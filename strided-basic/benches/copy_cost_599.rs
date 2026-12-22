//! Calibration rows for the shared copy cost model (tensor4all/strided-rs#599).
//!
//! Serial only. Each row is one layout copied by one engine
//! (`strided_perm::copy_into` or `CopyPlan::execute`), in nanoseconds per
//! element, beside what the shared model prices it at.
//!
//! * `contig`: rank 1, unit stride on both sides (the `Copy` row).
//! * `stride2`, `stride8`: rank 1, one-element runs without a transposition
//!   (stride 8 of `f64` puts every element on its own cache line).
//! * `run4`, `run16`: rank 2, runs of 4 and 16 elements with an equal gap.
//! * `transpose`: `n x n`, column-major destination, row-major source.
//!
//! `bytes` is the working set as the model computes it (the sum of the two
//! spans). Each cell warms up for [`Budget::warmup`], then takes
//! [`Budget::samples`] samples of at least [`Budget::sample`] each; the row
//! reports their median, minimum and maximum. `cpu` and `khz` are the CPU the
//! process is on and its `scaling_cur_freq` right after the row's last sample,
//! so pin the process to one CPU. On a host without cpufreq sysfs, `khz` is
//! that CPU's `cpu MHz` of `/proc/cpuinfo` instead, written `cpuinfo:<khz>`.
//! `nproc` is the host's online CPU count. The header records the host state.
//!
//! ```text
//! taskset -c 2 cargo bench -p strided-basic --bench copy_cost_599
//! ```
//!
//! `COPY_COST_599_QUICK=1` shortens every budget to check that the probe runs;
//! those rows are not measurements.

use std::fs;
use std::hint::black_box;
use std::time::{Duration, Instant};

use num_complex::Complex64;
use strided_basic::CopyPlan;
use strided_perm::{copy_into, copy_ns_per_element_for_plan, copy_ns_per_element_of, HostClass};
use strided_view::{RawStridedMut, RawStridedRef, StridedView, StridedViewMut};
use threadteam::Exec;

struct Budget {
    warmup: Duration,
    sample: Duration,
    samples: usize,
}

/// Model-side working sets of the rank-1 and rank-2 gapped rows: three inside
/// 1 MiB and three past it.
const TARGET_BYTES: [usize; 6] = [32 << 10, 128 << 10, 512 << 10, 4 << 20, 32 << 20, 256 << 20];

/// Sides of the transposing rows.
const SIDES: [usize; 13] = [
    32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096,
];

struct Layout {
    case: &'static str,
    dims: Vec<usize>,
    dst: Vec<isize>,
    src: Vec<isize>,
    /// Run length the model is asked at; `None` for a single contiguous run.
    run_len: Option<usize>,
}

fn layouts(element: usize) -> Vec<Layout> {
    let mut out = Vec::new();
    for bytes in TARGET_BYTES {
        for (case, stride) in [("contig", 1usize), ("stride2", 2), ("stride8", 8)] {
            let n = bytes / (2 * element * stride);
            out.push(Layout {
                case,
                dims: vec![n],
                dst: vec![stride as isize],
                src: vec![stride as isize],
                run_len: (stride != 1).then_some(1),
            });
        }
        for (case, run) in [("run4", 4usize), ("run16", 16)] {
            // Each run is followed by a gap of its own length.
            let runs = bytes / (2 * element * 2 * run);
            let strides = vec![1, 2 * run as isize];
            out.push(Layout {
                case,
                dims: vec![run, runs],
                dst: strides.clone(),
                src: strides,
                run_len: Some(run),
            });
        }
    }
    for n in SIDES {
        out.push(Layout {
            case: "transpose",
            dims: vec![n, n],
            dst: vec![1, n as isize],
            src: vec![n as isize, 1],
            run_len: Some(1),
        });
    }
    out
}

fn span(dims: &[usize], strides: &[isize]) -> usize {
    1 + dims
        .iter()
        .zip(strides)
        .map(|(&d, &s)| (d - 1) * s.unsigned_abs())
        .sum::<usize>()
}

/// `[median, min, max]` nanoseconds per element of `copy`.
fn measure(budget: &Budget, elements: usize, mut copy: impl FnMut()) -> [f64; 3] {
    let start = Instant::now();
    let mut warm = 0u32;
    while warm == 0 || start.elapsed() < budget.warmup {
        copy();
        warm += 1;
    }
    let once = start.elapsed() / warm;
    let reps = (budget.sample.as_nanos() / once.as_nanos().max(1) + 1) as usize;
    let mut samples: Vec<f64> = (0..budget.samples)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..reps {
                copy();
            }
            start.elapsed().as_secs_f64() * 1e9 / (reps * elements) as f64
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    [
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
    ]
}

fn read(path: &str) -> String {
    fs::read_to_string(path).map_or_else(|_| "n/a".into(), |s| s.trim().to_owned())
}

/// The CPU this thread last ran on (field 39 of `/proc/self/stat`).
fn current_cpu() -> Option<usize> {
    let stat = fs::read_to_string("/proc/self/stat").ok()?;
    stat.rsplit_once(')')?
        .1
        .split_whitespace()
        .nth(36)?
        .parse()
        .ok()
}

fn cpu_and_khz() -> (String, String) {
    current_cpu().map_or_else(
        || ("n/a".into(), "n/a".into()),
        |cpu| {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
            let khz = fs::read_to_string(&path).map_or_else(
                |_| cpuinfo_khz(cpu).map_or_else(|| "n/a".into(), |k| format!("cpuinfo:{k}")),
                |s| s.trim().to_owned(),
            );
            (cpu.to_string(), khz)
        },
    )
}

/// `cpu MHz` of `/proc/cpuinfo` for `cpu`, in kHz.
fn cpuinfo_khz(cpu: usize) -> Option<u64> {
    let cpuinfo = read("/proc/cpuinfo");
    let mut this_cpu = false;
    for (key, value) in cpuinfo.lines().filter_map(|l| l.split_once(':')) {
        match key.trim() {
            "processor" => this_cpu = value.trim().parse() == Ok(cpu),
            "cpu MHz" if this_cpu => {
                return value
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .map(|mhz| (mhz * 1e3) as u64);
            }
            _ => {}
        }
    }
    None
}

/// CPUs online on the host. Not the affinity count, which is 1 under the pin.
fn online_cpus() -> usize {
    read("/proc/cpuinfo")
        .lines()
        .filter(|l| l.starts_with("processor"))
        .count()
}

fn print_header(host: HostClass) {
    let cpuinfo = read("/proc/cpuinfo");
    let model = cpuinfo
        .lines()
        .find(|l| l.starts_with("model name"))
        .and_then(|l| l.split_once(':'))
        .map_or("n/a", |(_, v)| v.trim());
    let cpu = current_cpu().unwrap_or(0);
    let cpu_dir = format!("/sys/devices/system/cpu/cpu{cpu}");
    println!("# host_class={} cpu_model={model}", host.name());
    println!(
        "# online_cpus={} affinity_cpus={} governor={} boost={} intel_no_turbo={} l2={} l3={}",
        read("/sys/devices/system/cpu/online"),
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        read(&format!("{cpu_dir}/cpufreq/scaling_governor")),
        read("/sys/devices/system/cpu/cpufreq/boost"),
        read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        read(&format!("{cpu_dir}/cache/index2/size")),
        read(&format!("{cpu_dir}/cache/index3/size")),
    );
    println!("# loadavg_start={}", read("/proc/loadavg"));
    println!(
        "engine,dtype,case,dims,elements,run_len,bytes,median_ns,min_ns,max_ns,model_ns,nproc,cpu,khz"
    );
}

fn rows<T>(budget: &Budget, host: HostClass, dtype: &str, one: T)
where
    T: Copy + Default + Send + Sync + 'static,
{
    for layout in layouts(size_of::<T>()) {
        let Layout {
            case,
            dims,
            dst,
            src,
            run_len,
        } = &layout;
        let elements: usize = dims.iter().product();
        let (dst_len, src_len) = (span(dims, dst), span(dims, src));
        let bytes = (dst_len + src_len) * size_of::<T>();
        // Both buffers are written here so that no sample pays a page fault.
        let source = vec![one; src_len];
        let mut dest = vec![one; dst_len];
        let print = |engine: &str, [med, min, max]: [f64; 3], model: f64| {
            let (cpu, khz) = cpu_and_khz();
            let shape = dims
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("x");
            println!(
                "{engine},{dtype},{case},{shape},{elements},{},{bytes},{med:.4},{min:.4},{max:.4},{model:.4},{},{cpu},{khz}",
                run_len.unwrap_or(elements),
                online_cpus(),
            );
        };

        {
            let view = StridedView::new(&source, dims, src, 0).expect("source layout");
            let mut out = StridedViewMut::new(&mut dest, dims, dst, 0).expect("dest layout");
            let timing = measure(budget, elements, || {
                copy_into(black_box(&mut out), black_box(&view), Exec::serial()).expect("copy");
            });
            let model = run_len.map_or_else(
                || copy_ns_per_element_of(host),
                |run| copy_ns_per_element_for_plan(host, bytes, run),
            );
            print("copy_into", timing, model);
        }

        let plan = CopyPlan::compile(dims, dst, src).expect("plan");
        let view = RawStridedRef::new(&source, dims, src, 0).expect("source layout");
        let mut out = RawStridedMut::new(&mut dest, dims, dst, 0).expect("dest layout");
        let timing = measure(budget, elements, || {
            plan.execute(black_box(&mut out), black_box(&view), Exec::serial())
                .expect("replay");
        });
        let model = plan.serial_cost::<T>().as_secs_f64() * 1e9 / elements as f64;
        print("copy_plan", timing, model);
    }
}

fn main() {
    let budget = if std::env::var_os("COPY_COST_599_QUICK").is_some() {
        Budget {
            warmup: Duration::ZERO,
            sample: Duration::ZERO,
            samples: 1,
        }
    } else {
        Budget {
            warmup: Duration::from_millis(100),
            sample: Duration::from_millis(5),
            samples: 21,
        }
    };
    let host = HostClass::detect();
    print_header(host);
    rows(&budget, host, "f64", 1.0f64);
    rows(&budget, host, "c64", Complex64::new(1.0, 1.0));
    println!("# loadavg_end={}", read("/proc/loadavg"));
}
