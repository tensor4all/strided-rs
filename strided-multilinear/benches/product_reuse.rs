//! Comparator benchmark for tensor4all/strided-rs#667:
//! Control (`SegPolyPlan`) vs private Ordered treatment vs private Reassociated
//! treatment.
//!
//! `harness = false`: runs
//! 1. Candidate preselection on a tuning matrix (`E_TILE in {1, 2}`,
//!    `O_TILE in {1, 2, 4}`, `Immediate` vs `BoundedScratch`, `ScalarGroupOnly` vs
//!    `BoundedScratchTile` vs `RegisterReuse`) over `C in {3, 32, 128, 129}` and
//!    receiver degrees `{0, 1, 7, 46, 257}`.
//! 2. Held-out full-layer comparison using the single preselected Ordered and
//!    single preselected Reassociated configurations (never picking the best
//!    kernel per held-out row):
//!    - MP-0b3 structural fixture (86 paths, 76 triples, 22 pairs), `N=128 E=5888`
//!      and `N=1024 E=47104`, `f32` and `f64`, `1` and `4` workers;
//!    - Non-MACE sparse polynomial (`48` paths, `12` pairs);
//!    - No-reuse control polynomial (`8` disjoint paths);
//!    - Minimal collision fixture.
//! 3. Reports plan cache hit/miss counts, compile time, planning bytes, per-worker
//!    scratch bytes, steady-state replay allocations, receiver layout conversion
//!    time (separate from replay), paired median latency, Q1/Q3, candidate/control
//!    ratio with bootstrap 95% CI (10,000 resamples, seed 234), and numerical
//!    verification (exact bitwise equality for Ordered; A2 f64-reference gate for
//!    Reassociated).
//!
//! ```text
//! cargo bench --profile release -p strided-multilinear --bench product_reuse
//! ```

#[allow(dead_code)]
#[path = "product_reuse/mod.rs"]
mod product_reuse;

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use strided_basic::{Exec, Pool};
use strided_multilinear::lane_width;

use product_reuse::control::{convert_major_to_interleaved, get_or_compile_control, ControlCache};
use product_reuse::fixtures::{
    minimal_collision_problem, mp0b3_problem, no_reuse_problem, non_mace_poly_problem, Graph,
    Problem,
};
use product_reuse::oracle::{
    assert_bitwise_eq, check_against_f64_ref, eval_f64_reference, ScalarElem,
};
use product_reuse::ordered::{OrderedCache, OrderedConfig, OrderedDispatch, ReuseMode};
use product_reuse::reassoc::{ReassocCache, ReassocConfig, ReassocDispatch, ReassocStrategy};

// ---- Process-wide allocation counter across all participating threads -------

static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);
static GLOBAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            GLOBAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            GLOBAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            GLOBAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Counts heap allocations across all threads in the process during `f`.
/// Inactive during timed loops so steady-state timing incurs no atomic RMWs.
fn count_allocs_all_threads<R>(f: impl FnOnce() -> R) -> (R, usize) {
    GLOBAL_ALLOCS.store(0, Ordering::SeqCst);
    COUNTING_ACTIVE.store(true, Ordering::SeqCst);
    let out = f();
    COUNTING_ACTIVE.store(false, Ordering::SeqCst);
    let count = GLOBAL_ALLOCS.load(Ordering::SeqCst);
    (out, count)
}

// ---- Paired timing and bootstrap CI (seed 234, 10,000 resamples) ------------

const PAIRED_SAMPLES: usize = 12;
const SAMPLE_TARGET: Duration = Duration::from_millis(8);
const BOOTSTRAP_RESAMPLES: usize = 10_000;
const BOOTSTRAP_SEED: u64 = 234;

#[derive(Clone, Copy, Debug)]
struct TimingStats {
    median_us: f64,
    q1_us: f64,
    q3_us: f64,
}

#[derive(Clone, Debug)]
struct PairedResult {
    ctrl: TimingStats,
    cand: TimingStats,
    ratio_median: f64,
    ratio_ci_lo: f64,
    ratio_ci_hi: f64,
    ctrl_samples_us: Vec<f64>,
    cand_samples_us: Vec<f64>,
    ratios: Vec<f64>,
}

fn summarize(samples: &[f64]) -> TimingStats {
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    TimingStats {
        median_us: s[n / 2],
        q1_us: s[n / 4],
        q3_us: s[(3 * n) / 4],
    }
}

/// Paired alternating AB/BA timing with bootstrap 95% CI on paired candidate/control
/// ratios (10,000 resamples, seed 234).
fn measure_paired(
    mut ctrl_call: impl FnMut(),
    mut cand_call: impl FnMut(),
    samples: usize,
) -> PairedResult {
    // Warm both outside timing.
    ctrl_call();
    cand_call();

    let mut ctrl_us = Vec::with_capacity(samples);
    let mut cand_us = Vec::with_capacity(samples);

    let time_one = |f: &mut dyn FnMut()| -> f64 {
        let start = Instant::now();
        let mut iters = 0u32;
        while iters == 0 || start.elapsed() < SAMPLE_TARGET {
            f();
            iters += 1;
        }
        start.elapsed().as_secs_f64() * 1e6 / f64::from(iters)
    };

    for s in 0..samples {
        if s % 2 == 0 {
            let t_ctrl = time_one(&mut ctrl_call);
            let t_cand = time_one(&mut cand_call);
            ctrl_us.push(t_ctrl);
            cand_us.push(t_cand);
        } else {
            let t_cand = time_one(&mut cand_call);
            let t_ctrl = time_one(&mut ctrl_call);
            ctrl_us.push(t_ctrl);
            cand_us.push(t_cand);
        }
    }

    let ratios: Vec<f64> = cand_us
        .iter()
        .zip(ctrl_us.iter())
        .map(|(ca, ct)| ca / ct)
        .collect();
    let mut sorted_ratios = ratios.clone();
    sorted_ratios.sort_by(f64::total_cmp);
    let ratio_median = sorted_ratios[sorted_ratios.len() / 2];

    // Deterministic 10,000-sample percentile bootstrap with seed 234.
    let mut rng = BOOTSTRAP_SEED ^ 0x9e37_79b9_7f4a_7c15;
    let mut boot_medians = Vec::with_capacity(BOOTSTRAP_RESAMPLES);
    let mut resample = vec![0.0f64; ratios.len()];
    for _ in 0..BOOTSTRAP_RESAMPLES {
        for slot in &mut resample {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let idx = ((rng >> 33) as usize) % ratios.len();
            *slot = ratios[idx];
        }
        resample.sort_by(f64::total_cmp);
        boot_medians.push(resample[resample.len() / 2]);
    }
    boot_medians.sort_by(f64::total_cmp);
    let ratio_ci_lo = boot_medians[(BOOTSTRAP_RESAMPLES as f64 * 0.025) as usize];
    let ratio_ci_hi = boot_medians[(BOOTSTRAP_RESAMPLES as f64 * 0.975) as usize];

    PairedResult {
        ctrl: summarize(&ctrl_us),
        cand: summarize(&cand_us),
        ratio_median,
        ratio_ci_lo,
        ratio_ci_hi,
        ctrl_samples_us: ctrl_us,
        cand_samples_us: cand_us,
        ratios,
    }
}

fn measure_single(mut call: impl FnMut(), samples: usize) -> (TimingStats, Vec<f64>) {
    call();
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        let mut iters = 0u32;
        while iters == 0 || start.elapsed() < SAMPLE_TARGET {
            call();
            iters += 1;
        }
        times.push(start.elapsed().as_secs_f64() * 1e6 / f64::from(iters));
    }
    let stats = summarize(&times);
    (stats, times)
}

fn exec_for<'a>(pool: Option<&'a Pool>, workers: usize) -> Exec<'a> {
    if workers <= 1 {
        Exec::serial()
    } else {
        Exec::new(pool.expect("pool required for workers > 1"), workers).expect("pool token")
    }
}

fn format_samples(xs: &[f64], decimals: usize) -> String {
    let parts: Vec<String> = xs.iter().map(|v| format!("{v:.decimals$}")).collect();
    format!("[{}]", parts.join(", "))
}

fn print_host_state(tag: &str) {
    let cpus_allowed = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Cpus_allowed_list:"))
                .map(|l| l.trim().to_string())
        })
        .unwrap_or_else(|| "Cpus_allowed_list: unavailable".to_string());
    let smt = std::fs::read_to_string("/sys/devices/system/cpu/smt/active")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "n/a".to_string());
    let gov = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "n/a".to_string());
    let no_turbo = std::fs::read_to_string("/sys/devices/system/cpu/intel_pstate/no_turbo")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "n/a".to_string());
    let loadavg = std::fs::read_to_string("/proc/loadavg")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "n/a".to_string());
    println!(
        "host_state[{tag}]: {cpus_allowed} | smt_active={smt} | governor={gov} | intel_no_turbo={no_turbo} | loadavg=\"{loadavg}\""
    );
}

fn measure_reference_cell<T: ScalarElem + OrderedDispatch + ReassocDispatch>(
    prob: &Problem<T>,
    workers: usize,
    pool: Option<&Pool>,
    samples: usize,
) -> (TimingStats, Vec<f64>) {
    let map_ids = prob.map_ids();
    let e = prob.graph.num_edges();
    let mut ctrl_cache = ControlCache::<T>::new();
    let mut out_ctrl = vec![vec![T::zero(); prob.outputs[0].data.len()]];
    prob.with_call(
        &mut out_ctrl,
        |spec, in_l, out_l, in_v, out_v_ctrl, topos| {
            let ctrl = get_or_compile_control(&mut ctrl_cache, spec, in_l, out_l, &map_ids)
                .expect("ref ctrl")
                .clone();
            let mut s_ctrl = vec![T::zero(); ctrl.scratch_len(workers, e)];
            let mut exec = exec_for(pool, workers);
            measure_single(
                || {
                    ctrl.execute_into(
                        out_v_ctrl,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ctrl,
                        black_box(exec.reborrow()),
                    )
                    .expect("ref ctrl exec");
                },
                samples,
            )
        },
    )
}

// ---- Candidate preselection on tuning matrix --------------------------------

fn preselect_candidates<T: ScalarElem + OrderedDispatch + ReassocDispatch>(
    samples: usize,
) -> (OrderedConfig, ReassocConfig) {
    println!(
        "\n=== Stage 1: Candidate matrix preselection ({}) ===",
        T::NAME
    );
    println!(
        "{:<42} {:>10} {:>10} {:>9} {:>9} {:>8}",
        "candidate", "ctrl us", "cand us", "ratio", "scratch/w", "plan B"
    );

    // Tuning graph: mixed receiver degrees `{0, 1, 7, 46, 257}` repeated to realistic size,
    // distinct from the held-out Si128/Si1024 full-layer graphs.
    let mut tuning_degrees = Vec::new();
    for _ in 0..4 {
        tuning_degrees.extend_from_slice(&[0, 1, 7, 46, 257]);
    }
    let tuning_graph = Graph::from_receiver_degrees(&tuning_degrees, 11);
    let tuning_channels = [3usize, 32, 128, 129];

    let ordered_candidates = [
        OrderedConfig {
            edge_tile: 1,
            out_tile: 1,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 1,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 1,
            out_tile: 2,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 2,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 1,
            out_tile: 4,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 4,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 1,
            out_tile: 1,
            reuse_mode: ReuseMode::BoundedScratch,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 1,
            reuse_mode: ReuseMode::BoundedScratch,
        },
    ];

    let reassoc_candidates = [
        ReassocConfig {
            strategy: ReassocStrategy::ScalarGroupOnly,
            edge_tile: 1,
            out_tile: 4,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::ScalarGroupOnly,
            edge_tile: 2,
            out_tile: 4,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::BoundedScratchTile,
            edge_tile: 1,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::BoundedScratchTile,
            edge_tile: 2,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 1,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 1,
            out_tile: 2,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 2,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 1,
            out_tile: 4,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 4,
            allow_no_reuse: false,
        },
    ];

    // Preselect by geometric mean of candidate/control ratios across the tuning C values
    // (weighted equally across {3, 32, 128, 129} on the mixed-degree tuning graph).
    let mut best_ordered = (f64::INFINITY, ordered_candidates[0]);
    for cfg in ordered_candidates {
        let mut log_ratio_sum = 0.0f64;
        let mut last_ctrl = 0.0;
        let mut last_cand = 0.0;
        let mut last_scratch = 0usize;
        let mut last_plan_b = 0usize;
        for &c in &tuning_channels {
            let prob = mp0b3_problem::<T>("tune", tuning_graph.clone(), c, 42, false);
            let map_ids = prob.map_ids();
            let mut ctrl_cache = ControlCache::<T>::new();
            let mut ord_cache = OrderedCache::<T>::new(cfg);
            let mut out_ctrl = vec![vec![T::zero(); prob.outputs[0].data.len()]];
            let mut out_ord = [vec![T::zero(); prob.outputs[0].data.len()]];

            let (paired, scratch_w, plan_b) = prob.with_call(
                &mut out_ctrl,
                |spec, in_l, out_l, in_v, out_v_ctrl, topos| {
                    let ctrl = get_or_compile_control(&mut ctrl_cache, spec, in_l, out_l, &map_ids)
                        .expect("ctrl compile")
                        .clone();
                    let ord = ord_cache
                        .get_or_compile(spec, in_l, out_l, &map_ids)
                        .expect("ord compile")
                        .clone();
                    let mut s_ctrl = vec![T::zero(); ctrl.scratch_len(1, prob.graph.num_edges())];
                    let mut s_ord = vec![T::zero(); ord.scratch_len(1, prob.graph.num_edges())];
                    let mut out_v_ord = [strided_basic::RawStridedMut::new(
                        &mut out_ord[0],
                        &prob.outputs[0].dims,
                        &prob.outputs[0].strides,
                        0,
                    )
                    .expect("out view")];
                    let paired = measure_paired(
                        || {
                            ctrl.execute_into(
                                out_v_ctrl,
                                in_v,
                                spec.indexes,
                                topos,
                                &mut s_ctrl,
                                black_box(Exec::serial()),
                            )
                            .expect("ctrl exec");
                        },
                        || {
                            ord.execute_into(
                                &mut out_v_ord,
                                in_v,
                                spec.indexes,
                                topos,
                                &mut s_ord,
                                black_box(Exec::serial()),
                            )
                            .expect("ord exec");
                        },
                        samples,
                    );
                    (
                        paired,
                        ord.scratch_bytes_per_worker(prob.graph.num_edges()),
                        ord.plan_bytes,
                    )
                },
            );
            // Verify exact bitwise equality on every tuning point!
            assert_bitwise_eq("tune-ordered", &out_ord[0], &out_ctrl[0]);
            log_ratio_sum += paired.ratio_median.ln();
            if c == 128 {
                last_ctrl = paired.ctrl.median_us;
                last_cand = paired.cand.median_us;
                last_scratch = scratch_w;
                last_plan_b = plan_b;
            }
        }
        let geo = (log_ratio_sum / tuning_channels.len() as f64).exp();
        let mode_str = match cfg.reuse_mode {
            ReuseMode::Immediate => format!("imm/E{}/O{}", cfg.edge_tile, cfg.out_tile),
            ReuseMode::BoundedScratch => format!("bnd/E{}", cfg.edge_tile),
        };
        println!(
            "{:<42} {:>10.1} {:>10.1} {:>9.3} {:>9} {:>8}",
            format!("ordered/{mode_str} (C=128; geo={geo:.3})"),
            last_ctrl,
            last_cand,
            last_cand / last_ctrl,
            last_scratch,
            last_plan_b,
        );
        if geo < best_ordered.0 {
            best_ordered = (geo, cfg);
        }
    }

    let mut best_reassoc = (f64::INFINITY, reassoc_candidates[0]);
    for cfg in reassoc_candidates {
        let mut log_ratio_sum = 0.0f64;
        let mut last_ctrl = 0.0;
        let mut last_cand = 0.0;
        let mut last_scratch = 0usize;
        let mut last_plan_b = 0usize;
        for &c in &tuning_channels {
            let prob = mp0b3_problem::<T>("tune", tuning_graph.clone(), c, 42, false);
            let map_ids = prob.map_ids();
            let mut ctrl_cache = ControlCache::<T>::new();
            let mut rea_cache = ReassocCache::<T>::new(cfg);
            let mut out_ctrl = vec![vec![T::zero(); prob.outputs[0].data.len()]];
            let mut out_rea = [vec![T::zero(); prob.outputs[0].data.len()]];

            let (paired, scratch_w, plan_b, ref64, abs_sum) = prob.with_call(
                &mut out_ctrl,
                |spec, in_l, out_l, in_v, out_v_ctrl, topos| {
                    let ctrl = get_or_compile_control(&mut ctrl_cache, spec, in_l, out_l, &map_ids)
                        .expect("ctrl compile")
                        .clone();
                    let rea = rea_cache
                        .get_or_compile(spec, in_l, out_l, &map_ids)
                        .expect("rea compile")
                        .clone();
                    let mut s_ctrl = vec![T::zero(); ctrl.scratch_len(1, prob.graph.num_edges())];
                    let mut s_rea = vec![T::zero(); rea.scratch_len(1, prob.graph.num_edges())];
                    let mut out_v_rea = [strided_basic::RawStridedMut::new(
                        &mut out_rea[0],
                        &prob.outputs[0].dims,
                        &prob.outputs[0].strides,
                        0,
                    )
                    .expect("out view")];
                    let paired = measure_paired(
                        || {
                            ctrl.execute_into(
                                out_v_ctrl,
                                in_v,
                                spec.indexes,
                                topos,
                                &mut s_ctrl,
                                black_box(Exec::serial()),
                            )
                            .expect("ctrl exec");
                        },
                        || {
                            rea.execute_into(
                                &mut out_v_rea,
                                in_v,
                                spec.indexes,
                                topos,
                                &mut s_rea,
                                black_box(Exec::serial()),
                            )
                            .expect("rea exec");
                        },
                        samples,
                    );
                    let (ref64, abs_sum) =
                        eval_f64_reference(spec, in_v, prob.outputs[0].dims, topos, None);
                    (
                        paired,
                        rea.scratch_bytes_per_worker(prob.graph.num_edges()),
                        rea.plan_bytes,
                        ref64,
                        abs_sum,
                    )
                },
            );
            let err = check_against_f64_ref(&out_rea[0], &ref64, abs_sum);
            assert!(
                err.gate_passed,
                "tune-reassoc failed A2 gate (C={c}, {:?}): {err:?}",
                cfg
            );
            log_ratio_sum += paired.ratio_median.ln();
            if c == 128 {
                last_ctrl = paired.ctrl.median_us;
                last_cand = paired.cand.median_us;
                last_scratch = scratch_w;
                last_plan_b = plan_b;
            }
        }
        let geo = (log_ratio_sum / tuning_channels.len() as f64).exp();
        let strat_str = match cfg.strategy {
            ReassocStrategy::ScalarGroupOnly => {
                format!("scalar/E{}/O{}", cfg.edge_tile, cfg.out_tile)
            }
            ReassocStrategy::BoundedScratchTile => format!("bnd/E{}", cfg.edge_tile),
            ReassocStrategy::RegisterReuse => format!("reg/E{}/O{}", cfg.edge_tile, cfg.out_tile),
        };
        println!(
            "{:<42} {:>10.1} {:>10.1} {:>9.3} {:>9} {:>8}",
            format!("reassoc/{strat_str} (C=128; geo={geo:.3})"),
            last_ctrl,
            last_cand,
            last_cand / last_ctrl,
            last_scratch,
            last_plan_b,
        );
        if geo < best_reassoc.0 {
            best_reassoc = (geo, cfg);
        }
    }

    println!(
        "Preselected ({}): Ordered={:?} (geo={:.3}), Reassoc={:?} (geo={:.3})",
        T::NAME,
        best_ordered.1,
        best_ordered.0,
        best_reassoc.1,
        best_reassoc.0
    );
    (best_ordered.1, best_reassoc.1)
}

// ---- Stage 2: Held-out comparison -------------------------------------------

fn run_held_out_case<T: ScalarElem + OrderedDispatch + ReassocDispatch>(
    prob: &Problem<T>,
    workers: usize,
    pool: Option<&Pool>,
    ord_cfg: OrderedConfig,
    rea_cfg: ReassocConfig,
    samples: usize,
) {
    let map_ids = prob.map_ids();
    let e = prob.graph.num_edges();
    let n = prob.graph.num_nodes;
    let c = prob.channels;

    let mut ctrl_cache = ControlCache::<T>::new();
    let mut ord_cache = OrderedCache::<T>::new(ord_cfg);
    let mut rea_cache = ReassocCache::<T>::new(rea_cfg);

    let mut out_ctrl = vec![vec![T::zero(); prob.outputs[0].data.len()]];
    let mut out_ord = [vec![T::zero(); prob.outputs[0].data.len()]];
    let mut out_rea = [vec![T::zero(); prob.outputs[0].data.len()]];

    let label = format!("{}/{}/w{}", prob.name, T::NAME, workers);

    let (
        paired_ord,
        paired_rea,
        alloc_ctrl,
        alloc_ord,
        alloc_rea,
        ctrl_meta,
        ord_meta,
        rea_meta,
        ref64,
        abs_sum,
    ) = prob.with_call(
        &mut out_ctrl,
        |spec, in_l, out_l, in_v, out_v_ctrl, topos| {
            // Compile once, then verify cache hit on second lookup.
            let ctrl = get_or_compile_control(&mut ctrl_cache, spec, in_l, out_l, &map_ids)
                .expect("ctrl")
                .clone();
            let _ =
                get_or_compile_control(&mut ctrl_cache, spec, in_l, out_l, &map_ids).expect("hit");

            let ord = ord_cache
                .get_or_compile(spec, in_l, out_l, &map_ids)
                .expect("ord")
                .clone();
            let _ = ord_cache
                .get_or_compile(spec, in_l, out_l, &map_ids)
                .expect("hit");

            let rea = rea_cache
                .get_or_compile(spec, in_l, out_l, &map_ids)
                .expect("rea")
                .clone();
            let _ = rea_cache
                .get_or_compile(spec, in_l, out_l, &map_ids)
                .expect("hit");

            let mut s_ctrl = vec![T::zero(); ctrl.scratch_len(workers, e)];
            let mut s_ord = vec![T::zero(); ord.scratch_len(workers, e)];
            let mut s_rea = vec![T::zero(); rea.scratch_len(workers, e)];

            let mut out_v_ord = [strided_basic::RawStridedMut::new(
                &mut out_ord[0],
                &prob.outputs[0].dims,
                &prob.outputs[0].strides,
                0,
            )
            .expect("ord out")];
            let mut out_v_rea = [strided_basic::RawStridedMut::new(
                &mut out_rea[0],
                &prob.outputs[0].dims,
                &prob.outputs[0].strides,
                0,
            )
            .expect("rea out")];

            // Reuse one root Exec token across warmup, allocation check, and timing
            // so dev-dependency `threadteam/ledger` root registration does not run
            // inside the steady-state replay window.
            let mut exec_ctrl = exec_for(pool, workers);
            let mut exec_ord = exec_for(pool, workers);
            let mut exec_rea = exec_for(pool, workers);

            // Warm up with the exact timed worker configuration, then count heap
            // allocations across all threads in the process on steady-state replay.
            ctrl.execute_into(
                out_v_ctrl,
                in_v,
                spec.indexes,
                topos,
                &mut s_ctrl,
                exec_ctrl.reborrow(),
            )
            .expect("ctrl warmup");
            let (_, alloc_ctrl) = count_allocs_all_threads(|| {
                ctrl.execute_into(
                    out_v_ctrl,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut s_ctrl,
                    exec_ctrl.reborrow(),
                )
                .expect("ctrl");
            });
            ord.execute_into(
                &mut out_v_ord,
                in_v,
                spec.indexes,
                topos,
                &mut s_ord,
                exec_ord.reborrow(),
            )
            .expect("ord warmup");
            let (_, alloc_ord) = count_allocs_all_threads(|| {
                ord.execute_into(
                    &mut out_v_ord,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut s_ord,
                    exec_ord.reborrow(),
                )
                .expect("ord");
            });
            rea.execute_into(
                &mut out_v_rea,
                in_v,
                spec.indexes,
                topos,
                &mut s_rea,
                exec_rea.reborrow(),
            )
            .expect("rea warmup");
            let (_, alloc_rea) = count_allocs_all_threads(|| {
                rea.execute_into(
                    &mut out_v_rea,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut s_rea,
                    exec_rea.reborrow(),
                )
                .expect("rea");
            });

            // Paired measurements at requested worker count.
            let paired_ord = measure_paired(
                || {
                    ctrl.execute_into(
                        out_v_ctrl,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ctrl,
                        black_box(exec_ctrl.reborrow()),
                    )
                    .expect("ctrl");
                },
                || {
                    ord.execute_into(
                        &mut out_v_ord,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ord,
                        black_box(exec_ord.reborrow()),
                    )
                    .expect("ord");
                },
                samples,
            );

            let paired_rea = measure_paired(
                || {
                    ctrl.execute_into(
                        out_v_ctrl,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ctrl,
                        black_box(exec_ctrl.reborrow()),
                    )
                    .expect("ctrl");
                },
                || {
                    rea.execute_into(
                        &mut out_v_rea,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_rea,
                        black_box(exec_rea.reborrow()),
                    )
                    .expect("rea");
                },
                samples,
            );

            let (ref64, abs_sum) =
                eval_f64_reference(spec, in_v, prob.outputs[0].dims, topos, None);
            (
                paired_ord,
                paired_rea,
                alloc_ctrl,
                alloc_ord,
                alloc_rea,
                (ctrl.plan_bytes, ctrl.scratch_bytes_per_worker(e)),
                (
                    ord.plan_bytes,
                    ord.scratch_bytes_per_worker(e),
                    ord.num_shared_prefixes,
                    ord.num_prefix_reuses,
                ),
                (
                    rea.plan_bytes,
                    rea.scratch_bytes_per_worker(e),
                    rea.counts,
                    rea.uses_fast_path(),
                ),
                ref64,
                abs_sum,
            )
        },
    );

    // Receiver layout conversion timed separately (outside replay).
    let mut interleaved = vec![T::zero(); out_ctrl[0].len()];
    let (conv_stats, _conv_samples) = measure_single(
        || {
            convert_major_to_interleaved(
                black_box(&out_ctrl[0]),
                black_box(&mut interleaved),
                n,
                c,
                &prob.out_block_dims,
            );
        },
        samples.min(6),
    );

    // Verify correctness on the actual held-out outputs.
    assert_bitwise_eq(&format!("{label}/ordered"), &out_ord[0], &out_ctrl[0]);
    let err_rea = check_against_f64_ref(&out_rea[0], &ref64, abs_sum);
    assert!(
        err_rea.gate_passed,
        "{label}/reassoc failed A2 accuracy gate: {err_rea:?}"
    );

    let cs = ctrl_cache.stats();
    let os = ord_cache.stats();
    let rs = rea_cache.stats();

    println!(
        "{:<26} {:>9.1} {:>9.1} {:>6.3} [{:.3},{:.3}] | {:>9.1} {:>6.3} [{:.3},{:.3}] | conv {:>6.1}us | alloc {}/{}/{}",
        label,
        paired_ord.ctrl.median_us,
        paired_ord.cand.median_us,
        paired_ord.ratio_median,
        paired_ord.ratio_ci_lo,
        paired_ord.ratio_ci_hi,
        paired_rea.cand.median_us,
        paired_rea.ratio_median,
        paired_rea.ratio_ci_lo,
        paired_rea.ratio_ci_hi,
        conv_stats.median_us,
        alloc_ctrl,
        alloc_ord,
        alloc_rea,
    );
    println!(
        "   quartiles(us): ctrl=[{:.1},{:.1}] ord=[{:.1},{:.1}] rea=[{:.1},{:.1}] conv=[{:.1},{:.1}]",
        paired_ord.ctrl.q1_us,
        paired_ord.ctrl.q3_us,
        paired_ord.cand.q1_us,
        paired_ord.cand.q3_us,
        paired_rea.cand.q1_us,
        paired_rea.cand.q3_us,
        conv_stats.q1_us,
        conv_stats.q3_us,
    );
    println!(
        "   meta: planB ctrl={} ord={} rea={} | scratch/w ctrl={} ord={} rea={} | compile_us ctrl={:.1} ord={:.1} rea={:.1} | cache(h/m) {}/{} {}/{} {}/{} | ord_pfx={} reuse={} | rea_grp={}/{}/{} fast={} | rea_err max={:.2e} relL2={:.2e} gate={}",
        ctrl_meta.0,
        ord_meta.0,
        rea_meta.0,
        ctrl_meta.1,
        ord_meta.1,
        rea_meta.1,
        cs.last_compile_ns as f64 / 1e3,
        os.last_compile_ns as f64 / 1e3,
        rs.last_compile_ns as f64 / 1e3,
        cs.hits,
        cs.misses,
        os.hits,
        os.misses,
        rs.hits,
        rs.misses,
        ord_meta.2,
        ord_meta.3,
        rea_meta.2.raw_paths,
        rea_meta.2.triples,
        rea_meta.2.pairs,
        rea_meta.3,
        err_rea.max_abs,
        err_rea.rel_l2,
        err_rea.gate_passed,
    );
    println!(
        "   raw_ord_ctrl_us(AB/BA): {}",
        format_samples(&paired_ord.ctrl_samples_us, 1)
    );
    println!(
        "   raw_ord_cand_us(AB/BA): {}",
        format_samples(&paired_ord.cand_samples_us, 1)
    );
    println!(
        "   raw_ord_ratios:         {}",
        format_samples(&paired_ord.ratios, 4)
    );
    println!(
        "   raw_rea_ctrl_us(AB/BA): {}",
        format_samples(&paired_rea.ctrl_samples_us, 1)
    );
    println!(
        "   raw_rea_cand_us(AB/BA): {}",
        format_samples(&paired_rea.cand_samples_us, 1)
    );
    println!(
        "   raw_rea_ratios:         {}",
        format_samples(&paired_rea.ratios, 4)
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageSelect {
    Stage1,
    Stage2,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerSelect {
    One,
    Four,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DtypeSelect {
    F32,
    F64,
    All,
}

struct CliOpts {
    samples: usize,
    stage: StageSelect,
    workers: WorkerSelect,
    dtype: DtypeSelect,
    ord_cfg_override: Option<OrderedConfig>,
    rea_cfg_override: Option<ReassocConfig>,
}

fn parse_ord_cfg(s: &str) -> OrderedConfig {
    let parts: Vec<&str> = s.split(':').collect();
    let mode = match parts.first().copied() {
        Some("imm") => ReuseMode::Immediate,
        Some("bnd") => ReuseMode::BoundedScratch,
        _ => panic!("invalid --ord-cfg {s:?}; expected <imm|bnd>:<e1|e2>[:o1|o2|o4]"),
    };
    let edge_tile = match parts.get(1).copied() {
        Some("e1") => 1,
        Some("e2") => 2,
        _ => panic!("invalid edge_tile in --ord-cfg {s:?}"),
    };
    let out_tile = match parts.get(2).copied() {
        None | Some("o1") => 1,
        Some("o2") => 2,
        Some("o4") => 4,
        _ => panic!("invalid out_tile in --ord-cfg {s:?}"),
    };
    OrderedConfig {
        edge_tile,
        out_tile,
        reuse_mode: mode,
    }
}

fn parse_rea_cfg(s: &str) -> ReassocConfig {
    let parts: Vec<&str> = s.split(':').collect();
    let strategy = match parts.first().copied() {
        Some("scalar") => ReassocStrategy::ScalarGroupOnly,
        Some("bnd") => ReassocStrategy::BoundedScratchTile,
        Some("reg") => ReassocStrategy::RegisterReuse,
        _ => panic!("invalid --rea-cfg {s:?}; expected <scalar|bnd|reg>:<e1|e2>[:o1|o2|o4]"),
    };
    let edge_tile = match parts.get(1).copied() {
        Some("e1") => 1,
        Some("e2") => 2,
        _ => panic!("invalid edge_tile in --rea-cfg {s:?}"),
    };
    let out_tile = match parts.get(2).copied() {
        None | Some("o1") => 1,
        Some("o2") => 2,
        Some("o4") => 4,
        _ => panic!("invalid out_tile in --rea-cfg {s:?}"),
    };
    ReassocConfig {
        strategy,
        edge_tile,
        out_tile,
        allow_no_reuse: false,
    }
}

fn parse_cli() -> CliOpts {
    let mut opts = CliOpts {
        samples: PAIRED_SAMPLES,
        stage: StageSelect::All,
        workers: WorkerSelect::All,
        dtype: DtypeSelect::All,
        ord_cfg_override: None,
        rea_cfg_override: None,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--quick" => opts.samples = 6,
            "--samples" => {
                i += 1;
                opts.samples = args[i].parse().expect("valid --samples");
            }
            "--stage" => {
                i += 1;
                opts.stage = match args[i].as_str() {
                    "1" => StageSelect::Stage1,
                    "2" => StageSelect::Stage2,
                    "all" => StageSelect::All,
                    other => panic!("invalid --stage {other:?}; expected 1|2|all"),
                };
            }
            "--workers" => {
                i += 1;
                opts.workers = match args[i].as_str() {
                    "1" => WorkerSelect::One,
                    "4" => WorkerSelect::Four,
                    "all" => WorkerSelect::All,
                    other => panic!("invalid --workers {other:?}; expected 1|4|all"),
                };
            }
            "--dtype" => {
                i += 1;
                opts.dtype = match args[i].as_str() {
                    "f32" => DtypeSelect::F32,
                    "f64" => DtypeSelect::F64,
                    "all" => DtypeSelect::All,
                    other => panic!("invalid --dtype {other:?}; expected f32|f64|all"),
                };
            }
            "--ord-cfg" => {
                i += 1;
                opts.ord_cfg_override = Some(parse_ord_cfg(&args[i]));
            }
            "--rea-cfg" => {
                i += 1;
                opts.rea_cfg_override = Some(parse_rea_cfg(&args[i]));
            }
            "--bench" => {}
            other => panic!("unknown arg {other:?}"),
        }
        i += 1;
    }
    opts
}

fn default_stage1_configs<T: ScalarElem>() -> (OrderedConfig, ReassocConfig) {
    let ord = OrderedConfig {
        edge_tile: if T::NAME == "f64" { 2 } else { 1 },
        out_tile: 1,
        reuse_mode: ReuseMode::BoundedScratch,
    };
    let rea = ReassocConfig {
        strategy: ReassocStrategy::BoundedScratchTile,
        edge_tile: 2,
        out_tile: 1,
        allow_no_reuse: false,
    };
    (ord, rea)
}

fn run_suite<T: ScalarElem + OrderedDispatch + ReassocDispatch>(
    pool: Option<&Pool>,
    opts: &CliOpts,
) {
    let (ord_cfg, rea_cfg) = match opts.stage {
        StageSelect::Stage1 => {
            let _ = preselect_candidates::<T>(opts.samples.min(8));
            return;
        }
        StageSelect::All => preselect_candidates::<T>(opts.samples.min(8)),
        StageSelect::Stage2 => {
            let (def_ord, def_rea) = default_stage1_configs::<T>();
            (
                opts.ord_cfg_override.unwrap_or(def_ord),
                opts.rea_cfg_override.unwrap_or(def_rea),
            )
        }
    };

    let worker_list: &[usize] = match opts.workers {
        WorkerSelect::One => &[1],
        WorkerSelect::Four => &[4],
        WorkerSelect::All => &[1, 4],
    };

    println!(
        "\n=== Stage 2: Held-out comparison ({}, ord={:?}, rea={:?}, workers={:?}) ===",
        T::NAME,
        ord_cfg,
        rea_cfg,
        worker_list,
    );
    println!(
        "{:<26} {:>9} {:>9} {:>20} | {:>9} {:>20} | {:>13} | allocs(w)",
        "case",
        "ctrl us",
        "ord us",
        "ord/ctrl [95% CI]",
        "rea us",
        "rea/ctrl [95% CI]",
        "recv conv"
    );

    // Held-out graphs (independent of tuning graph).
    let g_small = Graph::uniform(128, 46, 1001); // N=128, E=5888 (Si128 scale)
    let g_large = Graph::uniform(1024, 46, 2002); // N=1024, E=47104 (Si1024 scale)
    let g_mixed = Graph::from_receiver_degrees(&[0, 1, 7, 46, 257, 46, 7, 1, 0, 13], 3003);

    let p_mp_small = mp0b3_problem::<T>("mp0b3-Si128", g_small.clone(), 128, 501, false);
    let p_mp_large = mp0b3_problem::<T>("mp0b3-Si1024", g_large, 128, 502, false);
    let p_non_mace = non_mace_poly_problem::<T>(g_small.clone(), 128, 503);
    let p_no_reuse = no_reuse_problem::<T>(g_small, 128, 504);
    let p_collision = minimal_collision_problem::<T>(g_mixed, 129, 505, false, false);

    let ref_workers = worker_list[0];
    let (ref_pre_stats, ref_pre_samples) =
        measure_reference_cell(&p_mp_small, ref_workers, pool, opts.samples);
    println!(
        "ref_preflight ({}/w{} mp0b3-Si128 ctrl): median={:.1}us Q1={:.1} Q3={:.1} samples={}",
        T::NAME,
        ref_workers,
        ref_pre_stats.median_us,
        ref_pre_stats.q1_us,
        ref_pre_stats.q3_us,
        format_samples(&ref_pre_samples, 1),
    );

    for &workers in worker_list {
        run_held_out_case(&p_mp_small, workers, pool, ord_cfg, rea_cfg, opts.samples);
        run_held_out_case(&p_mp_large, workers, pool, ord_cfg, rea_cfg, opts.samples);
        run_held_out_case(&p_non_mace, workers, pool, ord_cfg, rea_cfg, opts.samples);
        if workers == 1 {
            run_held_out_case(&p_no_reuse, 1, pool, ord_cfg, rea_cfg, opts.samples);
            run_held_out_case(&p_collision, 1, pool, ord_cfg, rea_cfg, opts.samples);
        }
    }

    let (ref_post_stats, ref_post_samples) =
        measure_reference_cell(&p_mp_small, ref_workers, pool, opts.samples);
    let drift_pct =
        (ref_post_stats.median_us - ref_pre_stats.median_us) / ref_pre_stats.median_us * 100.0;
    println!(
        "ref_postflight ({}/w{} mp0b3-Si128 ctrl): median={:.1}us Q1={:.1} Q3={:.1} drift={:+.2}% (gate<=10%: {}) samples={}",
        T::NAME,
        ref_workers,
        ref_post_stats.median_us,
        ref_post_stats.q1_us,
        ref_post_stats.q3_us,
        drift_pct,
        drift_pct.abs() <= 10.0,
        format_samples(&ref_post_samples, 1),
    );
}

fn main() {
    let opts = parse_cli();

    println!(
        "strided-multilinear #667 product-reuse comparator | lane_width: f32={} f64={} | paired_samples={} | bootstrap={} (seed={}) | stage={:?} | workers={:?} | dtype={:?}",
        lane_width::<f32>(),
        lane_width::<f64>(),
        opts.samples,
        BOOTSTRAP_RESAMPLES,
        BOOTSTRAP_SEED,
        opts.stage,
        opts.workers,
        opts.dtype,
    );
    print_host_state("start");

    if let Ok(data_dir) = std::env::var("DATA") {
        let json_path = std::path::Path::new(&data_dir).join("models/mp0b.e3rs/mace_lite.json");
        println!(
            "DATA env set: {} (exists={})",
            json_path.display(),
            json_path.exists()
        );
    } else {
        println!("DATA env not set: using pure-math SO(3) MP-0b3 structural fixture (86/76/22).");
    }

    let need_pool = opts.stage != StageSelect::Stage1
        && matches!(opts.workers, WorkerSelect::Four | WorkerSelect::All);
    let pool = if need_pool {
        Some(Pool::builder().threads(4).build().expect("4-thread pool"))
    } else {
        None
    };

    if matches!(opts.dtype, DtypeSelect::F32 | DtypeSelect::All) {
        run_suite::<f32>(pool.as_ref(), &opts);
    }
    if matches!(opts.dtype, DtypeSelect::F64 | DtypeSelect::All) {
        run_suite::<f64>(pool.as_ref(), &opts);
    }
    print_host_state("end");
}
