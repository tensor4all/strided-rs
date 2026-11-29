//! #537 sweep: block width x threads for the strided softmax walk (`outer == 1`).
//!
//! Env: `SAMPLES` (default 21), `THREADS` (pool size / budget, default 1), `AXIS` (default 512).
//! Block width is chosen per process with `MEASURE_BLOCK` (measurement-only patch; unset = policy).
//! Prints one line per `inner`: median and min ns.
use core::mem::MaybeUninit;
use std::hint::black_box;
use std::time::Instant;
use strided_basic::Exec;
use strided_nn::{softmax_axis_f32, softmax_axis_scratch_len, AxisShape};

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

fn time(samples: usize, mut f: impl FnMut()) -> (f64, f64) {
    f();
    let t = Instant::now();
    f();
    let one = t.elapsed().as_nanos().max(1) as f64;
    let reps = ((2.0e6 / one).ceil() as usize).clamp(1, 100_000);
    let mut v: Vec<f64> = (0..samples)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_nanos() as f64 / reps as f64
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0])
}

fn main() {
    let samples = env("SAMPLES", 21);
    let threads = env("THREADS", 1);
    let axis = env("AXIS", 512);
    let pool = threadteam::Pool::builder()
        .threads(threads)
        .build()
        .unwrap();
    for &inner in &[16usize, 64, 256, 1024] {
        let n = axis * inner;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 2654435761) % 1000) as f32 / 40.0 - 12.0)
            .collect();
        let mut out = vec![MaybeUninit::<f32>::uninit(); n];
        let s = AxisShape {
            inner,
            axis_len: axis,
            outer: 1,
        };
        let mut sc = vec![0.0f32; softmax_axis_scratch_len::<f32>(s, threads)];
        let mut e = if threads == 1 {
            Exec::serial()
        } else {
            Exec::new(&pool, threads).unwrap()
        };
        let (med, min) = time(samples, || {
            softmax_axis_f32(s, black_box(&x), &mut out, &mut sc, e.reborrow()).unwrap();
        });
        println!(
            "block={} axis={axis} inner={inner} T={threads} median_ns={med:.0} min_ns={min:.0}",
            std::env::var("MEASURE_BLOCK").unwrap_or("policy".into())
        );
    }
}
