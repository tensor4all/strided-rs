//! Row families (`strided_nn::row`): `SoftmaxRow` and `NormRow` forward and VJPs, over a
//! contiguous axis, a strided axis and one long row, at the same element count.
//!
//! Plain `std::time` harness (no new dependency). Prints the median nanoseconds per call over
//! `SAMPLES` samples (default 21) and the masked / unmasked ratio. `THREADS=n` (default 1 =
//! serial `Exec`) runs every call on an `n`-thread pool budget. Threads are not pinned to
//! cores and the warm-up is a single call, so absolute numbers are not comparable across
//! machines; compare ratios measured in one run.
//!
//! `cargo bench -p strided-nn --bench row_families`  (env `SAMPLES`, `THREADS`, `LOG2N`,
//! and `ROW`, the row length: `LOG2N=8 ROW=16` is 16 x 16)

use core::mem::MaybeUninit;
use std::hint::black_box;
use std::time::Instant;

use strided_basic::Exec;
use strided_nn::row::{
    norm_row_forward, norm_row_scratch_len, norm_row_vjp_input, norm_row_vjp_params,
    softmax_row_forward, softmax_row_scratch_len, softmax_row_vjp, AxisShape, Map, MaskRef,
    NormEntry, NormRow, NormStats, NormStatsRef, SoftmaxEntry, SoftmaxRow,
};

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(default)
}

/// Median ns of one call; the inner repeat count targets about 2 ms per sample.
fn time(mut f: impl FnMut()) -> f64 {
    f();
    let t = Instant::now();
    f();
    let one = t.elapsed().as_nanos().max(1) as f64;
    let reps = ((2.0e6 / one).ceil() as usize).clamp(1, 100_000);
    let mut v: Vec<f64> = (0..env("SAMPLES", 21))
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            t.elapsed().as_nanos() as f64 / reps as f64
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn uninit(n: usize) -> Vec<MaybeUninit<f64>> {
    vec![MaybeUninit::uninit(); n]
}

fn main() {
    let nt = env("THREADS", 1);
    let n = 1usize << env("LOG2N", 20);
    let pool = threadteam::Pool::builder().threads(nt).build().unwrap();
    let mut e = if nt == 1 {
        Exec::serial()
    } else {
        Exec::new(&pool, nt).unwrap()
    };
    println!("f64  n={n}  threads={nt}  median ns per call");
    let x: Vec<f64> = (0..n)
        .map(|i| ((i * 2654435761) % 1000) as f64 / 40.0 - 12.0)
        .collect();
    let dy: Vec<f64> = (0..n)
        .map(|i| ((i * 40503) % 997) as f64 / 500.0 - 1.0)
        .collect();
    let bits: Vec<u8> = (0..n).map(|k| u8::from(k % 7 != 3)).collect();
    let row = env("ROW", 1024).min(n);
    for (label, s) in [
        (
            "contig ",
            AxisShape {
                inner: 1,
                axis_len: row,
                outer: n / row,
            },
        ),
        (
            "strided",
            AxisShape {
                inner: n / row,
                axis_len: row,
                outer: 1,
            },
        ),
        (
            "longrow",
            AxisShape {
                inner: 1,
                axis_len: n,
                outer: 1,
            },
        ),
    ] {
        let mask = MaskRef {
            data: &bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        let mut y = uninit(n);
        for log in [false, true] {
            let spec = SoftmaxRow { log };
            let mut sc = uninit(softmax_row_scratch_len::<f64>(
                spec,
                s,
                SoftmaxEntry::Forward,
                nt,
            ));
            let plain = time(|| {
                softmax_row_forward(spec, s, black_box(&x), None, &mut y, &mut sc, e.reborrow())
                    .unwrap()
            });
            let masked = time(|| {
                softmax_row_forward(
                    spec,
                    s,
                    black_box(&x),
                    Some(mask),
                    &mut y,
                    &mut sc,
                    e.reborrow(),
                )
                .unwrap()
            });
            softmax_row_forward(spec, s, &x, None, &mut y, &mut sc, e.reborrow()).unwrap();
            // SAFETY: the forward wrote every slot.
            let yv: Vec<f64> = y.iter().map(|v| unsafe { v.assume_init() }).collect();
            let mut dx = uninit(n);
            let mut sv = uninit(softmax_row_scratch_len::<f64>(
                spec,
                s,
                SoftmaxEntry::Vjp,
                nt,
            ));
            let vjp = time(|| {
                softmax_row_vjp(
                    spec,
                    s,
                    black_box(&yv),
                    None,
                    &dy,
                    &mut dx,
                    &mut sv,
                    e.reborrow(),
                )
                .unwrap()
            });
            let name = if log { "log_softmax" } else { "softmax    " };
            println!(
                "{label} {name} fwd {plain:>11.0}  masked {masked:>11.0} ({:.2}x)  vjp {vjp:>11.0}",
                masked / plain
            );
        }
        for center in [true, false] {
            let spec = NormRow { center };
            let rows = s.inner * s.outer;
            let w: Vec<f64> = (0..s.axis_len).map(|j| 1.0 + j as f64 * 1e-3).collect();
            let b: Vec<f64> = (0..s.axis_len).map(|j| j as f64 * 1e-3).collect();
            let (mut mean, mut inv) = (vec![0.0; rows], vec![0.0; rows]);
            let mut sc = uninit(norm_row_scratch_len::<f64>(spec, s, NormEntry::Forward, nt));
            let fwd = time(|| {
                let stats = NormStats {
                    mean: Some(&mut mean),
                    inv: &mut inv,
                };
                norm_row_forward(
                    spec,
                    s,
                    1e-5,
                    black_box(&x),
                    Some(&w),
                    Some(&b),
                    &mut y,
                    Some(stats),
                    &mut sc,
                    e.reborrow(),
                )
                .unwrap()
            });
            let stats = NormStatsRef {
                mean: Some(&mean),
                inv: &inv,
            };
            let mut dx = uninit(n);
            let mut si = uninit(norm_row_scratch_len::<f64>(
                spec,
                s,
                NormEntry::VjpInput,
                nt,
            ));
            let vin = time(|| {
                norm_row_vjp_input(
                    spec,
                    s,
                    black_box(&x),
                    stats,
                    Some(&w),
                    &dy,
                    &mut dx,
                    &mut si,
                    e.reborrow(),
                )
                .unwrap()
            });
            let (mut dw, mut db) = (vec![0.0; s.axis_len], vec![0.0; s.axis_len]);
            let mut sp = uninit(norm_row_scratch_len::<f64>(
                spec,
                s,
                NormEntry::VjpParams,
                nt,
            ));
            let vpar = time(|| {
                norm_row_vjp_params(
                    spec,
                    s,
                    black_box(&x),
                    stats,
                    &dy,
                    Some(&mut dw),
                    Some(&mut db),
                    &mut sp,
                    e.reborrow(),
                )
                .unwrap()
            });
            let name = if center { "layer_norm " } else { "rms_norm   " };
            println!(
                "{label} {name} fwd {fwd:>11.0}  vjp_input {vin:>11.0}  vjp_params {vpar:>11.0}"
            );
        }
    }
}
