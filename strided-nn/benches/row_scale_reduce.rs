//! strided-rs#669 G2: existing row scaling plus dot composition versus the private fused
//! row scale and reduction candidate.
//!
//! Plain `std::time` harness (no new dependency). Every cell runs at 1 and 4 workers in an
//! explicitly bounded threadteam pool whose width is asserted; 1 worker uses `Exec::serial()`.
//! Setup is outside the timed region and outputs are `black_box`ed.
//!
//! ```text
//! cargo bench -p strided-nn --bench row_scale_reduce
//! ```
//! Env: `SAMPLES` (default 11).

use std::hint::black_box;
use std::time::Instant;

use strided_basic::{Exec, Pool};
use strided_nn::activation;
use strided_nn::{ActivationError, NormError};

#[allow(dead_code)]
#[path = "../src/candidates.rs"]
mod candidates;

const WIDTHS: [usize; 15] = [
    10, 11, 64, 65, 128, 129, 512, 513, 1023, 1024, 1025, 1280, 1281, 2048, 2049,
];
const ROWS: [usize; 2] = [128, 1024];
const THREADS: [usize; 2] = [1, 4];

fn samples() -> usize {
    std::env::var("SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(11)
}

fn time(mut f: impl FnMut()) -> f64 {
    f();
    let t = Instant::now();
    f();
    let one = t.elapsed().as_nanos().max(1) as f64;
    let reps = ((2.0e6 / one).ceil() as usize).clamp(1, 100_000);
    let mut v: Vec<f64> = (0..samples())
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

fn exec_for(pool: &Pool, threads: usize) -> Exec<'_> {
    assert_eq!(pool.width().get(), threads, "pool width");
    if threads == 1 {
        Exec::serial()
    } else {
        let e = Exec::new(pool, threads).unwrap();
        assert_eq!(e.budget().get(), threads, "token budget");
        e
    }
}

fn fill(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) * scale
        })
        .collect()
}

macro_rules! grid {
    ($t:ty, $name:literal, $cand:path, $base:path) => {{
        for threads in THREADS {
            let pool = Pool::builder().threads(threads).build().unwrap();
            let mut exec = exec_for(&pool, threads);
            for &rows in &ROWS {
                for &width in &WIDTHS {
                    let n = rows * width;
                    let z64 = fill(n, 401 + width as u64 + rows as u64, 2.0);
                    let bz64 = fill(n, 501 + width as u64 + rows as u64, 1.5);
                    let inv64: Vec<f64> = (0..rows).map(|r| 0.5 + (r % 7) as f64 * 0.25).collect();
                    let z: Vec<$t> = z64.iter().map(|&v| v as $t).collect();
                    let bz: Vec<$t> = bz64.iter().map(|&v| v as $t).collect();
                    let inv: Vec<$t> = inv64.iter().map(|&v| v as $t).collect();
                    let mut bm0 = vec![0.0 as $t; n];
                    let mut rho0 = vec![0.0 as $t; rows];
                    let mut bm1 = vec![0.0 as $t; n];
                    let mut rho1 = vec![0.0 as $t; rows];
                    let base_ns = time(|| {
                        $base(
                            width,
                            black_box(&z),
                            black_box(&bz),
                            black_box(&inv),
                            &mut bm0,
                            &mut rho0,
                            exec.reborrow(),
                        )
                        .unwrap();
                        black_box((&bm0, &rho0));
                    });
                    let cand_ns = time(|| {
                        $cand(
                            width,
                            black_box(&z),
                            black_box(&bz),
                            black_box(&inv),
                            &mut bm1,
                            &mut rho1,
                            exec.reborrow(),
                        )
                        .unwrap();
                        black_box((&bm1, &rho1));
                    });
                    println!(
                        "ROW {:<3} rows={:<4} width={:<4} T={threads} base {:>11.0} ns \
                         cand {:>11.0} ns ratio {:.3}",
                        $name,
                        rows,
                        width,
                        base_ns,
                        cand_ns,
                        cand_ns / base_ns
                    );
                }
            }
        }
    }};
}

fn main() {
    println!("samples per cell: {}", samples());
    grid!(
        f32,
        "f32",
        candidates::row_scale_reduce_f32,
        candidates::row_scale_reduce_baseline_f32
    );
    grid!(
        f64,
        "f64",
        candidates::row_scale_reduce_f64,
        candidates::row_scale_reduce_baseline_f64
    );
}
