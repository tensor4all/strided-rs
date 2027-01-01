//! strided-rs#669 G1: existing activation composition versus the private fused
//! scaled-SiLU tangent candidate, plus the complete hidden-layer consumer including packing,
//! coupled matrix products, activation and the separate final tangent projection.
//!
//! Plain `std::time` harness (no new dependency). Every cell runs at 1 and 4 workers in an
//! explicitly bounded threadteam pool whose width is asserted; 1 worker uses `Exec::serial()`.
//! Setup is outside the timed region and outputs are `black_box`ed. Pin the process to one
//! cache domain before measuring.
//!
//! ```text
//! cargo bench -p strided-nn --bench silu_tangent
//! ```
//! Env: `SAMPLES` (default 11).

use core::num::NonZeroUsize;
use core::ops::Range;
use std::hint::black_box;
use std::time::Instant;

use strided_basic::execution::SendPtr;
use strided_basic::{Exec, Pool};
use strided_nn::activation;
use strided_nn::{ActivationError, NormError};

#[allow(dead_code)]
#[path = "../src/candidates.rs"]
mod candidates;

const LENGTHS: [usize; 15] = [
    10, 11, 64, 65, 128, 129, 512, 513, 1023, 1024, 1025, 1280, 1281, 2048, 2049,
];
const THREADS: [usize; 2] = [1, 4];
const SI_ROWS: [usize; 2] = [128, 1024];
const INPUT: usize = 10;
const HIDDEN: usize = 64;
const FINAL_WIDTHS: [usize; 2] = [512, 1280];

fn samples() -> usize {
    std::env::var("SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(11)
}

/// Median ns of one call; the inner repeat count targets about 2 ms per sample.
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

trait CallerFloat: Copy + Send + Sync + 'static {
    const ZERO: Self;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
}

impl CallerFloat for f32 {
    const ZERO: Self = 0.0;
    fn add(self, other: Self) -> Self {
        self + other
    }
    fn mul(self, other: Self) -> Self {
        self * other
    }
}

impl CallerFloat for f64 {
    const ZERO: Self = 0.0;
    fn add(self, other: Self) -> Self {
        self + other
    }
    fn mul(self, other: Self) -> Self {
        self * other
    }
}

/// Caller-owned column-major matrix product stand-in for the model's GEMM. Both arms run
/// this identical code, so only the activation arm changes. It uses the same runtime SIMD
/// dispatch and caller `Exec` parallelism as the rest of the benchmark.
struct MatmulCols<'a, T> {
    rows: usize,
    inner: usize,
    a: &'a [T],
    b: &'a [T],
    out: SendPtr<T>,
    cols: Range<usize>,
}

impl<T: CallerFloat> pulp::WithSimd for MatmulCols<'_, T> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        matmul_cols(self.rows, self.inner, self.a, self.b, self.out, self.cols);
    }
}

#[inline(always)]
fn matmul_cols<T: CallerFloat>(
    rows: usize,
    inner: usize,
    a: &[T],
    b: &[T],
    out: SendPtr<T>,
    cols: Range<usize>,
) {
    for j in cols {
        // SAFETY: `out` holds `rows * cols` elements and `j < cols`; `for_ranges` gives
        // distinct tasks disjoint column ranges.
        let out_col = unsafe { core::slice::from_raw_parts_mut(out.as_ptr().add(j * rows), rows) };
        for v in out_col.iter_mut() {
            *v = T::ZERO;
        }
        for k in 0..inner {
            let alpha = b[k + inner * j];
            let a_col = &a[k * rows..(k + 1) * rows];
            for (o, &x) in out_col.iter_mut().zip(a_col) {
                *o = o.add(alpha.mul(x));
            }
        }
    }
}

// contraction-kernel-ok: benchmark caller stand-in for the caller's GEMM; not a library kernel.
fn matmul<T: CallerFloat>(
    rows: usize,
    inner: usize,
    cols: usize,
    a: &[T],
    b: &[T],
    out: &mut [T],
    exec: Exec<'_>,
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(b.len(), inner * cols);
    assert_eq!(out.len(), rows * cols);
    let out_ptr = SendPtr(out.as_mut_ptr());
    exec.for_ranges(cols, NonZeroUsize::MIN, |range| {
        pulp::Arch::new().dispatch(MatmulCols::<T> {
            rows,
            inner,
            a,
            b,
            out: out_ptr,
            cols: range,
        });
    });
}

/// Pack `h` and `h'` as `[2 * rows, in]` column-major for one coupled product.
fn pack<T: Copy>(rows: usize, cols: usize, h: &[T], dh: &[T], packed: &mut [T]) {
    for c in 0..cols {
        let dst = c * 2 * rows;
        packed[dst..dst + rows].copy_from_slice(&h[c * rows..(c + 1) * rows]);
        packed[dst + rows..dst + 2 * rows].copy_from_slice(&dh[c * rows..(c + 1) * rows]);
    }
}

fn unpack<T: Copy>(rows: usize, cols: usize, packed: &[T], u: &mut [T], du: &mut [T]) {
    for c in 0..cols {
        let src = c * 2 * rows;
        u[c * rows..(c + 1) * rows].copy_from_slice(&packed[src..src + rows]);
        du[c * rows..(c + 1) * rows].copy_from_slice(&packed[src + rows..src + 2 * rows]);
    }
}

macro_rules! elementwise_grid {
    ($t:ty, $name:literal, $cand:path, $base:path) => {{
        for threads in THREADS {
            let pool = Pool::builder().threads(threads).build().unwrap();
            let mut exec = exec_for(&pool, threads);
            for &n in &LENGTHS {
                let u64s = fill(n, 101 + n as u64, 3.0);
                let du64s = fill(n, 201 + n as u64, 1.0);
                let u: Vec<$t> = u64s.iter().map(|&v| v as $t).collect();
                let du: Vec<$t> = du64s.iter().map(|&v| v as $t).collect();
                let scale = 1.25 as $t;
                let mut y0 = vec![0.0 as $t; n];
                let mut dy0 = vec![0.0 as $t; n];
                let mut deriv = vec![0.0 as $t; n];
                let mut y1 = vec![0.0 as $t; n];
                let mut dy1 = vec![0.0 as $t; n];
                let mut sc0 = vec![0.0 as $t; activation::scratch_len(n, threads)];
                let mut sc1 = vec![0.0 as $t; activation::scratch_len(n, threads)];
                let base_ns = time(|| {
                    $base(
                        black_box(&u),
                        black_box(&du),
                        scale,
                        &mut y0,
                        &mut dy0,
                        &mut deriv,
                        &mut sc0,
                        exec.reborrow(),
                    )
                    .unwrap();
                    black_box((&y0, &dy0));
                });
                let cand_ns = time(|| {
                    $cand(
                        black_box(&u),
                        black_box(&du),
                        scale,
                        &mut y1,
                        &mut dy1,
                        &mut sc1,
                        exec.reborrow(),
                    )
                    .unwrap();
                    black_box((&y1, &dy1));
                });
                let extra_base = n * core::mem::size_of::<$t>();
                println!(
                    "EL {:<3} n={:<5} T={threads} base {:>9.0} ns cand {:>9.0} ns ratio {:.3} \
                     extra_deriv_base={extra_base} extra_deriv_cand=0",
                    $name,
                    n,
                    base_ns,
                    cand_ns,
                    cand_ns / base_ns
                );
            }
        }
    }};
}

macro_rules! complete_grid {
    ($t:ty, $name:literal, $cand:path, $base:path) => {{
        for threads in THREADS {
            let pool = Pool::builder().threads(threads).build().unwrap();
            let mut exec = exec_for(&pool, threads);
            for &rows in &SI_ROWS {
                let hidden_n = rows * HIDDEN;
                let h64 = fill(rows * INPUT, 301 + rows as u64, 1.5);
                let dh64 = fill(rows * INPUT, 302 + rows as u64, 0.5);
                let w0_64 = fill(INPUT * HIDDEN, 303 + rows as u64, 0.35);
                let w1_64 = fill(HIDDEN * HIDDEN, 304 + rows as u64, 0.30);
                let w2_64 = fill(HIDDEN * HIDDEN, 305 + rows as u64, 0.25);
                let h: Vec<$t> = h64.iter().map(|&v| v as $t).collect();
                let dh: Vec<$t> = dh64.iter().map(|&v| v as $t).collect();
                let w0: Vec<$t> = w0_64.iter().map(|&v| v as $t).collect();
                let w1: Vec<$t> = w1_64.iter().map(|&v| v as $t).collect();
                let w2: Vec<$t> = w2_64.iter().map(|&v| v as $t).collect();
                let scale = 1.25 as $t;

                let mut u = vec![0.0 as $t; hidden_n];
                let mut du = vec![0.0 as $t; hidden_n];
                let mut ya = vec![0.0 as $t; hidden_n];
                let mut dya = vec![0.0 as $t; hidden_n];
                let mut yb = vec![0.0 as $t; hidden_n];
                let mut dyb = vec![0.0 as $t; hidden_n];
                let mut yc = vec![0.0 as $t; hidden_n];
                let mut dyc = vec![0.0 as $t; hidden_n];
                let mut yd = vec![0.0 as $t; hidden_n];
                let mut dyd = vec![0.0 as $t; hidden_n];
                let mut deriv = vec![0.0 as $t; hidden_n];
                let mut sc0 = vec![0.0 as $t; activation::scratch_len(hidden_n, threads)];
                let mut sc1 = vec![0.0 as $t; activation::scratch_len(hidden_n, threads)];
                let mut packed = vec![0.0 as $t; 2 * hidden_n];
                let mut upacked = vec![0.0 as $t; 2 * hidden_n];

                // Populate the activation inputs before timing ACT.
                pack(rows, INPUT, &h, &dh, &mut packed);
                matmul(
                    2 * rows,
                    INPUT,
                    HIDDEN,
                    &packed[..2 * rows * INPUT],
                    &w0,
                    &mut upacked,
                    exec.reborrow(),
                );
                unpack(rows, HIDDEN, &upacked, &mut u, &mut du);

                let act_base_ns = time(|| {
                    $base(
                        black_box(&u),
                        black_box(&du),
                        scale,
                        &mut ya,
                        &mut dya,
                        &mut deriv,
                        &mut sc0,
                        exec.reborrow(),
                    )
                    .unwrap();
                    black_box((&ya, &dya));
                });
                let act_cand_ns = time(|| {
                    $cand(
                        black_box(&u),
                        black_box(&du),
                        scale,
                        &mut yc,
                        &mut dyc,
                        &mut sc1,
                        exec.reborrow(),
                    )
                    .unwrap();
                    black_box((&yc, &dyc));
                });
                println!(
                    "ACT {:<3} n={:<6} T={threads} base {:>9.0} ns cand {:>9.0} ns ratio {:.3}",
                    $name,
                    hidden_n,
                    act_base_ns,
                    act_cand_ns,
                    act_cand_ns / act_base_ns
                );

                for &final_width in &FINAL_WIDTHS {
                    let wf64 = fill(HIDDEN * final_width, 306 + final_width as u64, 0.20);
                    let wf: Vec<$t> = wf64.iter().map(|&v| v as $t).collect();
                    let mut out = vec![0.0 as $t; rows * final_width];
                    let mut dout = vec![0.0 as $t; rows * final_width];

                    let stage_base_ns = time(|| {
                        pack(rows, INPUT, &h, &dh, &mut packed);
                        matmul(
                            2 * rows,
                            INPUT,
                            HIDDEN,
                            &packed[..2 * rows * INPUT],
                            &w0,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        $base(
                            &u,
                            &du,
                            scale,
                            &mut ya,
                            &mut dya,
                            &mut deriv,
                            &mut sc0,
                            exec.reborrow(),
                        )
                        .unwrap();

                        pack(rows, HIDDEN, &ya, &dya, &mut packed);
                        matmul(
                            2 * rows,
                            HIDDEN,
                            HIDDEN,
                            &packed,
                            &w1,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        $base(
                            &u,
                            &du,
                            scale,
                            &mut yb,
                            &mut dyb,
                            &mut deriv,
                            &mut sc0,
                            exec.reborrow(),
                        )
                        .unwrap();

                        pack(rows, HIDDEN, &yb, &dyb, &mut packed);
                        matmul(
                            2 * rows,
                            HIDDEN,
                            HIDDEN,
                            &packed,
                            &w2,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        $base(
                            &u,
                            &du,
                            scale,
                            &mut ya,
                            &mut dya,
                            &mut deriv,
                            &mut sc0,
                            exec.reborrow(),
                        )
                        .unwrap();

                        matmul(
                            rows,
                            HIDDEN,
                            final_width,
                            &ya,
                            &wf,
                            &mut out,
                            exec.reborrow(),
                        );
                        matmul(
                            rows,
                            HIDDEN,
                            final_width,
                            &dya,
                            &wf,
                            &mut dout,
                            exec.reborrow(),
                        );
                        black_box((&out, &dout));
                    });
                    let stage_cand_ns = time(|| {
                        pack(rows, INPUT, &h, &dh, &mut packed);
                        matmul(
                            2 * rows,
                            INPUT,
                            HIDDEN,
                            &packed[..2 * rows * INPUT],
                            &w0,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        $cand(&u, &du, scale, &mut yc, &mut dyc, &mut sc1, exec.reborrow())
                            .unwrap();

                        pack(rows, HIDDEN, &yc, &dyc, &mut packed);
                        matmul(
                            2 * rows,
                            HIDDEN,
                            HIDDEN,
                            &packed,
                            &w1,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        $cand(&u, &du, scale, &mut yd, &mut dyd, &mut sc1, exec.reborrow())
                            .unwrap();

                        pack(rows, HIDDEN, &yd, &dyd, &mut packed);
                        matmul(
                            2 * rows,
                            HIDDEN,
                            HIDDEN,
                            &packed,
                            &w2,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        $cand(&u, &du, scale, &mut yc, &mut dyc, &mut sc1, exec.reborrow())
                            .unwrap();

                        matmul(
                            rows,
                            HIDDEN,
                            final_width,
                            &yc,
                            &wf,
                            &mut out,
                            exec.reborrow(),
                        );
                        matmul(
                            rows,
                            HIDDEN,
                            final_width,
                            &dyc,
                            &wf,
                            &mut dout,
                            exec.reborrow(),
                        );
                        black_box((&out, &dout));
                    });

                    let matrix_ns = time(|| {
                        pack(rows, INPUT, &h, &dh, &mut packed);
                        matmul(
                            2 * rows,
                            INPUT,
                            HIDDEN,
                            &packed[..2 * rows * INPUT],
                            &w0,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        pack(rows, HIDDEN, &u, &du, &mut packed);
                        matmul(
                            2 * rows,
                            HIDDEN,
                            HIDDEN,
                            &packed,
                            &w1,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        pack(rows, HIDDEN, &u, &du, &mut packed);
                        matmul(
                            2 * rows,
                            HIDDEN,
                            HIDDEN,
                            &packed,
                            &w2,
                            &mut upacked,
                            exec.reborrow(),
                        );
                        unpack(rows, HIDDEN, &upacked, &mut u, &mut du);
                        matmul(
                            rows,
                            HIDDEN,
                            final_width,
                            &u,
                            &wf,
                            &mut out,
                            exec.reborrow(),
                        );
                        matmul(
                            rows,
                            HIDDEN,
                            final_width,
                            &du,
                            &wf,
                            &mut dout,
                            exec.reborrow(),
                        );
                        black_box((&out, &dout));
                    });
                    let act_total_base = (stage_base_ns - matrix_ns).max(0.0);
                    let act_total_cand = (stage_cand_ns - matrix_ns).max(0.0);
                    println!(
                        "MAT {:<3} rows={:<4} width={:<4} T={threads} matrix {:>11.0} ns",
                        $name, rows, final_width, matrix_ns
                    );
                    println!(
                        "STAGE {:<3} rows={:<4} width={:<4} T={threads} base {:>11.0} ns \
                         cand {:>11.0} ns ratio {:.3} matrix {:>11.0} ns act_base {:>11.0} ns \
                         act_cand {:>11.0} ns act_share_base {:.3} act_share_cand {:.3}",
                        $name,
                        rows,
                        final_width,
                        stage_base_ns,
                        stage_cand_ns,
                        stage_cand_ns / stage_base_ns,
                        matrix_ns,
                        act_total_base,
                        act_total_cand,
                        act_total_base / stage_base_ns,
                        act_total_cand / stage_cand_ns
                    );
                }
            }
        }
    }};
}

fn main() {
    println!("samples per cell: {}", samples());
    elementwise_grid!(
        f32,
        "f32",
        candidates::silu_tangent_f32,
        candidates::silu_tangent_baseline_f32
    );
    elementwise_grid!(
        f64,
        "f64",
        candidates::silu_tangent_f64,
        candidates::silu_tangent_baseline_f64
    );
    complete_grid!(
        f32,
        "f32",
        candidates::silu_tangent_f32,
        candidates::silu_tangent_baseline_f32
    );
    complete_grid!(
        f64,
        "f64",
        candidates::silu_tangent_f64,
        candidates::silu_tangent_baseline_f64
    );
}
