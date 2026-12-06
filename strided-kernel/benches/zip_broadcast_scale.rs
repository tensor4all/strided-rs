//! Per-call cost of the erased zip entry for small operands, one thread: `add`
//! (contiguous rhs) against `scale_real` (`Multiply` with a stride-0 rhs, a
//! broadcast scalar), at rank 1 (the serial rank <= 1 fast path of
//! tensor4all/strided-rs#554 / #569) and at ranks 2 and 3 (the fast-path miss, which
//! still takes the planned path), over three sizes. A raw pointer loop is the floor.
//!
//! Every row goes through the same measurement function: warmup, then the median of
//! `SAMPLES` timed batches. The thread count is asserted, not assumed.
//!
//! `cargo bench -p strided-kernel --bench zip_broadcast_scale --features dtype-f64`
//! Run it on a machine with the performance governor and boost off.

use core::mem::MaybeUninit;
use std::hint::black_box;
use std::time::Instant;

use strided_kernel::{
    erased_zip_into_uninit, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut,
    ErasedZipOp, Exec, KernelDType,
};

const SAMPLES: usize = 21;

/// Median ns per call of `f` over `SAMPLES` batches of `iters`, after a warmup of `iters / 4`.
fn ns_per_call(iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..iters / 4 {
        f();
    }
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..iters {
                f();
            }
            start.elapsed().as_secs_f64() * 1e9 / iters as f64
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

/// Column-major dims of total length `n` at the given rank (leading axis takes the rest).
fn dims_for(n: usize, rank: usize) -> Vec<usize> {
    let mut dims = vec![2usize; rank];
    dims[0] = n >> (rank - 1);
    dims
}

fn col_major(dims: &[usize]) -> Vec<isize> {
    let mut stride = 1isize;
    dims.iter()
        .map(|&d| {
            let s = stride;
            stride *= d as isize;
            s
        })
        .collect()
}

fn main() {
    // The reported thread count is the one used: the serial token, verified.
    assert!(Exec::serial().is_serial(), "bench must run on one thread");
    println!("threads: 1 (Exec::serial, asserted)");
    println!("| rank | n | row | ns/call |");
    println!("|---|---|---|---|");
    for n in [4usize, 64, 4096] {
        let iters = if n <= 64 { 200_000 } else { 20_000 };
        for rank in 1..=3usize {
            let dims = dims_for(n, rank);
            let unit = col_major(&dims);
            let zero = vec![0isize; rank];
            let a: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let b = vec![0.5f64; n];
            let scalar = [2.0f64];
            let mut out = vec![MaybeUninit::<f64>::uninit(); n];
            let ra = ErasedRawStridedRef::from_slice(&a, &dims, &unit, 0).unwrap();
            let rb = ErasedRawStridedRef::from_slice(&b, &dims, &unit, 0).unwrap();
            let rs = ErasedRawStridedRef::from_slice(&scalar, &dims, &zero, 0).unwrap();
            let (pa, pb, ps) = (
                ErasedRawStridedPtr::from_ref(&ra),
                ErasedRawStridedPtr::from_ref(&rb),
                ErasedRawStridedPtr::from_ref(&rs),
            );
            for (name, op, rhs) in [
                ("add (contiguous rhs)", ErasedZipOp::Add, &pb),
                ("scale_real (stride-0 rhs)", ErasedZipOp::Multiply, &ps),
            ] {
                let mut dest =
                    ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &dims, &unit, 0)
                        .unwrap();
                let t = ns_per_call(iters, || {
                    erased_zip_into_uninit(
                        KernelDType::F64,
                        op,
                        &mut dest,
                        &pa,
                        black_box(rhs),
                        Exec::serial(),
                    )
                    .unwrap();
                });
                println!("| {rank} | {n} | {name} | {t:.1} |");
            }
            if rank == 1 {
                let s = black_box(&scalar);
                let t = ns_per_call(iters, || {
                    let s0 = s[0];
                    for (o, x) in out.iter_mut().zip(black_box(&a)) {
                        o.write(x * s0);
                    }
                });
                println!("| {rank} | {n} | raw loop floor (scale) | {t:.1} |");
            }
        }
    }
}
