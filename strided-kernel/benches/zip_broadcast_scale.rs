//! Per-call cost of the erased zip entry at n = 4 f64, one thread: `add`
//! (contiguous rhs) against `scale_real` (`Multiply` with a stride-0 rhs, a
//! broadcast scalar). See tensor4all/strided-rs#554.
//!
//! `cargo bench -p strided-kernel --bench zip_broadcast_scale --features dtype-f64`

use core::mem::MaybeUninit;
use std::hint::black_box;
use std::time::Instant;

use strided_kernel::{
    erased_zip_into_uninit, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut,
    ErasedZipOp, Exec, KernelDType,
};

const N: usize = 4;
const ITERS: usize = 200_000;
const SAMPLES: usize = 21;

fn ns_per_call(mut f: impl FnMut()) -> f64 {
    for _ in 0..ITERS / 4 {
        f();
    }
    let mut samples: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..ITERS {
                f();
            }
            start.elapsed().as_secs_f64() * 1e9 / ITERS as f64
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[SAMPLES / 2]
}

fn main() {
    let a = [1.0f64, 2.0, 3.0, 4.0];
    let b = [0.5f64; N];
    let scalar = [2.0f64];
    let mut out = [MaybeUninit::<f64>::uninit(); N];
    let dims = [N];
    let unit = [1isize];
    let zero = [0isize];
    let ra = ErasedRawStridedRef::from_slice(&a, &dims, &unit, 0).unwrap();
    let rb = ErasedRawStridedRef::from_slice(&b, &dims, &unit, 0).unwrap();
    let rs = ErasedRawStridedRef::from_slice(&scalar, &dims, &zero, 0).unwrap();
    let (pa, pb, ps) = (
        ErasedRawStridedPtr::from_ref(&ra),
        ErasedRawStridedPtr::from_ref(&rb),
        ErasedRawStridedPtr::from_ref(&rs),
    );
    println!("| row (n = 4 f64, 1 thread) | ns/call |");
    println!("|---|---|");
    for (name, op, rhs) in [
        ("add", ErasedZipOp::Add, &pb),
        (
            "scale_real (Multiply, stride-0 rhs)",
            ErasedZipOp::Multiply,
            &ps,
        ),
    ] {
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &dims, &unit, 0).unwrap();
        let t = ns_per_call(|| {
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
        println!("| {name} | {t:.1} |");
    }
}
