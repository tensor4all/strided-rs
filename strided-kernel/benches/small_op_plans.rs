//! Before/after for tensor4all/strided-rs#554: per-call cost of the erased
//! elementwise and reduction entries at n = 4 f64, one thread.
//!
//! "before" is the path a caller without a cached plan takes on every call:
//! the one-shot `erased_zip_into_uninit` / `erased_map_into_uninit`, and
//! `ErasedReducePlan::compile` + `execute` for the reduction. "after" is the
//! same call through a plan built once. `scale_real` has no erased entry of
//! its own; it is measured as `Multiply` with a stride-0 rhs (a broadcast
//! scalar), which is how a caller expresses it on this API.
//!
//! `cargo bench -p strided-kernel --bench small_op_plans`

use core::mem::MaybeUninit;
use std::hint::black_box;
use std::time::Instant;

use strided_kernel::{
    erased_map_into_uninit, erased_zip_into_uninit, ErasedMapOp, ErasedMapPlan,
    ErasedRawStridedMut, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut,
    ErasedReducePlan, ErasedZipOp, ErasedZipPlan, Exec, KernelDType, ReduceOp,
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

fn row(name: &str, before: f64, after: f64) {
    println!(
        "| {name} | {before:.1} | {after:.1} | {:.2}x |",
        before / after
    );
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
    let exec = Exec::serial;

    println!("| row (n = 4 f64, 1 thread) | before ns/call | after ns/call | ratio |");
    println!("|---|---|---|---|");

    for (name, op, rhs, rhs_strides) in [
        ("add", ErasedZipOp::Add, &pb, &unit),
        (
            "scale_real (Multiply, stride-0 rhs)",
            ErasedZipOp::Multiply,
            &ps,
            &zero,
        ),
    ] {
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &dims, &unit, 0).unwrap();
        let before = ns_per_call(|| {
            erased_zip_into_uninit(KernelDType::F64, op, &mut dest, &pa, black_box(rhs), exec())
                .unwrap();
        });
        let plan =
            ErasedZipPlan::compile(KernelDType::F64, op, &dims, &unit, &unit, rhs_strides).unwrap();
        let after = ns_per_call(|| {
            plan.execute_uninit(&mut dest, &pa, black_box(rhs), exec())
                .unwrap();
        });
        row(name, before, after);
    }

    {
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &dims, &unit, 0).unwrap();
        let before = ns_per_call(|| {
            erased_map_into_uninit(
                KernelDType::F64,
                ErasedMapOp::Negate,
                &mut dest,
                &pa,
                exec(),
            )
            .unwrap();
        });
        let plan =
            ErasedMapPlan::compile(KernelDType::F64, ErasedMapOp::Negate, &dims, &unit, &unit)
                .unwrap();
        let after = ns_per_call(|| {
            plan.execute_uninit(&mut dest, black_box(&pa), exec())
                .unwrap();
        });
        row("map negate", before, after);
    }

    {
        let mut sum = [0.0f64];
        let one = [1usize];
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut sum, &one, &unit, 0).unwrap();
        let before = ns_per_call(|| {
            let plan =
                ErasedReducePlan::compile(KernelDType::F64, ReduceOp::Sum, &dims, &unit).unwrap();
            plan.execute(&mut dest, black_box(&ra), exec()).unwrap();
        });
        let plan =
            ErasedReducePlan::compile(KernelDType::F64, ReduceOp::Sum, &dims, &unit).unwrap();
        let after = ns_per_call(|| {
            plan.execute(&mut dest, black_box(&ra), exec()).unwrap();
        });
        row("reduce_sum (compile+execute vs execute)", before, after);
    }
}
