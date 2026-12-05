//! `ErasedZipPlan` / `ErasedMapPlan` agree bitwise with the one-shot uninit
//! entries and reject a view that does not carry the compiled layout.

#![cfg(feature = "dtype-f64")]

use core::mem::MaybeUninit;
use strided_kernel::{
    erased_map_into_uninit, erased_zip_into_uninit, ErasedMapOp, ErasedMapPlan,
    ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut, ErasedZipOp,
    ErasedZipPlan, Exec, KernelDType, StridedError,
};

fn bits(out: &[MaybeUninit<f64>]) -> Vec<u64> {
    // SAFETY: every caller has just run a successful full overwrite.
    out.iter()
        .map(|v| unsafe { v.assume_init() }.to_bits())
        .collect()
}

#[test]
fn zip_plan_matches_one_shot_for_every_op_and_layout() {
    let a: Vec<f64> = (0..12).map(|i| i as f64 * 0.37 - 1.0).collect();
    let b: Vec<f64> = (0..12).map(|i| 2.0 - i as f64 * 0.11).collect();
    let dims = [3usize, 4];
    // (dst, lhs, rhs) strides: contiguous, transposed input, broadcast rhs.
    let layouts: [([isize; 2], [isize; 2], [isize; 2]); 3] = [
        ([1, 3], [1, 3], [1, 3]),
        ([1, 3], [4, 1], [1, 3]),
        ([1, 3], [1, 3], [0, 1]),
    ];
    let ops = [
        ErasedZipOp::Add,
        ErasedZipOp::Subtract,
        ErasedZipOp::Multiply,
        ErasedZipOp::Divide,
        ErasedZipOp::Maximum,
        ErasedZipOp::Minimum,
    ];
    for (dst_s, lhs_s, rhs_s) in layouts {
        let lhs = ErasedRawStridedRef::from_slice(&a, &dims, &lhs_s, 0).unwrap();
        let rhs = ErasedRawStridedRef::from_slice(&b, &dims, &rhs_s, 0).unwrap();
        for op in ops {
            let mut one = [MaybeUninit::<f64>::uninit(); 12];
            let mut planned = [MaybeUninit::<f64>::uninit(); 12];
            let mut d1 =
                ErasedRawStridedUninitMut::from_uninit_slice(&mut one, &dims, &dst_s, 0).unwrap();
            erased_zip_into_uninit(
                KernelDType::F64,
                op,
                &mut d1,
                &ErasedRawStridedPtr::from_ref(&lhs),
                &ErasedRawStridedPtr::from_ref(&rhs),
                Exec::serial(),
            )
            .unwrap();
            let plan = ErasedZipPlan::compile(KernelDType::F64, op, &dims, &dst_s, &lhs_s, &rhs_s)
                .unwrap();
            let mut d2 =
                ErasedRawStridedUninitMut::from_uninit_slice(&mut planned, &dims, &dst_s, 0)
                    .unwrap();
            for _ in 0..2 {
                plan.execute_uninit(
                    &mut d2,
                    &ErasedRawStridedPtr::from_ref(&lhs),
                    &ErasedRawStridedPtr::from_ref(&rhs),
                    Exec::serial(),
                )
                .unwrap();
            }
            assert_eq!(
                bits(&one),
                bits(&planned),
                "{op:?} {dst_s:?} {lhs_s:?} {rhs_s:?}"
            );
        }
    }
}

#[test]
fn zip_plan_rejects_other_layout_and_non_injective_dest() {
    let a = [1.0f64; 4];
    let lhs = ErasedRawStridedRef::from_slice(&a, &[4], &[1], 0).unwrap();
    let plan =
        ErasedZipPlan::compile(KernelDType::F64, ErasedZipOp::Add, &[4], &[1], &[1], &[1]).unwrap();
    let mut out = [MaybeUninit::<f64>::uninit(); 8];
    let mut dest = ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &[4], &[2], 0).unwrap();
    let p = ErasedRawStridedPtr::from_ref(&lhs);
    assert!(matches!(
        plan.execute_uninit(&mut dest, &p, &p, Exec::serial()),
        Err(StridedError::PlanLayoutMismatch)
    ));
    assert!(matches!(
        ErasedZipPlan::compile(KernelDType::F64, ErasedZipOp::Add, &[4], &[0], &[1], &[1]),
        Err(StridedError::NonInjectiveOutputLayout)
    ));
}

#[test]
fn map_plan_matches_one_shot_and_handles_empty() {
    let a: Vec<f64> = (0..6).map(|i| i as f64 - 2.5).collect();
    let dims = [2usize, 3];
    let src = ErasedRawStridedRef::from_slice(&a, &dims, &[3, 1], 0).unwrap();
    for op in [
        ErasedMapOp::Negate,
        ErasedMapOp::Abs,
        ErasedMapOp::Sign,
        ErasedMapOp::Conj,
    ] {
        let mut one = [MaybeUninit::<f64>::uninit(); 6];
        let mut planned = [MaybeUninit::<f64>::uninit(); 6];
        let mut d1 =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut one, &dims, &[1, 2], 0).unwrap();
        erased_map_into_uninit(
            KernelDType::F64,
            op,
            &mut d1,
            &ErasedRawStridedPtr::from_ref(&src),
            Exec::serial(),
        )
        .unwrap();
        let plan = ErasedMapPlan::compile(KernelDType::F64, op, &dims, &[1, 2], &[3, 1]).unwrap();
        let mut d2 =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut planned, &dims, &[1, 2], 0).unwrap();
        plan.execute_uninit(
            &mut d2,
            &ErasedRawStridedPtr::from_ref(&src),
            Exec::serial(),
        )
        .unwrap();
        assert_eq!(bits(&one), bits(&planned), "{op:?}");
    }
    let empty =
        ErasedMapPlan::compile(KernelDType::F64, ErasedMapOp::Negate, &[0], &[1], &[1]).unwrap();
    let e = ErasedRawStridedRef::from_slice(&a[..0], &[0], &[1], 0).unwrap();
    let mut none: [MaybeUninit<f64>; 0] = [];
    let mut ed = ErasedRawStridedUninitMut::from_uninit_slice(&mut none, &[0], &[1], 0).unwrap();
    empty
        .execute_uninit(&mut ed, &ErasedRawStridedPtr::from_ref(&e), Exec::serial())
        .unwrap();
}
