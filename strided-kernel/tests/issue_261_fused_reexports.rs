//! Regression test for issue #261: strided-kernel 0.4.1 dropped the fused API
//! that 0.4.0 exported from its crate root. These paths must keep resolving on
//! the 0.4 line so downstream crates pinned to `strided-kernel = "0.4"` build.

#[cfg(feature = "dtype-f64")]
use strided_kernel::{
    fused_elementwise_into, ErasedFusedPlan, ErasedRawStridedMut, ErasedRawStridedRef, Exec,
    FusedScalar, KernelDType, StridedView, StridedViewMut,
};
use strided_kernel::{FusedInst, FusedOp, FusedPlan};

fn add_plan() -> FusedPlan {
    FusedPlan {
        input_count: 2,
        outputs: vec![2].into_iter().collect(),
        ops: vec![FusedInst {
            op: FusedOp::Add,
            inputs: vec![0, 1].into_iter().collect(),
        }]
        .into_iter()
        .collect(),
    }
}

#[cfg(feature = "dtype-f64")]
fn assert_fused_scalar<T: FusedScalar>() {}

// The erased plan compiles for a dtype only when that dtype's feature is on;
// with `--no-default-features` it returns `UnsupportedDType`. The path-resolution
// half of this contract is still checked by the (ungated) type-identity test.
#[cfg(feature = "dtype-f64")]
#[test]
fn fused_api_is_reexported_at_0_4_0_paths() {
    assert_fused_scalar::<f64>();

    let a = [1.0f64, 2.0, 3.0];
    let b = [10.0f64, 20.0, 30.0];
    let mut out = [0.0f64; 3];
    {
        let av = StridedView::new(&a, &[3], &[1], 0).unwrap();
        let bv = StridedView::new(&b, &[3], &[1], 0).unwrap();
        let mut dests = [StridedViewMut::new(&mut out, &[3], &[1], 0).unwrap()];
        fused_elementwise_into(&mut dests, &[av, bv], &add_plan(), Exec::serial()).unwrap();
    }
    assert_eq!(out, [11.0, 22.0, 33.0]);

    let mut erased_out = [0.0f64; 3];
    {
        let inputs = [
            ErasedRawStridedRef::from_slice(&a, &[3], &[1], 0).unwrap(),
            ErasedRawStridedRef::from_slice(&b, &[3], &[1], 0).unwrap(),
        ];
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut erased_out, &[3], &[1], 0).unwrap();
        ErasedFusedPlan::compile(KernelDType::F64, add_plan())
            .unwrap()
            .execute(&mut dest, &inputs, Exec::serial())
            .unwrap();
    }
    assert_eq!(erased_out, [11.0, 22.0, 33.0]);
}

#[test]
fn fused_reexports_are_the_strided_fused_types() {
    // The compatibility paths must be the same items as strided-fused, not
    // copies, so values flow freely between crates that import either path.
    let plan: strided_fused::FusedPlan = add_plan();
    let _: FusedPlan = plan;
    let op: strided_fused::FusedOp = FusedOp::Multiply;
    assert_eq!(op.label(), strided_fused::FusedOp::Multiply.label());
}
