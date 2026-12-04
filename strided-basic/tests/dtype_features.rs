//! Reduced dtype sets (tensor4all/strided-rs#553): a dtype whose `dtype-*`
//! feature is off is rejected with `StridedError::UnsupportedDType` when the
//! plan runs, and the enabled dtypes keep working.
#![allow(unused_imports)] // each reduced feature set uses a different subset

use strided_basic::{
    ArgReduceOp, ErasedArgReducePlan, ErasedCopyPlan, ErasedNormPlan, ErasedRawStridedMut,
    ErasedRawStridedRef, Exec, KernelDType, NormSpec, StridedError,
};

#[cfg(feature = "dtype-f64")]
#[test]
fn enabled_dtype_copies() {
    let dims = [3usize];
    let strides = [1isize];
    let src = [1.0f64, 2.0, 3.0];
    let mut dst = [0.0f64; 3];
    let plan = ErasedCopyPlan::compile(KernelDType::F64, &dims, &strides, &strides).unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &dims, &strides, 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &strides, 0).unwrap();
    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    assert_eq!(dst, src);
}

#[cfg(not(feature = "dtype-f32"))]
#[test]
fn compiled_out_dtype_is_unsupported() {
    let dims = [3usize];
    let strides = [1isize];
    let src = [1.0f32, 2.0, 3.0];
    let mut dst = [0.0f32; 3];
    let err = match ErasedCopyPlan::compile(KernelDType::F32, &dims, &strides, &strides) {
        Err(err) => err,
        Ok(plan) => {
            let source = ErasedRawStridedRef::from_slice(&src, &dims, &strides, 0).unwrap();
            let mut dest =
                ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &strides, 0).unwrap();
            plan.execute(&mut dest, &source, Exec::serial())
                .unwrap_err()
        }
    };
    assert!(
        matches!(err, StridedError::UnsupportedDType { dtype: "f32" }),
        "{err:?}"
    );
    assert_eq!(dst, [0.0; 3], "nothing is written");
}

/// The norm kernel has an explicit arm per dtype: `f64` is not the fallthrough.
#[cfg(not(feature = "dtype-f64"))]
#[test]
fn compiled_out_f64_norm_is_unsupported() {
    let dims = [3usize];
    let strides = [1isize];
    let src = [1.0f64, 2.0, 3.0];
    let mut dst = [7.0f64; 3];
    let plan = ErasedNormPlan::compile(
        KernelDType::F64,
        NormSpec::layer_norm(1e-5),
        &dims,
        &strides,
        &strides,
        0,
    )
    .unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &dims, &strides, 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &strides, 0).unwrap();
    let err = plan
        .execute(&mut dest, &source, None, None, Exec::serial())
        .unwrap_err();
    assert!(
        matches!(err, StridedError::UnsupportedDType { dtype: "f64" }),
        "{err:?}"
    );
    assert_eq!(dst, [7.0; 3], "nothing is written");
}

/// The `i64` index dtype of arg-reduce is not the fallthrough either.
#[cfg(not(feature = "dtype-i64"))]
#[test]
fn compiled_out_i64_index_is_unsupported() {
    let src = [3.0f32, 9.0, 1.0];
    let mut out = [-1i64; 1];
    let plan = ErasedArgReducePlan::compile(
        KernelDType::F32,
        KernelDType::I64,
        ArgReduceOp::Max,
        &[3],
        &[1],
        &[],
        &[],
        0,
    )
    .unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &[3], &[1], 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &[], &[], 0).unwrap();
    let err = plan
        .execute(&mut dest, &source, Exec::serial())
        .unwrap_err();
    assert!(
        matches!(err, StridedError::UnsupportedDType { dtype: "i64" }),
        "{err:?}"
    );
    assert_eq!(out, [-1], "nothing is written");
}

#[cfg(all(feature = "dtype-f32", feature = "dtype-i32"))]
#[test]
fn enabled_f32_i32_arg_reduce_works() {
    let src = [3.0f32, 9.0, 1.0];
    let mut out = [-1i32; 1];
    let plan = ErasedArgReducePlan::compile(
        KernelDType::F32,
        KernelDType::I32,
        ArgReduceOp::Max,
        &[3],
        &[1],
        &[],
        &[],
        0,
    )
    .unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &[3], &[1], 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &[], &[], 0).unwrap();
    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    assert_eq!(out, [1]);
}
