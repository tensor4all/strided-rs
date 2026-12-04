//! Reduced dtype sets (tensor4all/strided-rs#553): a dtype whose `dtype-*`
//! feature is off is rejected with `StridedError::UnsupportedDType` when the
//! plan runs, and the enabled dtypes keep working.
#![cfg(feature = "dtype-f64")]

#[cfg(not(feature = "dtype-f32"))]
use strided_basic::StridedError;
use strided_basic::{ErasedCopyPlan, ErasedRawStridedMut, ErasedRawStridedRef, Exec, KernelDType};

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
