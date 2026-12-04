//! The `dtype-*` features gate the dtype-erased kernel arms.
//!
//! A call on a dtype whose feature is off returns `StridedError::UnsupportedDType`
//! naming the dtype, before any destination write. The assertions follow the
//! features this test is built with, so they hold for every feature set.

use num_complex::{Complex32, Complex64};
use strided_basic::{
    ErasedCopyPlan, ErasedRawStridedMut, ErasedRawStridedRef, ErasedReducePlan, Exec, KernelDType,
    KernelStorageElement, ReduceOp, StridedError,
};

fn check_copy<T>(dtype: KernelDType, compiled: bool, src_value: T, poison: T)
where
    T: Copy + PartialEq + core::fmt::Debug + KernelStorageElement,
{
    let dims = [3usize];
    let strides = [1isize];
    let src = [src_value; 3];
    let mut dst = [poison; 3];

    let plan = ErasedCopyPlan::compile(dtype, &dims, &strides, &strides).unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &dims, &strides, 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &strides, 0).unwrap();
    let result = plan.execute(&mut dest, &source, Exec::serial());

    if compiled {
        result.unwrap();
        assert_eq!(dst, src, "{} copies when compiled in", dtype.label());
    } else {
        match result {
            Err(StridedError::UnsupportedDType { dtype: name }) => {
                assert_eq!(name, dtype.label());
            }
            other => panic!(
                "{}: expected UnsupportedDType, got {other:?}",
                dtype.label()
            ),
        }
        assert_eq!(dst, [poison; 3], "{}: nothing is written", dtype.label());
    }
}

#[test]
fn copy_follows_the_compiled_dtype_set() {
    check_copy(KernelDType::F32, cfg!(feature = "dtype-f32"), 1.0f32, -1.0);
    check_copy(KernelDType::F64, cfg!(feature = "dtype-f64"), 1.0f64, -1.0);
    check_copy(KernelDType::I32, cfg!(feature = "dtype-i32"), 1i32, -1);
    check_copy(KernelDType::I64, cfg!(feature = "dtype-i64"), 1i64, -1);
    check_copy(KernelDType::Bool, cfg!(feature = "dtype-bool"), true, false);
    check_copy(
        KernelDType::C32,
        cfg!(feature = "dtype-c32"),
        Complex32::new(1.0, 2.0),
        Complex32::new(-1.0, -1.0),
    );
    check_copy(
        KernelDType::C64,
        cfg!(feature = "dtype-c64"),
        Complex64::new(1.0, 2.0),
        Complex64::new(-1.0, -1.0),
    );
}

#[test]
fn reduce_compile_rejects_a_compiled_out_dtype() {
    let cases = [
        (KernelDType::F32, cfg!(feature = "dtype-f32")),
        (KernelDType::F64, cfg!(feature = "dtype-f64")),
        (KernelDType::I32, cfg!(feature = "dtype-i32")),
        (KernelDType::I64, cfg!(feature = "dtype-i64")),
        (KernelDType::C32, cfg!(feature = "dtype-c32")),
        (KernelDType::C64, cfg!(feature = "dtype-c64")),
    ];
    for (dtype, compiled) in cases {
        let result = ErasedReducePlan::compile(dtype, ReduceOp::Sum, &[4], &[1]);
        if compiled {
            result.unwrap();
        } else {
            assert!(
                matches!(result, Err(StridedError::UnsupportedDType { dtype: name }) if name == dtype.label()),
                "{}: expected UnsupportedDType",
                dtype.label()
            );
        }
    }
}

// The complex features imply their real component type (Cargo.toml); a build
// that breaks the implication does not compile this test.
#[cfg(all(feature = "dtype-c32", not(feature = "dtype-f32")))]
compile_error!("`dtype-c32` must imply `dtype-f32`");
#[cfg(all(feature = "dtype-c64", not(feature = "dtype-f64")))]
compile_error!("`dtype-c64` must imply `dtype-f64`");

/// The index dtype of an arg-reduction is not an element dtype: an `f64`
/// argmax writes `i32` or `i64` indices when only `dtype-f64` is on.
#[cfg(feature = "dtype-f64")]
#[test]
fn f64_arg_reduce_keeps_both_index_dtypes() {
    use strided_basic::{ArgReduceOp, ErasedArgReducePlan};

    let src = [1.0f64, 7.0, 3.0];
    let src_ref = ErasedRawStridedRef::from_slice(&src, &[3], &[1], 0).unwrap();
    for index_dtype in [KernelDType::I32, KernelDType::I64] {
        let plan = ErasedArgReducePlan::compile(
            KernelDType::F64,
            index_dtype,
            ArgReduceOp::Max,
            &[3],
            &[1],
            &[],
            &[],
            0,
        )
        .unwrap();
        let index = if index_dtype == KernelDType::I32 {
            let mut out = [-1i32];
            let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &[], &[], 0).unwrap();
            plan.execute(&mut dest, &src_ref, Exec::serial()).unwrap();
            i64::from(out[0])
        } else {
            let mut out = [-1i64];
            let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &[], &[], 0).unwrap();
            plan.execute(&mut dest, &src_ref, Exec::serial()).unwrap();
            out[0]
        };
        assert_eq!(index, 1, "{}", index_dtype.label());
    }
}
