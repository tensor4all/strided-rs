//! The one-shot erased entries follow the `dtype-*` features: a compiled-out
//! dtype returns `StridedError::UnsupportedDType` naming it, before any write.
//! The assertions follow the features this test is built with, so they hold for
//! every feature set.

use strided_kernel::{
    erased_zip_into, ErasedRawStridedMut, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedZipOp,
    Exec, KernelDType, KernelStorageElement, StridedError,
};

fn check_add<T>(dtype: KernelDType, compiled: bool, one: T, sum: T, poison: T)
where
    T: Copy + PartialEq + core::fmt::Debug + KernelStorageElement,
{
    let dims = [3usize];
    let strides = [1isize];
    let lhs = [one; 3];
    let rhs = [one; 3];
    let mut dst = [poison; 3];

    let lhs_ref = ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap();
    let rhs_ref = ErasedRawStridedRef::from_slice(&rhs, &dims, &strides, 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &strides, 0).unwrap();
    let result = erased_zip_into(
        dtype,
        ErasedZipOp::Add,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        &ErasedRawStridedPtr::from_ref(&rhs_ref),
        Exec::serial(),
    );

    if compiled {
        result.unwrap();
        assert_eq!(dst, [sum; 3], "{} adds when compiled in", dtype.label());
    } else {
        assert!(
            matches!(&result, Err(StridedError::UnsupportedDType { dtype: name }) if *name == dtype.label()),
            "{}: expected UnsupportedDType, got {result:?}",
            dtype.label()
        );
        assert_eq!(dst, [poison; 3], "{}: nothing is written", dtype.label());
    }
}

#[test]
fn one_shot_zip_follows_the_compiled_dtype_set() {
    check_add(
        KernelDType::F32,
        cfg!(feature = "dtype-f32"),
        1.0f32,
        2.0,
        -1.0,
    );
    check_add(
        KernelDType::F64,
        cfg!(feature = "dtype-f64"),
        1.0f64,
        2.0,
        -1.0,
    );
    check_add(KernelDType::I32, cfg!(feature = "dtype-i32"), 1i32, 2, -1);
    check_add(KernelDType::I64, cfg!(feature = "dtype-i64"), 1i64, 2, -1);
}

/// Index and predicate dtypes are not element dtypes: the `i32`/`i64` start
/// indices of a dynamic slice and the `bool` output of a comparison stay
/// usable when only `dtype-f64` is on.
#[cfg(feature = "dtype-f64")]
#[test]
fn f64_kernels_keep_their_index_and_predicate_dtypes() {
    use core::mem::MaybeUninit;
    use strided_kernel::{erased_compare_into_uninit, CompareOp, ErasedDynamicSlicePlan};

    let operand = [10.0f64, 11.0, 12.0, 13.0];
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &[4], &[1], 0).unwrap();
    fn slice_at<I: KernelStorageElement>(
        index_dtype: KernelDType,
        start: I,
        operand: &ErasedRawStridedRef<'_>,
    ) -> [f64; 2] {
        let plan = ErasedDynamicSlicePlan::compile(
            KernelDType::F64,
            index_dtype,
            &[4],
            &[1],
            &[1],
            &[1],
            &[2],
            &[1],
            &[2],
        )
        .unwrap();
        let starts = [start];
        let starts = ErasedRawStridedRef::from_slice(&starts, &[1], &[1], 0).unwrap();
        let mut out = [0.0f64; 2];
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &[2], &[1], 0).unwrap();
        plan.execute(&mut dest, operand, &starts, Exec::serial())
            .unwrap();
        out
    }
    assert_eq!(slice_at(KernelDType::I32, 1i32, &operand_ref), [11.0, 12.0]);
    assert_eq!(slice_at(KernelDType::I64, 2i64, &operand_ref), [12.0, 13.0]);

    let rhs = [11.5f64; 4];
    let rhs_ref = ErasedRawStridedRef::from_slice(&rhs, &[4], &[1], 0).unwrap();
    let mut out = [MaybeUninit::<bool>::uninit(); 4];
    let mut dest =
        strided_kernel::ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &[4], &[1], 0)
            .unwrap();
    erased_compare_into_uninit(
        KernelDType::F64,
        CompareOp::Lt,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&operand_ref),
        &ErasedRawStridedPtr::from_ref(&rhs_ref),
        Exec::serial(),
    )
    .unwrap();
    // SAFETY: a successful call initializes every reachable element.
    let out = out.map(|value| unsafe { value.assume_init() });
    assert_eq!(out, [true, true, false, false]);
}
