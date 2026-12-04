use crate::*;
/// Reject an input overlapping any byte of the output backing allocation.
///
/// # Examples
///
/// ```
/// use strided_basic::{ErasedRawStridedRef, ErasedRawStridedPtr, ErasedRawStridedUninitMut, execution::validate_uninit_no_overlap};
/// use core::mem::MaybeUninit;
/// let input = ErasedRawStridedRef::from_slice(&[2_i32], &[1], &[1], 0).unwrap();
/// let input = ErasedRawStridedPtr::from_ref(&input);
/// let mut values = [MaybeUninit::<i32>::uninit()];
/// let output = ErasedRawStridedUninitMut::from_uninit_slice(&mut values, &[1], &[1], 0).unwrap();
/// validate_uninit_no_overlap(&output, &input, 0).unwrap();
/// ```
///
/// # Errors
/// Returns an overlap or byte-range overflow error without reading element values.
pub fn validate_uninit_no_overlap(
    dest: &ErasedRawStridedUninitMut<'_>,
    input: &ErasedRawStridedPtr<'_>,
    input_index: usize,
) -> Result<()> {
    if input.overlaps_uninit_mut(dest)? {
        Err(StridedError::OverlappingInputOutput { input: input_index })
    } else {
        Ok(())
    }
}
/// Whether the kernels for `dtype` are compiled into this build.
///
/// Governed by the `dtype-*` Cargo features; `dtype-c32` implies `dtype-f32`
/// and `dtype-c64` implies `dtype-f64`.
// Every arm is a `cfg!` value, and which of them are `true` depends on the build;
// with the default features all are, which is what the lint sees.
#[allow(clippy::match_like_matches_macro)]
pub(crate) const fn dtype_compiled(dtype: KernelDType) -> bool {
    match dtype {
        KernelDType::F32 => cfg!(feature = "dtype-f32"),
        KernelDType::F64 => cfg!(feature = "dtype-f64"),
        KernelDType::I32 => cfg!(feature = "dtype-i32"),
        KernelDType::I64 => cfg!(feature = "dtype-i64"),
        KernelDType::Bool => cfg!(feature = "dtype-bool"),
        KernelDType::C32 => cfg!(feature = "dtype-c32"),
        KernelDType::C64 => cfg!(feature = "dtype-c64"),
        _ => false,
    }
}
/// Reject a dtype whose kernels were compiled out by the `dtype-*` features.
///
/// # Errors
/// Returns `UnsupportedDType` naming the dtype.
pub(crate) fn check_dtype_compiled(dtype: KernelDType) -> Result<()> {
    if dtype_compiled(dtype) {
        Ok(())
    } else {
        Err(StridedError::UnsupportedDType {
            dtype: dtype.label(),
        })
    }
}
/// Check a descriptor dtype against a prepared operation.
///
/// # Examples
///
/// ```
/// use strided_basic::{KernelDType, execution::check_dtype};
/// check_dtype(KernelDType::F64, KernelDType::F64).unwrap();
/// assert!(check_dtype(KernelDType::F64, KernelDType::F32).is_err());
/// ```
///
/// # Errors
/// Returns `DTypeMismatch` when the tags differ.
pub fn check_dtype(expected: KernelDType, actual: KernelDType) -> Result<()> {
    if actual != expected {
        return Err(StridedError::DTypeMismatch {
            expected: expected.label(),
            actual: actual.label(),
        });
    }
    Ok(())
}
/// Check whether a dtype has a static-indexing implementation.
///
/// # Examples
///
/// ```
/// use strided_basic::{KernelDType, execution::check_static_indexing_dtype};
/// check_static_indexing_dtype(KernelDType::Bool).unwrap();
/// ```
///
/// # Errors
/// Returns `UnsupportedDType` for unimplemented tags.
pub fn check_static_indexing_dtype(dtype: KernelDType) -> Result<()> {
    check_dtype_compiled(dtype)?;
    match dtype {
        KernelDType::F32
        | KernelDType::F64
        | KernelDType::I32
        | KernelDType::I64
        | KernelDType::Bool
        | KernelDType::C32
        | KernelDType::C64 => Ok(()),
        _ => Err(StridedError::UnsupportedDType {
            dtype: dtype.label(),
        }),
    }
}
/// Borrow initialized element storage and its descriptor metadata.
///
/// # Examples
///
/// ```
/// use strided_basic::{ErasedRawStridedRef, execution::erased_view};
/// let values = [2.0_f64, 3.0];
/// let raw = ErasedRawStridedRef::from_slice(&values, &[2], &[1], 0).unwrap();
/// let view = erased_view::<f64>(&raw).unwrap();
/// assert_eq!(view.get(&[1]), 3.0);
/// ```
///
/// # Errors
/// Returns a dtype mismatch if `T` differs from the descriptor tag.
pub fn erased_view<'a, T: KernelStorageElement>(
    src: &'a ErasedRawStridedRef<'a>,
) -> Result<StridedView<'a, T>> {
    let data = src.data_as::<T>()?;
    Ok(unsafe { StridedView::new_unchecked(data, src.dims(), src.strides(), src.offset()) })
}
