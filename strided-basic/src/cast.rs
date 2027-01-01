//! Checked dtype casts between the workspace's seven scalar dtypes.
//!
//! The conversion table is keyed on the source dtype ([`CastFrom`]); every
//! pair of preset dtypes has an arm. A value-changing cast checks every source
//! value before writing anything: real or complex values cast to `i32` or `i64`
//! must be finite and inside the destination range (the imaginary part of a
//! complex value is dropped first), and an `i64` cast to `i32` must fit in
//! `i32`; complex -> real drops the imaginary part, and `f64 -> f32` may
//! overflow to infinity. Refused values are reported by [`CastError`].
//!
//! Casts read the logical elements of the source view directly, including
//! negative strides, offsets and padding, and write through the shared
//! strided map traversal, so the token's budget controls fan-out.

use core::mem::MaybeUninit;
use num_complex::{Complex32, Complex64};
use strided_view::{
    ErasedRawStridedMut, ErasedRawStridedUninitMut, KernelDType, KernelStorageElement,
};

use crate::cost::{for_len_tree, is_parallel, KernelClass};
use crate::execution::ensure_same_shape;
use crate::fuse::compute_costs;
use crate::inline::{InlineVec, OperandVec};
use crate::kernel::{build_plan_fused, same_contiguous_layout, total_len};
use crate::map_view::{map_into_validated, validate_destination_layout};
use crate::threading::{
    for_each_inner_block_with_offsets, mapreduce_threaded_fold, parallel_map_reduce, SendPtr,
};
use crate::{Exec, StridedError, StridedView, StridedViewMut};

/// Error returned by the dtype cast entries.
///
/// Refused source values carry the exact offending value and the source and
/// target dtype labels: [`CastError::RefusedValue`] for float and complex
/// sources, [`CastError::RefusedInt`] for integer sources; layout, shape and
/// dtype errors wrap [`StridedError`].
///
/// # Examples
///
/// ```
/// use strided_basic::{validate_real_cast_to_i32, CastError};
///
/// let err = validate_real_cast_to_i32(3.0e9).unwrap_err();
/// assert!(matches!(
///     err,
///     CastError::RefusedValue {
///         source: "f64",
///         target: "i32",
///         ..
///     }
/// ));
/// ```
#[derive(Debug)]
pub enum CastError {
    /// A float or complex source value is non-finite or outside the destination
    /// range.
    RefusedValue {
        /// The refused value: the real part for a complex source.
        value: f64,
        /// The source dtype label.
        source: &'static str,
        /// The destination dtype label.
        target: &'static str,
    },

    /// An integer source value is outside the destination range.
    RefusedInt {
        /// The refused value, exact.
        value: i64,
        /// The source dtype label.
        source: &'static str,
        /// The destination dtype label.
        target: &'static str,
    },

    /// An underlying strided layout, shape or dtype error.
    Strided(StridedError),
}

impl core::fmt::Display for CastError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RefusedValue {
                value,
                source,
                target,
            } => write!(
                formatter,
                "value {value} of dtype {source} cannot be cast to {target}"
            ),
            Self::RefusedInt {
                value,
                source,
                target,
            } => write!(
                formatter,
                "value {value} of dtype {source} cannot be cast to {target}"
            ),
            Self::Strided(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for CastError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RefusedValue { .. } | Self::RefusedInt { .. } => None,
            Self::Strided(error) => Some(error),
        }
    }
}

impl From<StridedError> for CastError {
    fn from(error: StridedError) -> Self {
        Self::Strided(error)
    }
}

/// A source dtype's explicit-cast table.
///
/// Implementations are provided for every preset scalar type compiled in by
/// its `dtype-*` feature. `KernelStorageElement` is sealed, so the set of
/// implementors is exactly the workspace scalar set. The destination dtype is
/// read from the destination descriptor, and every pair of enabled preset
/// dtypes is covered.
///
/// # Errors
///
/// Returns [`CastError::RefusedValue`] for a float or complex source value and
/// [`CastError::RefusedInt`] for an integer source value that cannot be
/// represented in the destination integer dtype, and [`CastError::Strided`]
/// wrapping [`StridedError::UnsupportedDType`] when the destination dtype is
/// not compiled in, [`StridedError::RankMismatch`] or
/// [`StridedError::ShapeMismatch`] when the views have different shapes,
/// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
/// cannot be proven injective, or [`StridedError::OffsetOverflow`] when the
/// layout or element count cannot be represented. A refusal writes nothing.
///
/// # Examples
///
/// ```
/// use strided_basic::{CastFrom, ErasedRawStridedMut, Exec, StridedView};
///
/// let src = [1.5_f64, -2.0];
/// let dims = [2usize];
/// let strides = [1isize];
/// let source = StridedView::new(&src, &dims, &strides, 0).unwrap();
/// let mut out = [0_i32; 2];
/// let mut dest =
///     ErasedRawStridedMut::from_slice_mut(&mut out, &dims, &strides, 0).unwrap();
/// <f64 as CastFrom>::cast_from(&mut dest, &source, Exec::serial()).unwrap();
/// assert_eq!(out, [1, -2]);
/// ```
pub trait CastFrom: Copy + KernelStorageElement {
    /// Cast every logical element of `src` into the initialized `dest`.
    ///
    /// # Errors
    ///
    /// See the trait-level list. The destination is not modified when this
    /// returns an error.
    fn cast_from(
        dest: &mut ErasedRawStridedMut<'_>,
        src: &StridedView<'_, Self>,
        exec: Exec<'_>,
    ) -> Result<(), CastError>;

    /// Cast every logical element of `src` into the uninitialized `dest`.
    ///
    /// # Errors
    ///
    /// See the trait-level list. The destination is not modified when this
    /// returns an error.
    fn cast_from_uninit(
        dest: &mut ErasedRawStridedUninitMut<'_>,
        src: &StridedView<'_, Self>,
        exec: Exec<'_>,
    ) -> Result<(), CastError>;
}

#[inline]
fn invalid_real_cast_to_i32(value: f64) -> bool {
    !value.is_finite() || value < i32::MIN as f64 || value > i32::MAX as f64
}

#[inline]
fn invalid_real_cast_to_i64(value: f64) -> bool {
    const I64_MIN_F64: f64 = -9_223_372_036_854_775_808.0;
    const I64_MAX_EXCLUSIVE_F64: f64 = 9_223_372_036_854_775_808.0;
    !value.is_finite() || !(I64_MIN_F64..I64_MAX_EXCLUSIVE_F64).contains(&value)
}

#[inline]
fn invalid_i64_cast_to_i32(value: i64) -> bool {
    value < i32::MIN as i64 || value > i32::MAX as i64
}

/// Fold `invalid` over every logical element of `src` without an early exit.
///
/// Contiguous runs are folded as slices so the check vectorizes, and the work
/// is split through `exec`; returns whether any element was refused.
fn any_invalid_value<S>(
    src: &StridedView<'_, S>,
    invalid: impl Fn(S) -> bool + Sync,
    exec: Exec<'_>,
) -> Result<bool, StridedError>
where
    S: Copy + Send + Sync,
{
    let dims = src.dims();
    if dims.contains(&0) {
        return Ok(false);
    }
    let total = total_len(dims)?;
    if same_contiguous_layout(dims, &[src.strides()]).is_some() {
        // SAFETY: the contiguous layout and the view's construction bounds prove
        // that `total` consecutive elements from `src.ptr()` are readable.
        let slice = unsafe { std::slice::from_raw_parts(src.ptr(), total) };
        let fold = |range: core::ops::Range<usize>| -> bool {
            slice[range]
                .iter()
                .fold(false, |any, &value| any | invalid(value))
        };
        if is_parallel(KernelClass::Reduce, total, &exec) {
            return Ok(parallel_map_reduce(
                0..total,
                for_len_tree(exec, KernelClass::Reduce, total),
                &fold,
                &|left, right| left | right,
            ));
        }
        return Ok(fold(0..total));
    }

    let strides_list: [&[isize]; 1] = [src.strides()];
    let (fused_dims, ordered_strides, plan) =
        build_plan_fused(dims, &strides_list, None, &[core::mem::size_of::<S>()]);
    let total = total_len(&fused_dims)?;
    let src_ptr = SendPtr(src.ptr() as *mut S);
    let invalid = &invalid;
    let fold_region = |dims: &[usize],
                       blocks: &[usize],
                       strides_list: &[&[isize]],
                       offsets: &[isize]|
     -> Result<bool, StridedError> {
        let mut any = false;
        for_each_inner_block_with_offsets(
            dims,
            blocks,
            strides_list,
            offsets,
            |offsets, len, strides| {
                // SAFETY: the block walk visits only reachable offsets of the
                // validated view, and `offsets[0]` is the block's starting
                // element offset within that view.
                let mut ptr = unsafe { src_ptr.as_const().offset(offsets[0]) };
                let stride = strides[0];
                if stride == 1 {
                    // SAFETY: the unit-stride block is `len` reachable elements
                    // of the validated view.
                    let run = unsafe { std::slice::from_raw_parts(ptr, len) };
                    any |= run.iter().fold(false, |acc, &value| acc | invalid(value));
                } else {
                    for index in 0..len {
                        // SAFETY: the block walk visits only reachable offsets
                        // of the validated view.
                        any |= invalid(unsafe { *ptr });
                        if index + 1 < len {
                            // SAFETY: the next element of the same reachable run.
                            ptr = ptr.wrapping_offset(stride);
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok(any)
    };
    let initial_offsets: OperandVec<isize> = ordered_strides.iter().map(|_| 0isize).collect();
    if is_parallel(KernelClass::Reduce, total, &exec) {
        let costs = compute_costs(&ordered_strides);
        mapreduce_threaded_fold(
            &fused_dims,
            &plan.block,
            &ordered_strides,
            &initial_offsets,
            &costs,
            KernelClass::Reduce,
            exec,
            &fold_region,
            &|left, right| left | right,
        )
    } else {
        let stride_refs: [&[isize]; 1] = [ordered_strides[0].as_slice()];
        fold_region(&fused_dims, &plan.block, &stride_refs, &initial_offsets)
    }
}

/// Refuse a source whose logical real values are not representable as `i32`.
fn validate_real_values_cast_to_i32<S: Copy + Send + Sync>(
    src: &StridedView<'_, S>,
    real: impl Fn(S) -> f64 + Sync,
    source: &'static str,
    exec: Exec<'_>,
) -> Result<(), CastError> {
    if !any_invalid_value(src, |value| invalid_real_cast_to_i32(real(value)), exec)? {
        return Ok(());
    }
    // Rescan in logical order only on failure to report the first offending value.
    for_each_logical_element(src, |value| {
        validate_real_value_cast_to_i32(real(value), source)
    })
}

/// Refuse a source whose logical real values are not representable as `i64`.
fn validate_real_values_cast_to_i64<S: Copy + Send + Sync>(
    src: &StridedView<'_, S>,
    real: impl Fn(S) -> f64 + Sync,
    source: &'static str,
    exec: Exec<'_>,
) -> Result<(), CastError> {
    if !any_invalid_value(src, |value| invalid_real_cast_to_i64(real(value)), exec)? {
        return Ok(());
    }
    // Rescan in logical order only on failure to report the first offending value.
    for_each_logical_element(src, |value| {
        validate_real_value_cast_to_i64(real(value), source)
    })
}

/// Refuse a source whose logical `i64` values are not representable as `i32`.
fn validate_i64_values_cast_to_i32(
    src: &StridedView<'_, i64>,
    exec: Exec<'_>,
) -> Result<(), CastError> {
    if !any_invalid_value(src, invalid_i64_cast_to_i32, exec)? {
        return Ok(());
    }
    // Rescan in logical order only on failure to report the first offending value.
    for_each_logical_element(src, |value| {
        if invalid_i64_cast_to_i32(value) {
            Err(CastError::RefusedInt {
                value,
                source: "i64",
                target: "i32",
            })
        } else {
            Ok(())
        }
    })
}

/// Visit every logical element of `src` once, advancing the offset incrementally.
fn for_each_logical_element<T: Copy>(
    src: &StridedView<'_, T>,
    mut visit: impl FnMut(T) -> Result<(), CastError>,
) -> Result<(), CastError> {
    let dims = src.dims();
    if dims.contains(&0) {
        return Ok(());
    }
    let strides = src.strides();
    let mut coordinates: InlineVec<usize> = dims.iter().map(|_| 0).collect();
    let mut resets: InlineVec<isize> = InlineVec::with_capacity(dims.len());
    for (&dim, &stride) in dims.iter().zip(strides) {
        let last = isize::try_from(dim - 1).map_err(|_| StridedError::OffsetOverflow)?;
        let reset = stride
            .checked_mul(last)
            .and_then(isize::checked_neg)
            .ok_or(StridedError::OffsetOverflow)?;
        resets.push(reset);
    }

    let ptr = src.ptr();
    let mut offset = 0isize;
    loop {
        // SAFETY: the layout validation of `src` proves every combination of
        // coordinates lands inside its backing storage, and the odometer keeps
        // each coordinate below its extent while moving by whole strides.
        visit(unsafe { *ptr.offset(offset) })?;

        let mut axis = 0;
        while axis < dims.len() && coordinates[axis] == dims[axis] - 1 {
            axis += 1;
        }
        if axis == dims.len() {
            return Ok(());
        }
        for reset_axis in 0..axis {
            coordinates[reset_axis] = 0;
            offset = offset
                .checked_add(resets[reset_axis])
                .ok_or(StridedError::OffsetOverflow)?;
        }
        coordinates[axis] = coordinates[axis]
            .checked_add(1)
            .ok_or(StridedError::OffsetOverflow)?;
        offset = offset
            .checked_add(strides[axis])
            .ok_or(StridedError::OffsetOverflow)?;
    }
}

/// Refuse a real value that is not representable as `i32`.
///
/// The accepted range is `[i32::MIN, i32::MAX]`; non-finite values and values
/// outside it are refused.
///
/// # Errors
///
/// Returns [`CastError::RefusedValue`] for a non-finite or out-of-range value.
///
/// # Examples
///
/// ```
/// use strided_basic::validate_real_cast_to_i32;
///
/// validate_real_cast_to_i32(i32::MIN as f64).unwrap();
/// validate_real_cast_to_i32(i32::MAX as f64).unwrap();
/// assert!(validate_real_cast_to_i32(f64::NAN).is_err());
/// assert!(validate_real_cast_to_i32(i32::MAX as f64 + 1.0).is_err());
/// ```
pub fn validate_real_cast_to_i32(value: f64) -> Result<(), CastError> {
    validate_real_value_cast_to_i32(value, "f64")
}

fn validate_real_value_cast_to_i32(value: f64, source: &'static str) -> Result<(), CastError> {
    if invalid_real_cast_to_i32(value) {
        return Err(CastError::RefusedValue {
            value,
            source,
            target: "i32",
        });
    }
    Ok(())
}

/// Refuse a real value that is not representable as `i64`.
///
/// The accepted range is the exact `i64` interval `[-2^63, 2^63)` in `f64`;
/// `i64::MAX as f64` rounds up to `2^63` and is therefore refused, while
/// `i64::MIN as f64` is exact and accepted. Non-finite values are refused.
///
/// # Errors
///
/// Returns [`CastError::RefusedValue`] for a non-finite or out-of-range value.
///
/// # Examples
///
/// ```
/// use strided_basic::validate_real_cast_to_i64;
///
/// validate_real_cast_to_i64(i64::MIN as f64).unwrap();
/// validate_real_cast_to_i64(9_223_372_036_854_775_808.0_f64.next_down()).unwrap();
/// assert!(validate_real_cast_to_i64(i64::MAX as f64).is_err());
/// assert!(validate_real_cast_to_i64(f64::INFINITY).is_err());
/// ```
pub fn validate_real_cast_to_i64(value: f64) -> Result<(), CastError> {
    validate_real_value_cast_to_i64(value, "f64")
}

fn validate_real_value_cast_to_i64(value: f64, source: &'static str) -> Result<(), CastError> {
    if invalid_real_cast_to_i64(value) {
        return Err(CastError::RefusedValue {
            value,
            source,
            target: "i64",
        });
    }
    Ok(())
}

fn no_validation<S>(_: &StridedView<'_, S>, _: Exec<'_>) -> Result<(), CastError> {
    Ok(())
}

/// Validate shape, destination layout and cast values, then run the map.
fn cast_map<S, Out>(
    dest: &mut StridedViewMut<Out>,
    src: &StridedView<S>,
    map: impl Fn(S) -> Out + Sync,
    validate: impl FnOnce(&StridedView<S>, Exec<'_>) -> Result<(), CastError>,
    mut exec: Exec<'_>,
) -> Result<(), CastError>
where
    S: Copy + Send + Sync,
    Out: Copy + Send + Sync,
{
    ensure_same_shape(dest.dims(), src.dims())?;
    let validated = validate_destination_layout(dest.dims(), dest.strides())?;
    validate(src, exec.reborrow())?;
    Ok(map_into_validated(dest, src, map, validated, exec)?)
}

macro_rules! cast_into_arm {
    ($dest:expr, $src:expr, $exec:expr, $source:ty, $dst:ty, $map:expr, $validate:expr) => {{
        let dims = $dest.dims();
        let strides = $dest.strides();
        let offset = $dest.offset();
        let data = $dest.data_as_mut::<$dst>()?;
        let mut view = StridedViewMut::new(data, dims, strides, offset)?;
        cast_map::<$source, $dst>(&mut view, $src, $map, $validate, $exec)
    }};
}

macro_rules! cast_uninit_arm {
    ($dest:expr, $src:expr, $exec:expr, $source:ty, $dst:ty, $map:expr, $validate:expr) => {{
        let dims = $dest.dims();
        let strides = $dest.strides();
        let offset = $dest.offset();
        let data = $dest.data_as_uninit_mut::<$dst>()?;
        let mut view = StridedViewMut::new(data, dims, strides, offset)?;
        cast_map::<$source, MaybeUninit<$dst>>(
            &mut view,
            $src,
            |x| MaybeUninit::new(($map)(x)),
            $validate,
            $exec,
        )
    }};
}

macro_rules! impl_cast_from {
    (
        $source:ty,
        [
            $( ($feature:literal, $dest_dtype:ident, $dst:ty, $map:expr, $validate:expr) ),* $(,)?
        ]
    ) => {
        impl CastFrom for $source {
            fn cast_from(
                dest: &mut ErasedRawStridedMut<'_>,
                src: &StridedView<'_, Self>,
                exec: Exec<'_>,
            ) -> Result<(), CastError> {
                match dest.dtype() {
                    $(
                        #[cfg(feature = $feature)]
                        KernelDType::$dest_dtype => {
                            cast_into_arm!(dest, src, exec, $source, $dst, $map, $validate)
                        }
                    )*
                    other => Err(CastError::Strided(StridedError::UnsupportedDType {
                        dtype: other.label(),
                    })),
                }
            }

            fn cast_from_uninit(
                dest: &mut ErasedRawStridedUninitMut<'_>,
                src: &StridedView<'_, Self>,
                exec: Exec<'_>,
            ) -> Result<(), CastError> {
                match dest.dtype() {
                    $(
                        #[cfg(feature = $feature)]
                        KernelDType::$dest_dtype => {
                            cast_uninit_arm!(dest, src, exec, $source, $dst, $map, $validate)
                        }
                    )*
                    other => Err(CastError::Strided(StridedError::UnsupportedDType {
                        dtype: other.label(),
                    })),
                }
            }
        }
    };
}

#[cfg(feature = "dtype-f32")]
impl_cast_from!(
    f32,
    [
        ("dtype-f32", F32, f32, |x: f32| x, no_validation),
        ("dtype-f64", F64, f64, |x: f32| x as f64, no_validation),
        (
            "dtype-i32",
            I32,
            i32,
            |x: f32| x as i32,
            |src, exec| validate_real_values_cast_to_i32(src, |x| x as f64, "f32", exec)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |x: f32| x as i64,
            |src, exec| validate_real_values_cast_to_i64(src, |x| x as f64, "f32", exec)
        ),
        ("dtype-bool", Bool, bool, |x: f32| x != 0.0, no_validation),
        (
            "dtype-c32",
            C32,
            Complex32,
            |x: f32| Complex32::new(x, 0.0),
            no_validation
        ),
        (
            "dtype-c64",
            C64,
            Complex64,
            |x: f32| Complex64::new(x as f64, 0.0),
            no_validation
        ),
    ]
);

#[cfg(feature = "dtype-f64")]
impl_cast_from!(
    f64,
    [
        ("dtype-f32", F32, f32, |x: f64| x as f32, no_validation),
        ("dtype-f64", F64, f64, |x: f64| x, no_validation),
        (
            "dtype-i32",
            I32,
            i32,
            |x: f64| x as i32,
            |src, exec| validate_real_values_cast_to_i32(src, |x| x, "f64", exec)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |x: f64| x as i64,
            |src, exec| validate_real_values_cast_to_i64(src, |x| x, "f64", exec)
        ),
        ("dtype-bool", Bool, bool, |x: f64| x != 0.0, no_validation),
        (
            "dtype-c32",
            C32,
            Complex32,
            |x: f64| Complex32::new(x as f32, 0.0),
            no_validation
        ),
        (
            "dtype-c64",
            C64,
            Complex64,
            |x: f64| Complex64::new(x, 0.0),
            no_validation
        ),
    ]
);

#[cfg(feature = "dtype-i32")]
impl_cast_from!(
    i32,
    [
        ("dtype-f32", F32, f32, |x: i32| x as f32, no_validation),
        ("dtype-f64", F64, f64, |x: i32| x as f64, no_validation),
        ("dtype-i32", I32, i32, |x: i32| x, no_validation),
        ("dtype-i64", I64, i64, |x: i32| x as i64, no_validation),
        ("dtype-bool", Bool, bool, |x: i32| x != 0, no_validation),
        (
            "dtype-c32",
            C32,
            Complex32,
            |x: i32| Complex32::new(x as f32, 0.0),
            no_validation
        ),
        (
            "dtype-c64",
            C64,
            Complex64,
            |x: i32| Complex64::new(x as f64, 0.0),
            no_validation
        ),
    ]
);

#[cfg(feature = "dtype-i64")]
impl_cast_from!(
    i64,
    [
        ("dtype-f32", F32, f32, |x: i64| x as f32, no_validation),
        ("dtype-f64", F64, f64, |x: i64| x as f64, no_validation),
        (
            "dtype-i32",
            I32,
            i32,
            |x: i64| x as i32,
            validate_i64_values_cast_to_i32
        ),
        ("dtype-i64", I64, i64, |x: i64| x, no_validation),
        ("dtype-bool", Bool, bool, |x: i64| x != 0, no_validation),
        (
            "dtype-c32",
            C32,
            Complex32,
            |x: i64| Complex32::new(x as f32, 0.0),
            no_validation
        ),
        (
            "dtype-c64",
            C64,
            Complex64,
            |x: i64| Complex64::new(x as f64, 0.0),
            no_validation
        ),
    ]
);

#[cfg(feature = "dtype-bool")]
impl_cast_from!(
    bool,
    [
        (
            "dtype-f32",
            F32,
            f32,
            |x: bool| if x { 1.0 } else { 0.0 },
            no_validation
        ),
        (
            "dtype-f64",
            F64,
            f64,
            |x: bool| if x { 1.0 } else { 0.0 },
            no_validation
        ),
        (
            "dtype-i32",
            I32,
            i32,
            |x: bool| if x { 1 } else { 0 },
            no_validation
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |x: bool| if x { 1 } else { 0 },
            no_validation
        ),
        ("dtype-bool", Bool, bool, |x: bool| x, no_validation),
        (
            "dtype-c32",
            C32,
            Complex32,
            |x: bool| Complex32::new(if x { 1.0 } else { 0.0 }, 0.0),
            no_validation
        ),
        (
            "dtype-c64",
            C64,
            Complex64,
            |x: bool| Complex64::new(if x { 1.0 } else { 0.0 }, 0.0),
            no_validation
        ),
    ]
);

#[cfg(feature = "dtype-c32")]
impl_cast_from!(
    Complex32,
    [
        ("dtype-f32", F32, f32, |z: Complex32| z.re, no_validation),
        (
            "dtype-f64",
            F64,
            f64,
            |z: Complex32| z.re as f64,
            no_validation
        ),
        (
            "dtype-i32",
            I32,
            i32,
            |z: Complex32| z.re as i32,
            |src, exec| validate_real_values_cast_to_i32(src, |z| z.re as f64, "c32", exec)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |z: Complex32| z.re as i64,
            |src, exec| validate_real_values_cast_to_i64(src, |z| z.re as f64, "c32", exec)
        ),
        (
            "dtype-bool",
            Bool,
            bool,
            |z: Complex32| z.re != 0.0 || z.im != 0.0,
            no_validation
        ),
        ("dtype-c32", C32, Complex32, |z: Complex32| z, no_validation),
        (
            "dtype-c64",
            C64,
            Complex64,
            |z: Complex32| Complex64::new(z.re as f64, z.im as f64),
            no_validation
        ),
    ]
);

#[cfg(feature = "dtype-c64")]
impl_cast_from!(
    Complex64,
    [
        (
            "dtype-f32",
            F32,
            f32,
            |z: Complex64| z.re as f32,
            no_validation
        ),
        ("dtype-f64", F64, f64, |z: Complex64| z.re, no_validation),
        (
            "dtype-i32",
            I32,
            i32,
            |z: Complex64| z.re as i32,
            |src, exec| validate_real_values_cast_to_i32(src, |z| z.re, "c64", exec)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |z: Complex64| z.re as i64,
            |src, exec| validate_real_values_cast_to_i64(src, |z| z.re, "c64", exec)
        ),
        (
            "dtype-bool",
            Bool,
            bool,
            |z: Complex64| z.re != 0.0 || z.im != 0.0,
            no_validation
        ),
        (
            "dtype-c32",
            C32,
            Complex32,
            |z: Complex64| Complex32::new(z.re as f32, z.im as f32),
            no_validation
        ),
        ("dtype-c64", C64, Complex64, |z: Complex64| z, no_validation),
    ]
);

/// Cast every logical element of `src` into the initialized `dest`.
///
/// The conversion is selected by the compile-time source and destination
/// types. It follows the shared explicit-cast table: real and complex values
/// cast to `i32` or `i64` are checked for finiteness and range before anything
/// is written, an `i64` cast to `i32` is checked for range, complex -> real
/// drops the imaginary part, and `f64 -> f32` may overflow to infinity. Both
/// views may be strided, reversed, offset or padded; only the destination's
/// logical elements are written. The token's budget controls whether the
/// element map fans out.
///
/// # Errors
///
/// Returns [`CastError::RefusedValue`] for a float or complex source value and
/// [`CastError::RefusedInt`] for an integer source value that cannot be
/// represented in the destination integer dtype, and [`CastError::Strided`]
/// wrapping [`StridedError::UnsupportedDType`] when the destination dtype is
/// not compiled in, [`StridedError::RankMismatch`] or
/// [`StridedError::ShapeMismatch`] when the views have different shapes,
/// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
/// cannot be proven injective, or [`StridedError::OffsetOverflow`] when the
/// layout or element count cannot be represented. A refusal writes nothing.
///
/// # Examples
///
/// ```
/// use strided_basic::{cast_into, Exec, StridedView, StridedViewMut};
///
/// let src = [1.5_f64, -2.0];
/// let mut out = [0_i32; 2];
/// cast_into(
///     &mut StridedViewMut::new(&mut out, &[2], &[1], 0).unwrap(),
///     &StridedView::new(&src, &[2], &[1], 0).unwrap(),
///     Exec::serial(),
/// )
/// .unwrap();
/// assert_eq!(out, [1, -2]);
/// ```
pub fn cast_into<S, D>(
    dest: &mut StridedViewMut<D>,
    src: &StridedView<S>,
    exec: Exec<'_>,
) -> Result<(), CastError>
where
    S: CastFrom,
    D: KernelStorageElement,
{
    let dims: InlineVec<usize> = dest.dims().iter().copied().collect();
    let strides: InlineVec<isize> = dest.strides().iter().copied().collect();
    let offset = dest.offset();
    let data = dest.data_mut();
    let mut raw = ErasedRawStridedMut::from_slice_mut(data, &dims, &strides, offset)?;
    S::cast_from(&mut raw, src, exec)
}

/// Cast every logical element of `src` into the uninitialized `dest`.
///
/// On success every logical destination element is initialized and holes are
/// untouched. Semantics, strided-view handling, threading and refusals match
/// [`cast_into`]; a refusal writes nothing.
///
/// # Errors
///
/// See [`cast_into`]. The destination is not modified when this returns an
/// error.
///
/// # Examples
///
/// ```
/// use core::mem::MaybeUninit;
/// use strided_basic::{cast_into_uninit, Exec, StridedView, StridedViewMut};
///
/// let src = [1.5_f64, -2.0];
/// let mut out = [MaybeUninit::<i32>::uninit(); 2];
/// cast_into_uninit(
///     &mut StridedViewMut::new(&mut out, &[2], &[1], 0).unwrap(),
///     &StridedView::new(&src, &[2], &[1], 0).unwrap(),
///     Exec::serial(),
/// )
/// .unwrap();
/// // SAFETY: the successful cast initialized both elements.
/// assert_eq!(
///     [unsafe { out[0].assume_init() }, unsafe { out[1].assume_init() }],
///     [1, -2]
/// );
/// ```
pub fn cast_into_uninit<S, D>(
    dest: &mut StridedViewMut<MaybeUninit<D>>,
    src: &StridedView<S>,
    exec: Exec<'_>,
) -> Result<(), CastError>
where
    S: CastFrom,
    D: KernelStorageElement,
{
    let dims: InlineVec<usize> = dest.dims().iter().copied().collect();
    let strides: InlineVec<isize> = dest.strides().iter().copied().collect();
    let offset = dest.offset();
    let data = dest.data_mut();
    let mut raw = ErasedRawStridedUninitMut::from_uninit_slice(data, &dims, &strides, offset)?;
    S::cast_from_uninit(&mut raw, src, exec)
}
