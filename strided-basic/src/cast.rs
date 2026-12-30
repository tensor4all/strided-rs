//! Checked dtype casts between the workspace's seven scalar dtypes.
//!
//! The conversion table is keyed on the source dtype ([`CastFrom`]); every
//! pair of preset dtypes has an arm. A value-changing cast checks every source
//! value before writing anything: real or complex values cast to `i32` or `i64`
//! must be finite and inside the destination range (the imaginary part of a
//! complex value is dropped first), while `i64 -> i32` wraps, complex -> real
//! drops the imaginary part, and `f64 -> f32` may overflow to infinity.
//!
//! Casts read the logical elements of the source view directly, including
//! negative strides, offsets and padding, and write through the shared
//! strided map traversal, so the token's budget controls fan-out.

use core::mem::MaybeUninit;
use num_complex::{Complex32, Complex64};
use strided_view::{
    ErasedRawStridedMut, ErasedRawStridedUninitMut, KernelDType, KernelStorageElement,
};

use crate::execution::ensure_same_shape;
use crate::inline::InlineVec;
use crate::map_view::{map_into_validated, validate_destination_layout};
use crate::{Exec, Result, StridedError, StridedView, StridedViewMut};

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
/// Returns [`StridedError::UnsupportedDType`] when the destination dtype is
/// not compiled in, [`StridedError::InvalidCastValue`] when a real or complex
/// value cast to `i32` or `i64` is non-finite or out of range,
/// [`StridedError::RankMismatch`] or [`StridedError::ShapeMismatch`] when the
/// views have different shapes, and [`StridedError::NonInjectiveOutputLayout`]
/// when the destination layout cannot be proven injective. A refusal writes
/// nothing.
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
    ) -> Result<()>;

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
    ) -> Result<()>;
}

/// Refuse a source whose logical real values are not representable as `i32`.
fn validate_real_values_cast_to_i32<S: Copy>(
    src: &StridedView<'_, S>,
    real: impl Fn(S) -> f64,
) -> Result<()> {
    for_each_logical_element(src, |value| validate_real_cast_to_i32(real(value)))
}

/// Refuse a source whose logical real values are not representable as `i64`.
fn validate_real_values_cast_to_i64<S: Copy>(
    src: &StridedView<'_, S>,
    real: impl Fn(S) -> f64,
) -> Result<()> {
    for_each_logical_element(src, |value| validate_real_cast_to_i64(real(value)))
}

/// Visit every logical element of `src` once, advancing the offset incrementally.
fn for_each_logical_element<T: Copy>(
    src: &StridedView<'_, T>,
    mut visit: impl FnMut(T) -> Result<()>,
) -> Result<()> {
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

    // INVARIANT: the layout validation of `src` proves every combination of
    // coordinates lands inside its backing storage, and the odometer keeps
    // each coordinate below its extent while moving by whole strides.
    let ptr = src.ptr();
    let mut offset = 0isize;
    loop {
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
/// Returns [`StridedError::InvalidCastValue`] for a non-finite or out-of-range
/// value.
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
pub fn validate_real_cast_to_i32(value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(invalid_cast_value(format!(
            "real value must be finite when casting to i32, got {value}"
        )));
    }
    if value < i32::MIN as f64 || value > i32::MAX as f64 {
        return Err(invalid_cast_value(format!(
            "real value {value} is out of i32 range"
        )));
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
/// Returns [`StridedError::InvalidCastValue`] for a non-finite or out-of-range
/// value.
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
pub fn validate_real_cast_to_i64(value: f64) -> Result<()> {
    const I64_MIN_F64: f64 = -9_223_372_036_854_775_808.0;
    const I64_MAX_EXCLUSIVE_F64: f64 = 9_223_372_036_854_775_808.0;

    if !value.is_finite() {
        return Err(invalid_cast_value(format!(
            "real value must be finite when casting to i64, got {value}"
        )));
    }
    if !(I64_MIN_F64..I64_MAX_EXCLUSIVE_F64).contains(&value) {
        return Err(invalid_cast_value(format!(
            "real value {value} is out of i64 range"
        )));
    }
    Ok(())
}

fn invalid_cast_value(message: String) -> StridedError {
    StridedError::InvalidCastValue { message }
}

fn no_validation<S>(_: &StridedView<'_, S>) -> Result<()> {
    Ok(())
}

/// Validate shape, destination layout and cast values, then run the map.
fn cast_map<S, D, Out>(
    dest: &mut StridedViewMut<Out>,
    src: &StridedView<S>,
    map: impl Fn(S) -> Out + Sync,
    validate: impl FnOnce(&StridedView<S>) -> Result<()>,
    exec: Exec<'_>,
) -> Result<()>
where
    S: Copy + Send + Sync,
    Out: Copy + Send + Sync,
{
    ensure_same_shape(dest.dims(), src.dims())?;
    let validated = validate_destination_layout(dest.dims(), dest.strides())?;
    validate(src)?;
    map_into_validated(dest, src, map, validated, exec)
}

macro_rules! cast_into_arm {
    ($dest:expr, $src:expr, $exec:expr, $source:ty, $dst:ty, $map:expr, $validate:expr) => {{
        let dims = $dest.dims();
        let strides = $dest.strides();
        let offset = $dest.offset();
        let data = $dest.data_as_mut::<$dst>()?;
        let mut view = StridedViewMut::new(data, dims, strides, offset)?;
        cast_map::<$source, $dst, $dst>(&mut view, $src, $map, $validate, $exec)
    }};
}

macro_rules! cast_uninit_arm {
    ($dest:expr, $src:expr, $exec:expr, $source:ty, $dst:ty, $map:expr, $validate:expr) => {{
        let dims = $dest.dims();
        let strides = $dest.strides();
        let offset = $dest.offset();
        let data = $dest.data_as_uninit_mut::<$dst>()?;
        let mut view = StridedViewMut::new(data, dims, strides, offset)?;
        cast_map::<$source, $dst, MaybeUninit<$dst>>(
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
            ) -> Result<()> {
                match dest.dtype() {
                    $(
                        #[cfg(feature = $feature)]
                        KernelDType::$dest_dtype => {
                            cast_into_arm!(dest, src, exec, $source, $dst, $map, $validate)
                        }
                    )*
                    other => Err(StridedError::UnsupportedDType {
                        dtype: other.label(),
                    }),
                }
            }

            fn cast_from_uninit(
                dest: &mut ErasedRawStridedUninitMut<'_>,
                src: &StridedView<'_, Self>,
                exec: Exec<'_>,
            ) -> Result<()> {
                match dest.dtype() {
                    $(
                        #[cfg(feature = $feature)]
                        KernelDType::$dest_dtype => {
                            cast_uninit_arm!(dest, src, exec, $source, $dst, $map, $validate)
                        }
                    )*
                    other => Err(StridedError::UnsupportedDType {
                        dtype: other.label(),
                    }),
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
            |src| validate_real_values_cast_to_i32(src, |x| x as f64)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |x: f32| x as i64,
            |src| validate_real_values_cast_to_i64(src, |x| x as f64)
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
            |src| validate_real_values_cast_to_i32(src, |x| x)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |x: f64| x as i64,
            |src| validate_real_values_cast_to_i64(src, |x| x)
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
        ("dtype-i32", I32, i32, |x: i64| x as i32, no_validation),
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
            |src| validate_real_values_cast_to_i32(src, |z| z.re as f64)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |z: Complex32| z.re as i64,
            |src| validate_real_values_cast_to_i64(src, |z| z.re as f64)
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
            |src| validate_real_values_cast_to_i32(src, |z| z.re)
        ),
        (
            "dtype-i64",
            I64,
            i64,
            |z: Complex64| z.re as i64,
            |src| validate_real_values_cast_to_i64(src, |z| z.re)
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
/// is written, `i64 -> i32` wraps, complex -> real drops the imaginary part,
/// and `f64 -> f32` may overflow to infinity. Both views may be strided,
/// reversed, offset or padded; only the destination's logical elements are
/// written. The token's budget controls whether the element map fans out.
///
/// # Errors
///
/// Returns [`StridedError::UnsupportedDType`] when the destination dtype is
/// not compiled in, [`StridedError::InvalidCastValue`] when a value cast to
/// `i32` or `i64` is non-finite or out of range,
/// [`StridedError::RankMismatch`] or [`StridedError::ShapeMismatch`] when the
/// views have different shapes, [`StridedError::NonInjectiveOutputLayout`]
/// when the destination layout cannot be proven injective, and
/// [`StridedError::OffsetOverflow`] when the layout or element count cannot be
/// represented. A refusal writes nothing.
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
) -> Result<()>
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
) -> Result<()>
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
