//! Contiguous-slice level-1 kernels with runtime SIMD dispatch.
//!
//! These entries operate directly on Rust slices, which are unit-stride and
//! contiguous by construction. They cover the Krylov/BLAS-1 shapes used by
//! downstream callers without a strided traversal plan:
//!
//! - [`axpby`]: `y = alpha * x + beta * y`, with `beta == 0` as an overwrite
//!   (strong zero: the old `y` is never read) and `beta == 1` as an update,
//!   both selected once per call;
//! - [`conj_dot`]: `sum conj(x_i) * y_i` (the conjugation is the identity for
//!   real slices);
//! - [`squared_norm`]: `sum |x_i|^2` as the real scalar type.
//!
//! The SIMD level is selected once per call by `pulp::Arch::new().dispatch`,
//! not inside an element loop. When the `simd` feature is disabled, or the
//! slice is shorter than the shared dispatch threshold, the same fixed-order
//! scalar loop runs.
//!
//! # Fixed reduction order
//!
//! `conj_dot` and `squared_norm` use the same reduction order on every target
//! and SIMD level, so the result is reproducible and independent of
//! scheduling:
//!
//! - Let `K = 16` when the real scalar is `f32` (including `Complex32`), and
//!   `K = 8` when it is `f64` (including `Complex64`).
//! - Element `i` contributes to accumulator `i % K`. Full blocks of `K`
//!   elements are visited in increasing index order, then the trailing
//!   `len % K` elements contribute to accumulators `0 .. len % K` in order.
//! - The `K` partial accumulators are finally added left to right,
//!   `acc[0] + acc[1] + ... + acc[K - 1]`.
//!
//! Each accumulator therefore sees its elements in increasing index order and
//! no reassociation is performed, so the scalar and dispatched paths produce
//! bit-identical results for the same inputs, except possibly NaN sign/payload
//! bits. Real products use two rounded operations (`a * b` then the
//! accumulator add). Complex conjugate-dot products use the fused-multiply-add
//! association of `pulp::Simd::conj_mul_c32s` / `conj_mul_c64s` (pulp 0.22.3,
//! `re = fma(x.re, y.re, x.im * y.im)`, `im = fma(x.re, y.im, -(x.im * y.re))`),
//! which the scalar path reproduces with `mul_add`. pulp's wasm SIMD does not
//! have a fused multiply-add and its `conj_mul_*` uses separate rounding, so
//! wasm uses the scalar complex-dot path.

#[cfg(feature = "simd")]
use crate::simd::DISPATCH_MIN_LEN;
use crate::{Result, StridedError};
use core::any::TypeId;
use num_complex::{Complex, Complex32, Complex64, ComplexFloat};
use num_traits::{Float, Zero};

/// Fixed logical reduction lanes for a 32-bit real component (`f32`/`Complex32`).
const K32: usize = 16;
/// Fixed logical reduction lanes for a 64-bit real component (`f64`/`Complex64`).
const K64: usize = 8;

const MODE_OVERWRITE: u8 = 0;
const MODE_UPDATE: u8 = 1;
const MODE_GENERAL: u8 = 2;

/// Update a contiguous slice: `y = alpha * x + beta * y`.
///
/// `beta == 0` is the overwrite case: the old `y` is not read at all, so a
/// stale `NaN` or infinity in `y` does not leak into the result. `beta == 1`
/// is the update case: `y` is not multiplied by one. The `beta` case is
/// selected once per call, never inside the element loop. For any other
/// `beta`, `y` is multiplied by `beta`.
///
/// This entry is an addition and does not change [`crate::axpby_accum`], whose
/// accumulation semantics always read the previous `y` (including for
/// `beta == 0`).
///
/// # Errors
/// Returns [`StridedError::ShapeMismatch`] when `x` and `y` have different
/// lengths, before modifying `y`.
///
/// # Examples
/// ```
/// let mut y = [3.0, 4.0];
/// strided_basic::axpby(2.0, &[1.0, 2.0], 0.0, &mut y).unwrap();
/// assert_eq!(y, [2.0, 4.0]);
/// ```
pub fn axpby<T>(alpha: T, x: &[T], beta: T, y: &mut [T]) -> Result<()>
where
    T: ComplexFloat + Send + Sync + 'static,
{
    if x.len() != y.len() {
        return Err(StridedError::ShapeMismatch(vec![x.len()], vec![y.len()]));
    }
    if x.is_empty() {
        return Ok(());
    }
    dispatch_axpby(alpha, x, beta, y);
    Ok(())
}

#[inline(always)]
fn axpby_impl<T: ComplexFloat, const MODE: u8>(alpha: T, x: &[T], beta: T, y: &mut [T]) {
    if MODE == MODE_OVERWRITE {
        for (out, &src) in y.iter_mut().zip(x) {
            *out = alpha * src;
        }
    } else if MODE == MODE_UPDATE {
        for (out, &src) in y.iter_mut().zip(x) {
            *out = alpha * src + *out;
        }
    } else {
        for (out, &src) in y.iter_mut().zip(x) {
            *out = alpha * src + beta * *out;
        }
    }
}

fn dispatch_axpby<T: ComplexFloat>(alpha: T, x: &[T], beta: T, y: &mut [T]) {
    if beta == T::zero() {
        dispatch_axpby_mode::<T, MODE_OVERWRITE>(alpha, x, beta, y);
    } else if beta == T::one() {
        dispatch_axpby_mode::<T, MODE_UPDATE>(alpha, x, beta, y);
    } else {
        dispatch_axpby_mode::<T, MODE_GENERAL>(alpha, x, beta, y);
    }
}

fn dispatch_axpby_mode<T: ComplexFloat, const MODE: u8>(alpha: T, x: &[T], beta: T, y: &mut [T]) {
    #[cfg(feature = "simd")]
    if x.len() >= DISPATCH_MIN_LEN {
        pulp::Arch::new().dispatch(AxpbyBody::<T, MODE> { alpha, x, beta, y });
        return;
    }
    axpby_impl::<T, MODE>(alpha, x, beta, y);
}

#[cfg(feature = "simd")]
struct AxpbyBody<'a, T, const MODE: u8> {
    alpha: T,
    x: &'a [T],
    beta: T,
    y: &'a mut [T],
}

#[cfg(feature = "simd")]
impl<T: ComplexFloat, const MODE: u8> pulp::WithSimd for AxpbyBody<'_, T, MODE> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        axpby_impl::<T, MODE>(self.alpha, self.x, self.beta, self.y);
    }
}

/// Conjugate dot product of two contiguous slices: `sum conj(x_i) * y_i`.
///
/// For real slices the conjugation is the identity, so this is the ordinary
/// dot product. The result is independent of scheduling and uses a fixed
/// reduction order: with `K = 16` for `f32`/`Complex32` and `K = 8` for
/// `f64`/`Complex64`, element `i` accumulates into `acc[i % K]` in increasing
/// index order, then `acc[0] + acc[1] + ... + acc[K - 1]` is added left to
/// right. The scalar and runtime-dispatched paths are bit-identical for the
/// same input, except possibly NaN sign/payload bits. Complex products use
/// the `mul_add` association `re = fma(x.re, y.re, x.im * y.im)`,
/// `im = fma(x.re, y.im, -(x.im * y.re))` in both paths; wasm uses the scalar
/// path because its SIMD backend has no fused multiply-add.
///
/// # Errors
/// Returns [`StridedError::ShapeMismatch`] when `x` and `y` have different
/// lengths.
///
/// # Examples
/// ```
/// use num_complex::Complex64;
/// let x = [Complex64::new(1.0, 2.0)];
/// let y = [Complex64::new(3.0, 4.0)];
/// let dot = strided_basic::conj_dot(&x, &y).unwrap();
/// assert_eq!(dot, Complex64::new(11.0, -2.0));
/// ```
pub fn conj_dot<T>(x: &[T], y: &[T]) -> Result<T>
where
    T: ComplexFloat + Send + Sync + 'static,
{
    if x.len() != y.len() {
        return Err(StridedError::ShapeMismatch(vec![x.len()], vec![y.len()]));
    }
    if x.is_empty() {
        return Ok(T::zero());
    }
    if TypeId::of::<T>() == TypeId::of::<Complex64>() {
        // SAFETY: the `TypeId` guard proves `T` is `Complex64`, which has the
        // same size and layout as the slice view we cast to.
        let xc = unsafe { &*(x as *const [T] as *const [Complex64]) };
        let yc = unsafe { &*(y as *const [T] as *const [Complex64]) };
        let value = dispatch_complex_dot64(xc, yc);
        // SAFETY: the same `TypeId` guard proves the result type is `T`.
        return Ok(unsafe { core::mem::transmute_copy(&value) });
    }
    if TypeId::of::<T>() == TypeId::of::<Complex32>() {
        // SAFETY: as for `Complex64` above.
        let xc = unsafe { &*(x as *const [T] as *const [Complex32]) };
        let yc = unsafe { &*(y as *const [T] as *const [Complex32]) };
        let value = dispatch_complex_dot32(xc, yc);
        // SAFETY: as for `Complex64` above.
        return Ok(unsafe { core::mem::transmute_copy(&value) });
    }
    let value = if core::mem::size_of::<T::Real>() == 4 {
        dispatch_dot::<T, K32>(x, y)
    } else {
        dispatch_dot::<T, K64>(x, y)
    };
    Ok(value)
}

/// Conjugate product matching pulp 0.22.3's `Simd::conj_mul_c32s` /
/// `conj_mul_c64s` formula (`re = fma(a.re, b.re, a.im * b.im)`,
/// `im = fma(a.re, b.im, -(a.im * b.re))`), so the scalar path is bit-identical
/// to the FMA SIMD paths.
#[inline(always)]
fn conj_mul_fma<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(
        a.re.mul_add(b.re, a.im * b.im),
        a.re.mul_add(b.im, -(a.im * b.re)),
    )
}

#[inline(always)]
fn complex_dot_scalar<T: Float, const K: usize>(x: &[Complex<T>], y: &[Complex<T>]) -> Complex<T> {
    let mut acc = [Complex::new(T::zero(), T::zero()); K];
    let (xb, x_tail) = x.as_chunks::<K>();
    let (yb, y_tail) = y.as_chunks::<K>();
    for (bx, by) in xb.iter().zip(yb.iter()) {
        for j in 0..K {
            acc[j] = acc[j] + conj_mul_fma(bx[j], by[j]);
        }
    }
    for (j, (&a, &b)) in x_tail.iter().zip(y_tail.iter()).enumerate() {
        acc[j] = acc[j] + conj_mul_fma(a, b);
    }
    let mut sum = acc[0];
    for &value in &acc[1..] {
        sum = sum + value;
    }
    sum
}

fn dispatch_complex_dot64(x: &[Complex64], y: &[Complex64]) -> Complex64 {
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(ComplexDotBody64 { x, y });
    }
    complex_dot_scalar::<f64, K64>(x, y)
}

fn dispatch_complex_dot32(x: &[Complex32], y: &[Complex32]) -> Complex32 {
    #[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(ComplexDotBody32 { x, y });
    }
    complex_dot_scalar::<f32, K32>(x, y)
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
struct ComplexDotBody64<'a> {
    x: &'a [Complex64],
    y: &'a [Complex64],
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
impl pulp::WithSimd for ComplexDotBody64<'_> {
    type Output = Complex64;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        match S::C64_LANES {
            4 => complex_dot_simd64::<S, 2>(simd, self.x, self.y),
            2 => complex_dot_simd64::<S, 4>(simd, self.x, self.y),
            1 => complex_dot_simd64::<S, 8>(simd, self.x, self.y),
            _ => complex_dot_scalar::<f64, K64>(self.x, self.y),
        }
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline(always)]
fn complex_dot_simd64<S: pulp::Simd, const GROUPS: usize>(
    simd: S,
    x: &[Complex64],
    y: &[Complex64],
) -> Complex64 {
    let mut acc = [simd.splat_c64s(Complex64::new(0.0, 0.0)); GROUPS];
    let (xb, x_tail) = x.as_chunks::<K64>();
    let (yb, y_tail) = y.as_chunks::<K64>();
    for (bx, by) in xb.iter().zip(yb.iter()) {
        let (xh, _) = S::as_simd_c64s(bx);
        let (yh, _) = S::as_simd_c64s(by);
        for ((dst, &xv), &yv) in acc.iter_mut().zip(xh).zip(yh) {
            *dst = simd.add_c64s(*dst, simd.conj_mul_c64s(xv, yv));
        }
    }
    let mut out = [Complex64::new(0.0, 0.0); K64];
    {
        let (out_head, _) = S::as_mut_simd_c64s(&mut out);
        for (dst, &src) in out_head.iter_mut().zip(acc.iter()) {
            *dst = src;
        }
    }
    for (j, (&a, &b)) in x_tail.iter().zip(y_tail.iter()).enumerate() {
        out[j] += conj_mul_fma(a, b);
    }
    let mut sum = out[0];
    for &value in &out[1..] {
        sum += value;
    }
    sum
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
struct ComplexDotBody32<'a> {
    x: &'a [Complex32],
    y: &'a [Complex32],
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
impl pulp::WithSimd for ComplexDotBody32<'_> {
    type Output = Complex32;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        match S::C32_LANES {
            8 => complex_dot_simd32::<S, 2>(simd, self.x, self.y),
            4 => complex_dot_simd32::<S, 4>(simd, self.x, self.y),
            2 => complex_dot_simd32::<S, 8>(simd, self.x, self.y),
            1 => complex_dot_simd32::<S, 16>(simd, self.x, self.y),
            _ => complex_dot_scalar::<f32, K32>(self.x, self.y),
        }
    }
}

#[cfg(all(feature = "simd", not(target_arch = "wasm32")))]
#[inline(always)]
fn complex_dot_simd32<S: pulp::Simd, const GROUPS: usize>(
    simd: S,
    x: &[Complex32],
    y: &[Complex32],
) -> Complex32 {
    let mut acc = [simd.splat_c32s(Complex32::new(0.0, 0.0)); GROUPS];
    let (xb, x_tail) = x.as_chunks::<K32>();
    let (yb, y_tail) = y.as_chunks::<K32>();
    for (bx, by) in xb.iter().zip(yb.iter()) {
        let (xh, _) = S::as_simd_c32s(bx);
        let (yh, _) = S::as_simd_c32s(by);
        for ((dst, &xv), &yv) in acc.iter_mut().zip(xh).zip(yh) {
            *dst = simd.add_c32s(*dst, simd.conj_mul_c32s(xv, yv));
        }
    }
    let mut out = [Complex32::new(0.0, 0.0); K32];
    {
        let (out_head, _) = S::as_mut_simd_c32s(&mut out);
        for (dst, &src) in out_head.iter_mut().zip(acc.iter()) {
            *dst = src;
        }
    }
    for (j, (&a, &b)) in x_tail.iter().zip(y_tail.iter()).enumerate() {
        out[j] += conj_mul_fma(a, b);
    }
    let mut sum = out[0];
    for &value in &out[1..] {
        sum += value;
    }
    sum
}

#[inline(always)]
fn dot_impl<T: ComplexFloat, const K: usize>(x: &[T], y: &[T]) -> T {
    let mut acc = [T::zero(); K];
    let (xb, x_tail) = x.as_chunks::<K>();
    let (yb, y_tail) = y.as_chunks::<K>();
    for (bx, by) in xb.iter().zip(yb.iter()) {
        for j in 0..K {
            acc[j] = acc[j] + bx[j].conj() * by[j];
        }
    }
    for (j, (&xv, &yv)) in x_tail.iter().zip(y_tail.iter()).enumerate() {
        acc[j] = acc[j] + xv.conj() * yv;
    }
    let mut sum = acc[0];
    for &value in &acc[1..] {
        sum = sum + value;
    }
    sum
}

fn dispatch_dot<T: ComplexFloat, const K: usize>(x: &[T], y: &[T]) -> T {
    #[cfg(feature = "simd")]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(DotBody::<T, K> { x, y });
    }
    dot_impl::<T, K>(x, y)
}

#[cfg(feature = "simd")]
struct DotBody<'a, T, const K: usize> {
    x: &'a [T],
    y: &'a [T],
}

#[cfg(feature = "simd")]
impl<T: ComplexFloat, const K: usize> pulp::WithSimd for DotBody<'_, T, K> {
    type Output = T;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        dot_impl::<T, K>(self.x, self.y)
    }
}

/// Squared Euclidean norm of a contiguous slice: `sum |x_i|^2`.
///
/// For real slices the result is `sum x_i * x_i`; for complex slices it is
/// `sum (re_i^2 + im_i^2)` as the real scalar type. The result is independent
/// of scheduling and uses a fixed reduction order: with `K = 16` for
/// `f32`/`Complex32` and `K = 8` for `f64`/`Complex64`, element `i` accumulates
/// into `acc[i % K]` in increasing index order, then
/// `acc[0] + acc[1] + ... + acc[K - 1]` is added left to right. The scalar and
/// runtime-dispatched paths are bit-identical for the same input, except
/// possibly NaN sign/payload bits.
///
/// # Examples
/// ```
/// use num_complex::Complex64;
/// let x = [Complex64::new(3.0, 4.0), Complex64::new(0.0, 0.0)];
/// assert_eq!(strided_basic::squared_norm(&x), 25.0);
/// assert_eq!(strided_basic::squared_norm(&[1.0f64, 2.0, 2.0]), 9.0);
/// ```
pub fn squared_norm<T>(x: &[T]) -> T::Real
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Send + Sync + 'static,
{
    if x.is_empty() {
        return T::Real::zero();
    }
    let complex = core::mem::size_of::<T>() != core::mem::size_of::<T::Real>();
    if core::mem::size_of::<T::Real>() == 4 {
        dispatch_squared_norm::<T, K32>(x, complex)
    } else {
        dispatch_squared_norm::<T, K64>(x, complex)
    }
}

#[inline(always)]
fn squared_norm_impl<T: ComplexFloat, const K: usize>(x: &[T], complex: bool) -> T::Real {
    let mut acc = [T::Real::zero(); K];
    let (chunks, remainder) = x.as_chunks::<K>();
    if complex {
        for chunk in chunks {
            for j in 0..K {
                let value = chunk[j];
                let re = value.re();
                let im = value.im();
                acc[j] = acc[j] + (re * re + im * im);
            }
        }
        for (j, &value) in remainder.iter().enumerate() {
            let re = value.re();
            let im = value.im();
            acc[j] = acc[j] + (re * re + im * im);
        }
    } else {
        for chunk in chunks {
            for j in 0..K {
                let re = chunk[j].re();
                acc[j] = acc[j] + re * re;
            }
        }
        for (j, &value) in remainder.iter().enumerate() {
            let re = value.re();
            acc[j] = acc[j] + re * re;
        }
    }
    let mut sum = acc[0];
    for &value in &acc[1..] {
        sum = sum + value;
    }
    sum
}

fn dispatch_squared_norm<T: ComplexFloat + 'static, const K: usize>(
    x: &[T],
    complex: bool,
) -> T::Real {
    #[cfg(feature = "simd")]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(SquaredNormBody::<T, K> { x, complex });
    }
    squared_norm_impl::<T, K>(x, complex)
}

#[cfg(feature = "simd")]
#[inline(always)]
fn squared_norm_simd_f64<S: pulp::Simd, const K: usize>(simd: S, x: &[f64]) -> f64 {
    let mut acc = [0.0f64; K];
    let (chunks, remainder) = x.as_chunks::<K>();
    {
        let (ah, at) = S::as_mut_simd_f64s(&mut acc);
        for chunk in chunks {
            let (vh, vt) = S::as_simd_f64s(chunk);
            for (a, &v) in ah.iter_mut().zip(vh) {
                *a = simd.add_f64s(*a, simd.mul_f64s(v, v));
            }
            for (a, &v) in at.iter_mut().zip(vt) {
                *a += v * v;
            }
        }
    }
    for (j, &value) in remainder.iter().enumerate() {
        acc[j] += value * value;
    }
    let mut sum = acc[0];
    for &value in &acc[1..] {
        sum += value;
    }
    sum
}

#[cfg(feature = "simd")]
#[inline(always)]
fn squared_norm_simd_f32<S: pulp::Simd, const K: usize>(simd: S, x: &[f32]) -> f32 {
    let mut acc = [0.0f32; K];
    let (chunks, remainder) = x.as_chunks::<K>();
    {
        let (ah, at) = S::as_mut_simd_f32s(&mut acc);
        for chunk in chunks {
            let (vh, vt) = S::as_simd_f32s(chunk);
            for (a, &v) in ah.iter_mut().zip(vh) {
                *a = simd.add_f32s(*a, simd.mul_f32s(v, v));
            }
            for (a, &v) in at.iter_mut().zip(vt) {
                *a += v * v;
            }
        }
    }
    for (j, &value) in remainder.iter().enumerate() {
        acc[j] += value * value;
    }
    let mut sum = acc[0];
    for &value in &acc[1..] {
        sum += value;
    }
    sum
}

#[cfg(feature = "simd")]
#[inline(always)]
fn squared_norm_simd_c64<S: pulp::Simd, const K: usize>(simd: S, x: &[Complex64]) -> f64 {
    let mut acc = [Complex64::new(0.0, 0.0); K];
    let (chunks, remainder) = x.as_chunks::<K>();
    {
        let (ah, at) = S::as_mut_simd_c64s(&mut acc);
        for chunk in chunks {
            let (vh, vt) = S::as_simd_c64s(chunk);
            for (a, &v) in ah.iter_mut().zip(vh) {
                *a = simd.add_c64s(*a, simd.abs2_c64s(v));
            }
            for (a, &v) in at.iter_mut().zip(vt) {
                a.re += v.re * v.re + v.im * v.im;
            }
        }
    }
    for (j, &value) in remainder.iter().enumerate() {
        acc[j].re += value.re * value.re + value.im * value.im;
    }
    let mut sum = acc[0].re;
    for &value in &acc[1..] {
        sum += value.re;
    }
    sum
}

#[cfg(feature = "simd")]
#[inline(always)]
fn squared_norm_simd_c32<S: pulp::Simd, const K: usize>(simd: S, x: &[Complex32]) -> f32 {
    let mut acc = [Complex32::new(0.0, 0.0); K];
    let (chunks, remainder) = x.as_chunks::<K>();
    {
        let (ah, at) = S::as_mut_simd_c32s(&mut acc);
        for chunk in chunks {
            let (vh, vt) = S::as_simd_c32s(chunk);
            for (a, &v) in ah.iter_mut().zip(vh) {
                *a = simd.add_c32s(*a, simd.abs2_c32s(v));
            }
            for (a, &v) in at.iter_mut().zip(vt) {
                a.re += v.re * v.re + v.im * v.im;
            }
        }
    }
    for (j, &value) in remainder.iter().enumerate() {
        acc[j].re += value.re * value.re + value.im * value.im;
    }
    let mut sum = acc[0].re;
    for &value in &acc[1..] {
        sum += value.re;
    }
    sum
}

#[cfg(feature = "simd")]
struct SquaredNormBody<'a, T, const K: usize> {
    x: &'a [T],
    complex: bool,
}

#[cfg(feature = "simd")]
impl<T: ComplexFloat + 'static, const K: usize> pulp::WithSimd for SquaredNormBody<'_, T, K> {
    type Output = T::Real;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let type_t = TypeId::of::<T>();
        if type_t == TypeId::of::<f64>() {
            // SAFETY: the `TypeId` guard proves `T` is `f64`.
            let x = unsafe { &*(self.x as *const [T] as *const [f64]) };
            let value = squared_norm_simd_f64::<S, K>(simd, x);
            // SAFETY: the same guard proves `T::Real` is `f64`.
            return unsafe { core::mem::transmute_copy(&value) };
        }
        if type_t == TypeId::of::<f32>() {
            // SAFETY: the `TypeId` guard proves `T` is `f32`.
            let x = unsafe { &*(self.x as *const [T] as *const [f32]) };
            let value = squared_norm_simd_f32::<S, K>(simd, x);
            // SAFETY: the same guard proves `T::Real` is `f32`.
            return unsafe { core::mem::transmute_copy(&value) };
        }
        if type_t == TypeId::of::<Complex64>() {
            // SAFETY: the `TypeId` guard proves `T` is `Complex64`.
            let x = unsafe { &*(self.x as *const [T] as *const [Complex64]) };
            let value = squared_norm_simd_c64::<S, K>(simd, x);
            // SAFETY: the same guard proves `T::Real` is `f64`.
            return unsafe { core::mem::transmute_copy(&value) };
        }
        if type_t == TypeId::of::<Complex32>() {
            // SAFETY: the `TypeId` guard proves `T` is `Complex32`.
            let x = unsafe { &*(self.x as *const [T] as *const [Complex32]) };
            let value = squared_norm_simd_c32::<S, K>(simd, x);
            // SAFETY: the same guard proves `T::Real` is `f32`.
            return unsafe { core::mem::transmute_copy(&value) };
        }
        squared_norm_impl::<T, K>(self.x, self.complex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::{Complex32, Complex64};

    fn bits_f64(value: f64) -> u64 {
        value.to_bits()
    }

    fn bits_f32(value: f32) -> u32 {
        value.to_bits()
    }

    fn ref_dot_f64(x: &[f64], y: &[f64]) -> f64 {
        let mut acc = [0.0f64; K64];
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            acc[i % K64] += a * b;
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_dot_f32(x: &[f32], y: &[f32]) -> f32 {
        let mut acc = [0.0f32; K32];
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            acc[i % K32] += a * b;
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_conj_mul_c64(a: Complex64, b: Complex64) -> Complex64 {
        Complex64::new(
            a.re.mul_add(b.re, a.im * b.im),
            a.re.mul_add(b.im, -(a.im * b.re)),
        )
    }

    fn ref_conj_mul_c32(a: Complex32, b: Complex32) -> Complex32 {
        Complex32::new(
            a.re.mul_add(b.re, a.im * b.im),
            a.re.mul_add(b.im, -(a.im * b.re)),
        )
    }

    fn ref_dot_c64(x: &[Complex64], y: &[Complex64]) -> Complex64 {
        let mut acc = [Complex64::new(0.0, 0.0); K64];
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            acc[i % K64] += ref_conj_mul_c64(a, b);
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_dot_c32(x: &[Complex32], y: &[Complex32]) -> Complex32 {
        let mut acc = [Complex32::new(0.0, 0.0); K32];
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            acc[i % K32] += ref_conj_mul_c32(a, b);
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_norm_f64(x: &[f64]) -> f64 {
        let mut acc = [0.0f64; K64];
        for (i, &v) in x.iter().enumerate() {
            acc[i % K64] += v * v;
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_norm_f32(x: &[f32]) -> f32 {
        let mut acc = [0.0f32; K32];
        for (i, &v) in x.iter().enumerate() {
            acc[i % K32] += v * v;
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_norm_c64(x: &[Complex64]) -> f64 {
        let mut acc = [0.0f64; K64];
        for (i, v) in x.iter().enumerate() {
            acc[i % K64] += v.re * v.re + v.im * v.im;
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    fn ref_norm_c32(x: &[Complex32]) -> f32 {
        let mut acc = [0.0f32; K32];
        for (i, v) in x.iter().enumerate() {
            acc[i % K32] += v.re * v.re + v.im * v.im;
        }
        let mut sum = acc[0];
        for &v in &acc[1..] {
            sum += v;
        }
        sum
    }

    #[test]
    fn axpby_dispatched_beta_cases_match_scalar_for_all_dtypes() {
        for len in [63usize, 64, 65, 79] {
            let x64: Vec<f64> = (0..len).map(|i| (i as f64).sin() * 1.3 + 0.1).collect();
            let old64: Vec<f64> = (0..len).map(|i| (i as f64).cos() * 0.7 - 0.2).collect();
            let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
            let old32: Vec<f32> = old64.iter().map(|&v| v as f32).collect();
            let xc64: Vec<Complex64> = x64
                .iter()
                .zip(&old64)
                .map(|(&a, &b)| Complex64::new(a, b))
                .collect();
            let oldc64: Vec<Complex64> = old64
                .iter()
                .zip(&x64)
                .map(|(&a, &b)| Complex64::new(b, -a))
                .collect();
            let xc32: Vec<Complex32> = xc64
                .iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect();
            let oldc32: Vec<Complex32> = oldc64
                .iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect();

            for beta in [0.0f64, 1.0, -2.5] {
                let mut y = old64.clone();
                axpby(1.5, &x64, beta, &mut y).unwrap();
                for i in 0..len {
                    let want = if beta == 0.0 {
                        1.5 * x64[i]
                    } else if beta == 1.0 {
                        1.5 * x64[i] + old64[i]
                    } else {
                        1.5 * x64[i] + beta * old64[i]
                    };
                    assert_eq!(bits_f64(y[i]), bits_f64(want));
                }
            }
            for beta in [0.0f32, 1.0, -2.5] {
                let mut y = old32.clone();
                axpby(1.5f32, &x32, beta, &mut y).unwrap();
                for i in 0..len {
                    let want = if beta == 0.0 {
                        1.5f32 * x32[i]
                    } else if beta == 1.0 {
                        1.5f32 * x32[i] + old32[i]
                    } else {
                        1.5f32 * x32[i] + beta * old32[i]
                    };
                    assert_eq!(bits_f32(y[i]), bits_f32(want));
                }
            }
            let alpha64 = Complex64::new(1.5, -0.25);
            for beta in [
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(-2.0, 0.5),
            ] {
                let mut y = oldc64.clone();
                axpby(alpha64, &xc64, beta, &mut y).unwrap();
                for i in 0..len {
                    let want = if beta == Complex64::new(0.0, 0.0) {
                        alpha64 * xc64[i]
                    } else if beta == Complex64::new(1.0, 0.0) {
                        alpha64 * xc64[i] + oldc64[i]
                    } else {
                        alpha64 * xc64[i] + beta * oldc64[i]
                    };
                    assert_eq!(bits_f64(y[i].re), bits_f64(want.re));
                    assert_eq!(bits_f64(y[i].im), bits_f64(want.im));
                }
            }
            let alpha32 = Complex32::new(1.5, -0.25);
            for beta in [
                Complex32::new(0.0, 0.0),
                Complex32::new(1.0, 0.0),
                Complex32::new(-2.0, 0.5),
            ] {
                let mut y = oldc32.clone();
                axpby(alpha32, &xc32, beta, &mut y).unwrap();
                for i in 0..len {
                    let want = if beta == Complex32::new(0.0, 0.0) {
                        alpha32 * xc32[i]
                    } else if beta == Complex32::new(1.0, 0.0) {
                        alpha32 * xc32[i] + oldc32[i]
                    } else {
                        alpha32 * xc32[i] + beta * oldc32[i]
                    };
                    assert_eq!(bits_f32(y[i].re), bits_f32(want.re));
                    assert_eq!(bits_f32(y[i].im), bits_f32(want.im));
                }
            }
        }

        // Strong zero: an old NaN/infinity in y must not leak into beta = 0,
        // including on the dispatched path (length >= 64).
        let x: Vec<f64> = (0..79).map(|i| (i as f64).sin() * 1.3 + 0.1).collect();
        let mut y = vec![f64::NAN; 79];
        y[7] = f64::INFINITY;
        axpby(2.0, &x, 0.0, &mut y).unwrap();
        assert!(y
            .iter()
            .zip(&x)
            .all(|(&got, &v)| bits_f64(got) == bits_f64(2.0 * v)));
        let xc: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, -v)).collect();
        let mut yc = vec![Complex64::new(f64::NAN, f64::INFINITY); 79];
        let alpha = Complex64::new(1.5, -0.25);
        axpby(alpha, &xc, Complex64::new(0.0, 0.0), &mut yc).unwrap();
        for (got, &v) in yc.iter().zip(&xc) {
            let want = alpha * v;
            assert_eq!(bits_f64(got.re), bits_f64(want.re));
            assert_eq!(bits_f64(got.im), bits_f64(want.im));
        }
    }

    #[test]
    fn fixed_order_scalar_and_dispatched_match_bitwise() {
        for len in [63usize, 64, 65, 79] {
            let x: Vec<f64> = (0..len).map(|i| (i as f64).sin() * 1.3 + 0.1).collect();
            let y: Vec<f64> = (0..len).map(|i| (i as f64).cos() * 0.7 - 0.2).collect();
            assert_eq!(
                bits_f64(conj_dot(&x, &y).unwrap()),
                bits_f64(ref_dot_f64(&x, &y))
            );
            assert_eq!(bits_f64(squared_norm(&x)), bits_f64(ref_norm_f64(&x)));

            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
            assert_eq!(
                bits_f32(conj_dot(&x32, &y32).unwrap()),
                bits_f32(ref_dot_f32(&x32, &y32))
            );
            assert_eq!(bits_f32(squared_norm(&x32)), bits_f32(ref_norm_f32(&x32)));

            let xc: Vec<Complex64> = x
                .iter()
                .zip(&y)
                .map(|(&a, &b)| Complex64::new(a, b))
                .collect();
            let yc: Vec<Complex64> = y
                .iter()
                .zip(&x)
                .map(|(&a, &b)| Complex64::new(b, -a))
                .collect();
            let got = conj_dot(&xc, &yc).unwrap();
            let want = ref_dot_c64(&xc, &yc);
            assert_eq!(bits_f64(got.re), bits_f64(want.re));
            assert_eq!(bits_f64(got.im), bits_f64(want.im));
            assert_eq!(bits_f64(squared_norm(&xc)), bits_f64(ref_norm_c64(&xc)));

            let xc32: Vec<Complex32> = xc
                .iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect();
            let yc32: Vec<Complex32> = yc
                .iter()
                .map(|c| Complex32::new(c.re as f32, c.im as f32))
                .collect();
            let got32 = conj_dot(&xc32, &yc32).unwrap();
            let want32 = ref_dot_c32(&xc32, &yc32);
            assert_eq!(bits_f32(got32.re), bits_f32(want32.re));
            assert_eq!(bits_f32(got32.im), bits_f32(want32.im));
            assert_eq!(bits_f32(squared_norm(&xc32)), bits_f32(ref_norm_c32(&xc32)));
        }
    }

    #[test]
    fn complex_dot_fma_association_cancellation_case() {
        // fma(1 + eps, 1 - eps, -1) = -eps^2 exactly, while two rounded
        // products would round (1 + eps) * (1 - eps) to 1 and give 0.
        let eps = 2.0f64.powi(-28);
        let mut x = vec![Complex64::new(0.0, 0.0); 64];
        let mut y = vec![Complex64::new(0.0, 0.0); 64];
        x[0] = Complex64::new(1.0 + eps, 1.0);
        y[0] = Complex64::new(1.0 - eps, -1.0);
        let got = conj_dot(&x, &y).unwrap();
        assert_eq!(got.re, -eps * eps);
        assert_eq!(got.im, -2.0);
    }

    #[cfg(feature = "simd")]
    fn check_isa_bodies<S: pulp::Simd>(simd: S) {
        const LEN: usize = 79;
        let x: Vec<f64> = (0..LEN).map(|i| (i as f64).sin() * 1.3 + 0.1).collect();
        let y: Vec<f64> = (0..LEN).map(|i| (i as f64).cos() * 0.7 - 0.2).collect();
        let xc: Vec<Complex64> = x
            .iter()
            .zip(&y)
            .map(|(&a, &b)| Complex64::new(a, b))
            .collect();
        let yc: Vec<Complex64> = y
            .iter()
            .zip(&x)
            .map(|(&a, &b)| Complex64::new(b, -a))
            .collect();

        assert_eq!(
            bits_f64(simd.vectorize(DotBody::<f64, K64> { x: &x, y: &y })),
            bits_f64(ref_dot_f64(&x, &y))
        );
        assert_eq!(
            bits_f64(simd.vectorize(SquaredNormBody::<f64, K64> {
                x: &x,
                complex: false
            })),
            bits_f64(ref_norm_f64(&x))
        );
        let mut ax = y.clone();
        simd.vectorize(AxpbyBody::<f64, MODE_GENERAL> {
            alpha: 1.5,
            x: &x,
            beta: -2.5,
            y: &mut ax,
        });
        for i in 0..LEN {
            assert_eq!(bits_f64(ax[i]), bits_f64(1.5 * x[i] - 2.5 * y[i]));
        }

        let got = simd.vectorize(ComplexDotBody64 { x: &xc, y: &yc });
        let want = ref_dot_c64(&xc, &yc);
        assert_eq!(bits_f64(got.re), bits_f64(want.re));
        assert_eq!(bits_f64(got.im), bits_f64(want.im));
        assert_eq!(
            bits_f64(simd.vectorize(SquaredNormBody::<Complex64, K64> {
                x: &xc,
                complex: true
            })),
            bits_f64(ref_norm_c64(&xc))
        );
        let mut axc = yc.clone();
        let alpha = Complex64::new(1.5, -0.25);
        simd.vectorize(AxpbyBody::<Complex64, MODE_GENERAL> {
            alpha,
            x: &xc,
            beta: Complex64::new(-2.0, 0.5),
            y: &mut axc,
        });
        for i in 0..LEN {
            let want = alpha * xc[i] + Complex64::new(-2.0, 0.5) * yc[i];
            assert_eq!(bits_f64(axc[i].re), bits_f64(want.re));
            assert_eq!(bits_f64(axc[i].im), bits_f64(want.im));
        }

        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let xc32: Vec<Complex32> = xc
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        let yc32: Vec<Complex32> = yc
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        assert_eq!(
            bits_f32(simd.vectorize(DotBody::<f32, K32> { x: &x32, y: &y32 })),
            bits_f32(ref_dot_f32(&x32, &y32))
        );
        assert_eq!(
            bits_f32(simd.vectorize(SquaredNormBody::<f32, K32> {
                x: &x32,
                complex: false
            })),
            bits_f32(ref_norm_f32(&x32))
        );
        let mut ax32 = y32.clone();
        simd.vectorize(AxpbyBody::<f32, MODE_GENERAL> {
            alpha: 1.5f32,
            x: &x32,
            beta: -2.5f32,
            y: &mut ax32,
        });
        for i in 0..LEN {
            assert_eq!(
                bits_f32(ax32[i]),
                bits_f32(1.5f32 * x32[i] - 2.5f32 * y32[i])
            );
        }
        let got32 = simd.vectorize(ComplexDotBody32 { x: &xc32, y: &yc32 });
        let want32 = ref_dot_c32(&xc32, &yc32);
        assert_eq!(bits_f32(got32.re), bits_f32(want32.re));
        assert_eq!(bits_f32(got32.im), bits_f32(want32.im));
        assert_eq!(
            bits_f32(simd.vectorize(SquaredNormBody::<Complex32, K32> {
                x: &xc32,
                complex: true
            })),
            bits_f32(ref_norm_c32(&xc32))
        );
        let mut axc32 = yc32.clone();
        let alpha32 = Complex32::new(1.5, -0.25);
        simd.vectorize(AxpbyBody::<Complex32, MODE_GENERAL> {
            alpha: alpha32,
            x: &xc32,
            beta: Complex32::new(-2.0, 0.5),
            y: &mut axc32,
        });
        for i in 0..LEN {
            let want = alpha32 * xc32[i] + Complex32::new(-2.0, 0.5) * yc32[i];
            assert_eq!(bits_f32(axc32[i].re), bits_f32(want.re));
            assert_eq!(bits_f32(axc32[i].im), bits_f32(want.im));
        }
    }

    #[test]
    fn every_available_isa_matches_scalar_bodies() {
        #[cfg(feature = "simd")]
        {
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(simd) = pulp::x86::V3::try_new() {
                    check_isa_bodies(simd);
                }
                if let Some(simd) = pulp::x86::V4::try_new() {
                    check_isa_bodies(simd);
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                if let Some(simd) = pulp::aarch64::Neon::try_new() {
                    check_isa_bodies(simd);
                }
            }
        }
    }
}
