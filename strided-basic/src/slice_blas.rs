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
//! bit-identical results. Complex products use the ordinary `num_complex`
//! formula (two rounded products followed by an add/subtract), not a fused
//! multiply-add, so the scalar and dispatched paths also round identically.

use crate::simd::DISPATCH_MIN_LEN;
use crate::{Result, StridedError};
use core::any::TypeId;
use num_complex::{Complex, Complex32, Complex64, ComplexFloat};
use num_traits::{Float, One, Zero};

/// Fixed logical reduction lanes for a 32-bit real component (`f32`/`Complex32`).
const K32: usize = 16;
/// Fixed logical reduction lanes for a 64-bit real component (`f64`/`Complex64`).
const K64: usize = 8;

const MODE_OVERWRITE: u8 = 0;
const MODE_UPDATE: u8 = 1;
const MODE_GENERAL: u8 = 2;

fn axpby_mode<T: Zero + One + PartialEq>(beta: T) -> u8 {
    if beta == T::zero() {
        MODE_OVERWRITE
    } else if beta == T::one() {
        MODE_UPDATE
    } else {
        MODE_GENERAL
    }
}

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
    let mode = axpby_mode(beta);
    dispatch_axpby(alpha, x, beta, y, mode);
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

fn dispatch_axpby<T: ComplexFloat>(alpha: T, x: &[T], beta: T, y: &mut [T], mode: u8) {
    match mode {
        MODE_OVERWRITE => dispatch_axpby_mode::<T, MODE_OVERWRITE>(alpha, x, beta, y),
        MODE_UPDATE => dispatch_axpby_mode::<T, MODE_UPDATE>(alpha, x, beta, y),
        _ => dispatch_axpby_mode::<T, MODE_GENERAL>(alpha, x, beta, y),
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
/// dot product. The result uses the fixed reduction order documented at the
/// module level and does not depend on scheduling.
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

/// Conjugate product with the fused-multiply-add association that pulp's
/// complex SIMD `conj_mul_*` operations use, so scalar and dispatched results
/// are bit-identical.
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
    #[cfg(feature = "simd")]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(ComplexDotBody64 { x, y });
    }
    complex_dot_scalar::<f64, K64>(x, y)
}

fn dispatch_complex_dot32(x: &[Complex32], y: &[Complex32]) -> Complex32 {
    #[cfg(feature = "simd")]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(ComplexDotBody32 { x, y });
    }
    complex_dot_scalar::<f32, K32>(x, y)
}

#[cfg(feature = "simd")]
struct ComplexDotBody64<'a> {
    x: &'a [Complex64],
    y: &'a [Complex64],
}

#[cfg(feature = "simd")]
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

#[cfg(feature = "simd")]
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

#[cfg(feature = "simd")]
struct ComplexDotBody32<'a> {
    x: &'a [Complex32],
    y: &'a [Complex32],
}

#[cfg(feature = "simd")]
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

#[cfg(feature = "simd")]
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
/// `sum (re_i^2 + im_i^2)` as the real scalar type. The result uses the fixed
/// reduction order documented at the module level and does not depend on
/// scheduling.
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

fn dispatch_squared_norm<T: ComplexFloat, const K: usize>(x: &[T], complex: bool) -> T::Real {
    #[cfg(feature = "simd")]
    if x.len() >= DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(SquaredNormBody::<T, K> { x, complex });
    }
    squared_norm_impl::<T, K>(x, complex)
}

#[cfg(feature = "simd")]
struct SquaredNormBody<'a, T, const K: usize> {
    x: &'a [T],
    complex: bool,
}

#[cfg(feature = "simd")]
impl<T: ComplexFloat, const K: usize> pulp::WithSimd for SquaredNormBody<'_, T, K> {
    type Output = T::Real;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        squared_norm_impl::<T, K>(self.x, self.complex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::{Complex32, Complex64};

    fn scalar_dot<T: ComplexFloat, const K: usize>(x: &[T], y: &[T]) -> T {
        dot_impl::<T, K>(x, y)
    }

    fn bits_f64(value: f64) -> u64 {
        value.to_bits()
    }

    fn bits_f32(value: f32) -> u32 {
        value.to_bits()
    }

    #[test]
    fn axpby_beta_cases_and_strong_zero() {
        let x = [1.0f64, -2.0, 3.5];
        let mut y = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        axpby(2.0, &x, 0.0, &mut y).unwrap();
        assert_eq!(y, [2.0, -4.0, 7.0]);

        let mut y = [10.0f64, 20.0, 30.0];
        axpby(2.0, &x, 1.0, &mut y).unwrap();
        assert_eq!(y, [12.0, 16.0, 37.0]);

        let mut y = [10.0f64, 20.0, 30.0];
        axpby(2.0, &x, -3.0, &mut y).unwrap();
        assert_eq!(y, [-28.0, -64.0, -83.0]);

        let x = [Complex64::new(1.0, 2.0), Complex64::new(-2.0, 0.5)];
        let alpha = Complex64::new(0.5, -1.0);
        let mut y = [Complex64::new(3.0, 4.0), Complex64::new(-1.0, 2.0)];
        let want: Vec<_> = x.iter().map(|&v| alpha * v).collect();
        axpby(alpha, &x, Complex64::new(0.0, 0.0), &mut y).unwrap();
        assert_eq!(y.to_vec(), want);

        let mut y = [Complex64::new(3.0, 4.0), Complex64::new(-1.0, 2.0)];
        let want: Vec<_> = x.iter().zip(&y).map(|(&v, &w)| alpha * v + w).collect();
        axpby(alpha, &x, Complex64::new(1.0, 0.0), &mut y).unwrap();
        assert_eq!(y.to_vec(), want);

        let beta = Complex64::new(-2.0, 0.5);
        let mut y = [Complex64::new(3.0, 4.0), Complex64::new(-1.0, 2.0)];
        let want: Vec<_> = x
            .iter()
            .zip(&y)
            .map(|(&v, &w)| alpha * v + beta * w)
            .collect();
        axpby(alpha, &x, beta, &mut y).unwrap();
        assert_eq!(y.to_vec(), want);

        let x32 = [1.0f32, -2.0, 3.5];
        let mut y32 = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        axpby(2.0f32, &x32, 0.0f32, &mut y32).unwrap();
        assert_eq!(y32, [2.0, -4.0, 7.0]);

        let xc32 = [Complex32::new(1.0, 2.0), Complex32::new(-2.0, 0.5)];
        let alpha32 = Complex32::new(0.5, -1.0);
        let mut yc32 = [Complex32::new(3.0, 4.0), Complex32::new(-1.0, 2.0)];
        let want32: Vec<_> = xc32.iter().map(|&v| alpha32 * v).collect();
        axpby(alpha32, &xc32, Complex32::new(0.0, 0.0), &mut yc32).unwrap();
        assert_eq!(yc32.to_vec(), want32);
    }

    #[test]
    fn axpby_dispatched_beta_cases_match_scalar() {
        const LEN: usize = 129;
        let x: Vec<f64> = (0..LEN).map(|i| (i as f64).sin() * 1.3 + 0.1).collect();
        let old: Vec<f64> = (0..LEN).map(|i| (i as f64).cos() * 0.7 - 0.2).collect();
        for beta in [0.0, 1.0, -2.5] {
            let mut y = old.clone();
            axpby(1.5, &x, beta, &mut y).unwrap();
            let want: Vec<f64> = if beta == 0.0 {
                x.iter().map(|&v| 1.5 * v).collect()
            } else if beta == 1.0 {
                x.iter().zip(&old).map(|(&v, &w)| 1.5 * v + w).collect()
            } else {
                x.iter()
                    .zip(&old)
                    .map(|(&v, &w)| 1.5 * v + beta * w)
                    .collect()
            };
            assert_eq!(y, want);
        }

        // Strong zero: an old NaN/infinity in y must not leak into beta = 0.
        let mut y = vec![f64::NAN; LEN];
        y[7] = f64::INFINITY;
        axpby(2.0, &x, 0.0, &mut y).unwrap();
        assert!(y.iter().zip(&x).all(|(&got, &v)| got == 2.0 * v));

        let xc: Vec<Complex64> = (0..LEN)
            .map(|i| Complex64::new((i as f64).sin(), (i as f64).cos()))
            .collect();
        let oldc: Vec<Complex64> = (0..LEN)
            .map(|i| Complex64::new((i as f64) * 0.01, -(i as f64) * 0.02))
            .collect();
        for beta in [
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(-2.0, 0.5),
        ] {
            let alpha = Complex64::new(1.5, -0.25);
            let mut y = oldc.clone();
            axpby(alpha, &xc, beta, &mut y).unwrap();
            let want: Vec<Complex64> = xc
                .iter()
                .zip(&oldc)
                .map(|(&v, &w)| {
                    if beta == Complex64::new(0.0, 0.0) {
                        alpha * v
                    } else if beta == Complex64::new(1.0, 0.0) {
                        alpha * v + w
                    } else {
                        alpha * v + beta * w
                    }
                })
                .collect();
            assert_eq!(y, want);
        }
    }

    #[test]
    fn axpby_rejects_length_mismatch_before_writing() {
        let mut y = [7.0f64, 8.0];
        let err = axpby(1.0, &[1.0], 1.0, &mut y).unwrap_err();
        assert!(matches!(err, StridedError::ShapeMismatch(_, _)));
        assert_eq!(y, [7.0, 8.0]);
    }

    #[test]
    fn conj_dot_and_squared_norm_exact_values() {
        let x = [1.0f64, -2.0, 3.0];
        let y = [4.0f64, 5.0, -6.0];
        assert_eq!(conj_dot(&x, &y).unwrap(), 4.0 - 10.0 - 18.0);
        assert_eq!(squared_norm(&x), 1.0 + 4.0 + 9.0);

        let x = [Complex64::new(1.0, 2.0), Complex64::new(-3.0, 4.0)];
        let y = [Complex64::new(5.0, -6.0), Complex64::new(7.0, 8.0)];
        let want = x[0].conj() * y[0] + x[1].conj() * y[1];
        assert_eq!(conj_dot(&x, &y).unwrap(), want);
        assert_eq!(
            squared_norm(&x),
            1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0 + 4.0 * 4.0
        );

        let x32 = [Complex32::new(1.0, 2.0), Complex32::new(-3.0, 4.0)];
        let y32 = [Complex32::new(5.0, -6.0), Complex32::new(7.0, 8.0)];
        let want32 = x32[0].conj() * y32[0] + x32[1].conj() * y32[1];
        assert_eq!(conj_dot(&x32, &y32).unwrap(), want32);
        assert_eq!(
            squared_norm(&x32),
            1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0 + 4.0 * 4.0
        );

        let xr32 = [1.0f32, -2.0, 3.0];
        let yr32 = [4.0f32, 5.0, -6.0];
        assert_eq!(conj_dot(&xr32, &yr32).unwrap(), 4.0 - 10.0 - 18.0);
        assert_eq!(squared_norm(&xr32), 1.0 + 4.0 + 9.0);
    }

    #[test]
    fn conj_dot_rejects_length_mismatch() {
        let err = conj_dot(&[1.0f64, 2.0], &[1.0]).unwrap_err();
        assert!(matches!(err, StridedError::ShapeMismatch(_, _)));
    }

    #[test]
    fn fixed_order_scalar_and_dispatched_match_bitwise() {
        // Lengths above the dispatch threshold exercise the dispatched body;
        // the reference is the same fixed-order scalar loop.
        const LEN: usize = 129;
        let x: Vec<f64> = (0..LEN).map(|i| (i as f64).sin() * 1.3 + 0.1).collect();
        let y: Vec<f64> = (0..LEN).map(|i| (i as f64).cos() * 0.7 - 0.2).collect();
        assert_eq!(
            bits_f64(conj_dot(&x, &y).unwrap()),
            bits_f64(scalar_dot::<f64, K64>(&x, &y))
        );
        assert_eq!(
            bits_f64(squared_norm(&x)),
            bits_f64(squared_norm_impl::<f64, K64>(&x, false))
        );

        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        assert_eq!(
            bits_f32(conj_dot(&x32, &y32).unwrap()),
            bits_f32(scalar_dot::<f32, K32>(&x32, &y32))
        );
        assert_eq!(
            bits_f32(squared_norm(&x32)),
            bits_f32(squared_norm_impl::<f32, K32>(&x32, false))
        );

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
        let want = complex_dot_scalar::<f64, K64>(&xc, &yc);
        assert_eq!(bits_f64(got.re), bits_f64(want.re));
        assert_eq!(bits_f64(got.im), bits_f64(want.im));
        assert_eq!(
            bits_f64(squared_norm(&xc)),
            bits_f64(squared_norm_impl::<Complex64, K64>(&xc, true))
        );

        let xc32: Vec<Complex32> = xc
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        let yc32: Vec<Complex32> = yc
            .iter()
            .map(|c| Complex32::new(c.re as f32, c.im as f32))
            .collect();
        let got32 = conj_dot(&xc32, &yc32).unwrap();
        let want32 = complex_dot_scalar::<f32, K32>(&xc32, &yc32);
        assert_eq!(bits_f32(got32.re), bits_f32(want32.re));
        assert_eq!(bits_f32(got32.im), bits_f32(want32.im));
        assert_eq!(
            bits_f32(squared_norm(&xc32)),
            bits_f32(squared_norm_impl::<Complex32, K32>(&xc32, true))
        );
    }
}
