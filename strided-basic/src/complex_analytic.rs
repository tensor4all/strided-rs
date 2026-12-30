//! Accurate complex `expm1` and `log1p`.
//!
//! `Complex::exp(z) - 1` and `(1 + z).ln()` round to zero when the result is
//! below the spacing at 1, losing the leading `x` and `y`/`y²` terms. These
//! helpers use the real-component formulas of `expm1` and `ln_1p` so tiny
//! arguments of either part survive.
//!
//! The formulas follow `tensor4all/tenferro-rs`
//! (`crates/tenferro-cpu/src/analytic.rs`, commit 6fe6ba0,
//! `expm1_elem`/`log1p_elem`) and the contract of tensor4all/strided-rs#647.
//! The `log1p` real part also uses `ln(|1 + z|)` below `|1 + z| = 0.5` so the
//! near-`-1` region keeps full precision instead of evaluating `ln_1p` at a
//! ratio rounded to `-1`.

use num_complex::{Complex32, Complex64};
use num_traits::Float;

/// Float constants shared by the two concrete complex dtypes.
trait AnalyticFloat: Float {
    const HALF: Self;
    const THREE_HALVES: Self;
    const LN_2: Self;
    /// Upper limit for the single-`exp` path: at or below this `exp(x)`
    /// stays finite, above it the split `exp(x/2)` path handles overflow.
    const EXP_LIMIT: Self;

    /// Real part of `ln(1 + z)` in the middle branch `|1 + z|` near 1.
    fn log1p_middle(x: Self, y: Self) -> Self;
}

impl AnalyticFloat for f32 {
    const HALF: Self = 0.5;
    const THREE_HALVES: Self = 1.5;
    const LN_2: Self = core::f32::consts::LN_2;
    const EXP_LIMIT: Self = 88.722_83;

    fn log1p_middle(x: Self, y: Self) -> Self {
        // The error-free sum needs more than f32 precision near cancellation.
        log1p_middle_f64(f64::from(x), f64::from(y)) as f32
    }
}

impl AnalyticFloat for f64 {
    const HALF: Self = 0.5;
    const THREE_HALVES: Self = 1.5;
    const LN_2: Self = core::f64::consts::LN_2;
    const EXP_LIMIT: Self = 709.782_712_893_384;

    fn log1p_middle(x: Self, y: Self) -> Self {
        log1p_middle_f64(x, y)
    }
}

#[inline]
fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}

/// `ln_1p((2x + x² + y²) / (|1 + z| + 1))` with error-free terms.
#[inline]
fn log1p_middle_f64(x: f64, y: f64) -> f64 {
    let x2 = x * x;
    let x2_err = x.mul_add(x, -x2);
    let y2 = y * y;
    let y2_err = y.mul_add(y, -y2);
    let (xy_sum, xy_err) = two_sum_f64(x2, y2);
    let (hi, hi_err) = two_sum_f64(2.0_f64 * x, xy_sum);
    let numerator = hi + (xy_err + hi_err + x2_err + y2_err);
    let abs_w = (1.0_f64 + x).hypot(y);
    (numerator / (abs_w + 1.0_f64)).ln_1p()
}

#[inline]
fn complex_expm1_impl<T: AnalyticFloat>(z: num_complex::Complex<T>) -> num_complex::Complex<T> {
    let (x, y) = (z.re, z.im);
    if y == T::zero() {
        // `expm1(x + i0)` is real; preserving `y` keeps the sign of zero.
        return num_complex::Complex::new(x.exp_m1(), y);
    }
    if x.is_nan() {
        return num_complex::Complex::new(T::nan(), T::nan());
    }
    if x == T::infinity() {
        if !y.is_finite() {
            return num_complex::Complex::new(T::infinity(), T::nan());
        }
    } else if x == T::neg_infinity() {
        if !y.is_finite() {
            return num_complex::Complex::new(-T::one(), T::zero());
        }
        // The exponential term is zero; keep the signed zero of `0 * sin(y)`.
        return num_complex::Complex::new(-T::one(), T::zero() * y.sin());
    }
    if !y.is_finite() {
        return num_complex::Complex::new(T::nan(), T::nan());
    }

    let two = T::one() + T::one();
    // exp(z) - 1 = expm1(x) cos(y) - 2 sin²(y/2) + i exp(x) sin(y).
    // Above the overflow limit, split `exp(x)` into `exp(x/2)` twice so a
    // small `sin(y)`/`cos(y)` factor keeps a finite result finite.
    if x > T::EXP_LIMIT {
        let half_exp = (x * T::HALF).exp();
        let sin_half_y = (y * T::HALF).sin();
        let re = (half_exp * y.cos()) * half_exp - two * sin_half_y * sin_half_y;
        let im = (half_exp * y.sin()) * half_exp;
        return num_complex::Complex::new(re, im);
    }

    // One `exp`-family call, as before: for `x >= -ln 2`, `exp(x) = expm1(x) + 1`
    // loses at most an ulp, and for `x < -ln 2`, `exp(x) - 1` has no cancellation.
    let (exp_x_m1, exp_x) = if x < -T::LN_2 {
        let exp_x = x.exp();
        (exp_x - T::one(), exp_x)
    } else {
        let exp_x_m1 = x.exp_m1();
        (exp_x_m1, exp_x_m1 + T::one())
    };

    let sin_half_y = (y * T::HALF).sin();
    let re = exp_x_m1 * y.cos() - two * sin_half_y * sin_half_y;
    let im = exp_x * y.sin();
    num_complex::Complex::new(re, im)
}

#[inline]
fn complex_log1p_impl<T: AnalyticFloat>(z: num_complex::Complex<T>) -> num_complex::Complex<T> {
    let (x, y) = (z.re, z.im);
    let w_re = T::one() + x;
    let abs_w = w_re.hypot(y);
    let re = if abs_w > T::HALF && abs_w < T::THREE_HALVES {
        // |1 + z| - 1 = (2x + x² + y²) / (|1 + z| + 1); the error-free sum
        // keeps the cancellation near `|1 + z| = 1` accurate.
        T::log1p_middle(x, y)
    } else if abs_w.is_infinite() && x.is_finite() && y.is_finite() {
        // `hypot` overflowed: |1 + z| = 2 * hypot((1+x)/2, y/2).
        let abs_half = (w_re * T::HALF).hypot(y * T::HALF);
        abs_half.ln() + T::LN_2
    } else {
        abs_w.ln()
    };
    num_complex::Complex::new(re, y.atan2(w_re))
}

/// Complex `exp(z) - 1` for `Complex32`, accurate for tiny `z`.
///
/// Uses the real `expm1`/`sin`/`cos` form so arguments below the spacing at 1
/// keep their leading terms, and preserves the signed zero of the imaginary
/// part on the real axis.
///
/// The real part `expm1(x) cos(y) - 2 sin²(y/2)` subtracts two nearly equal
/// terms near `exp(x) cos(y) = 1`, so its relative accuracy degrades there:
/// the absolute error stays around one ulp of `exp(x) cos(y)` (e.g. at
/// `z = 1.0633122101964032 - 1.2182270578256729i` the exact real part is
/// `~4.5e-20` and the formula returns `~1.1e-16`). The formula is the one
/// prescribed by tensor4all/strided-rs#647.
///
/// # Examples
///
/// ```
/// use num_complex::Complex32;
/// use strided_basic::complex_expm1_f32;
///
/// let got = complex_expm1_f32(Complex32::new(1.0e-10, 0.0));
/// assert_eq!(got, Complex32::new(1.0e-10, 0.0));
/// ```
#[inline]
pub fn complex_expm1_f32(z: Complex32) -> Complex32 {
    complex_expm1_impl(z)
}

/// Complex `exp(z) - 1` for `Complex64`, accurate for tiny `z`.
///
/// Uses the real `expm1`/`sin`/`cos` form so arguments below the spacing at 1
/// keep their leading terms, and preserves the signed zero of the imaginary
/// part on the real axis.
///
/// The real part `expm1(x) cos(y) - 2 sin²(y/2)` subtracts two nearly equal
/// terms near `exp(x) cos(y) = 1`, so its relative accuracy degrades there:
/// the absolute error stays around one ulp of `exp(x) cos(y)` (e.g. at
/// `z = 1.0633122101964032 - 1.2182270578256729i` the exact real part is
/// `~4.5e-20` and the formula returns `~1.1e-16`). The formula is the one
/// prescribed by tensor4all/strided-rs#647.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use strided_basic::complex_expm1_f64;
///
/// let got = complex_expm1_f64(Complex64::new(1.0e-20, 0.0));
/// assert_eq!(got, Complex64::new(1.0e-20, 0.0));
/// ```
#[inline]
pub fn complex_expm1_f64(z: Complex64) -> Complex64 {
    complex_expm1_impl(z)
}

/// Complex `ln(1 + z)` for `Complex32`, accurate for tiny `z` and near `-1`.
///
/// Uses `ln_1p` near `|1 + z| = 1` so sub-ulp real parts survive, and the
/// direct `ln|1 + z|` branch when `|1 + z|` is far from 1 (including near
/// `-1`).
///
/// # Examples
///
/// ```
/// use num_complex::Complex32;
/// use strided_basic::complex_log1p_f32;
///
/// let got = complex_log1p_f32(Complex32::new(1.0e-10, 0.0));
/// assert_eq!(got, Complex32::new(1.0e-10, 0.0));
/// ```
#[inline]
pub fn complex_log1p_f32(z: Complex32) -> Complex32 {
    complex_log1p_impl(z)
}

/// Complex `ln(1 + z)` for `Complex64`, accurate for tiny `z` and near `-1`.
///
/// Uses `ln_1p` near `|1 + z| = 1` so sub-ulp real parts survive, and the
/// direct `ln|1 + z|` branch when `|1 + z|` is far from 1 (including near
/// `-1`).
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use strided_basic::complex_log1p_f64;
///
/// let got = complex_log1p_f64(Complex64::new(1.0e-20, 0.0));
/// assert_eq!(got, Complex64::new(1.0e-20, 0.0));
/// ```
#[inline]
pub fn complex_log1p_f64(z: Complex64) -> Complex64 {
    complex_log1p_impl(z)
}

#[cfg(test)]
mod tests;
