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
}

impl AnalyticFloat for f32 {
    const HALF: Self = 0.5;
    const THREE_HALVES: Self = 1.5;
    const LN_2: Self = core::f32::consts::LN_2;
}

impl AnalyticFloat for f64 {
    const HALF: Self = 0.5;
    const THREE_HALVES: Self = 1.5;
    const LN_2: Self = core::f64::consts::LN_2;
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

    // One `exp`-family call, as before: for `x >= -ln 2`, `exp(x) = expm1(x) + 1`
    // loses at most an ulp, and for `x < -ln 2`, `exp(x) - 1` has no cancellation.
    let two = T::one() + T::one();
    let (exp_x_m1, exp_x) = if x < -T::LN_2 {
        let exp_x = x.exp();
        (exp_x - T::one(), exp_x)
    } else {
        let exp_x_m1 = x.exp_m1();
        (exp_x_m1, exp_x_m1 + T::one())
    };

    // exp(z) - 1 = expm1(x) cos(y) - 2 sin²(y/2) + i exp(x) sin(y)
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
    let two = T::one() + T::one();
    let re = if abs_w > T::HALF && abs_w < T::THREE_HALVES {
        // |1 + z| - 1 = (x(x + 2) + y²) / (|1 + z| + 1). The FMA and the
        // `y²` residual keep the cancellation between `x(x + 2)` and `y²`
        // accurate when `|1 + z|` is close to 1.
        let y2 = y * y;
        let y2_err = y.mul_add(y, -y2);
        let delta = (x.mul_add(x + two, y2) + y2_err) / (abs_w + T::one());
        delta.ln_1p()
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
#[inline]
pub fn complex_expm1_f32(z: Complex32) -> Complex32 {
    complex_expm1_impl(z)
}

/// Complex `exp(z) - 1` for `Complex64`, accurate for tiny `z`.
///
/// Uses the real `expm1`/`sin`/`cos` form so arguments below the spacing at 1
/// keep their leading terms, and preserves the signed zero of the imaginary
/// part on the real axis.
#[inline]
pub fn complex_expm1_f64(z: Complex64) -> Complex64 {
    complex_expm1_impl(z)
}

/// Complex `ln(1 + z)` for `Complex32`, accurate for tiny `z` and near `-1`.
///
/// Uses `ln_1p` near `|1 + z| = 1` so sub-ulp real parts survive, and the
/// direct `ln|1 + z|` branch when `|1 + z|` is far from 1 (including near
/// `-1`).
#[inline]
pub fn complex_log1p_f32(z: Complex32) -> Complex32 {
    complex_log1p_impl(z)
}

/// Complex `ln(1 + z)` for `Complex64`, accurate for tiny `z` and near `-1`.
///
/// Uses `ln_1p` near `|1 + z| = 1` so sub-ulp real parts survive, and the
/// direct `ln|1 + z|` branch when `|1 + z|` is far from 1 (including near
/// `-1`).
#[inline]
pub fn complex_log1p_f64(z: Complex64) -> Complex64 {
    complex_log1p_impl(z)
}

#[cfg(test)]
mod tests;
