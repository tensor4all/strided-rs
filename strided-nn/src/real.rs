//! Crate-private float abstraction (public only so the sealed `row::RowFloat` can name it) and fixed-order lane reductions shared by the row kernels.
//!
//! Every reduction uses eight independent accumulators combined in a fixed tree, so a
//! sum has one order regardless of the ISA level, the token, or the thread count.

use core::mem::MaybeUninit;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

// Supertrait methods are callable through `RowFloat`; only this crate can pass this token.
pub struct ConvertF64(());
pub(crate) const CONVERT_F64: ConvertF64 = ConvertF64(());

pub trait Real:
    Copy
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + PartialOrd
    + core::fmt::Debug
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const NEG_INFINITY: Self;
    /// The lowest finite value (`MIN`).
    const LOWEST: Self;
    /// The smallest positive normal value.
    const MIN_POSITIVE: Self;
    const NAN: Self;
    fn is_nan(self) -> bool;
    fn from_usize(n: usize) -> Self;
    fn to_f64(self, token: ConvertF64) -> f64;
    fn from_f64(v: f64, token: ConvertF64) -> Self;
    fn sqrt(self) -> Self;
    /// Vectorized `exp(src)` into `dst`, or `false` when the slice lengths differ.
    fn exp_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
    /// Vectorized logistic `sigmoid(src)` into `dst` (`elem-simd-math`), or `false` on a
    /// length mismatch.
    fn sigmoid_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
    /// Vectorized `silu(src) = src * sigmoid(src)` into `dst` (`elem-simd-math`), or `false`
    /// on a length mismatch.
    fn silu_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
    /// Vectorized natural `log(src)` into `dst` (`elem-simd-math`), or `false` on a length
    /// mismatch.
    fn log_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
}

macro_rules! real {
    ($t:ident, $from_f64:expr) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NEG_INFINITY: Self = $t::NEG_INFINITY;
            const LOWEST: Self = $t::MIN;
            const MIN_POSITIVE: Self = $t::MIN_POSITIVE;
            const NAN: Self = $t::NAN;
            #[inline(always)]
            fn is_nan(self) -> bool {
                $t::is_nan(self)
            }
            #[inline(always)]
            fn from_usize(n: usize) -> Self {
                n as $t
            }
            #[inline(always)]
            fn to_f64(self, _: ConvertF64) -> f64 {
                f64::from(self)
            }
            #[inline(always)]
            fn from_f64(v: f64, _: ConvertF64) -> Self {
                $from_f64(v)
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                $t::sqrt(self)
            }
            fn exp_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
                elem_simd_math::$t::exp(src, dst).is_ok()
            }
            fn sigmoid_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
                elem_simd_math::$t::sigmoid(src, dst).is_ok()
            }
            fn silu_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
                elem_simd_math::$t::silu(src, dst).is_ok()
            }
            fn log_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
                elem_simd_math::$t::log(src, dst).is_ok()
            }
        }
    };
}
real!(f32, |v: f64| v as f32);
real!(f64, |v: f64| v);

/// `sum_i f(i)` for `i in 0..n` over eight fixed lanes.
#[inline(always)]
pub(crate) fn lane_sum<T: Real>(n: usize, f: impl Fn(usize) -> T) -> T {
    let mut acc = [T::ZERO; 8];
    let body = n - n % 8;
    let mut i = 0;
    while i < body {
        for (k, a) in acc.iter_mut().enumerate() {
            *a += f(i + k);
        }
        i += 8;
    }
    for (k, a) in acc.iter_mut().enumerate().take(n - body) {
        *a += f(body + k);
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}
