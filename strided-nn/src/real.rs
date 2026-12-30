//! Crate-private float abstraction (public only so the sealed `row::RowFloat` can name it) and fixed-order lane reductions shared by the row kernels.
//!
//! Every reduction uses eight independent accumulators combined in a fixed tree, so a
//! sum has one order regardless of the ISA level, the token, or the thread count.

use core::mem::MaybeUninit;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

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
    /// The type the softmax forward and VJP accumulate their row sums in: `f64` for both
    /// element types.
    type Wide: Real;
    fn widen(self) -> Self::Wide;
    fn narrow(wide: Self::Wide) -> Self;
    /// `narrow` of every element, written over the front of the same buffer.
    fn narrow_in_place(wide: &mut [Self::Wide]) -> &mut [Self];
    fn is_nan(self) -> bool;
    fn from_usize(n: usize) -> Self;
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
    ($t:ident, $narrow_in_place:expr) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NEG_INFINITY: Self = $t::NEG_INFINITY;
            const LOWEST: Self = $t::MIN;
            const MIN_POSITIVE: Self = $t::MIN_POSITIVE;
            const NAN: Self = $t::NAN;
            type Wide = f64;
            #[inline(always)]
            fn widen(self) -> f64 {
                f64::from(self)
            }
            #[inline(always)]
            fn narrow(wide: f64) -> Self {
                wide as $t
            }
            #[inline(always)]
            fn narrow_in_place(wide: &mut [f64]) -> &mut [Self] {
                $narrow_in_place(wide)
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                $t::is_nan(self)
            }
            #[inline(always)]
            fn from_usize(n: usize) -> Self {
                n as $t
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
real!(f32, narrow_in_place_f32);
real!(f64, |wide| wide);

#[inline(always)]
fn narrow_in_place_f32(wide: &mut [f64]) -> &mut [f32] {
    let len = wide.len();
    let src = wide.as_mut_ptr();
    let dst = src.cast::<f32>();
    for k in 0..len {
        // SAFETY: `k < len`. Writing `f32` element `k` touches only `f64` element `k / 2 <= k`,
        // which has been read already; both pointers come from the same `&mut` borrow.
        unsafe { dst.add(k).write(src.add(k).read() as f32) };
    }
    // SAFETY: the first `len` `f32`s of the buffer were just written, and `f64` alignment
    // satisfies `f32` alignment.
    unsafe { core::slice::from_raw_parts_mut(dst, len) }
}

/// Sum of eight fixed lane accumulators, combined in a fixed tree.
#[inline(always)]
fn reduce_lanes<T: Real>(acc: [T; 8]) -> T {
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// Slots of `T` that hold `len` values of `T::Wide` wherever the region starts: the values
/// themselves plus the padding up to the wider alignment.
#[inline(always)]
pub(crate) fn wide_len<T: Real>(len: usize) -> usize {
    let ratio = core::mem::size_of::<T::Wide>() / core::mem::size_of::<T>();
    len * ratio + (ratio - 1)
}

/// `len` `T::Wide` values at the widest-aligned start of `region` (`wide_len::<T>(len)` slots).
///
/// # Safety
/// `region.len()` must be `wide_len::<T>(len)`, and the caller must initialize the returned
/// values before reading them (they overlap the `T` slots of `region`).
#[inline(always)]
pub(crate) unsafe fn wide_slots<T: Real>(region: &mut [T], len: usize) -> &mut [T::Wide] {
    debug_assert_eq!(region.len(), wide_len::<T>(len));
    let align = core::mem::align_of::<T::Wide>();
    let skip = (region.as_ptr() as usize).wrapping_neg() % align / core::mem::size_of::<T>();
    let region = &mut region[skip..];
    assert!(core::mem::size_of_val(region) >= len * core::mem::size_of::<T::Wide>());
    // SAFETY: the start is aligned for `T::Wide`, the length was just checked, and the borrow
    // of `region` is carried over.
    unsafe { core::slice::from_raw_parts_mut(region.as_mut_ptr().cast::<T::Wide>(), len) }
}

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
    reduce_lanes(acc)
}

/// Three sums `sum_i f(i).0`, `.1`, `.2` for `i in 0..n`, accumulated together over eight
/// fixed lanes each (same lane order as three separate [`lane_sum`] calls).
#[inline(always)]
pub(crate) fn lane_sum3<T: Real>(n: usize, f: impl Fn(usize) -> (T, T, T)) -> (T, T, T) {
    let (mut a, mut b, mut c) = ([T::ZERO; 8], [T::ZERO; 8], [T::ZERO; 8]);
    let body = n - n % 8;
    let mut i = 0;
    while i < body {
        for k in 0..8 {
            let (x, y, z) = f(i + k);
            a[k] += x;
            b[k] += y;
            c[k] += z;
        }
        i += 8;
    }
    for k in 0..(n - body) {
        let (x, y, z) = f(body + k);
        a[k] += x;
        b[k] += y;
        c[k] += z;
    }
    (reduce_lanes(a), reduce_lanes(b), reduce_lanes(c))
}
