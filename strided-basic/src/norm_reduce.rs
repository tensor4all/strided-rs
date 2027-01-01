//! Thread-count-independent norm reductions over strided views.
//!
//! This module provides the Euclidean norm, the squared Euclidean norm and the
//! absolute sum as reductions over any subset of axes. They use fixed
//! accumulator kernels instead of a caller closure so a contiguous run can use
//! the runtime SIMD dispatch, and they partition a full reduction at fixed
//! boundaries so the result is bit-identical for every thread count.
//!
//! `f32` and `Complex32` accumulate in `f64` and convert the final result back
//! to `f32`; `f64` and `Complex64` accumulate in `f64`. The Euclidean norm for
//! `f32` / `Complex32` sums squares in `f64` and takes a square root at the end
//! (the whole `f32` range squares in `f64`); `f64` / `Complex64` use a scaled
//! three-bucket accumulator so large and tiny finite values neither overflow
//! nor underflow their intermediate squares.

use crate::cost::{for_len, for_len_tree, is_parallel, KernelClass};
use crate::inline::InlineVec;
use crate::kernel::{build_plan_fused, for_each_inner_block_preordered, total_len};
use crate::layout_check::is_injective_layout;
use crate::threading::{fork2, parallel_for_each, SendPtr};
use crate::{Exec, Result, StridedArray, StridedError, StridedView, StridedViewMut};
use core::num::NonZeroUsize;
use core::ops::Range;
use num_complex::ComplexFloat;
use num_traits::{Float, Zero};
use strided_view::ElementOp;

/// Independent accumulators of the contiguous leaf kernel.
const LANES: usize = 16;

/// Fixed element budget of one leaf of the deterministic full-reduction tree.
const FULL_REDUCE_LEAF: usize = 65536;

/// Outputs accumulated together by the outer-axis sweep of partial reductions.
const SWEEP_BLOCK: usize = 2048;

/// Reduction path selected for a partial reduction layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReductionPath {
    Sweep,
    ShortBlock,
    Outputs,
}

#[cfg(test)]
thread_local! {
    static LAST_PATH: core::cell::Cell<Option<ReductionPath>> =
        const { core::cell::Cell::new(None) };
}

#[inline]
fn record_path(path: ReductionPath) {
    #[cfg(test)]
    LAST_PATH.with(|slot| slot.set(Some(path)));
    #[cfg(not(test))]
    let _ = path;
}

/// Conversion of a real component to the `f64` accumulator.
#[inline(always)]
fn to_f64<R: Float>(value: R) -> f64 {
    value.to_f64().unwrap_or(f64::NAN)
}

/// Conversion of a finished `f64` accumulator to the output real type.
#[inline(always)]
fn from_f64<R: Float + Zero>(value: f64) -> R {
    num_traits::cast::<f64, R>(value).unwrap_or_else(R::zero)
}

/// Whether `T` is a complex scalar (`Complex32` / `Complex64`).
#[inline(always)]
fn is_complex<T: ComplexFloat>() -> bool {
    core::mem::size_of::<T>() != core::mem::size_of::<T::Real>()
}

/// Accumulator of one norm-like reduction.
trait NormAcc<T: ComplexFloat>: Copy + Send + Sync {
    /// Whether the short contiguous block path is used for this accumulator.
    const BLOCK_PATH: bool = true;

    fn identity() -> Self;
    fn push(&mut self, value: T);
    /// Adds `value` on the moderate-range fast path, setting `bad` when the
    /// value needs the scaled buckets.
    ///
    /// The accumulator must hold only fast-path contributions (it starts at
    /// `identity()`). Accumulators without a range branch ignore `bad`; for
    /// [`BlueAcc`], `bad` stays zero exactly when every component is in
    /// `[TSML, TBIG]` or zero. When `bad` is nonzero the caller must discard
    /// the fast accumulator and redo the same element order with `push`.
    #[inline(always)]
    fn push_fast(&mut self, value: T, bad: &mut u8) {
        let _ = bad;
        self.push(value);
    }
    /// Folds a contiguous slice of at least `2 * LANES` elements on the
    /// moderate-range fast path with independent lane accumulators.
    #[inline(always)]
    fn fold_slice_fast_lanes<Op: ElementOp<T>>(slice: &[T]) -> (Self, u8) {
        fold_slice_fast_lanes_generic::<Self, T, Op>(slice)
    }
    fn combine(self, rhs: Self) -> Self;
    fn finish(self) -> f64;
    /// Sweeps a block of adjacent outputs, updating each with its reduced
    /// elements in the fixed column order.
    ///
    /// Each accumulator implements this with its own concrete `add_value` so
    /// the hot loop does not dispatch through trait methods.
    ///
    /// # Safety
    /// `ptr.offset(k * stride + i)` must be readable for `k < len` and every
    /// `i < accs.len()`.
    unsafe fn sweep_run<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [Self],
    );
    /// Sweeps a block of adjacent outputs, initializing each accumulator from
    /// the reduced elements instead of adding to an existing identity.
    ///
    /// # Safety
    /// `ptr.offset(k * stride + i)` must be readable for `k < len` and every
    /// `i < accs.len()`.
    unsafe fn sweep_run_init<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [core::mem::MaybeUninit<Self>],
    );
    /// Folds a block of outputs whose reduced runs are contiguous and whose
    /// starts are `out_stride` elements apart, updating each output in the
    /// fixed element order.
    ///
    /// Every element of `accs` must hold `A::identity()` on entry.
    ///
    /// # Safety
    /// `ptr.offset(i * out_stride + k)` must be readable for every
    /// `i < accs.len()` and `k < len`.
    unsafe fn block_run<Op: ElementOp<T>>(
        ptr: *const T,
        out_stride: isize,
        len: usize,
        accs: &mut [Self],
    );
}

/// Shared body of [`NormAcc::sweep_run`].
macro_rules! sweep_run_body {
    ($ptr:expr, $stride:expr, $len:expr, $accs:expr) => {{
        let ptr = $ptr;
        let stride = $stride;
        let len = $len;
        let accs = $accs;
        let width = accs.len();
        let mut row = ptr;
        let mut k = 0usize;
        while k + 4 <= len {
            let r0 = row;
            let r1 = r0.wrapping_offset(stride);
            let r2 = r1.wrapping_offset(stride);
            let r3 = r2.wrapping_offset(stride);
            // SAFETY: the caller proves every row's `width` contiguous
            // elements are readable, and `k + 4 <= len` covers all four rows.
            let (v0, v1, v2, v3) = unsafe {
                (
                    core::slice::from_raw_parts(r0, width),
                    core::slice::from_raw_parts(r1, width),
                    core::slice::from_raw_parts(r2, width),
                    core::slice::from_raw_parts(r3, width),
                )
            };
            for (index, slot) in accs.iter_mut().enumerate() {
                let mut acc = *slot;
                acc.add_value(Op::apply(v0[index]));
                acc.add_value(Op::apply(v1[index]));
                acc.add_value(Op::apply(v2[index]));
                acc.add_value(Op::apply(v3[index]));
                *slot = acc;
            }
            k += 4;
            if k < len {
                row = r3.wrapping_offset(stride);
            }
        }
        while k < len {
            // SAFETY: the caller proves the `width` contiguous elements from
            // `row` are readable.
            let values = unsafe { core::slice::from_raw_parts(row, width) };
            for (slot, &value) in accs.iter_mut().zip(values) {
                slot.add_value(Op::apply(value));
            }
            k += 1;
            if k < len {
                row = row.wrapping_offset(stride);
            }
        }
    }};
}

/// Shared body of [`NormAcc::sweep_run_init`].
macro_rules! sweep_run_init_body {
    ($ptr:expr, $stride:expr, $len:expr, $accs:expr) => {{
        let ptr = $ptr;
        let stride = $stride;
        let len = $len;
        let accs = $accs;
        let width = accs.len();
        if len == 0 {
            for slot in accs.iter_mut() {
                slot.write(<Self as NormAcc<T>>::identity());
            }
        } else {
            let mut row = ptr;
            let mut k;
            if len >= 4 {
                let r0 = row;
                let r1 = r0.wrapping_offset(stride);
                let r2 = r1.wrapping_offset(stride);
                let r3 = r2.wrapping_offset(stride);
                // SAFETY: the caller proves every row's `width` contiguous
                // elements are readable, and `len >= 4` covers all four rows.
                let (v0, v1, v2, v3) = unsafe {
                    (
                        core::slice::from_raw_parts(r0, width),
                        core::slice::from_raw_parts(r1, width),
                        core::slice::from_raw_parts(r2, width),
                        core::slice::from_raw_parts(r3, width),
                    )
                };
                for (index, slot) in accs.iter_mut().enumerate() {
                    let mut acc = <Self as NormAcc<T>>::identity();
                    acc.add_value(Op::apply(v0[index]));
                    acc.add_value(Op::apply(v1[index]));
                    acc.add_value(Op::apply(v2[index]));
                    acc.add_value(Op::apply(v3[index]));
                    slot.write(acc);
                }
                k = 4;
                if k < len {
                    row = r3.wrapping_offset(stride);
                }
            } else {
                // SAFETY: the caller proves the `width` contiguous elements
                // from `row` are readable.
                let values = unsafe { core::slice::from_raw_parts(row, width) };
                for (slot, &value) in accs.iter_mut().zip(values) {
                    let mut acc = <Self as NormAcc<T>>::identity();
                    acc.add_value(Op::apply(value));
                    slot.write(acc);
                }
                k = 1;
                if k < len {
                    row = row.wrapping_offset(stride);
                }
            }
            while k + 4 <= len {
                let r0 = row;
                let r1 = r0.wrapping_offset(stride);
                let r2 = r1.wrapping_offset(stride);
                let r3 = r2.wrapping_offset(stride);
                // SAFETY: as for the first group above.
                let (v0, v1, v2, v3) = unsafe {
                    (
                        core::slice::from_raw_parts(r0, width),
                        core::slice::from_raw_parts(r1, width),
                        core::slice::from_raw_parts(r2, width),
                        core::slice::from_raw_parts(r3, width),
                    )
                };
                for (index, slot) in accs.iter_mut().enumerate() {
                    // SAFETY: every slot was initialized in the first group.
                    let mut acc = unsafe { slot.assume_init() };
                    acc.add_value(Op::apply(v0[index]));
                    acc.add_value(Op::apply(v1[index]));
                    acc.add_value(Op::apply(v2[index]));
                    acc.add_value(Op::apply(v3[index]));
                    slot.write(acc);
                }
                k += 4;
                if k < len {
                    row = r3.wrapping_offset(stride);
                }
            }
            while k < len {
                // SAFETY: as for the first group above.
                let values = unsafe { core::slice::from_raw_parts(row, width) };
                for (slot, &value) in accs.iter_mut().zip(values) {
                    // SAFETY: every slot was initialized in the first group.
                    let mut acc = unsafe { slot.assume_init() };
                    acc.add_value(Op::apply(value));
                    slot.write(acc);
                }
                k += 1;
                if k < len {
                    row = row.wrapping_offset(stride);
                }
            }
        }
    }};
}

/// Shared body of [`NormAcc::block_run`].
macro_rules! block_run_body {
    ($ptr:expr, $out_stride:expr, $len:expr, $accs:expr) => {{
        let ptr = $ptr;
        let out_stride = $out_stride;
        let len = $len;
        let accs = $accs;
        let width = accs.len();
        let mut index = 0usize;
        while index + 4 <= width {
            let mut a0 = accs[index];
            let mut a1 = accs[index + 1];
            let mut a2 = accs[index + 2];
            let mut a3 = accs[index + 3];
            let mut p0 = ptr.wrapping_offset(index as isize * out_stride);
            let mut p1 = p0.wrapping_offset(out_stride);
            let mut p2 = p1.wrapping_offset(out_stride);
            let mut p3 = p2.wrapping_offset(out_stride);
            for _ in 0..len {
                // SAFETY: the caller proves every output run is readable.
                unsafe {
                    a0.add_value(Op::apply(*p0));
                    a1.add_value(Op::apply(*p1));
                    a2.add_value(Op::apply(*p2));
                    a3.add_value(Op::apply(*p3));
                    p0 = p0.wrapping_offset(1);
                    p1 = p1.wrapping_offset(1);
                    p2 = p2.wrapping_offset(1);
                    p3 = p3.wrapping_offset(1);
                }
            }
            accs[index] = a0;
            accs[index + 1] = a1;
            accs[index + 2] = a2;
            accs[index + 3] = a3;
            index += 4;
        }
        while index < width {
            let mut acc = accs[index];
            let mut p = ptr.wrapping_offset(index as isize * out_stride);
            for _ in 0..len {
                // SAFETY: the caller proves every output run is readable.
                unsafe {
                    acc.add_value(Op::apply(*p));
                    p = p.wrapping_offset(1);
                }
            }
            accs[index] = acc;
            index += 1;
        }
    }};
}

/// Blue's three-bucket scaled Euclidean norm accumulator.
///
/// Adapted nearly line for line from tenferro's `BlueNormAcc`. The three-bucket
/// algorithm is J. L. Blue, "A Portable Fortran Program to Find the Euclidean
/// Norm of a Vector", ACM Transactions on Mathematical Software 4(1), 15-23
/// (1978).
#[derive(Clone, Copy)]
struct BlueAcc<const COMPLEX: bool> {
    sbig: f64,
    smed: f64,
    ssml: f64,
}

impl<const COMPLEX: bool> BlueAcc<COMPLEX> {
    const fn pow2(exp: i32) -> f64 {
        // INVARIANT: `exp` is one of the fixed IEEE-754 exponents below,
        // strictly within the normal biased exponent range [1, 2046].
        let bits = ((1023_i32 + exp) as u64) << 52;
        f64::from_bits(bits)
    }

    const TSML: f64 = Self::pow2(-511);
    const TBIG: f64 = Self::pow2(486);
    const SSML: f64 = Self::pow2(563);
    const SBIG: f64 = Self::pow2(-563);

    #[inline(always)]
    fn push_real(&mut self, x: f64) {
        let ax = x.abs();
        if ax > Self::TBIG {
            let v = ax * Self::SBIG;
            self.sbig += v * v;
        } else if ax < Self::TSML {
            let v = ax * Self::SSML;
            self.ssml += v * v;
        } else {
            // NaN falls through here and lands in `smed`, which `finish`
            // reports as NaN like any other bucket.
            self.smed += ax * ax;
        }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            sbig: self.sbig + rhs.sbig,
            smed: self.smed + rhs.smed,
            ssml: self.ssml + rhs.ssml,
        }
    }

    #[inline(always)]
    fn add_value<T: ComplexFloat>(&mut self, value: T) {
        let mut unit = Self::unit_real(to_f64(value.re()));
        if COMPLEX {
            let im = Self::unit_real(to_f64(value.im()));
            unit = Self {
                sbig: unit.sbig + im.sbig,
                smed: unit.smed + im.smed,
                ssml: unit.ssml + im.ssml,
            };
        }
        *self = self.add(unit);
    }

    #[inline(always)]
    fn unit_real(x: f64) -> Self {
        let ax = x.abs();
        if ax > Self::TBIG {
            let v = ax * Self::SBIG;
            Self {
                sbig: v * v,
                smed: 0.0,
                ssml: 0.0,
            }
        } else if ax < Self::TSML {
            let v = ax * Self::SSML;
            Self {
                sbig: 0.0,
                smed: 0.0,
                ssml: v * v,
            }
        } else {
            // NaN falls through here and lands in `smed`.
            Self {
                sbig: 0.0,
                smed: ax * ax,
                ssml: 0.0,
            }
        }
    }
    #[inline(always)]
    fn sweep_term<T: ComplexFloat>(value: T, bad: &mut u8) -> f64 {
        let re = to_f64(value.re());
        let ax = re.abs();
        *bad |= ((ax > Self::TBIG) | ((ax < Self::TSML) & (ax != 0.0))) as u8;
        let mut term = re * re;
        if COMPLEX {
            let im = to_f64(value.im());
            let ay = im.abs();
            *bad |= ((ay > Self::TBIG) | ((ay < Self::TSML) & (ay != 0.0))) as u8;
            term += im * im;
        }
        term
    }

    #[inline(always)]
    fn lane_term<T: ComplexFloat>(value: T) -> (f64, u64) {
        let re = to_f64(value.re());
        let ax = re.abs();
        let mut flag = ((ax > Self::TBIG) | ((ax < Self::TSML) & (ax != 0.0))) as u64;
        let mut term = re * re;
        if COMPLEX {
            let im = to_f64(value.im());
            let ay = im.abs();
            flag |= ((ay > Self::TBIG) | ((ay < Self::TSML) & (ay != 0.0))) as u64;
            term += im * im;
        }
        (term, flag)
    }
}

impl<const COMPLEX: bool, T: ComplexFloat> NormAcc<T> for BlueAcc<COMPLEX> {
    #[inline(always)]
    fn identity() -> Self {
        Self {
            sbig: 0.0,
            smed: 0.0,
            ssml: 0.0,
        }
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.push_real(to_f64(value.re()));
        if COMPLEX {
            self.push_real(to_f64(value.im()));
        }
    }

    #[inline(always)]
    fn push_fast(&mut self, value: T, bad: &mut u8) {
        self.smed += Self::sweep_term(value, bad);
    }

    #[inline(always)]
    fn fold_slice_fast_lanes<Op: ElementOp<T>>(slice: &[T]) -> (Self, u8) {
        // Flat lane sums let the compiler vectorize the moderate-range loop;
        // an array of three-bucket structs stayed scalar in the f64 body.
        let mut sums = [0.0f64; LANES];
        let mut flags = [0u64; LANES];
        let (chunks, remainder) = slice.as_chunks::<LANES>();
        for chunk in chunks {
            for lane in 0..LANES {
                let (term, flag) = Self::lane_term(Op::apply(chunk[lane]));
                flags[lane] |= flag;
                sums[lane] += term;
            }
        }
        for (lane, &value) in remainder.iter().enumerate() {
            let (term, flag) = Self::lane_term(Op::apply(value));
            flags[lane] |= flag;
            sums[lane] += term;
        }
        let mut total = sums[0];
        for &sum in &sums[1..] {
            total += sum;
        }
        let bad = flags.iter().fold(0u8, |bad, &flag| bad | (flag != 0) as u8);
        (
            Self {
                sbig: 0.0,
                smed: total,
                ssml: 0.0,
            },
            bad,
        )
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        self.add(rhs)
    }

    #[inline(always)]
    unsafe fn sweep_run<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        sweep_run_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn sweep_run_init<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [core::mem::MaybeUninit<Self>],
    ) {
        let width = accs.len();
        let mut bad = [0u8; SWEEP_BLOCK];
        for (index, slot) in accs.iter_mut().enumerate() {
            slot.write(Self {
                sbig: 0.0,
                smed: 0.0,
                ssml: 0.0,
            });
            bad[index] = 0;
        }
        let mut row = ptr;
        let mut k = 0usize;
        while k + 4 <= len {
            let r0 = row;
            let r1 = r0.wrapping_offset(stride);
            let r2 = r1.wrapping_offset(stride);
            let r3 = r2.wrapping_offset(stride);
            // SAFETY: the caller proves every row's `width` contiguous
            // elements are readable, and `k + 4 <= len` covers all four rows.
            let (v0, v1, v2, v3) = unsafe {
                (
                    core::slice::from_raw_parts(r0, width),
                    core::slice::from_raw_parts(r1, width),
                    core::slice::from_raw_parts(r2, width),
                    core::slice::from_raw_parts(r3, width),
                )
            };
            for index in 0..width {
                // SAFETY: every slot was initialized above.
                let acc = unsafe { accs[index].assume_init_mut() };
                let mut flag = bad[index];
                acc.smed += Self::sweep_term(Op::apply(v0[index]), &mut flag);
                acc.smed += Self::sweep_term(Op::apply(v1[index]), &mut flag);
                acc.smed += Self::sweep_term(Op::apply(v2[index]), &mut flag);
                acc.smed += Self::sweep_term(Op::apply(v3[index]), &mut flag);
                bad[index] = flag;
            }
            k += 4;
            if k < len {
                row = r3.wrapping_offset(stride);
            }
        }
        while k < len {
            // SAFETY: the caller proves the `width` contiguous elements from
            // `row` are readable.
            let values = unsafe { core::slice::from_raw_parts(row, width) };
            for (index, &value) in values.iter().enumerate() {
                // SAFETY: every slot was initialized above.
                let acc = unsafe { accs[index].assume_init_mut() };
                let mut flag = bad[index];
                acc.smed += Self::sweep_term(Op::apply(value), &mut flag);
                bad[index] = flag;
            }
            k += 1;
            if k < len {
                row = row.wrapping_offset(stride);
            }
        }
        if bad[..width].iter().any(|&flag| flag != 0) {
            // Redo the whole block with the scaled-bucket body so the outputs
            // stay vectorized across the leading kept axis; recomputing only
            // the flagged outputs one strided column at a time loses SIMD and
            // cache locality. The body overwrites every slot, so the fast-path
            // results need no reset.
            sweep_run_init_body!(ptr, stride, len, accs);
        }
    }

    #[inline(always)]
    unsafe fn block_run<Op: ElementOp<T>>(
        ptr: *const T,
        out_stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        let width = accs.len();
        let mut index = 0usize;
        while index + 4 <= width {
            let mut sums = [0.0f64; 4];
            let mut bad = [0u8; 4];
            let mut ptrs = [
                ptr.wrapping_offset(index as isize * out_stride),
                ptr.wrapping_offset((index + 1) as isize * out_stride),
                ptr.wrapping_offset((index + 2) as isize * out_stride),
                ptr.wrapping_offset((index + 3) as isize * out_stride),
            ];
            for _ in 0..len {
                for j in 0..4 {
                    // SAFETY: the caller proves every output run is readable.
                    let value = Op::apply(unsafe { *ptrs[j] });
                    let re = to_f64(value.re());
                    let ax = re.abs();
                    bad[j] |= ((ax > Self::TBIG) | ((ax < Self::TSML) & (ax != 0.0))) as u8;
                    let mut term = re * re;
                    if COMPLEX {
                        let im = to_f64(value.im());
                        let ay = im.abs();
                        bad[j] |= ((ay > Self::TBIG) | ((ay < Self::TSML) & (ay != 0.0))) as u8;
                        term += im * im;
                    }
                    sums[j] += term;
                    ptrs[j] = ptrs[j].wrapping_offset(1);
                }
            }
            for j in 0..4 {
                if bad[j] == 0 {
                    accs[index + j] = Self {
                        sbig: 0.0,
                        smed: sums[j],
                        ssml: 0.0,
                    };
                } else {
                    let mut acc = Self {
                        sbig: 0.0,
                        smed: 0.0,
                        ssml: 0.0,
                    };
                    let mut q = ptr.wrapping_offset((index + j) as isize * out_stride);
                    for _ in 0..len {
                        // SAFETY: as in the fast path above.
                        let value = Op::apply(unsafe { *q });
                        acc.add_value(value);
                        q = q.wrapping_offset(1);
                    }
                    accs[index + j] = acc;
                }
            }
            index += 4;
        }
        while index < width {
            let mut acc = Self {
                sbig: 0.0,
                smed: 0.0,
                ssml: 0.0,
            };
            let mut q = ptr.wrapping_offset(index as isize * out_stride);
            for _ in 0..len {
                // SAFETY: as in the fast path above.
                let value = Op::apply(unsafe { *q });
                acc.add_value(value);
                q = q.wrapping_offset(1);
            }
            accs[index] = acc;
            index += 1;
        }
    }

    fn finish(self) -> f64 {
        if self.sbig.is_nan() || self.smed.is_nan() || self.ssml.is_nan() {
            return f64::NAN;
        }
        if self.sbig > 0.0 {
            if self.sbig.is_infinite() {
                return f64::INFINITY;
            }
            let abig = self.sbig.sqrt();
            if self.smed > 0.0 {
                let amed = self.smed.sqrt() * Self::SBIG;
                let (ymax, ymin) = if abig >= amed {
                    (abig, amed)
                } else {
                    (amed, abig)
                };
                return (ymax * (1.0 + (ymin / ymax).powi(2)).sqrt()) / Self::SBIG;
            }
            return abig / Self::SBIG;
        }
        if self.smed > 0.0 {
            if self.smed.is_infinite() {
                return f64::INFINITY;
            }
            let ymed = self.smed.sqrt();
            if self.ssml > 0.0 {
                let ysml = self.ssml.sqrt() / Self::SSML;
                let (ymax, ymin) = if ymed >= ysml {
                    (ymed, ysml)
                } else {
                    (ysml, ymed)
                };
                return ymax * (1.0 + (ymin / ymax).powi(2)).sqrt();
            }
            return ymed;
        }
        if self.ssml > 0.0 {
            return self.ssml.sqrt() / Self::SSML;
        }
        0.0
    }
}

/// Sum of squared magnitudes accumulated in `f64`.
#[derive(Clone, Copy)]
struct SquaredAcc<const COMPLEX: bool>(f64);

impl<const COMPLEX: bool> SquaredAcc<COMPLEX> {
    #[inline(always)]
    fn add_value<T: ComplexFloat>(&mut self, value: T) {
        let re = to_f64(value.re());
        let mut term = re * re;
        if COMPLEX {
            let im = to_f64(value.im());
            term += im * im;
        }
        self.0 += term;
    }
}

impl<const COMPLEX: bool, T: ComplexFloat> NormAcc<T> for SquaredAcc<COMPLEX> {
    const BLOCK_PATH: bool = !COMPLEX || core::mem::size_of::<T::Real>() != 4;

    #[inline(always)]
    fn identity() -> Self {
        Self(0.0)
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.add_value(value);
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn finish(self) -> f64 {
        self.0
    }

    #[inline(always)]
    unsafe fn sweep_run<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        sweep_run_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn sweep_run_init<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [core::mem::MaybeUninit<Self>],
    ) {
        sweep_run_init_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn block_run<Op: ElementOp<T>>(
        ptr: *const T,
        out_stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        block_run_body!(ptr, out_stride, len, accs);
    }
}

/// Sum of squared magnitudes accumulated in `f64`, finished with a square root.
///
/// Used by `norm` for 32-bit real types (`f32` / `Complex32`), whose whole
/// range squares without overflow or underflow in `f64`.
#[derive(Clone, Copy)]
struct SqrtSquaredAcc<const COMPLEX: bool>(f64);

impl<const COMPLEX: bool> SqrtSquaredAcc<COMPLEX> {
    #[inline(always)]
    fn add_value<T: ComplexFloat>(&mut self, value: T) {
        let re = to_f64(value.re());
        let mut term = re * re;
        if COMPLEX {
            let im = to_f64(value.im());
            term += im * im;
        }
        self.0 += term;
    }
}

impl<const COMPLEX: bool, T: ComplexFloat> NormAcc<T> for SqrtSquaredAcc<COMPLEX> {
    const BLOCK_PATH: bool = !COMPLEX || core::mem::size_of::<T::Real>() != 4;

    #[inline(always)]
    fn identity() -> Self {
        Self(0.0)
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.add_value(value);
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn finish(self) -> f64 {
        self.0.sqrt()
    }

    #[inline(always)]
    unsafe fn sweep_run<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        sweep_run_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn sweep_run_init<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [core::mem::MaybeUninit<Self>],
    ) {
        sweep_run_init_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn block_run<Op: ElementOp<T>>(
        ptr: *const T,
        out_stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        block_run_body!(ptr, out_stride, len, accs);
    }
}

/// Sum of absolute values (magnitudes for complex values) accumulated in `f64`.
#[derive(Clone, Copy)]
struct AbsAcc<const COMPLEX: bool>(f64);

impl<const COMPLEX: bool> AbsAcc<COMPLEX> {
    #[inline(always)]
    fn add_value<T: ComplexFloat>(&mut self, value: T) {
        let re = to_f64(value.re());
        let magnitude = if COMPLEX {
            let im = to_f64(value.im());
            if core::mem::size_of::<T::Real>() == 4 {
                (re * re + im * im).sqrt()
            } else {
                re.hypot(im)
            }
        } else {
            re.abs()
        };
        self.0 += magnitude;
    }
}

impl<const COMPLEX: bool, T: ComplexFloat> NormAcc<T> for AbsAcc<COMPLEX> {
    #[inline(always)]
    fn identity() -> Self {
        Self(0.0)
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        self.add_value(value);
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn finish(self) -> f64 {
        self.0
    }

    #[inline(always)]
    unsafe fn sweep_run<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        sweep_run_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn sweep_run_init<Op: ElementOp<T>>(
        ptr: *const T,
        stride: isize,
        len: usize,
        accs: &mut [core::mem::MaybeUninit<Self>],
    ) {
        sweep_run_init_body!(ptr, stride, len, accs);
    }

    #[inline(always)]
    unsafe fn block_run<Op: ElementOp<T>>(
        ptr: *const T,
        out_stride: isize,
        len: usize,
        accs: &mut [Self],
    ) {
        block_run_body!(ptr, out_stride, len, accs);
    }
}

/// One kept (non-reduced) axis of the source and destination layouts.
#[derive(Clone, Copy, Default)]
struct KeptAxis {
    extent: usize,
    src_stride: isize,
    dest_stride: isize,
}

fn validate_axes(axes: &[usize], rank: usize) -> Result<()> {
    let mut inline = [false; strided_view::INLINE_RANK];
    let mut spill: Vec<bool> = Vec::new();
    let seen: &mut [bool] = if rank <= strided_view::INLINE_RANK {
        &mut inline[..rank]
    } else {
        spill.resize(rank, false);
        &mut spill
    };
    for &axis in axes {
        if axis >= rank {
            return Err(StridedError::InvalidAxis { axis, rank });
        }
        if seen[axis] {
            return Err(StridedError::InvalidAxis { axis, rank });
        }
        seen[axis] = true;
    }
    Ok(())
}

fn output_dims(src_dims: &[usize], axes: &[usize]) -> Result<InlineVec<usize>> {
    validate_axes(axes, src_dims.len())?;
    total_len(src_dims)?;
    let mut dims = InlineVec::new();
    for (axis, &dim) in src_dims.iter().enumerate() {
        if !axes.contains(&axis) {
            dims.push(dim);
        }
    }
    Ok(dims)
}

/// Combines the lanes of [`fold_slice`] left to right.
///
/// Not inlined on purpose: the lane array crosses the call by memory, which
/// keeps the lanes of the surrounding loop in vector registers instead of
/// making the loop extract and re-insert every lane on each chunk.
#[inline(never)]
fn combine_lanes<A, T>(lanes: [A; LANES]) -> A
where
    A: NormAcc<T>,
    T: ComplexFloat,
{
    let mut acc = lanes[0];
    for &lane in &lanes[1..] {
        acc = A::combine(acc, lane);
    }
    acc
}

/// Folds one contiguous slice with independent lane accumulators using the
/// scaled buckets.
#[inline(always)]
fn fold_slice<A, T, Op>(slice: &[T]) -> A
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    if slice.len() < 2 * LANES {
        // Below two lanes there is no lane parallelism to amortize the range
        // flag; the bucket path is both correct and slightly faster here.
        let mut acc = A::identity();
        for &value in slice {
            acc.push(Op::apply(value));
        }
        return acc;
    }
    let (head, rest) = slice.split_at(LANES);
    let mut lanes: [A; LANES] = core::array::from_fn(|lane| {
        let mut acc = A::identity();
        acc.push(Op::apply(head[lane]));
        acc
    });
    let (chunks, remainder) = rest.as_chunks::<LANES>();
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            lane.push(Op::apply(value));
        }
    }
    for (lane, &value) in lanes.iter_mut().zip(remainder) {
        lane.push(Op::apply(value));
    }
    combine_lanes(lanes)
}

/// Default fast lane fold for accumulators whose lanes are single accumulators.
///
/// The slice must hold at least `2 * LANES` elements.
#[inline(always)]
fn fold_slice_fast_lanes_generic<A, T, Op>(slice: &[T]) -> (A, u8)
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    let mut bad = 0u8;
    let (head, rest) = slice.split_at(LANES);
    let mut lanes: [A; LANES] = core::array::from_fn(|lane| {
        let mut acc = A::identity();
        acc.push_fast(Op::apply(head[lane]), &mut bad);
        acc
    });
    let (chunks, remainder) = rest.as_chunks::<LANES>();
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            lane.push_fast(Op::apply(value), &mut bad);
        }
    }
    for (lane, &value) in lanes.iter_mut().zip(remainder) {
        lane.push_fast(Op::apply(value), &mut bad);
    }
    (combine_lanes(lanes), bad)
}

/// Folds one contiguous slice with independent lane accumulators on the
/// moderate-range fast path.
#[inline(always)]
fn fold_slice_fast<A, T, Op>(slice: &[T]) -> (A, u8)
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    if slice.len() < 2 * LANES {
        let mut acc = A::identity();
        for &value in slice {
            acc.push(Op::apply(value));
        }
        return (acc, 0);
    }
    A::fold_slice_fast_lanes::<Op>(slice)
}

/// Dispatched contiguous leaf body for [`push_run`].
///
/// Using `pulp::WithSimd` with `#[inline(always)]` inlines [`fold_slice`] into
/// pulp's `V3`/`V4` target-feature functions on baseline builds, unlike a
/// closure passed to `simd::dispatch_if_large`.
#[cfg(feature = "simd")]
struct FoldSlice<'a, A, T, Op> {
    slice: &'a [T],
    _acc: core::marker::PhantomData<A>,
    _op: core::marker::PhantomData<Op>,
}

#[cfg(feature = "simd")]
impl<A, T, Op> pulp::WithSimd for FoldSlice<'_, A, T, Op>
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    type Output = A;

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        fold_slice::<A, T, Op>(self.slice)
    }
}

/// Runs [`fold_slice`] under runtime SIMD dispatch when the slice is large
/// enough to amortize the dispatch.
#[inline(always)]
fn dispatch_fold_slice<A, T, Op>(slice: &[T]) -> A
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    #[cfg(feature = "simd")]
    if slice.len() >= crate::simd::DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(FoldSlice {
            slice,
            _acc: core::marker::PhantomData::<A>,
            _op: core::marker::PhantomData::<Op>,
        });
    }
    fold_slice::<A, T, Op>(slice)
}

/// Dispatched moderate-range contiguous leaf body for [`push_run_fast`].
#[cfg(feature = "simd")]
struct FoldSliceFast<'a, A, T, Op> {
    slice: &'a [T],
    _acc: core::marker::PhantomData<A>,
    _op: core::marker::PhantomData<Op>,
}

#[cfg(feature = "simd")]
impl<A, T, Op> pulp::WithSimd for FoldSliceFast<'_, A, T, Op>
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    type Output = (A, u8);

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        fold_slice_fast::<A, T, Op>(self.slice)
    }
}

/// Runs [`fold_slice_fast`] under runtime SIMD dispatch when the slice is large
/// enough to amortize the dispatch.
#[inline(always)]
fn dispatch_fold_slice_fast<A, T, Op>(slice: &[T]) -> (A, u8)
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    #[cfg(feature = "simd")]
    if slice.len() >= crate::simd::DISPATCH_MIN_LEN {
        return pulp::Arch::new().dispatch(FoldSliceFast {
            slice,
            _acc: core::marker::PhantomData::<A>,
            _op: core::marker::PhantomData::<Op>,
        });
    }
    fold_slice_fast::<A, T, Op>(slice)
}

/// Folds `len` elements starting at `ptr` with step `stride` into `acc`.
///
/// # Safety
/// Every `ptr.offset(i * stride)` for `i < len` must be a readable element.
#[inline(always)]
fn push_run<A, T, Op>(ptr: *const T, stride: isize, len: usize, acc: &mut A)
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    if len == 0 {
        return;
    }
    if stride == 1 {
        // SAFETY: the caller proves `len` readable unit-stride elements.
        let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
        let local = dispatch_fold_slice::<A, T, Op>(slice);
        *acc = A::combine(*acc, local);
        return;
    }
    let mut cursor = ptr;
    for index in 0..len {
        // SAFETY: the caller proves every visited element is readable.
        acc.push(Op::apply(unsafe { *cursor }));
        if index + 1 < len {
            cursor = cursor.wrapping_offset(stride);
        }
    }
}

/// Folds `len` elements starting at `ptr` with step `stride` into `acc` on the
/// moderate-range fast path, setting `bad` when any element needs the scaled
/// buckets.
///
/// # Safety
/// Every `ptr.offset(i * stride)` for `i < len` must be a readable element.
#[inline(always)]
fn push_run_fast<A, T, Op>(ptr: *const T, stride: isize, len: usize, acc: &mut A, bad: &mut u8)
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    if len == 0 {
        return;
    }
    if stride == 1 {
        // SAFETY: the caller proves `len` readable unit-stride elements.
        let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
        let (local, local_bad) = dispatch_fold_slice_fast::<A, T, Op>(slice);
        *acc = A::combine(*acc, local);
        *bad |= local_bad;
        return;
    }
    let mut cursor = ptr;
    for index in 0..len {
        // SAFETY: the caller proves every visited element is readable.
        let value = Op::apply(unsafe { *cursor });
        acc.push_fast(value, bad);
        if index + 1 < len {
            cursor = cursor.wrapping_offset(stride);
        }
    }
}

/// Folds one reduced run into a block of adjacent outputs at once.
///
/// The leading kept axis has unit source stride, so for each reduced index the
/// block's source values are contiguous and each output receives the reduced
/// elements in the same fixed order.
///
/// # Safety
/// `ptr.offset(k * stride + i)` must be a readable element for `k < len` and
/// every `i < accs.len()`.
#[inline(always)]
unsafe fn push_sweep_run<A, T, Op>(ptr: *const T, stride: isize, len: usize, accs: &mut [A])
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    // SAFETY: forwarded from the caller.
    A::sweep_run::<Op>(ptr, stride, len, accs);
}

/// Initializes a block of adjacent outputs from a sweep of reduced runs.
///
/// # Safety
/// `ptr.offset(k * stride + i)` must be readable for `k < len` and every
/// `i < accs.len()`.
#[inline(always)]
unsafe fn push_sweep_run_init<A, T, Op>(
    ptr: *const T,
    stride: isize,
    len: usize,
    accs: &mut [core::mem::MaybeUninit<A>],
) where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    // SAFETY: forwarded from the caller.
    A::sweep_run_init::<Op>(ptr, stride, len, accs);
}

/// Dispatched sweep body for [`push_sweep_run`].
///
/// Using `pulp::WithSimd` with `#[inline(always)]` inlines the inner output
/// loop into pulp's `V3`/`V4` target-feature functions on baseline builds.
#[cfg(all(feature = "simd", not(target_feature = "avx512f")))]
struct SweepRun<'a, A, T, Op> {
    ptr: *const T,
    stride: isize,
    len: usize,
    accs: &'a mut [A],
    _op: core::marker::PhantomData<Op>,
}

#[cfg(all(feature = "simd", not(target_feature = "avx512f")))]
impl<A, T, Op> pulp::WithSimd for SweepRun<'_, A, T, Op>
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        // SAFETY: forwarded from `dispatch_sweep_run`'s caller.
        unsafe { push_sweep_run::<A, T, Op>(self.ptr, self.stride, self.len, self.accs) }
    }
}

/// Runs [`push_sweep_run`] under runtime SIMD dispatch when the block work is
/// large enough to amortize it.
///
/// # Safety
/// Same safety contract as [`push_sweep_run`].
#[inline(always)]
unsafe fn dispatch_sweep_run<A, T, Op>(ptr: *const T, stride: isize, len: usize, accs: &mut [A])
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    #[cfg(feature = "simd")]
    if len.saturating_mul(accs.len()) >= crate::simd::DISPATCH_MIN_LEN {
        // An AVX-512 build already carries the vector features, and calling
        // the body directly keeps its target-tuned auto-vectorization (pulp's
        // `#[target_feature]` wrapper loses it; measured on Zen 5: 42 us vs
        // 53 us for the 300x300 f64 sweep). An AVX2-only build (x86-64-v3)
        // must still dispatch at run time, or it stays on
        // AVX2 even on an AVX-512 machine; baseline builds dispatch too.
        #[cfg(target_feature = "avx512f")]
        {
            // SAFETY: forwarded caller contract.
            unsafe { push_sweep_run::<A, T, Op>(ptr, stride, len, accs) };
        }
        #[cfg(not(target_feature = "avx512f"))]
        {
            pulp::Arch::new().dispatch(SweepRun {
                ptr,
                stride,
                len,
                accs,
                _op: core::marker::PhantomData::<Op>,
            });
        }
        return;
    }
    // SAFETY: forwarded caller contract.
    unsafe { push_sweep_run::<A, T, Op>(ptr, stride, len, accs) };
}

/// Dispatched initializing sweep body for [`push_sweep_run_init`].
#[cfg(all(feature = "simd", not(target_feature = "avx512f")))]
struct SweepRunInit<'a, A, T, Op> {
    ptr: *const T,
    stride: isize,
    len: usize,
    accs: &'a mut [core::mem::MaybeUninit<A>],
    _op: core::marker::PhantomData<Op>,
}

#[cfg(all(feature = "simd", not(target_feature = "avx512f")))]
impl<A, T, Op> pulp::WithSimd for SweepRunInit<'_, A, T, Op>
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        // SAFETY: forwarded from `dispatch_sweep_run_init`'s caller.
        unsafe { push_sweep_run_init::<A, T, Op>(self.ptr, self.stride, self.len, self.accs) }
    }
}

/// Runs [`push_sweep_run_init`] under runtime SIMD dispatch when the block work
/// is large enough to amortize it.
///
/// # Safety
/// Same safety contract as [`push_sweep_run_init`].
#[inline(always)]
unsafe fn dispatch_sweep_run_init<A, T, Op>(
    ptr: *const T,
    stride: isize,
    len: usize,
    accs: &mut [core::mem::MaybeUninit<A>],
) where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    #[cfg(feature = "simd")]
    if len.saturating_mul(accs.len()) >= crate::simd::DISPATCH_MIN_LEN {
        #[cfg(target_feature = "avx512f")]
        {
            // SAFETY: forwarded caller contract.
            unsafe { push_sweep_run_init::<A, T, Op>(ptr, stride, len, accs) };
        }
        #[cfg(not(target_feature = "avx512f"))]
        {
            pulp::Arch::new().dispatch(SweepRunInit {
                ptr,
                stride,
                len,
                accs,
                _op: core::marker::PhantomData::<Op>,
            });
        }
        return;
    }
    // SAFETY: forwarded caller contract.
    unsafe { push_sweep_run_init::<A, T, Op>(ptr, stride, len, accs) };
}

/// Folds one full-reduction leaf over fused dims and strides.
///
/// With `FAST`, the leaf accumulates on the moderate-range fast path and
/// returns its range flag; the caller redoes the whole leaf with the scaled
/// buckets when the flag is set.
fn fold_leaf<A, T, Op, const FAST: bool>(
    src: SendPtr<T>,
    dims: &[usize],
    strides: &[isize],
    blocks: &[usize],
    offset: isize,
) -> (A, u8)
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    let mut acc = A::identity();
    let mut bad = 0u8;
    let initial = [offset];
    let stride_refs: [&[isize]; 1] = [strides];
    // INVARIANT: the callback is infallible, so the preordered walk's only
    // error source cannot occur; all offsets were validated by the view.
    let _ = for_each_inner_block_preordered(
        dims,
        blocks,
        &stride_refs,
        &initial,
        |offsets, len, inner| {
            let stride = inner.first().copied().unwrap_or(1);
            // SAFETY: the fused plan visits exactly the validated source
            // elements of this subregion.
            let ptr = unsafe { src.as_const().offset(offsets[0]) };
            if FAST {
                push_run_fast::<A, T, Op>(ptr, stride, len, &mut acc, &mut bad);
            } else {
                push_run::<A, T, Op>(ptr, stride, len, &mut acc);
            }
            Ok(())
        },
    );
    (acc, bad)
}

/// Deterministic full-reduction tree over fused dims and strides.
///
/// The tree shape depends only on the layout and [`FULL_REDUCE_LEAF`], never on
/// the budget, so a serial call and every thread count combine the same leaves
/// in the same order.
fn fold_tree<A, T, Op>(
    src: SendPtr<T>,
    dims: &[usize],
    strides: &[isize],
    blocks: &[usize],
    offset: isize,
    total: usize,
    mut exec: Exec<'_>,
) -> A
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    if total <= FULL_REDUCE_LEAF {
        let (acc, bad) = fold_leaf::<A, T, Op, true>(src, dims, strides, blocks, offset);
        if bad != 0 {
            return fold_leaf::<A, T, Op, false>(src, dims, strides, blocks, offset).0;
        }
        return acc;
    }

    let Some(axis) = dims
        .iter()
        .enumerate()
        .filter(|&(_, &extent)| extent > 1)
        .max_by_key(|&(_, &extent)| extent)
        .map(|(axis, _)| axis)
    else {
        let (acc, bad) = fold_leaf::<A, T, Op, true>(src, dims, strides, blocks, offset);
        if bad != 0 {
            return fold_leaf::<A, T, Op, false>(src, dims, strides, blocks, offset).0;
        }
        return acc;
    };

    let extent = dims[axis];
    let left_extent = extent / 2;
    let right_extent = extent - left_extent;
    let mut left_dims: InlineVec<usize> = dims.iter().copied().collect();
    left_dims[axis] = left_extent;
    let mut right_dims: InlineVec<usize> = dims.iter().copied().collect();
    right_dims[axis] = right_extent;
    let left_total = total / extent * left_extent;
    let right_total = total - left_total;
    // SAFETY: `left_extent < extent`, so the right origin is a reachable
    // coordinate of the validated layout.
    let right_offset = offset + left_extent as isize * strides[axis];

    let (left, right) = if is_parallel(KernelClass::Reduce, total, &exec) {
        fork2(
            exec,
            |child| {
                fold_tree::<A, T, Op>(src, &left_dims, strides, blocks, offset, left_total, child)
            },
            |child| {
                fold_tree::<A, T, Op>(
                    src,
                    &right_dims,
                    strides,
                    blocks,
                    right_offset,
                    right_total,
                    child,
                )
            },
        )
    } else {
        let left = fold_tree::<A, T, Op>(
            src,
            &left_dims,
            strides,
            blocks,
            offset,
            left_total,
            exec.reborrow(),
        );
        let right = fold_tree::<A, T, Op>(
            src,
            &right_dims,
            strides,
            blocks,
            right_offset,
            right_total,
            exec.reborrow(),
        );
        (left, right)
    };
    A::combine(left, right)
}

/// Walks the outputs in `range` with a per-output fold and writes their
/// destinations.
fn reduce_outputs_with<A, T, F>(
    dest: SendPtr<T::Real>,
    range: Range<usize>,
    kept: &[KeptAxis],
    mut fold: F,
) where
    A: NormAcc<T>,
    T: ComplexFloat,
    T::Real: Float + Zero,
    F: FnMut(isize, bool) -> (A, u8),
{
    let rank = kept.len();
    let mut coords_inline = [0usize; strided_view::INLINE_RANK];
    let mut coords_heap: Vec<usize> = Vec::new();
    let coords: &mut [usize] = if rank <= strided_view::INLINE_RANK {
        &mut coords_inline[..rank]
    } else {
        coords_heap.resize(rank, 0);
        &mut coords_heap[..]
    };
    let mut rest = range.start;
    let mut src_off = 0isize;
    let mut dest_off = 0isize;
    for (coord, axis) in coords.iter_mut().zip(kept) {
        *coord = rest % axis.extent;
        rest /= axis.extent;
        src_off += *coord as isize * axis.src_stride;
        dest_off += *coord as isize * axis.dest_stride;
    }

    let mut output = range.start;
    let dest_ptr = dest.as_ptr();
    while output < range.end {
        let (mut acc, bad) = fold(src_off, true);
        if bad != 0 {
            acc = fold(src_off, false).0;
        }
        // SAFETY: the destination is an injective view and `output` is one of
        // its validated logical outputs.
        unsafe {
            dest_ptr
                .offset(dest_off)
                .write(from_f64::<T::Real>(acc.finish()))
        };
        output += 1;
        if output >= range.end {
            break;
        }
        let mut axis = 0;
        loop {
            coords[axis] += 1;
            if coords[axis] < kept[axis].extent {
                src_off += kept[axis].src_stride;
                dest_off += kept[axis].dest_stride;
                break;
            }
            coords[axis] = 0;
            src_off -= (kept[axis].extent - 1) as isize * kept[axis].src_stride;
            dest_off -= (kept[axis].extent - 1) as isize * kept[axis].dest_stride;
            axis += 1;
        }
    }
}

/// Reduces the outputs in `range` into their destination offsets.
fn reduce_outputs_range<A, T, Op>(
    src: SendPtr<T>,
    dest: SendPtr<T::Real>,
    range: Range<usize>,
    kept: &[KeptAxis],
    red_dims: &[usize],
    red_blocks: &[usize],
    red_strides: &[InlineVec<isize>],
) where
    A: NormAcc<T>,
    T: ComplexFloat,
    T::Real: Float + Zero,
    Op: ElementOp<T>,
{
    if red_dims.is_empty() {
        reduce_outputs_with::<A, T, _>(dest, range, kept, |src_off, fast| {
            let mut acc = A::identity();
            let mut bad = 0u8;
            // SAFETY: a rank-0 reduced plan visits the single source element
            // of this output.
            let value = Op::apply(unsafe { *src.as_const().offset(src_off) });
            if fast {
                acc.push_fast(value, &mut bad);
            } else {
                acc.push(value);
            }
            (acc, bad)
        });
        return;
    }
    if red_dims.len() == 1 {
        let stride = red_strides
            .first()
            .and_then(|strides| strides.first().copied())
            .unwrap_or(1);
        let len = red_dims[0];
        if stride == 1 {
            reduce_outputs_with::<A, T, _>(dest, range, kept, |src_off, fast| {
                // SAFETY: the single fused reduced axis covers the validated
                // source elements belonging to this output.
                let slice =
                    unsafe { core::slice::from_raw_parts(src.as_const().offset(src_off), len) };
                if fast {
                    dispatch_fold_slice_fast::<A, T, Op>(slice)
                } else {
                    (dispatch_fold_slice::<A, T, Op>(slice), 0)
                }
            });
        } else {
            // Strided outputs runs have no lanes, so the range flag is pure
            // overhead; keep them on the scaled-bucket path.
            reduce_outputs_with::<A, T, _>(dest, range, kept, |src_off, _fast| {
                let mut acc = A::identity();
                // SAFETY: the single fused reduced axis covers the validated
                // source elements belonging to this output.
                let ptr = unsafe { src.as_const().offset(src_off) };
                push_run::<A, T, Op>(ptr, stride, len, &mut acc);
                (acc, 0)
            });
        }
        return;
    }
    reduce_outputs_with::<A, T, _>(dest, range, kept, |src_off, fast| {
        let mut acc = A::identity();
        let mut bad = 0u8;
        let initial = [src_off];
        // INVARIANT: the callback is infallible; every source offset is within
        // the validated source view.
        let _ = for_each_inner_block_preordered(
            red_dims,
            red_blocks,
            red_strides,
            &initial,
            |offsets, len, inner| {
                let stride = inner.first().copied().unwrap_or(1);
                // SAFETY: the reduced-axis plan visits the validated source
                // elements belonging to this output.
                let ptr = unsafe { src.as_const().offset(offsets[0]) };
                if fast && stride == 1 {
                    push_run_fast::<A, T, Op>(ptr, stride, len, &mut acc, &mut bad);
                } else {
                    // Strided outputs runs have no lanes; keep them on the
                    // scaled-bucket path.
                    push_run::<A, T, Op>(ptr, stride, len, &mut acc);
                }
                Ok(())
            },
        );
        (acc, bad)
    });
}

/// Reduces the outputs in `range` by sweeping a block of adjacent outputs
/// along the leading kept axis together.
///
/// Requires `kept[0].src_stride == 1` and `kept[0].dest_stride == 1`. Each
/// output still sees its reduced elements in the fixed plan order, so the
/// result is independent of how the output range is partitioned.
fn sweep_outputs_range<A, T, Op>(
    src: SendPtr<T>,
    dest: SendPtr<T::Real>,
    range: Range<usize>,
    kept: &[KeptAxis],
    red_dims: &[usize],
    red_blocks: &[usize],
    red_strides: &[InlineVec<isize>],
) where
    A: NormAcc<T>,
    T: ComplexFloat,
    T::Real: Float + Zero,
    Op: ElementOp<T>,
{
    let rank = kept.len();
    let mut coords_inline = [0usize; strided_view::INLINE_RANK];
    let mut coords_heap: Vec<usize> = Vec::new();
    let coords: &mut [usize] = if rank <= strided_view::INLINE_RANK {
        &mut coords_inline[..rank]
    } else {
        coords_heap.resize(rank, 0);
        &mut coords_heap[..]
    };
    let mut rest = range.start;
    let mut src_off = 0isize;
    let mut dest_off = 0isize;
    for (coord, axis) in coords.iter_mut().zip(kept) {
        *coord = rest % axis.extent;
        rest /= axis.extent;
        src_off += *coord as isize * axis.src_stride;
        dest_off += *coord as isize * axis.dest_stride;
    }

    let mut output = range.start;
    let dest_ptr = dest.as_ptr();
    while output < range.end {
        let len = (kept[0].extent - coords[0])
            .min(range.end - output)
            .min(SWEEP_BLOCK);
        let mut accs = [const { core::mem::MaybeUninit::<A>::uninit() }; SWEEP_BLOCK];
        if red_dims.is_empty() {
            // SAFETY: the rank-0 reduced plan visits the single source element
            // of each output in the block, contiguous along `kept[0]`.
            unsafe {
                dispatch_sweep_run_init::<A, T, Op>(
                    src.as_const().offset(src_off),
                    1,
                    1,
                    &mut accs[..len],
                );
            }
        } else if red_dims.len() == 1 {
            let stride = red_strides
                .first()
                .and_then(|strides| strides.first().copied())
                .unwrap_or(1);
            // SAFETY: the single fused reduced axis visits the validated source
            // elements of this output block, contiguous along `kept[0]`.
            unsafe {
                dispatch_sweep_run_init::<A, T, Op>(
                    src.as_const().offset(src_off),
                    stride,
                    red_dims[0],
                    &mut accs[..len],
                );
            }
        } else {
            for slot in &mut accs[..len] {
                slot.write(A::identity());
            }
            // SAFETY: the first `len` slots were just initialized and `A` is
            // `Copy` with no drop glue.
            let acc_slice: &mut [A] =
                unsafe { core::slice::from_raw_parts_mut(accs.as_mut_ptr().cast::<A>(), len) };
            let initial = [src_off];
            // INVARIANT: the callback is infallible; every source offset is
            // within the validated source view.
            let _ = for_each_inner_block_preordered(
                red_dims,
                red_blocks,
                red_strides,
                &initial,
                |offsets, run_len, inner| {
                    let stride = inner.first().copied().unwrap_or(1);
                    // SAFETY: the reduced-axis plan visits the validated
                    // elements of this output block, and `kept[0]` has unit
                    // source stride.
                    unsafe {
                        dispatch_sweep_run::<A, T, Op>(
                            src.as_const().offset(offsets[0]),
                            stride,
                            run_len,
                            acc_slice,
                        );
                    }
                    Ok(())
                },
            );
        }
        // SAFETY: every slot in the first `len` entries was initialized above
        // and `A` is `Copy` with no drop glue.
        let acc_slice: &[A] =
            unsafe { core::slice::from_raw_parts(accs.as_ptr().cast::<A>(), len) };
        for (index, acc) in acc_slice.iter().enumerate() {
            // SAFETY: the destination is injective, these are outputs in
            // `range`, and `kept[0]` has unit destination stride.
            unsafe {
                dest_ptr
                    .offset(dest_off + index as isize)
                    .write(from_f64::<T::Real>(acc.finish()));
            }
        }
        output += len;
        coords[0] += len;
        src_off += len as isize;
        dest_off += len as isize;
        if output >= range.end {
            break;
        }
        if coords[0] == kept[0].extent {
            src_off -= kept[0].extent as isize;
            dest_off -= kept[0].extent as isize;
            coords[0] = 0;
            let mut axis = 1;
            loop {
                coords[axis] += 1;
                if coords[axis] < kept[axis].extent {
                    src_off += kept[axis].src_stride;
                    dest_off += kept[axis].dest_stride;
                    break;
                }
                coords[axis] = 0;
                src_off -= (kept[axis].extent - 1) as isize * kept[axis].src_stride;
                dest_off -= (kept[axis].extent - 1) as isize * kept[axis].dest_stride;
                axis += 1;
            }
        }
    }
}

/// Reduces a block of adjacent outputs whose reduced runs are short,
/// contiguous, and laid out one after another in the source.
///
/// Requires `kept[0].dest_stride == 1`, `kept[0].src_stride == len` and a
/// single fused reduced axis of unit stride `len`. Each output still sees its
/// elements in increasing order, so the result is independent of how the
/// output range is partitioned.
fn block_outputs_range<A, T, Op>(
    src: SendPtr<T>,
    dest: SendPtr<T::Real>,
    range: Range<usize>,
    kept: &[KeptAxis],
    len: usize,
) where
    A: NormAcc<T>,
    T: ComplexFloat,
    T::Real: Float + Zero,
    Op: ElementOp<T>,
{
    let rank = kept.len();
    let mut coords_inline = [0usize; strided_view::INLINE_RANK];
    let mut coords_heap: Vec<usize> = Vec::new();
    let coords: &mut [usize] = if rank <= strided_view::INLINE_RANK {
        &mut coords_inline[..rank]
    } else {
        coords_heap.resize(rank, 0);
        &mut coords_heap[..]
    };
    let mut rest = range.start;
    let mut src_off = 0isize;
    let mut dest_off = 0isize;
    for (coord, axis) in coords.iter_mut().zip(kept) {
        *coord = rest % axis.extent;
        rest /= axis.extent;
        src_off += *coord as isize * axis.src_stride;
        dest_off += *coord as isize * axis.dest_stride;
    }

    let out_stride = kept[0].src_stride;
    let mut output = range.start;
    let dest_ptr = dest.as_ptr();
    while output < range.end {
        let width = (kept[0].extent - coords[0])
            .min(range.end - output)
            .min(SWEEP_BLOCK);
        let mut accs = [const { core::mem::MaybeUninit::<A>::uninit() }; SWEEP_BLOCK];
        for slot in &mut accs[..width] {
            slot.write(A::identity());
        }
        // SAFETY: the first `width` slots were just initialized and `A` is
        // `Copy` with no drop glue.
        let acc_slice: &mut [A] =
            unsafe { core::slice::from_raw_parts_mut(accs.as_mut_ptr().cast::<A>(), width) };
        // SAFETY: the single fused reduced axis covers the validated source
        // elements of this output block, and `kept[0].src_stride == len` makes
        // the block contiguous.
        unsafe {
            A::block_run::<Op>(src.as_const().offset(src_off), out_stride, len, acc_slice);
        }
        for (index, acc) in acc_slice.iter().enumerate() {
            // SAFETY: the destination is injective, these are outputs in
            // `range`, and `kept[0]` has unit destination stride.
            unsafe {
                dest_ptr
                    .offset(dest_off + index as isize)
                    .write(from_f64::<T::Real>(acc.finish()));
            }
        }
        output += width;
        coords[0] += width;
        src_off += width as isize * out_stride;
        dest_off += width as isize;
        if output >= range.end {
            break;
        }
        if coords[0] == kept[0].extent {
            src_off -= kept[0].extent as isize * out_stride;
            dest_off -= kept[0].extent as isize;
            coords[0] = 0;
            let mut axis = 1;
            loop {
                coords[axis] += 1;
                if coords[axis] < kept[axis].extent {
                    src_off += kept[axis].src_stride;
                    dest_off += kept[axis].dest_stride;
                    break;
                }
                coords[axis] = 0;
                src_off -= (kept[axis].extent - 1) as isize * kept[axis].src_stride;
                dest_off -= (kept[axis].extent - 1) as isize * kept[axis].dest_stride;
                axis += 1;
            }
        }
    }
}

/// Writes the identity into every destination element of the outputs in `range`.
fn fill_zero_range<R: Float + Zero>(dest: SendPtr<R>, range: Range<usize>, kept: &[KeptAxis]) {
    let rank = kept.len();
    let mut coords_inline = [0usize; strided_view::INLINE_RANK];
    let mut coords_heap: Vec<usize> = Vec::new();
    let coords: &mut [usize] = if rank <= strided_view::INLINE_RANK {
        &mut coords_inline[..rank]
    } else {
        coords_heap.resize(rank, 0);
        &mut coords_heap[..]
    };
    let mut rest = range.start;
    let mut dest_off = 0isize;
    for (coord, axis) in coords.iter_mut().zip(kept) {
        *coord = rest % axis.extent;
        rest /= axis.extent;
        dest_off += *coord as isize * axis.dest_stride;
    }
    let mut output = range.start;
    let dest_ptr = dest.as_ptr();
    while output < range.end {
        // SAFETY: the destination is an injective view and `output` is one of
        // its validated logical outputs.
        unsafe { dest_ptr.offset(dest_off).write(R::zero()) };
        output += 1;
        if output >= range.end {
            break;
        }
        let mut axis = 0;
        loop {
            coords[axis] += 1;
            if coords[axis] < kept[axis].extent {
                dest_off += kept[axis].dest_stride;
                break;
            }
            coords[axis] = 0;
            dest_off -= (kept[axis].extent - 1) as isize * kept[axis].dest_stride;
            axis += 1;
        }
    }
}

/// Chooses the partial-reduction path for the fused reduced axes and kept
/// leading axis.
fn select_path<A, T>(
    kept: &[KeptAxis],
    fused_dims: &[usize],
    red_lead_stride: isize,
) -> ReductionPath
where
    A: NormAcc<T>,
    T: ComplexFloat,
{
    let sweep = kept[0].src_stride == 1
        && kept[0].dest_stride == 1
        && kept[0].extent >= 2
        && !fused_dims.is_empty()
        && red_lead_stride != 1;
    let short_block = A::BLOCK_PATH
        && kept[0].dest_stride == 1
        && kept[0].extent >= 8
        && (kept[0].extent.is_multiple_of(4) || kept[0].extent >= 32)
        && fused_dims.len() == 1
        && red_lead_stride == 1
        && kept[0].src_stride == fused_dims[0] as isize
        && fused_dims[0] < 2 * LANES;
    if sweep {
        ReductionPath::Sweep
    } else if short_block {
        ReductionPath::ShortBlock
    } else {
        ReductionPath::Outputs
    }
}

/// Shared implementation of the three `_into` norm reductions.
fn reduce_into<A, T, Op>(
    dest: &mut StridedViewMut<T::Real>,
    src: &StridedView<T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> Result<()>
where
    A: NormAcc<T>,
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    let rank = src.ndim();
    validate_axes(axes, rank)?;
    let src_dims = src.dims();
    let src_strides = src.strides();
    total_len(src_dims)?;
    let dest_total = total_len(dest.dims())?;
    let kept_rank = rank - axes.len();
    if kept_rank == 0 {
        if dest_total != 1 {
            return Err(StridedError::ShapeMismatch(vec![dest_total], vec![1]));
        }
    } else {
        if dest.ndim() != kept_rank {
            return Err(StridedError::RankMismatch(dest.ndim(), kept_rank));
        }
        let mut d = 0usize;
        for (axis, &src_dim) in src_dims.iter().enumerate() {
            if axes.contains(&axis) {
                continue;
            }
            if src_dim != dest.dims()[d] {
                let expected: Vec<usize> = src_dims
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !axes.contains(i))
                    .map(|(_, &d)| d)
                    .collect();
                return Err(StridedError::ShapeMismatch(dest.dims().to_vec(), expected));
            }
            d += 1;
        }
        if !is_injective_layout(dest.dims(), dest.strides()) {
            return Err(StridedError::NonInjectiveOutputLayout);
        }
    }

    if rank == 0 {
        // The source is one element and every axis (there are none) is
        // reduced; the destination may have any rank with one element.
        let mut acc = A::identity();
        // SAFETY: a rank-0 view references exactly one readable element.
        acc.push(Op::apply(unsafe { *src.ptr() }));
        // SAFETY: validation proved the destination has exactly one reachable
        // element.
        unsafe { dest.as_mut_ptr().write(from_f64::<T::Real>(acc.finish())) };
        return Ok(());
    }

    if axes.is_empty() {
        return crate::map_into(
            dest,
            src,
            |value: T| {
                let mut acc = A::identity();
                acc.push(value);
                from_f64::<T::Real>(acc.finish())
            },
            exec,
        );
    }

    if dest_total == 0 {
        return Ok(());
    }

    let mut reduce_total = 1usize;
    for &axis in axes {
        reduce_total = reduce_total
            .checked_mul(src_dims[axis])
            .ok_or(StridedError::OffsetOverflow)?;
    }

    let mut kept: InlineVec<KeptAxis> = InlineVec::new();
    let mut d = 0usize;
    for (axis, (&extent, &src_stride)) in src_dims.iter().zip(src_strides).enumerate() {
        if axes.contains(&axis) {
            continue;
        }
        let dest_stride = if kept_rank == 0 { 0 } else { dest.strides()[d] };
        kept.push(KeptAxis {
            extent,
            src_stride,
            dest_stride,
        });
        d += 1;
    }

    if kept_rank == 0 || dest_total == 1 {
        // A full reduction, or a partial reduction whose kept axes all have
        // extent one (`dest_total == 1`): every kept extent is one, so folding
        // all source axes visits exactly the requested elements and keeps the
        // fixed split tree shared with the full-reduction case.
        if reduce_total == 0 {
            // SAFETY: validation proved the destination has exactly one
            // reachable element.
            unsafe { dest.as_mut_ptr().write(T::Real::zero()) };
            return Ok(());
        }
        let (fused_dims, ordered_strides, plan) =
            build_plan_fused(src_dims, &[src_strides], None, &[core::mem::size_of::<T>()]);
        let total = total_len(&fused_dims)?;
        let exec = for_len_tree(exec, KernelClass::Reduce, total);
        let src_send = SendPtr(src.ptr() as *mut T);
        let acc = fold_tree::<A, T, Op>(
            src_send,
            &fused_dims,
            &ordered_strides[0],
            &plan.block,
            0,
            total,
            exec,
        );
        // SAFETY: validation proved the destination has exactly one reachable
        // element and `as_mut_ptr` points at it.
        unsafe { dest.as_mut_ptr().write(from_f64::<T::Real>(acc.finish())) };
        return Ok(());
    }

    let kept_slice: &[KeptAxis] = &kept;
    if reduce_total == 0 {
        let dest_send = SendPtr(dest.as_mut_ptr());
        let exec = for_len(exec, KernelClass::Copy, dest_total);
        if !exec.is_serial() {
            parallel_for_each(0..dest_total, exec, &|range| {
                fill_zero_range(dest_send, range, kept_slice);
            });
        } else {
            fill_zero_range(dest_send, 0..dest_total, kept_slice);
        }
        return Ok(());
    }

    let mut red_dims: InlineVec<usize> = InlineVec::new();
    let mut red_strides: InlineVec<isize> = InlineVec::new();
    for &axis in axes {
        red_dims.push(src_dims[axis]);
        red_strides.push(src_strides[axis]);
    }
    let (fused_dims, ordered_strides, plan) = build_plan_fused(
        &red_dims,
        &[red_strides.as_slice()],
        None,
        &[core::mem::size_of::<T>()],
    );

    let work = dest_total.saturating_mul(reduce_total);
    let exec = for_len(exec, KernelClass::Reduce, work)
        .limit(NonZeroUsize::new(dest_total).unwrap_or(NonZeroUsize::MIN));
    let src_send = SendPtr(src.ptr() as *mut T);
    let dest_send = SendPtr(dest.as_mut_ptr());
    let red_strides_ref: &[InlineVec<isize>] = &ordered_strides;
    let red_lead_stride = ordered_strides
        .first()
        .and_then(|strides| strides.first().copied())
        .unwrap_or(1);
    let path = select_path::<A, T>(kept_slice, &fused_dims, red_lead_stride);
    record_path(path);
    if !exec.is_serial() {
        parallel_for_each(0..dest_total, exec, &|range| match path {
            ReductionPath::Sweep => sweep_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                range,
                kept_slice,
                &fused_dims,
                &plan.block,
                red_strides_ref,
            ),
            ReductionPath::ShortBlock => block_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                range,
                kept_slice,
                fused_dims[0],
            ),
            ReductionPath::Outputs => reduce_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                range,
                kept_slice,
                &fused_dims,
                &plan.block,
                red_strides_ref,
            ),
        });
    } else {
        match path {
            ReductionPath::Sweep => sweep_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                0..dest_total,
                kept_slice,
                &fused_dims,
                &plan.block,
                red_strides_ref,
            ),
            ReductionPath::ShortBlock => block_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                0..dest_total,
                kept_slice,
                fused_dims[0],
            ),
            ReductionPath::Outputs => reduce_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                0..dest_total,
                kept_slice,
                &fused_dims,
                &plan.block,
                red_strides_ref,
            ),
        }
    }
    Ok(())
}

/// Scaled Euclidean norm over `axes` into `dest`.
///
/// `dest` must have the source shape with `axes` removed, in source-axis
/// order, or hold exactly one element when every axis is reduced. Every
/// reachable destination element is overwritten; a reduced axis of extent zero
/// produces the identity `0`.
///
/// The result is bit-identical for every thread count. `f32` and `Complex32`
/// sum squares in `f64` and take a square root at the end (the whole `f32`
/// range squares in `f64`); `f64` and `Complex64` use a scaled three-bucket
/// accumulator that avoids intermediate overflow and underflow. A NaN input
/// yields NaN, an infinite input yields `+inf`, and true overflow yields
/// `+inf`.
///
/// # Errors
///
/// Returns [`StridedError::InvalidAxis`] when `axes` repeats an axis or names
/// one outside the source rank, [`StridedError::RankMismatch`] /
/// [`StridedError::ShapeMismatch`] when `dest` does not have the reduced
/// shape, [`StridedError::NonInjectiveOutputLayout`] when `dest` aliases
/// elements, and [`StridedError::OffsetOverflow`] for unrepresentable sizes.
///
/// # Examples
///
/// ```
/// use strided_basic::{norm_into, Exec, StridedArray};
/// let src = StridedArray::<f64>::from_parts(
///     vec![3.0, 4.0, 0.0, 0.0],
///     &[2, 2],
///     &[1, 2],
///     0,
/// )
/// .unwrap();
/// let mut dest = StridedArray::<f64>::col_major(&[2]);
/// norm_into(&mut dest.view_mut(), &src.view(), &[0], Exec::serial()).unwrap();
/// assert_eq!(dest.data(), &[5.0, 0.0]);
/// ```
pub fn norm_into<T, Op>(
    dest: &mut StridedViewMut<T::Real>,
    src: &StridedView<T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> Result<()>
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    if core::mem::size_of::<T::Real>() == 4 {
        if is_complex::<T>() {
            reduce_into::<SqrtSquaredAcc<true>, T, Op>(dest, src, axes, exec)
        } else {
            reduce_into::<SqrtSquaredAcc<false>, T, Op>(dest, src, axes, exec)
        }
    } else if is_complex::<T>() {
        reduce_into::<BlueAcc<true>, T, Op>(dest, src, axes, exec)
    } else {
        reduce_into::<BlueAcc<false>, T, Op>(dest, src, axes, exec)
    }
}

/// Squared Euclidean norm over `axes` into `dest`.
///
/// `dest` must have the source shape with `axes` removed, in source-axis
/// order, or hold exactly one element when every axis is reduced. Every
/// reachable destination element is overwritten; a reduced axis of extent zero
/// produces the identity `0`.
///
/// The result is bit-identical for every thread count. `f32` and `Complex32`
/// accumulate in `f64`; the final value is converted to the real output type.
/// Squares are not rescaled, so an intermediate sum may overflow to `inf` for
/// values whose square exceeds the accumulator range.
///
/// For a contiguous slice, [`squared_norm`](crate::squared_norm) computes the
/// same sum accumulating in the scalar type itself (`f32` / `Complex32` in
/// `f32`, `f64` / `Complex64` in `f64`). This strided form accumulates `f32`
/// and `Complex32` in `f64` and converts the final result to the output type,
/// so the two can differ in roundoff.
///
/// # Errors
///
/// As [`norm_into`].
///
/// # Examples
///
/// ```
/// use strided_basic::{squared_norm_into, Exec, StridedArray};
/// let src = StridedArray::<f32>::from_parts(
///     vec![1.0, 2.0, 3.0, 4.0],
///     &[2, 2],
///     &[1, 2],
///     0,
/// )
/// .unwrap();
/// let mut dest = StridedArray::<f32>::col_major(&[2]);
/// squared_norm_into(&mut dest.view_mut(), &src.view(), &[0], Exec::serial()).unwrap();
/// assert_eq!(dest.data(), &[5.0, 25.0]);
/// ```
pub fn squared_norm_into<T, Op>(
    dest: &mut StridedViewMut<T::Real>,
    src: &StridedView<T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> Result<()>
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    if is_complex::<T>() {
        reduce_into::<SquaredAcc<true>, T, Op>(dest, src, axes, exec)
    } else {
        reduce_into::<SquaredAcc<false>, T, Op>(dest, src, axes, exec)
    }
}

/// Sum of absolute values (magnitudes for complex values) over `axes` into `dest`.
///
/// `dest` must have the source shape with `axes` removed, in source-axis
/// order, or hold exactly one element when every axis is reduced. Every
/// reachable destination element is overwritten; a reduced axis of extent zero
/// produces the identity `0`.
///
/// The result is bit-identical for every thread count. `f32` and `Complex32`
/// accumulate in `f64`; complex magnitudes are evaluated in `f64`.
/// `Complex64` uses `hypot`, so a value with one infinite and one NaN
/// component contributes `+inf`; `Complex32` uses `sqrt(re^2 + im^2)`, which
/// gives NaN for that case. [`norm_into`] and [`squared_norm_into`] yield NaN
/// for both.
///
/// # Errors
///
/// As [`norm_into`].
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use strided_basic::{abs_sum_into, Exec, StridedArray};
/// let src = StridedArray::<Complex64>::from_parts(
///     vec![Complex64::new(3.0, -4.0), Complex64::new(-1.0, 0.0)],
///     &[2],
///     &[1],
///     0,
/// )
/// .unwrap();
/// let mut dest = StridedArray::<f64>::col_major(&[]);
/// abs_sum_into(&mut dest.view_mut(), &src.view(), &[0], Exec::serial()).unwrap();
/// assert_eq!(dest.data(), &[6.0]);
/// ```
pub fn abs_sum_into<T, Op>(
    dest: &mut StridedViewMut<T::Real>,
    src: &StridedView<T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> Result<()>
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    if is_complex::<T>() {
        reduce_into::<AbsAcc<true>, T, Op>(dest, src, axes, exec)
    } else {
        reduce_into::<AbsAcc<false>, T, Op>(dest, src, axes, exec)
    }
}

/// Scaled Euclidean norm over `axes`, returning a new column-major array.
///
/// The output has the source shape with `axes` removed; a full reduction
/// returns a rank-0 array. See [`norm_into`] for the numerical contract.
///
/// # Errors
///
/// As [`norm_into`], plus [`StridedError::OffsetOverflow`] when the output
/// layout cannot be represented.
///
/// # Examples
///
/// ```
/// use strided_basic::{norm, Exec, StridedArray};
/// let src = StridedArray::<f64>::from_parts(
///     vec![3.0, 4.0, 0.0, 0.0],
///     &[2, 2],
///     &[1, 2],
///     0,
/// )
/// .unwrap();
/// let out = norm(&src.view(), &[0, 1], Exec::serial()).unwrap();
/// assert_eq!(out.dims(), &[] as &[usize]);
/// assert_eq!(out.data(), &[5.0]);
/// ```
pub fn norm<T, Op>(
    src: &StridedView<T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> Result<StridedArray<T::Real>>
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    let dims = output_dims(src.dims(), axes)?;
    let mut out = StridedArray::<T::Real>::try_col_major(&dims)?;
    norm_into(&mut out.view_mut(), src, axes, exec)?;
    Ok(out)
}

/// Sum of absolute values (magnitudes for complex values) over `axes`,
/// returning a new column-major array.
///
/// The output has the source shape with `axes` removed; a full reduction
/// returns a rank-0 array. See [`abs_sum_into`] for the numerical contract.
///
/// # Errors
///
/// As [`abs_sum_into`], plus [`StridedError::OffsetOverflow`] when the output
/// layout cannot be represented.
///
/// # Examples
///
/// ```
/// use strided_basic::{abs_sum, Exec, StridedArray};
/// let src = StridedArray::<f64>::from_parts(vec![1.0, -2.0, 3.0], &[3], &[1], 0).unwrap();
/// let out = abs_sum(&src.view(), &[0], Exec::serial()).unwrap();
/// assert_eq!(out.data(), &[6.0]);
/// ```
pub fn abs_sum<T, Op>(
    src: &StridedView<T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> Result<StridedArray<T::Real>>
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    let dims = output_dims(src.dims(), axes)?;
    let mut out = StridedArray::<T::Real>::try_col_major(&dims)?;
    abs_sum_into(&mut out.view_mut(), src, axes, exec)?;
    Ok(out)
}

#[cfg(test)]
mod path_tests {
    use super::*;
    use num_complex::Complex32;

    fn span(dims: &[usize], strides: &[isize]) -> usize {
        dims.iter()
            .zip(strides)
            .map(|(&dim, &stride)| (dim - 1) * stride as usize)
            .sum::<usize>()
            + 1
    }

    fn take_path() -> ReductionPath {
        LAST_PATH
            .with(|slot| slot.replace(None))
            .expect("reduction path recorded")
    }

    fn kept_dims(dims: &[usize], axes: &[usize]) -> Vec<usize> {
        dims.iter()
            .enumerate()
            .filter(|(axis, _)| !axes.contains(axis))
            .map(|(_, &dim)| dim)
            .collect()
    }

    fn norm_path_f64(dims: &[usize], strides: &[isize], axes: &[usize]) -> ReductionPath {
        let data = vec![0.0f64; span(dims, strides)];
        let view = StridedView::<f64>::new(&data, dims, strides, 0)
            .unwrap_or_else(|e| panic!("view {dims:?} {strides:?}: {e:?}"));
        norm(&view, axes, Exec::serial())
            .unwrap_or_else(|e| panic!("norm {dims:?} {strides:?} {axes:?}: {e:?}"));
        take_path()
    }

    fn squared_path_f64(dims: &[usize], strides: &[isize], axes: &[usize]) -> ReductionPath {
        let data = vec![0.0f64; span(dims, strides)];
        let view = StridedView::<f64>::new(&data, dims, strides, 0)
            .unwrap_or_else(|e| panic!("view {dims:?} {strides:?}: {e:?}"));
        let mut dest = StridedArray::<f64>::col_major(&kept_dims(dims, axes));
        squared_norm_into(&mut dest.view_mut(), &view, axes, Exec::serial())
            .unwrap_or_else(|e| panic!("sq {dims:?} {strides:?} {axes:?}: {e:?}"));
        take_path()
    }

    fn abs_path_f64(dims: &[usize], strides: &[isize], axes: &[usize]) -> ReductionPath {
        let data = vec![0.0f64; span(dims, strides)];
        let view = StridedView::<f64>::new(&data, dims, strides, 0)
            .unwrap_or_else(|e| panic!("view {dims:?} {strides:?}: {e:?}"));
        abs_sum(&view, axes, Exec::serial())
            .unwrap_or_else(|e| panic!("abs {dims:?} {strides:?} {axes:?}: {e:?}"));
        take_path()
    }

    fn norm_path_c32(dims: &[usize], strides: &[isize], axes: &[usize]) -> ReductionPath {
        let data = vec![Complex32::new(0.0, 0.0); span(dims, strides)];
        let view = StridedView::<Complex32>::new(&data, dims, strides, 0)
            .unwrap_or_else(|e| panic!("view c32 {dims:?} {strides:?}: {e:?}"));
        norm(&view, axes, Exec::serial())
            .unwrap_or_else(|e| panic!("norm {dims:?} {strides:?} {axes:?}: {e:?}"));
        take_path()
    }

    fn squared_path_c32(dims: &[usize], strides: &[isize], axes: &[usize]) -> ReductionPath {
        let data = vec![Complex32::new(0.0, 0.0); span(dims, strides)];
        let view = StridedView::<Complex32>::new(&data, dims, strides, 0)
            .unwrap_or_else(|e| panic!("view c32 {dims:?} {strides:?}: {e:?}"));
        let mut dest = StridedArray::<f32>::col_major(&kept_dims(dims, axes));
        squared_norm_into(&mut dest.view_mut(), &view, axes, Exec::serial())
            .unwrap_or_else(|e| panic!("sq {dims:?} {strides:?} {axes:?}: {e:?}"));
        take_path()
    }

    fn abs_path_c32(dims: &[usize], strides: &[isize], axes: &[usize]) -> ReductionPath {
        let data = vec![Complex32::new(0.0, 0.0); span(dims, strides)];
        let view = StridedView::<Complex32>::new(&data, dims, strides, 0)
            .unwrap_or_else(|e| panic!("view c32 {dims:?} {strides:?}: {e:?}"));
        abs_sum(&view, axes, Exec::serial())
            .unwrap_or_else(|e| panic!("abs {dims:?} {strides:?} {axes:?}: {e:?}"));
        take_path()
    }

    fn assert_f64_paths(
        dims: &[usize],
        strides: &[isize],
        axes: &[usize],
        expected: ReductionPath,
    ) {
        assert_eq!(
            norm_path_f64(dims, strides, axes),
            expected,
            "norm {dims:?}"
        );
        assert_eq!(
            squared_path_f64(dims, strides, axes),
            expected,
            "squared_norm_into {dims:?}"
        );
        assert_eq!(
            abs_path_f64(dims, strides, axes),
            expected,
            "abs_sum {dims:?}"
        );
    }

    #[test]
    fn partial_reduction_paths_match_layouts() {
        use ReductionPath::{Outputs, ShortBlock, Sweep};

        // Column-major 16x4000 axis 0: contiguous 16-element reduced runs.
        assert_f64_paths(&[16, 4000], &[1, 16], &[0], ShortBlock);
        // Row-major 4000x16 axis 1 is the same physical layout.
        assert_f64_paths(&[4000, 16], &[16, 1], &[1], ShortBlock);
        // Other short contiguous run lengths that reach the block path.
        assert_f64_paths(&[8, 8000], &[1, 8], &[0], ShortBlock);
        assert_f64_paths(&[4, 16000], &[1, 4], &[0], ShortBlock);
        assert_f64_paths(&[31, 2064], &[1, 31], &[0], ShortBlock);

        // Width gate: below 32 the leading kept extent must be a multiple of 4.
        assert_f64_paths(&[16, 12], &[1, 16], &[0], ShortBlock);
        assert_f64_paths(&[16, 9], &[1, 16], &[0], Outputs);
        assert_f64_paths(&[16, 31], &[1, 16], &[0], Outputs);
        assert_f64_paths(&[16, 33], &[1, 16], &[0], ShortBlock);

        // Small leading kept extents stay off the block path.
        assert_f64_paths(&[16, 2, 2000], &[1, 16, 32], &[0], Outputs);
        assert_f64_paths(&[2, 2, 16000], &[1, 2, 4], &[0], Outputs);

        // The evo2 probe builds row-major arrays: 16x4000 axis 0 reduces the
        // outer length-16 axis with stride 4000 and takes the sweep path.
        assert_f64_paths(&[16, 4000], &[4000, 1], &[0], Sweep);
        assert_f64_paths(&[16, 8], &[8, 1], &[0], Sweep);

        // Complex32 excludes norm and squared_norm_into from the block path but
        // keeps abs_sum on it.
        assert_eq!(
            norm_path_c32(&[16, 4000], &[1, 16], &[0]),
            Outputs,
            "c32 norm"
        );
        assert_eq!(
            squared_path_c32(&[16, 4000], &[1, 16], &[0]),
            Outputs,
            "c32 squared_norm_into"
        );
        assert_eq!(
            abs_path_c32(&[16, 4000], &[1, 16], &[0]),
            ShortBlock,
            "c32 abs_sum"
        );
        // The sweep path is independent of the accumulator's block flag.
        assert_eq!(
            norm_path_c32(&[16, 4000], &[4000, 1], &[0]),
            Sweep,
            "c32 norm sweep"
        );
        assert_eq!(
            squared_path_c32(&[16, 4000], &[4000, 1], &[0]),
            Sweep,
            "c32 squared sweep"
        );
        assert_eq!(
            abs_path_c32(&[16, 4000], &[4000, 1], &[0]),
            Sweep,
            "c32 abs_sum sweep"
        );
    }
}
