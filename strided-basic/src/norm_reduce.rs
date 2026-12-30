//! Thread-count-independent norm reductions over strided views.
//!
//! This module provides the Euclidean norm, the squared Euclidean norm and the
//! absolute sum as reductions over any subset of axes. They use fixed
//! accumulator kernels instead of a caller closure so a contiguous run can use
//! the runtime SIMD dispatch, and they partition a full reduction at fixed
//! boundaries so the result is bit-identical for every thread count.
//!
//! `f32` and `Complex32` accumulate in `f64` and convert the final result back
//! to `f32`; `f64` and `Complex64` accumulate in `f64`. The Euclidean norm uses
//! a scaled three-bucket accumulator so large and tiny finite values neither
//! overflow nor underflow their intermediate squares.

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
const LANES: usize = 8;

/// Fixed element budget of one leaf of the deterministic full-reduction tree.
const FULL_REDUCE_LEAF: usize = 4096;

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
    fn identity() -> Self;
    fn push(&mut self, value: T);
    fn combine(self, rhs: Self) -> Self;
    fn finish(self) -> f64;
}

/// Blue's three-bucket scaled Euclidean norm accumulator.
#[derive(Clone, Copy)]
struct BlueAcc {
    sbig: f64,
    smed: f64,
    ssml: f64,
}

impl BlueAcc {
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
        if ax.is_nan() {
            self.smed += ax;
        } else if ax > Self::TBIG {
            let v = ax * Self::SBIG;
            self.sbig += v * v;
        } else if ax < Self::TSML {
            let v = ax * Self::SSML;
            self.ssml += v * v;
        } else {
            self.smed += ax * ax;
        }
    }
}

impl<T: ComplexFloat> NormAcc<T> for BlueAcc {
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
        if is_complex::<T>() {
            self.push_real(to_f64(value.im()));
        }
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self {
            sbig: self.sbig + rhs.sbig,
            smed: self.smed + rhs.smed,
            ssml: self.ssml + rhs.ssml,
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
struct SquaredAcc(f64);

impl<T: ComplexFloat> NormAcc<T> for SquaredAcc {
    #[inline(always)]
    fn identity() -> Self {
        Self(0.0)
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        let re = to_f64(value.re());
        let mut sum = re * re;
        if is_complex::<T>() {
            let im = to_f64(value.im());
            sum += im * im;
        }
        self.0 += sum;
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn finish(self) -> f64 {
        self.0
    }
}

/// Sum of absolute values (magnitudes for complex values) accumulated in `f64`.
#[derive(Clone, Copy)]
struct AbsAcc(f64);

impl<T: ComplexFloat> NormAcc<T> for AbsAcc {
    #[inline(always)]
    fn identity() -> Self {
        Self(0.0)
    }

    #[inline(always)]
    fn push(&mut self, value: T) {
        let re = to_f64(value.re());
        let magnitude = if is_complex::<T>() {
            re.hypot(to_f64(value.im()))
        } else {
            re.abs()
        };
        self.0 += magnitude;
    }

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    #[inline(always)]
    fn finish(self) -> f64 {
        self.0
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

/// Folds one contiguous slice with independent lane accumulators.
#[inline(always)]
fn fold_slice<A, T, Op>(slice: &[T]) -> A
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
        return acc;
    }
    let mut lanes = [A::identity(); LANES];
    let (chunks, remainder) = slice.as_chunks::<LANES>();
    for chunk in chunks {
        for (lane, &value) in lanes.iter_mut().zip(chunk) {
            lane.push(Op::apply(value));
        }
    }
    for (lane, &value) in lanes.iter_mut().zip(remainder) {
        lane.push(Op::apply(value));
    }
    let mut acc = lanes[0];
    for &lane in &lanes[1..] {
        acc = A::combine(acc, lane);
    }
    acc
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
        let local = crate::simd::dispatch_if_large(len, || fold_slice::<A, T, Op>(slice));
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
        let mut acc = A::identity();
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
                push_run::<A, T, Op>(
                    unsafe { src.as_const().offset(offsets[0]) },
                    stride,
                    len,
                    &mut acc,
                );
                Ok(())
            },
        );
        return acc;
    }

    let Some(axis) = dims
        .iter()
        .enumerate()
        .filter(|&(_, &extent)| extent > 1)
        .max_by_key(|&(_, &extent)| extent)
        .map(|(axis, _)| axis)
    else {
        let mut acc = A::identity();
        let initial = [offset];
        let stride_refs: [&[isize]; 1] = [strides];
        let _ = for_each_inner_block_preordered(
            dims,
            blocks,
            &stride_refs,
            &initial,
            |offsets, len, inner| {
                let stride = inner.first().copied().unwrap_or(1);
                // SAFETY: as for the leaf above.
                push_run::<A, T, Op>(
                    unsafe { src.as_const().offset(offsets[0]) },
                    stride,
                    len,
                    &mut acc,
                );
                Ok(())
            },
        );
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

/// Folds the reduced axes of one output starting at `base_offset`.
fn fold_reduced_at<A, T, Op>(
    src: SendPtr<T>,
    base_offset: isize,
    red_dims: &[usize],
    red_blocks: &[usize],
    red_strides: &[InlineVec<isize>],
) -> A
where
    A: NormAcc<T>,
    T: ComplexFloat,
    Op: ElementOp<T>,
{
    let mut acc = A::identity();
    let initial = [base_offset];
    // INVARIANT: the callback is infallible; every source offset is within the
    // validated source view.
    let _ = for_each_inner_block_preordered(
        red_dims,
        red_blocks,
        red_strides,
        &initial,
        |offsets, len, inner| {
            let stride = inner.first().copied().unwrap_or(1);
            // SAFETY: the reduced-axis plan visits the validated source elements
            // belonging to this output.
            push_run::<A, T, Op>(
                unsafe { src.as_const().offset(offsets[0]) },
                stride,
                len,
                &mut acc,
            );
            Ok(())
        },
    );
    acc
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
        let acc = fold_reduced_at::<A, T, Op>(src, src_off, red_dims, red_blocks, red_strides);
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

    if kept_rank == 0 {
        // All axes are reduced: one output element.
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
    let exec = for_len_tree(exec, KernelClass::Reduce, work)
        .limit(NonZeroUsize::new(dest_total).unwrap_or(NonZeroUsize::MIN));
    let src_send = SendPtr(src.ptr() as *mut T);
    let dest_send = SendPtr(dest.as_mut_ptr());
    let red_strides_ref: &[InlineVec<isize>] = &ordered_strides;
    if !exec.is_serial() {
        parallel_for_each(0..dest_total, exec, &|range| {
            reduce_outputs_range::<A, T, Op>(
                src_send,
                dest_send,
                range,
                kept_slice,
                &fused_dims,
                &plan.block,
                red_strides_ref,
            );
        });
    } else {
        reduce_outputs_range::<A, T, Op>(
            src_send,
            dest_send,
            0..dest_total,
            kept_slice,
            &fused_dims,
            &plan.block,
            red_strides_ref,
        );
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
/// accumulate in `f64`; `f64` and `Complex64` use a scaled three-bucket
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
    reduce_into::<BlueAcc, T, Op>(dest, src, axes, exec)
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
/// # Errors
///
/// As [`norm_into`].
///
/// # Examples
///
/// ```
/// use strided_basic::{norm_squared_into, Exec, StridedArray};
/// let src = StridedArray::<f32>::from_parts(
///     vec![1.0, 2.0, 3.0, 4.0],
///     &[2, 2],
///     &[1, 2],
///     0,
/// )
/// .unwrap();
/// let mut dest = StridedArray::<f32>::col_major(&[2]);
/// norm_squared_into(&mut dest.view_mut(), &src.view(), &[0], Exec::serial()).unwrap();
/// assert_eq!(dest.data(), &[5.0, 25.0]);
/// ```
pub fn norm_squared_into<T, Op>(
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
    reduce_into::<SquaredAcc, T, Op>(dest, src, axes, exec)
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
    reduce_into::<AbsAcc, T, Op>(dest, src, axes, exec)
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

/// Squared Euclidean norm over `axes`, returning a new column-major array.
///
/// The output has the source shape with `axes` removed; a full reduction
/// returns a rank-0 array. See [`norm_squared_into`] for the numerical
/// contract.
///
/// # Errors
///
/// As [`norm_squared_into`], plus [`StridedError::OffsetOverflow`] when the
/// output layout cannot be represented.
///
/// # Examples
///
/// ```
/// use strided_basic::{norm_squared, Exec, StridedArray};
/// let src = StridedArray::<f64>::from_parts(vec![1.0, 2.0, 3.0], &[3], &[1], 0).unwrap();
/// let out = norm_squared(&src.view(), &[0], Exec::serial()).unwrap();
/// assert_eq!(out.data(), &[14.0]);
/// ```
pub fn norm_squared<T, Op>(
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
    norm_squared_into(&mut out.view_mut(), src, axes, exec)?;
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
