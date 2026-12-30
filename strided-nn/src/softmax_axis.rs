//! Softmax over any axis of a contiguous column-major tensor, forward and VJP.
//!
//! The tensor is viewed as `[inner, axis_len, outer]` (column-major, so element
//! `(i, j, o)` sits at `i + inner * (j + axis_len * o)`) and the softmax runs over
//! the middle axis.
//!
//! * `inner == 1`: the softmax axis is the contiguous one. This is exactly
//!   [`softmax_axis0_f32`](crate::softmax_axis0_f32) over `outer` columns; the
//!   forward delegates to it, so its results are unchanged bit for bit.
//! * `inner > 1`: the axis is strided by `inner`. The kernel does **not** transpose
//!   and does **not** copy the tensor: it walks the axis one contiguous row of
//!   `inner` elements at a time and keeps a running max and a running sum per
//!   column in a block-sized scratch (the block is a run of columns whose
//!   `axis_len` rows fit a cache budget). Every pass is a vector operation
//!   across the contiguous columns, so the extra cost over the contiguous case
//!   is one more read of the block per pass, not a second full-size buffer.
//!
//! Numerics are those of the axis-0 kernel: subtract the exact axis maximum,
//! `exp` (the same `elem-simd-math` kernel), sum, divide. The forward sum is
//! accumulated in `f64` for `f32` and `f64` alike, then narrowed once to `T`.
//! `max`, `shift`, `exp` and the division are elementwise-identical to the
//! contiguous kernel; only the order of the summation can differ. The strided path
//! sums the axis in source order (`j = 0, 1, ...`), which is bit-identical to
//! `softmax_axis0_f64` (a source-order sum) and differs from the lane-order
//! `softmax_axis0_f32` sum by rounding only.
//!
//! # `+ epsilon` variant (routing)
//!
//! `softmax_plus_eps_axis_*` returns `softmax(x) + eps`, the routing form of #504 A4
//! (`fairchem_uma_mole_softmax_plus_epsilon_rows`): `eps` is added to every element **after**
//! the division, as the issue writes it; the result is **not** renormalised, so each axis sums
//! to `1 + axis_len * eps`. The softmax itself is the plain kernel above, bit for bit, on both
//! the contiguous and the strided path; the add is one extra elementwise pass over the output.
//!
//! **VJP:** the Jacobian of `softmax(x) + eps` equals that of `softmax(x)`, because `eps` is
//! a constant. There is therefore no `+ eps` VJP: call [`softmax_vjp_axis_f32`] with the
//! softmax output `y`, not with `y + eps`. A caller that kept only `y + eps` can recover `y`
//! by subtracting `eps`, which loses the bits of `y` below `ulp(eps)`; saving `y` avoids that.
//!
//! The VJP is the standard `dx = y * (dy - sum(y * dy))` over the same axis. It
//! consumes the forward output `y`; it does not change the forward numerics (the
//! stable formulation of #335 is a separate decision).

use core::mem::MaybeUninit;

use strided_basic::execution::{tree_width, KernelClass, SendPtr};
use strided_basic::Exec;

use crate::error::SoftmaxError;
use crate::par::{for_unit_ranges, span_mut};
use crate::real::{wide_len, wide_slots, Real};
use crate::softmax::{fan_out, scratch_len as axis0_scratch_len};

mod lanes;
use lanes::Lanes;

/// Shape `[inner, axis_len, outer]` of a column-major tensor whose middle axis is reduced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AxisShape {
    /// Elements before the axis (the axis stride); `1` when the axis is contiguous.
    pub inner: usize,
    /// Length of the softmax axis.
    pub axis_len: usize,
    /// Elements after the axis.
    pub outer: usize,
}

/// Cache budget in bytes of one block of columns (`axis_len` rows of the block width).
const BLOCK_BYTES: usize = 2097152;
/// Smallest block width in columns: one 64-byte line of `f32`.
const MIN_BLOCK: usize = 16;
/// Smallest contiguous-VJP task, in elements (see the contiguous branch of `vjp`).
const VJP_TASK_ELEMS: usize = 16384;
/// Fewest bytes of a row slice per task: narrower blocks cost more serial time than a
/// second thread buys back (strided-rs#537 sweep). A call with `inner * size` below twice
/// this stays one block, i.e. serial.
const PAR_BLOCK_BYTES: usize = 512;
/// `exp` dominates the passes, as in the contiguous kernel.
const CLASS: KernelClass = KernelClass::Transcendental;

/// Columns per block for a strided softmax.
pub(crate) fn block_width(inner: usize, axis_len: usize, size: usize) -> usize {
    let per_column = axis_len.saturating_mul(size).max(1);
    let by_cache = (BLOCK_BYTES / per_column) / MIN_BLOCK * MIN_BLOCK;
    by_cache.max(MIN_BLOCK).min(inner)
}

/// A zero-element tensor with a zero axis and every slice empty: `Ok` for every entry (the
/// contiguous entry is `softmax_axis0`, which accepts it), forward and VJP alike.
fn is_empty_tensor(axis_len: usize, lens: &[usize]) -> bool {
    axis_len == 0 && lens.iter().all(|&n| n == 0)
}

/// Shape check; returns the element count.
fn check_shape(
    inner: usize,
    axis_len: usize,
    outer: usize,
    size: usize,
) -> Result<usize, SoftmaxError> {
    if axis_len == 0 {
        return Err(SoftmaxError::EmptyAxis);
    }
    let overflow = SoftmaxError::SizeOverflow {
        axis_len,
        element_size: size,
    };
    inner
        .checked_mul(axis_len)
        .and_then(|n| n.checked_mul(outer))
        .filter(|n| n.checked_mul(size).is_some())
        .ok_or(overflow)
}

/// Columns per block when a thread `budget` is available: the cache block, narrowed so the
/// call has about `budget` blocks, but never below [`PAR_BLOCK_BYTES`] of a row (so a small
/// `inner` stays one block and one task). Depends on the shape and budget only.
pub(crate) fn block_for_budget(
    inner: usize,
    axis_len: usize,
    outer: usize,
    size: usize,
    budget: usize,
) -> usize {
    block_within(
        block_width(inner, axis_len, size),
        inner,
        outer,
        size,
        budget,
    )
}

/// [`block_for_budget`] starting from the cache block `cache`.
pub(crate) fn block_within(
    cache: usize,
    inner: usize,
    outer: usize,
    size: usize,
    budget: usize,
) -> usize {
    if budget <= 1 {
        return cache;
    }
    let per_slab = budget.div_ceil(outer.max(1));
    let even = inner
        .div_ceil(per_slab)
        .div_ceil(MIN_BLOCK)
        .saturating_mul(MIN_BLOCK);
    let floor = (PAR_BLOCK_BYTES / size.max(1)).max(MIN_BLOCK);
    cache.min(even.max(floor)).min(inner)
}

/// Units (`outer` slabs times column blocks) and block width of a strided call.
fn units(
    inner: usize,
    axis_len: usize,
    outer: usize,
    size: usize,
    budget: usize,
) -> (usize, usize) {
    let block = block_for_budget(inner, axis_len, outer, size, budget);
    (block, inner.div_ceil(block).saturating_mul(outer))
}

/// Elements of caller scratch [`softmax_axis_f32`]/[`softmax_axis_f64`] need when the
/// call's [`Exec`] has the given `budget`.
///
/// For `inner == 1` this is [`scratch_len`](crate::scratch_len) of the contiguous
/// kernel; otherwise a block-width row of `T` for the running max, a block-width row of
/// `T` for the shifted row, and a block-width row of `f64` for the running sum (for
/// `f32`, two `T` slots per column plus one for alignment) per task.
///
/// ```
/// use strided_nn::{softmax_axis_scratch_len, AxisShape};
/// let shape = |inner, axis_len, outer| AxisShape { inner, axis_len, outer };
/// // A contiguous axis needs the axis-0 scratch; a strided one two 16-column `f32` rows
/// // plus a 16-column `f64` row (33 slots) per task here.
/// assert!(softmax_axis_scratch_len::<f32>(shape(1, 64, 8), 1) > 0);
/// assert_eq!(softmax_axis_scratch_len::<f32>(shape(16, 4096, 1), 4), 2 * 16 + 33);
/// ```
pub fn softmax_axis_scratch_len<T>(shape: AxisShape, budget: usize) -> usize {
    strided_scratch_len::<T>(shape, budget, |block| {
        let ratio = core::mem::size_of::<f64>() / core::mem::size_of::<T>().max(1);
        2 * block + block * ratio + ratio.saturating_sub(1)
    })
}

/// Elements of caller scratch [`softmax_vjp_axis_f32`]/[`softmax_vjp_axis_f64`] need:
/// zero for `inner == 1`, otherwise one block-width row per task.
///
/// ```
/// use strided_nn::{softmax_vjp_axis_scratch_len, AxisShape};
/// let shape = |inner, axis_len, outer| AxisShape { inner, axis_len, outer };
/// assert_eq!(softmax_vjp_axis_scratch_len::<f64>(shape(1, 64, 8), 4), 0);
/// assert_eq!(softmax_vjp_axis_scratch_len::<f64>(shape(16, 4096, 1), 4), 16);
/// ```
pub fn softmax_vjp_axis_scratch_len<T>(shape: AxisShape, budget: usize) -> usize {
    if shape.inner == 1 {
        return 0;
    }
    strided_scratch_len::<T>(shape, budget, |block| block)
}

fn strided_scratch_len<T>(
    shape: AxisShape,
    budget: usize,
    per_task: impl Fn(usize) -> usize,
) -> usize {
    let AxisShape {
        inner,
        axis_len,
        outer,
    } = shape;
    let size = core::mem::size_of::<T>();
    if axis_len == 0 {
        return 0;
    }
    if inner == 1 {
        return axis0_scratch_len::<T>(axis_len, axis_len.saturating_mul(outer), budget);
    }
    if axis_len == 0 || inner == 0 || outer == 0 {
        return 0;
    }
    let (block, units) = units(inner, axis_len, outer, size, budget);
    per_task(block).saturating_mul(units.min(budget.max(1)))
}

/// Scratch slots of `T` one forward task needs for `block` columns: the running max, the
/// shifted row, and the widened running sum.
fn forward_per_task<T: Real>(block: usize) -> usize {
    2 * block + wide_len::<T>(block)
}

/// The initialized view of an output span that `exp_into` has filled.
///
/// # Safety
/// Every element of `chunk` must have been written.
unsafe fn initialized<T>(chunk: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` has the size and alignment of `T`; the caller guarantees every
    // element is initialized.
    unsafe { core::slice::from_raw_parts_mut(chunk.as_mut_ptr().cast::<T>(), chunk.len()) }
}

/// Task split of a strided call: `tasks` tasks of `per_task` consecutive units each.
struct Split {
    block: usize,
    blocks: usize,
    units: usize,
    per_task: usize,
    tasks: usize,
}

fn split(
    shape: AxisShape,
    size: usize,
    scratch_len: usize,
    per_task: impl Fn(usize) -> usize,
    width: usize,
    budget: usize,
) -> Result<Split, SoftmaxError> {
    let AxisShape {
        inner,
        axis_len,
        outer,
    } = shape;
    let (block, units) = units(inner, axis_len, outer, size, budget);
    let per = per_task(block);
    let capacity = scratch_len / per;
    if capacity == 0 {
        return Err(SoftmaxError::ScratchTooSmall {
            need: per,
            got: scratch_len,
        });
    }
    let cap = capacity.min(width).min(units).max(1);
    let per_task = units.div_ceil(cap);
    Ok(Split {
        block,
        blocks: inner.div_ceil(block),
        units,
        per_task,
        tasks: units.div_ceil(per_task),
    })
}

fn forward<T: Lanes>(
    shape_in: AxisShape,
    input: &[T],
    output: &mut [MaybeUninit<T>],
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let AxisShape {
        inner,
        axis_len,
        outer,
    } = shape_in;
    let size = core::mem::size_of::<T>();
    if is_empty_tensor(axis_len, &[input.len(), output.len()]) {
        return Ok(());
    }
    let len = check_shape(inner, axis_len, outer, size)?;
    if input.len() != len {
        return Err(SoftmaxError::ShapeMismatch {
            expected: len,
            got: input.len(),
        });
    }
    if output.len() != len {
        return Err(SoftmaxError::LengthMismatch {
            input: len,
            output: output.len(),
        });
    }
    if len == 0 {
        return Ok(());
    }
    if inner == 1 {
        return T::softmax_axis0(axis_len, input, output, scratch, exec);
    }
    let width = tree_width(&exec, CLASS, len);
    let plan = split(
        shape_in,
        size,
        scratch.len(),
        |block| forward_per_task::<T>(block),
        width.get(),
        exec.budget().get(),
    )?;
    let exec = exec.limit(width);
    let out_ptr = SendPtr(output.as_mut_ptr());
    let scratch_ptr = SendPtr(scratch.as_mut_ptr());
    let per = forward_per_task::<T>(plan.block);
    let body = |task: usize| {
        // SAFETY: `split` kept `tasks <= scratch.len() / per`, and `task < tasks`, so
        // `task * per .. (task + 1) * per` lies inside `scratch`; tasks get disjoint
        // regions, and `scratch` is borrowed `&mut` for the call.
        let region = unsafe { span_mut(scratch_ptr, task * per, per) };
        let (max, rest) = region.split_at_mut(plan.block);
        let (sum_slots, temp) = rest.split_at_mut(wide_len::<T>(plan.block));
        let first = task * plan.per_task;
        for unit in first..(first + plan.per_task).min(plan.units) {
            let (slab, block_index) = (unit / plan.blocks, unit % plan.blocks);
            let col = block_index * plan.block;
            let w = plan.block.min(inner - col);
            let base = slab * inner * axis_len + col;
            let (max, temp) = (&mut max[..w], &mut temp[..w]);
            // SAFETY: `sum_slots` has `wide_len::<T>(plan.block)` slots, and `scratch` is
            // borrowed `&mut` for the call; the wide values are initialized below.
            let sum = unsafe { wide_slots::<T>(sum_slots, plan.block) };
            let sum = &mut sum[..w];
            max.fill(T::NEG_INFINITY);
            for j in 0..axis_len {
                let at = base + j * inner;
                T::max_into(max, &input[at..at + w]);
            }
            T::clamp_max(max);
            sum.fill(<T::Wide>::ZERO);
            for j in 0..axis_len {
                let at = base + j * inner;
                T::shift_into(&input[at..at + w], max, temp);
                // SAFETY: `at + w <= base + (axis_len - 1) * inner + w <= len`, since the block
                // lies inside slab `slab` and column range `col..col + w <= inner`. Distinct
                // `(slab, block_index, j)` triples address disjoint spans, each unit is handled
                // by exactly one task (`fan_out` hands each task index out once), and `output`
                // is borrowed `&mut` for the call; this span is the only live reference to it.
                let row = unsafe { span_mut(out_ptr, at, w) };
                T::exp_into_slots(temp, row);
                // SAFETY: `exp_into_slots` wrote every element of `row`.
                let row = unsafe { initialized(row) };
                T::add_wide_into(sum, row);
            }
            let sum = T::narrow_in_place(sum);
            T::clamp_sum(sum);
            for j in 0..axis_len {
                let at = base + j * inner;
                // SAFETY: as above; every slot was initialized by the exp pass of this unit.
                let row = unsafe { initialized(span_mut(out_ptr, at, w)) };
                T::div_into(row, sum);
            }
        }
    };
    fan_out(plan.tasks, exec, body);
    Ok(())
}

fn vjp<T: Lanes>(
    shape_in: AxisShape,
    y: &[T],
    dy: &[T],
    dx: &mut [T],
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let AxisShape {
        inner,
        axis_len,
        outer,
    } = shape_in;
    let size = core::mem::size_of::<T>();
    if is_empty_tensor(axis_len, &[y.len(), dy.len(), dx.len()]) {
        return Ok(());
    }
    let len = check_shape(inner, axis_len, outer, size)?;
    for got in [y.len(), dy.len()] {
        if got != len {
            return Err(SoftmaxError::ShapeMismatch { expected: len, got });
        }
    }
    if dx.len() != len {
        return Err(SoftmaxError::LengthMismatch {
            input: len,
            output: dx.len(),
        });
    }
    if len == 0 {
        return Ok(());
    }
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    if inner == 1 {
        // At least `VJP_TASK_ELEMS` elements per task: below that, dispatch costs more than the
        // rows (measured: 8 threads on 512 x 16 f32 was 4x slower than serial without the floor).
        let max_tasks = (len / VJP_TASK_ELEMS).max(1);
        for_unit_ranges(outer, len, CLASS, exec, max_tasks, |r0, r1| {
            let (a, b) = (r0 * axis_len, r1 * axis_len);
            // SAFETY: `r0..r1` lies inside `0..outer`, so `a..b` lies inside `dx`; ranges of
            // distinct tasks are disjoint and `dx` is borrowed `&mut` for the call.
            let out = unsafe { span_mut(dx_ptr, a, b - a) };
            T::vjp_rows(&y[a..b], &dy[a..b], out, axis_len);
        });
        return Ok(());
    }
    let width = tree_width(&exec, KernelClass::Map, len);
    let plan = split(
        shape_in,
        size,
        scratch.len(),
        |block| block,
        width.get(),
        exec.budget().get(),
    )?;
    let exec = exec.limit(width);
    let scratch_ptr = SendPtr(scratch.as_mut_ptr());
    let body = |task: usize| {
        // SAFETY: as in `forward`, with one row per task.
        let dot = unsafe { span_mut(scratch_ptr, task * plan.block, plan.block) };
        let first = task * plan.per_task;
        for unit in first..(first + plan.per_task).min(plan.units) {
            let (slab, block_index) = (unit / plan.blocks, unit % plan.blocks);
            let col = block_index * plan.block;
            let w = plan.block.min(inner - col);
            let base = slab * inner * axis_len + col;
            let dot = &mut dot[..w];
            dot.fill(T::ZERO);
            for j in 0..axis_len {
                let at = base + j * inner;
                T::dot_into(dot, &y[at..at + w], &dy[at..at + w]);
            }
            for j in 0..axis_len {
                let at = base + j * inner;
                // SAFETY: as in `forward`: in-bounds, disjoint per `(unit, j)`, `dx` borrowed `&mut`.
                let out = unsafe { span_mut(dx_ptr, at, w) };
                T::apply_into(&y[at..at + w], &dy[at..at + w], dot, out);
            }
        }
    };
    fan_out(plan.tasks, exec, body);
    Ok(())
}

macro_rules! entries {
    ($t:ty, $fwd:ident, $vjp:ident) => {
        /// Softmax over the middle axis of a column-major `[inner, axis_len, outer]` slice.
        ///
        /// `inner == 1` is the contiguous-axis case and runs the axis-0 kernel unchanged;
        /// `inner > 1` walks the strided axis with no transpose and no copy (module docs).
        /// The scratch is sized by [`softmax_axis_scratch_len`].
        ///
        /// # Errors
        ///
        /// [`SoftmaxError`] when `axis_len` is zero, a slice does not hold
        /// `shape.inner * shape.axis_len * shape.outer` elements, or the scratch is too small.
        pub fn $fwd(
            shape: AxisShape,
            input: &[$t],
            output: &mut [MaybeUninit<$t>],
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), SoftmaxError> {
            forward(shape, input, output, scratch, exec)
        }

        /// Softmax VJP over the middle axis of `[inner, axis_len, outer]`:
        /// `dx = y * (dy - sum_axis(y * dy))`, from the forward output `y`.
        ///
        /// The scratch is sized by [`softmax_vjp_axis_scratch_len`].
        ///
        /// # Errors
        ///
        /// [`SoftmaxError`] on a zero axis, a slice of the wrong length, or too little scratch.
        pub fn $vjp(
            shape: AxisShape,
            y: &[$t],
            dy: &[$t],
            dx: &mut [$t],
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), SoftmaxError> {
            vjp(shape, y, dy, dx, scratch, exec)
        }
    };
}
fn forward_plus_eps<T: Lanes>(
    shape: AxisShape,
    eps: T,
    input: &[T],
    output: &mut [MaybeUninit<T>],
    scratch: &mut [T],
    mut exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    forward(shape, input, output, scratch, exec.reborrow())?;
    let len = output.len();
    if len == 0 {
        return Ok(());
    }
    let out_ptr = SendPtr(output.as_mut_ptr());
    // The add is elementwise, so any split is bit-identical; units are 16-element lines.
    let lines = len.div_ceil(MIN_BLOCK);
    for_unit_ranges(lines, len, KernelClass::Map, exec, usize::MAX, |l0, l1| {
        let (a, b) = (l0 * MIN_BLOCK, (l1 * MIN_BLOCK).min(len));
        // SAFETY: `a..b` lies inside `output`, ranges of distinct tasks are disjoint, `output`
        // is borrowed `&mut` for the call and `forward` initialised every element.
        let row = unsafe { initialized(span_mut(out_ptr, a, b - a)) };
        T::add_scalar(row, eps);
    });
    Ok(())
}

macro_rules! plus_eps {
    ($t:ty, $name:ident) => {
        /// `softmax(x) + eps` over the middle axis of a column-major `[inner, axis_len, outer]`
        /// slice: the softmax of the matching `softmax_axis_*` entry, then `eps` added to every
        /// element without renormalising (module docs, `+ epsilon` variant). The VJP is that of
        /// the plain softmax, evaluated at the softmax output.
        ///
        /// The scratch is sized by [`softmax_axis_scratch_len`].
        ///
        /// # Errors
        ///
        /// [`SoftmaxError`] as for the plain forward entry.
        pub fn $name(
            shape: AxisShape,
            eps: $t,
            input: &[$t],
            output: &mut [MaybeUninit<$t>],
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), SoftmaxError> {
            forward_plus_eps(shape, eps, input, output, scratch, exec)
        }
    };
}
plus_eps!(f32, softmax_plus_eps_axis_f32);
plus_eps!(f64, softmax_plus_eps_axis_f64);

entries!(f32, softmax_axis_f32, softmax_vjp_axis_f32);
entries!(f64, softmax_axis_f64, softmax_vjp_axis_f64);

#[cfg(test)]
mod tests;
