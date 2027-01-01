//! `SoftmaxRow`: forward and VJP of softmax / log-softmax, optionally masked.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use super::{
    chunk_elems, elements, fill, init, nan_max, run_flat_units, run_units, slots, split_min_elems,
    split_width, wide_slots, wide_zeros, with_keep, AxisShape, KeepAll, Map, MaskRef, MaskRun,
    RowFloat, Schedule, Seg, SoftmaxEntry, SoftmaxRow,
};
use crate::error::SoftmaxError;
use crate::real::{lane_sum, wide_len, Real};

/// `exp` dominates the forward; the VJP is a reduction plus a map (the log VJP has one `exp`).
const FORWARD_CLASS: KernelClass = KernelClass::Transcendental;

/// L1-resident staging chunk in bytes for `exp(y)` during the log-softmax VJP (`1 KiB`:
/// `128` `f64` or `256` `f32` elements). Keeping the temporary `exp` buffer to 16 cache lines
/// avoids evicting `dy`, per-column accumulators, and `elem-simd-math`'s tables from L1D
/// between `exp` and the subtract-multiply apply loop.
const LOG_VJP_EXP_BYTES: usize = 1024;

/// Maximum staging batch in bytes when combining multiple very short rows into one `exp` call
/// during the log-softmax VJP (`2 KiB`: `256` `f64` or `512` `f32` elements). Amortizes `exp`
/// dispatch overhead on narrow shapes (such as `16 x 16` or narrow-`inner` tiled rows) while
/// staying well inside L1D.
const LOG_VJP_BATCH_BYTES: usize = 2048;

/// Per-task staging stride in bytes for contiguous log-softmax VJP (`4 KiB`: one page per
/// thread). Each task only touches the leading [`LOG_VJP_EXP_BYTES`] (or [`LOG_VJP_BATCH_BYTES`]
/// for very short rows), keeping the live buffer in L1D while preventing adjacent worker threads
/// from sharing a 4 KiB L2 prefetcher page.
const LOG_VJP_TASK_STRIDE_BYTES: usize = 4096;

/// Padding in bytes between the per-column accumulator and the `exp` staging buffer in tiled
/// log-softmax VJP, breaking 4 KiB aliasing when `block` is a page-multiple stride (such as
/// `1024` `f64` = `8 KiB`).
const TILED_STAGE_PAD_BYTES: usize = 128;

#[inline(always)]
pub(super) fn log_vjp_exp_elems<T: Real>() -> usize {
    (LOG_VJP_EXP_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

#[inline(always)]
pub(super) fn log_vjp_batch_elems<T: Real>() -> usize {
    (LOG_VJP_BATCH_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

#[inline(always)]
fn log_vjp_task_stride_elems<T: Real>() -> usize {
    (LOG_VJP_TASK_STRIDE_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

#[inline(always)]
fn tiled_stage_pad<T: Real>() -> usize {
    (TILED_STAGE_PAD_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

/// Per-task staging buffer for a tiled row forward: `chunk_elems::<T>()` on a long row whose
/// `inner` stays a single column block at every budget (`inner <= max(512 / size, 16)`) so `exp`
/// calls batch multiple `j` rows instead of dispatching on narrow `inner`; otherwise one
/// `s.block` row. Independent of `budget` whenever `inner` is narrow, keeping scratch size
/// monotonic in `budget` and always `>= s.block`.
fn tiled_stage_len<T: Real>(shape: AxisShape, s: &Schedule) -> usize {
    let c = chunk_elems::<T>();
    let narrow_floor = (512 / core::mem::size_of::<T>().max(1)).max(16);
    if shape.axis_len > c && s.blocks == 1 && shape.inner <= narrow_floor && shape.inner < c {
        c
    } else {
        s.block
    }
}

/// Per-task `exp` staging buffer for a tiled log-softmax VJP: batches consecutive `j` rows up to
/// [`LOG_VJP_BATCH_BYTES`] on a narrow-`inner` long row, and caps wide column blocks at
/// [`LOG_VJP_EXP_BYTES`] so the staging slice stays L1-resident.
fn tiled_vjp_stage_len<T: Real>(shape: AxisShape, s: &Schedule) -> usize {
    let c = chunk_elems::<T>();
    let narrow_floor = (512 / core::mem::size_of::<T>().max(1)).max(16);
    let batch = log_vjp_batch_elems::<T>();
    if shape.axis_len > c && s.blocks == 1 && shape.inner <= narrow_floor && shape.inner < batch {
        (batch / shape.inner).max(1) * shape.inner
    } else {
        s.block.min(log_vjp_exp_elems::<T>())
    }
}

/// Per-task `exp` staging buffer stride for a contiguous log-softmax VJP.
fn contiguous_vjp_stage_len<T: Real>(shape: AxisShape, s: &Schedule) -> usize {
    let c = chunk_elems::<T>();
    let exp_cap = log_vjp_exp_elems::<T>();
    let stride = log_vjp_task_stride_elems::<T>();
    if shape.axis_len > c || shape.axis_len >= exp_cap {
        stride
    } else {
        let span = s.blocks.min(shape.outer) * shape.axis_len;
        let batch_rows = (log_vjp_batch_elems::<T>() / shape.axis_len).max(1);
        let need = (batch_rows * shape.axis_len).min(span);
        if s.units > 1 {
            need.max(stride)
        } else {
            need
        }
    }
}

/// Scratch elements one task of `entry` needs in whole-unit mode.
fn per_task<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    entry: SoftmaxEntry,
    s: &Schedule,
) -> usize {
    let log = usize::from(spec.log);
    let c = chunk_elems::<T>();
    if shape.inner == 1 {
        match entry {
            SoftmaxEntry::Forward => {
                if shape.axis_len <= c {
                    s.blocks.min(shape.outer) * shape.axis_len
                } else {
                    c
                }
            }
            SoftmaxEntry::Vjp => log * contiguous_vjp_stage_len::<T>(shape, s),
        }
    } else if shape.axis_len <= c {
        match entry {
            SoftmaxEntry::Forward => 2 * s.block + wide_len::<T>(s.block),
            SoftmaxEntry::Vjp => {
                wide_len::<T>(s.block)
                    + log * (tiled_stage_pad::<T>() + s.block.min(log_vjp_exp_elems::<T>()))
            }
        }
    } else {
        match entry {
            SoftmaxEntry::Forward => {
                let stage = tiled_stage_len::<T>(shape, s);
                s.block + 2 * wide_len::<T>(s.block) + stage
            }
            SoftmaxEntry::Vjp => {
                let stage = tiled_vjp_stage_len::<T>(shape, s);
                2 * wide_len::<T>(s.block) + log * (tiled_stage_pad::<T>() + stage)
            }
        }
    }
}

/// Fixed overhead (partials + per-row scalars) and per-task staging size of split-row mode for a
/// long row above `split_min_elems::<T>()`.
fn split_scratch_parts<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    entry: SoftmaxEntry,
    s: &Schedule,
) -> (usize, usize) {
    let c = chunk_elems::<T>();
    let chunks = shape.axis_len.div_ceil(c);
    let rows = shape.inner.saturating_mul(shape.outer);
    let partials = chunks.saturating_mul(rows);
    match entry {
        SoftmaxEntry::Forward => {
            let stage = if shape.inner == 1 {
                c
            } else {
                tiled_stage_len::<T>(shape, s)
            };
            (
                wide_len::<T>(partials).saturating_add(wide_len::<T>(rows)),
                stage,
            )
        }
        SoftmaxEntry::Vjp => {
            if spec.log {
                let stage = if shape.inner == 1 {
                    log_vjp_task_stride_elems::<T>()
                } else {
                    tiled_vjp_stage_len::<T>(shape, s)
                };
                let pad = if shape.inner == 1 {
                    0
                } else {
                    tiled_stage_pad::<T>()
                };
                (
                    wide_len::<T>(partials)
                        .saturating_add(wide_len::<T>(rows))
                        .saturating_add(pad),
                    stage,
                )
            } else {
                (wide_len::<T>(partials).saturating_add(rows), 0)
            }
        }
    }
}

/// Elements of caller scratch `entry` of `spec` needs over `shape` when its [`Exec`] has the
/// given `budget`.
///
/// Short contiguous rows (`inner == 1`, `axis_len <= chunk_elems`) stage one group of whole rows
/// per task for the forward, an L1-bounded `exp` staging buffer (page-spaced across threads) for
/// the `log` VJP, and none for the plain VJP. Long rows (`axis_len > chunk_elems`, contiguous or
/// tiled) need per-task staging plus, when `budget` exceeds the whole-unit count and
/// `axis_len > split_min_elems`, the widened chunk partials and per-row scalars for cross-thread
/// chunk splitting. Short tiled rows need two block-width rows of `T` (the running max and the
/// temporary row) plus one `f64` running-sum row per task for the forward, and one `f64` sum per
/// column (plus an L1-bounded padded `exp` staging slice with `log`) for the VJP. A zero-element
/// shape needs none.
///
/// # Examples
///
/// ```
/// use strided_nn::row::{softmax_row_scratch_len, AxisShape, SoftmaxEntry, SoftmaxRow};
/// let shape = AxisShape { inner: 1, axis_len: 4, outer: 2 };
/// // Two short rows of four, staged together.
/// assert_eq!(softmax_row_scratch_len::<f32>(SoftmaxRow { log: false }, shape, SoftmaxEntry::Forward, 1), 8);
/// // The plain VJP of contiguous short rows needs no scratch.
/// assert_eq!(softmax_row_scratch_len::<f32>(SoftmaxRow { log: false }, shape, SoftmaxEntry::Vjp, 4), 0);
/// ```
pub fn softmax_row_scratch_len<T: RowFloat>(
    spec: SoftmaxRow,
    shape: AxisShape,
    entry: SoftmaxEntry,
    budget: usize,
) -> usize {
    if elements::<T>(shape).is_none_or(|n| n == 0) {
        return 0;
    }
    let b = budget.max(1);
    let s = Schedule::of::<T>(shape, b);
    let whole = s.scratch_len(per_task::<T>(spec, shape, entry, &s), b);
    let c = chunk_elems::<T>();
    if shape.axis_len > split_min_elems::<T>() && s.units < b {
        let chunks = shape.axis_len.div_ceil(c);
        let tasks = s.units.saturating_mul(chunks).min(b);
        let (fixed, stage) = split_scratch_parts::<T>(spec, shape, entry, &s);
        let split = fixed.saturating_add(tasks.saturating_mul(stage));
        whole.max(split)
    } else {
        whole
    }
}

/// Validate the shape and the slice lengths; returns the element count.
fn check<T>(
    shape: AxisShape,
    inputs: &[usize],
    output: usize,
    mask: Option<&MaskRef<'_>>,
) -> Result<usize, SoftmaxError> {
    let len = elements::<T>(shape).ok_or(SoftmaxError::SizeOverflow {
        axis_len: shape.axis_len,
        element_size: core::mem::size_of::<T>(),
    })?;
    for &got in inputs {
        if got != len {
            return Err(SoftmaxError::ShapeMismatch { expected: len, got });
        }
    }
    if output != len {
        return Err(SoftmaxError::LengthMismatch { input: len, output });
    }
    if len > 0 {
        if let Some(m) = mask {
            m.validate(shape)?;
        }
    }
    Ok(len)
}

/// `exp(src)` into `dst` (equal lengths), returning the initialized `dst`.
#[inline(always)]
fn exp_slots<'a, T: Real>(src: &[T], dst: &'a mut [MaybeUninit<T>]) -> &'a mut [T] {
    assert!(T::exp_into(src, dst), "equal lengths");
    // SAFETY: `exp_into` returned `true`, so it wrote every element of `dst`.
    unsafe { init(dst) }
}

/// `log(v)` through the vector kernel, so it rounds as the `log` of every other path. For the one
/// sum of a long row; short rows batch theirs ([`finish_log_rows`]).
#[inline(always)]
fn log1<T: Real>(v: T) -> T {
    let mut out = [MaybeUninit::new(v)];
    assert!(T::log_into(&[v], &mut out), "equal lengths");
    // SAFETY: the slot was initialized at construction and `log_into` only stores values.
    unsafe { out[0].assume_init() }
}

/// `max(m, LOWEST)` keeping `NaN`: an all-masked / all-`-inf` row keeps `x - m' = -inf`.
#[inline(always)]
fn clamp_max<T: Real>(m: T) -> T {
    nan_max(m, T::LOWEST)
}

/// `max(sum, MIN_POSITIVE)` keeping `NaN`: an all-masked row gives `0` / `-inf`.
#[inline(always)]
fn clamp_sum<T: Real>(s: T) -> T {
    nan_max(s, T::MIN_POSITIVE)
}

/// A forward row sum accumulated in `T::Wide`, narrowed once and clamped in `T`.
#[inline(always)]
fn clamp_wide_sum<T: Real>(s: T::Wide) -> T {
    clamp_sum(T::narrow(s))
}

/// Sum of a row of `n` terms: eight lanes per chunk of `c`, chunks added in ascending order.
#[inline(always)]
pub(crate) fn row_sum<T: Real>(n: usize, c: usize, f: impl Fn(usize) -> T) -> T {
    if n <= c {
        return lane_sum(n, f);
    }
    let mut total = T::ZERO;
    let mut lo = 0;
    while lo < n {
        let m = c.min(n - lo);
        total += lane_sum(m, |k| f(lo + k));
        lo += m;
    }
    total
}

/// [`lane_sum`] of the terms `f(keep, a[j], b[j])`, `j in 0..a.len()`, in the same order. It
/// walks the slices in fixed chunks of eight, so the lane loop has no bounds check and
/// vectorizes, and it indexes the lanes by constants only (the tail too), so they stay in
/// registers on a short row. `a` and `b` have equal lengths. The chunked shape follows the lane
/// reductions of tenferro-rs `crates/tenferro-cpu/src/softmax.rs` (same authors, `d92ff4834`),
/// with this crate's order.
#[inline(always)]
fn zip_sum<'m, T: Copy, W: Real>(
    a: &[T],
    b: &[T],
    keep: impl MaskRun<'m>,
    f: impl Fn(bool, T, T) -> W,
) -> W {
    let mut acc = [W::ZERO; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    if let Some(bytes) = keep.bytes() {
        let (mc, mr) = bytes[..a.len()].as_chunks::<8>();
        for ((x, y), m) in ac.iter().zip(bc).zip(mc) {
            for k in 0..8 {
                acc[k] += f(m[k] != 0, x[k], y[k]);
            }
        }
        let (br, mr) = (&br[..ar.len()], &mr[..ar.len()]);
        for k in 0..8 {
            if k < ar.len() {
                acc[k] += f(mr[k] != 0, ar[k], br[k]);
            }
        }
    } else {
        for (i, (x, y)) in ac.iter().zip(bc).enumerate() {
            for k in 0..8 {
                acc[k] += f(keep.keep(8 * i + k), x[k], y[k]);
            }
        }
        let body = 8 * ac.len();
        let br = &br[..ar.len()];
        for k in 0..8 {
            if k < ar.len() {
                acc[k] += f(keep.keep(body + k), ar[k], br[k]);
            }
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// [`row_sum`] over slices: [`zip_sum`] per chunk of `c`, chunks added in ascending order.
#[inline(always)]
fn zip_row_sum<'m, T: Copy, W: Real>(
    a: &[T],
    b: &[T],
    c: usize,
    keep: impl MaskRun<'m>,
    f: impl Fn(bool, T, T) -> W,
) -> W {
    if a.len() <= c {
        return zip_sum(a, b, keep, f);
    }
    let mut total = W::ZERO;
    let mut lo = 0;
    for (x, y) in a.chunks(c).zip(b.chunks(c)) {
        total += zip_sum(x, y, keep.sub(lo, x.len()), &f);
        lo += x.len();
    }
    total
}

/// Lanes of the main loop of [`row_max`]: several vectors at every level, so the loop is bound by
/// throughput and not by the latency of one maximum.
const MAX_LANES: usize = 32;

/// Lanes of [`row_max`] for what is left below [`MAX_LANES`], all of a shorter row.
const SHORT_MAX_LANES: usize = 8;

/// The larger of `acc` and `v`; a `NaN` in `v` is skipped. This is the operand order of the x86
/// `max` instructions, so a lane costs one instruction where [`nan_max`] costs four.
#[inline(always)]
fn ordered_max<T: Real>(acc: T, v: T) -> T {
    if v > acc {
        v
    } else {
        acc
    }
}

/// Max of the kept entries of `x` that are not `NaN`, `-inf` if there is none.
///
/// Skipping a `NaN` here does not lose it: a kept `NaN` is still `NaN` after the shift by any
/// maximum, so it reaches the row sum through `exp` and from there every output of the row. The
/// ordered compare follows `fast_max` of tenferro-rs `crates/tenferro-cpu/src/softmax.rs` (same
/// authors, `ed618c19`). A maximum is exact, so the lanes give the value of the serial fold.
#[inline(always)]
fn row_max<'m, T: Real>(x: &[T], keep: impl MaskRun<'m>) -> T {
    let (wide, rest) = x.as_chunks::<MAX_LANES>();
    let (short, tail) = rest.as_chunks::<SHORT_MAX_LANES>();
    let short_at = x.len() - rest.len();
    let tail_at = x.len() - tail.len();
    let mut m = T::NEG_INFINITY;
    if !wide.is_empty() {
        m = chunks_max(wide, keep.sub(0, short_at));
    }
    if !short.is_empty() {
        m = ordered_max(m, chunks_max(short, keep.sub(short_at, tail_at - short_at)));
    }
    for (k, &v) in tail.iter().enumerate() {
        if keep.keep(tail_at + k) {
            m = ordered_max(m, v);
        }
    }
    m
}

/// [`row_max`] of whole chunks of `L` lanes; `keep` covers exactly `chunks`.
#[inline(always)]
fn chunks_max<'m, T: Real, const L: usize>(chunks: &[[T; L]], keep: impl MaskRun<'m>) -> T {
    let mut acc = [T::NEG_INFINITY; L];
    if let Some(bytes) = keep.bytes() {
        for (c, m) in chunks.iter().zip(bytes.as_chunks::<L>().0) {
            for k in 0..L {
                acc[k] = ordered_max(acc[k], if m[k] != 0 { c[k] } else { T::NEG_INFINITY });
            }
        }
    } else {
        for (i, c) in chunks.iter().enumerate() {
            for k in 0..L {
                let v = if keep.keep(L * i + k) {
                    c[k]
                } else {
                    T::NEG_INFINITY
                };
                acc[k] = ordered_max(acc[k], v);
            }
        }
    }
    // One lane after the other: a pairwise tree here makes LLVM group the lanes in twos and carry
    // that width back into the loop above (128-bit vectors inside the AVX-512 dispatch).
    acc.iter().fold(T::NEG_INFINITY, |m, &v| ordered_max(m, v))
}

/// `out[j] = x'[j] - m`, `x'` the masked run.
#[inline(always)]
fn shift_into<'m, T: Real>(x: &[T], out: &mut [MaybeUninit<T>], m: T, keep: impl MaskRun<'m>) {
    if let Some(bytes) = keep.bytes() {
        for ((slot, &v), &kb) in out.iter_mut().zip(x).zip(bytes) {
            slot.write(if kb != 0 { v } else { T::NEG_INFINITY } - m);
        }
    } else {
        for (j, (slot, &v)) in out.iter_mut().zip(x).enumerate() {
            slot.write(if keep.keep(j) { v } else { T::NEG_INFINITY } - m);
        }
    }
}

// ------------------------------------------------------------------------ forward

/// Softmax (or log-softmax, `spec.log`) along the middle axis of `[inner, axis_len, outer]`.
///
/// `x` and `y` hold `inner * axis_len * outer` elements; `y` may be uninitialized and is fully
/// written. With `mask`, masked-out entries are read as `-inf` (module docs). `scratch` is
/// sized by [`softmax_row_scratch_len`] and may be uninitialized.
///
/// # Errors
///
/// [`SoftmaxError::SizeOverflow`] for an overflowing shape, [`SoftmaxError::ShapeMismatch`]
/// for an `x` of the wrong length or a mask whose offsets leave its data (or whose table has
/// the wrong length), [`SoftmaxError::LengthMismatch`] for a `y` of the wrong length, and
/// [`SoftmaxError::ScratchTooSmall`]; all before any output is written.
///
/// # Examples
///
/// ```
/// use core::mem::MaybeUninit;
/// use strided_basic::Exec;
/// use strided_nn::row::{softmax_row_forward, softmax_row_scratch_len, AxisShape, SoftmaxEntry, SoftmaxRow};
///
/// // A 2 x 2 tensor reduced over its second (non-contiguous) axis.
/// let shape = AxisShape { inner: 2, axis_len: 2, outer: 1 };
/// let x = [0.0f64, 1.0, 0.0, 1.0];
/// let spec = SoftmaxRow { log: false };
/// let mut y = [MaybeUninit::uninit(); 4];
/// let mut scratch = vec![MaybeUninit::uninit(); softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Forward, 1)];
/// softmax_row_forward(spec, shape, &x, None, &mut y, &mut scratch, Exec::serial()).unwrap();
/// let y: Vec<f64> = y.iter().map(|v| unsafe { v.assume_init() }).collect();
/// assert_eq!(y, [0.5, 0.5, 0.5, 0.5]);
/// ```
pub fn softmax_row_forward<T: RowFloat>(
    spec: SoftmaxRow,
    shape: AxisShape,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    y: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    mut exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let len = check::<T>(shape, &[x.len()], y.len(), mask.as_ref())?;
    if len == 0 {
        return Ok(());
    }
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    if !exec.is_serial() && n > c && n > split_min_elems::<T>() {
        let width = split_width(&exec, FORWARD_CLASS.estimate(len), 3);
        if sched.units < width {
            let (fixed, stage) =
                split_scratch_parts::<T>(spec, shape, SoftmaxEntry::Forward, &sched);
            let min_need = fixed.saturating_add(2usize.saturating_mul(stage));
            if scratch.len() >= min_need {
                let task_cap = (scratch.len() - fixed) / stage;
                let chunks = n.div_ceil(c);
                let total_units = sched.units * chunks;
                let eff_width = width.min(task_cap).min(total_units);
                if eff_width > sched.units {
                    if shape.inner == 1 {
                        split_contiguous_forward(
                            spec,
                            shape,
                            x,
                            mask,
                            y,
                            scratch,
                            eff_width,
                            exec.reborrow(),
                        );
                    } else {
                        split_tiled_forward(
                            spec,
                            shape,
                            &sched,
                            x,
                            mask,
                            y,
                            scratch,
                            eff_width,
                            exec.reborrow(),
                        );
                    }
                    return Ok(());
                }
            }
        }
    }
    let per = per_task::<T>(spec, shape, SoftmaxEntry::Forward, &sched);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    run_units(
        sched.units,
        len,
        FORWARD_CLASS,
        per,
        scratch.len(),
        exec,
        true,
        #[inline(always)]
        |task, u0, u1| {
            // SAFETY: `run_units` hands out `task < scratch.len() / per` with disjoint regions,
            // and `scratch` is borrowed `&mut` for the call.
            let tmp = unsafe { slots(s_ptr, task * per, per) };
            for u in u0..u1 {
                if shape.inner == 1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    // SAFETY: rows `r0..r1` lie inside `0..outer`, so the span lies inside `y`
                    // (`y.len() == outer * n`, checked); unit `u` belongs to one task only.
                    let yg = unsafe { slots(y_ptr, r0 * n, (r1 - r0) * n) };
                    let xg = &x[r0 * n..r1 * n];
                    contiguous_forward(spec, n, r0, xg, yg, tmp, |o| row_seg(&mask, o, n));
                } else {
                    let unit = TiledUnit::new(shape, &sched, u);
                    let ob = match &mask {
                        None => 0,
                        Some(m) => m.outer.at(unit.slab),
                    };
                    if n > c {
                        tiled_long_forward(spec, &unit, x, mask, ob, y_ptr, tmp);
                    } else {
                        tiled_forward(spec, &unit, x, y_ptr, tmp, |j| {
                            col_seg(&mask, unit.col, unit.width, j, ob)
                        });
                    }
                }
            }
        },
    )
    .map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
}

/// One chunk of a long contiguous row: shift, `exp`, and eight-lane partial sum in `T::Wide`.
#[inline(always)]
fn long_chunk_exp_sum<'m, T: Real>(
    spec: SoftmaxRow,
    xr: &[T],
    yr: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    m: T,
    keep: impl MaskRun<'m>,
) -> T::Wide {
    if spec.log {
        shift_into(xr, yr, m, keep);
        // SAFETY: every slot of `yr` was just written.
        let s = unsafe { init(yr) };
        let e = exp_slots(s, tmp);
        zip_sum(e, e, KeepAll, |_, v, _| v.widen())
    } else {
        shift_into(xr, tmp, m, keep);
        // SAFETY: every slot of `tmp` was just written.
        let s = unsafe { init(tmp) };
        let e = exp_slots(s, yr);
        zip_sum(e, e, KeepAll, |_, v, _| v.widen())
    }
}

/// Split-row contiguous long-row forward: fans out `(row, chunk)` across `width` tasks in three
/// flat passes, merging chunk maxes and widened (`f64`) chunk sums in ascending chunk order.
#[allow(clippy::too_many_arguments)]
fn split_contiguous_forward<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    y: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    width: usize,
    mut exec: Exec<'_>,
) {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let outer = shape.outer;
    let chunks = n.div_ceil(c);
    let total_chunks = outer * chunks;
    let p_slots = wide_len::<T>(total_chunks);
    let r_slots = wide_len::<T>(outer);
    let (partials_raw, rest) = scratch.split_at_mut(p_slots);
    let (row_vals_raw, staging) = rest.split_at_mut(r_slots);
    let row_vals = &mut row_vals_raw[..outer];
    let y_ptr = SendPtr(y.as_mut_ptr());
    let st_ptr = SendPtr(staging.as_mut_ptr());

    // Pass 1: chunk maxima.
    let p_max = &mut partials_raw[..total_chunks];
    let p_ptr = SendPtr(p_max.as_mut_ptr());
    run_flat_units(
        total_chunks,
        width,
        exec.reborrow(),
        true,
        #[inline(always)]
        |_, u0, u1| {
            for u in u0..u1 {
                let (o, ch) = (u / chunks, u % chunks);
                let lo = ch * c;
                let w = c.min(n - lo);
                let xr = &x[o * n + lo..o * n + lo + w];
                let m = with_keep!(row_seg(&mask, o, n), |keep| row_max(xr, keep.sub(lo, w)));
                // SAFETY: `u < total_chunks == p_max.len()`, distinct tasks own disjoint `u`.
                unsafe { (*p_ptr.as_ptr().add(u)).write(m) };
            }
        },
    );
    // SAFETY: Pass 1 wrote every slot of `p_max`.
    let p_init = unsafe { init(p_max) };
    for o in 0..outer {
        let m = p_init[o * chunks..(o + 1) * chunks]
            .iter()
            .fold(T::NEG_INFINITY, |acc, &v| ordered_max(acc, v));
        row_vals[o].write(clamp_max(m));
    }
    // SAFETY: every row max was just written.
    let row_maxes: &[T] = unsafe { init(row_vals) };

    // Pass 2: shift, `exp`, and chunk partial sums in `T::Wide`.
    let partials = wide_slots::<T>(partials_raw, total_chunks);
    let p_ptr = SendPtr(partials.as_mut_ptr());
    run_flat_units(
        total_chunks,
        width,
        exec.reborrow(),
        true,
        #[inline(always)]
        |task, u0, u1| {
            // SAFETY: `task < width <= staging.len() / c`, disjoint per task.
            let tmp = unsafe { slots(st_ptr, task * c, c) };
            for u in u0..u1 {
                let (o, ch) = (u / chunks, u % chunks);
                let lo = ch * c;
                let w = c.min(n - lo);
                let m = row_maxes[o];
                let xr = &x[o * n + lo..o * n + lo + w];
                // SAFETY: `(o, ch)` spans lie inside `y` and are disjoint across `u`.
                let yr = unsafe { slots(y_ptr, o * n + lo, w) };
                let partial = with_keep!(row_seg(&mask, o, n), |keep| {
                    long_chunk_exp_sum(spec, xr, yr, &mut tmp[..w], m, keep.sub(lo, w))
                });
                // SAFETY: `u < total_chunks == partials.len()`, disjoint across `u`.
                unsafe { (*p_ptr.as_ptr().add(u)).write(partial) };
            }
        },
    );
    // SAFETY: Pass 2 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };
    for o in 0..outer {
        let mut total = <T::Wide>::ZERO;
        for &partial in &p_init[o * chunks..(o + 1) * chunks] {
            total += partial;
        }
        let sum = clamp_wide_sum::<T>(total);
        row_vals[o].write(if spec.log { log1(sum) } else { T::ONE / sum });
    }
    // SAFETY: every row scale/log was just written.
    let row_scales: &[T] = unsafe { init(row_vals) };

    // Pass 3: finish each chunk in place.
    run_flat_units(
        total_chunks,
        width,
        exec,
        true,
        #[inline(always)]
        |_, u0, u1| {
            for u in u0..u1 {
                let (o, ch) = (u / chunks, u % chunks);
                let lo = ch * c;
                let w = c.min(n - lo);
                // SAFETY: Pass 2 initialized every chunk of `y`; spans are disjoint across `u`.
                let yr = unsafe { init(slots(y_ptr, o * n + lo, w)) };
                let val = row_scales[o];
                if spec.log {
                    shift_back_row(yr, val);
                } else {
                    for v in yr {
                        *v = *v * val;
                    }
                }
            }
        },
    );
}

/// Split-row tiled long-row forward: fans out `(tiled unit, chunk)` across `width` tasks in
/// three flat passes, merging per-column chunk partials in ascending chunk order.
#[allow(clippy::too_many_arguments)]
fn split_tiled_forward<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    sched: &Schedule,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    y: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    width: usize,
    mut exec: Exec<'_>,
) {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let inner = shape.inner;
    let outer = shape.outer;
    let chunks = n.div_ceil(c);
    let rows = outer * inner;
    let stage = tiled_vjp_stage_len::<T>(shape, sched);
    let total_units = sched.units * chunks;
    let p_slots = wide_len::<T>(chunks * rows);
    let r_slots = wide_len::<T>(rows);
    let (partials_raw, rest) = scratch.split_at_mut(p_slots);
    let (row_vals_raw, staging) = rest.split_at_mut(r_slots);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let st_ptr = SendPtr(staging.as_mut_ptr());

    // Pass 1: per-chunk per-column maxima.
    let p_max = &mut partials_raw[..chunks * rows];
    let p_ptr = SendPtr(p_max.as_mut_ptr());
    run_flat_units(
        total_units,
        width,
        exec.reborrow(),
        true,
        #[inline(always)]
        |_, u0, u1| {
            for idx in u0..u1 {
                let (tu, ch) = (idx / chunks, idx % chunks);
                let u = TiledUnit::new(shape, sched, tu);
                let j0 = ch * c;
                let j1 = (j0 + c).min(n);
                let ob = mask.as_ref().map_or(0, |m| m.outer.at(u.slab));
                let p_off = (u.slab * chunks + ch) * inner + u.col;
                // SAFETY: `(slab, ch, col..col+width)` spans lie inside `p_max` (`chunks *
                // outer * inner`) and are disjoint across `(tu, ch)`.
                let dst = unsafe { slots(p_ptr, p_off, u.width) };
                tiled_chunk_max(&u, j0, j1, x, mask, ob, dst);
            }
        },
    );
    // SAFETY: Pass 1 wrote every slot of `p_max`.
    let p_init = unsafe { init(p_max) };
    let row_maxes_buf = &mut row_vals_raw[..rows];
    for slab in 0..outer {
        let base_r = slab * inner;
        let mx = fill(&mut row_maxes_buf[base_r..base_r + inner], T::NEG_INFINITY);
        for ch in 0..chunks {
            let p = &p_init[(slab * chunks + ch) * inner..(slab * chunks + ch + 1) * inner];
            for (m, &v) in mx.iter_mut().zip(p) {
                *m = nan_max(*m, v);
            }
        }
        for m in mx.iter_mut() {
            *m = clamp_max(*m);
        }
    }
    // SAFETY: every row max was just written.
    let row_maxes: &[T] = unsafe { init(row_maxes_buf) };

    // Pass 2: shift, `exp`, and per-chunk per-column sums in `T::Wide`.
    let partials = wide_slots::<T>(partials_raw, chunks * rows);
    let p_ptr = SendPtr(partials.as_mut_ptr());
    run_flat_units(
        total_units,
        width,
        exec.reborrow(),
        true,
        #[inline(always)]
        |task, u0, u1| {
            // SAFETY: `task < width <= staging.len() / stage`, disjoint per task.
            let tmp = unsafe { slots(st_ptr, task * stage, stage) };
            for idx in u0..u1 {
                let (tu, ch) = (idx / chunks, idx % chunks);
                let u = TiledUnit::new(shape, sched, tu);
                let j0 = ch * c;
                let j1 = (j0 + c).min(n);
                let ob = mask.as_ref().map_or(0, |m| m.outer.at(u.slab));
                let mx = &row_maxes[u.slab * inner + u.col..u.slab * inner + u.col + u.width];
                let p_off = (u.slab * chunks + ch) * inner + u.col;
                // SAFETY: disjoint per `(tu, ch)` inside `partials`.
                let dst = unsafe { slots(p_ptr, p_off, u.width) };
                tiled_chunk_exp_sum(spec, &u, j0, j1, x, mask, ob, mx, y_ptr, tmp, dst);
            }
        },
    );
    // SAFETY: Pass 2 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };
    let row_sums_wide = wide_zeros::<T>(row_vals_raw, rows);
    for slab in 0..outer {
        let sm = &mut row_sums_wide[slab * inner..(slab + 1) * inner];
        for ch in 0..chunks {
            let p = &p_init[(slab * chunks + ch) * inner..(slab * chunks + ch + 1) * inner];
            for (a, &v) in sm.iter_mut().zip(p) {
                *a += v;
            }
        }
    }
    let row_sums = T::narrow_in_place(row_sums_wide);
    for a in row_sums.iter_mut() {
        *a = clamp_sum(*a);
    }
    let factors: &[T] = if spec.log {
        // Reuse the first `rows` slots of `partials_raw` (`chunks >= 2`, so `partials_raw.len()
        // >= 2 * rows`) to hold `log(sum)` for Pass 3.
        let ls = &mut partials_raw[..rows];
        assert!(T::log_into(row_sums, ls), "equal lengths");
        // SAFETY: `log_into` wrote every slot of `ls`.
        unsafe { init(ls) }
    } else {
        for a in row_sums.iter_mut() {
            *a = T::ONE / *a;
        }
        row_sums
    };

    // Pass 3: apply `1 / sum` or `-log(sum)` to each chunk in place.
    run_flat_units(
        total_units,
        width,
        exec,
        true,
        #[inline(always)]
        |_, u0, u1| {
            for idx in u0..u1 {
                let (tu, ch) = (idx / chunks, idx % chunks);
                let u = TiledUnit::new(shape, sched, tu);
                let j0 = ch * c;
                let j1 = (j0 + c).min(n);
                let factor = &factors[u.slab * inner + u.col..u.slab * inner + u.col + u.width];
                tiled_chunk_finish(spec.log, &u, j0, j1, y_ptr, factor);
            }
        },
    );
}

/// Rows `r0..` of a contiguous group: `x`/`y` hold whole rows of `n`; `seg(o)` is the mask
/// run of row `o`.
#[inline(always)]
fn contiguous_forward<'m, T: Real>(
    spec: SoftmaxRow,
    n: usize,
    r0: usize,
    x: &[T],
    y: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    seg: impl Fn(usize) -> Seg<'m>,
) {
    let c = chunk_elems::<T>();
    let rows = x.len() / n;
    if n > c {
        // Long rows: one row per unit, three exact passes over `x`, chunk partials in order.
        for (k, (xr, yr)) in x.chunks(n).zip(y.chunks_mut(n)).enumerate() {
            with_keep!(seg(r0 + k), |keep| long_row_forward(
                spec, c, xr, yr, tmp, keep
            ));
        }
        return;
    }
    // Short rows: shift every row of the group, one `exp` over the group, then per row.
    let span = rows * n;
    let t = &mut tmp[..span];
    let (s_dst, e_dst) = if spec.log {
        (&mut *y, &mut *t)
    } else {
        (&mut *t, &mut *y)
    };
    for (k, (xr, sr)) in x.chunks(n).zip(s_dst.chunks_mut(n)).enumerate() {
        with_keep!(seg(r0 + k), |keep| shift_row(xr, sr, keep));
    }
    // SAFETY: every row of the group was written above.
    let s = unsafe { init(s_dst) };
    let e = exp_slots(s, e_dst);
    if spec.log {
        for (sb, eb) in s.chunks_mut(LOG_BATCH * n).zip(e.chunks(LOG_BATCH * n)) {
            finish_log_rows(n, sb, eb);
        }
    } else {
        for er in e.chunks_mut(n) {
            let sum = clamp_wide_sum::<T>(zip_sum(er, er, KeepAll, |_, v, _| v.widen()));
            scale_row(er, sum);
        }
    }
}

/// `sr = x' - m'` for one short row, `x'` the masked row.
#[inline(always)]
fn shift_row<'m, T: Real>(xr: &[T], sr: &mut [MaybeUninit<T>], keep: impl MaskRun<'m>) {
    let m = clamp_max(row_max(xr, keep));
    shift_into(xr, sr, m, keep);
}

/// One long row: chunk-by-chunk max (merged in ascending order), then chunk-by-chunk shift,
/// `exp` and partial sum (merged in ascending order), then finish. Executes the exact same
/// operations in the exact same order as [`split_contiguous_forward`].
#[inline(always)]
fn long_row_forward<'m, T: Real>(
    spec: SoftmaxRow,
    c: usize,
    xr: &[T],
    yr: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    keep: impl MaskRun<'m>,
) {
    let n = xr.len();
    let mut m = T::NEG_INFINITY;
    let mut lo = 0;
    while lo < n {
        let w = c.min(n - lo);
        m = ordered_max(m, row_max(&xr[lo..lo + w], keep.sub(lo, w)));
        lo += w;
    }
    let m = clamp_max(m);
    let mut total = <T::Wide>::ZERO;
    let mut lo = 0;
    while lo < n {
        let w = c.min(n - lo);
        let partial = long_chunk_exp_sum(
            spec,
            &xr[lo..lo + w],
            &mut yr[lo..lo + w],
            &mut tmp[..w],
            m,
            keep.sub(lo, w),
        );
        total += partial;
        lo += w;
    }
    // SAFETY: every chunk of the row was written above.
    let yr = unsafe { init(yr) };
    let sum = clamp_wide_sum::<T>(total);
    if spec.log {
        shift_back_row(yr, log1(sum));
    } else {
        scale_row(yr, sum);
    }
}

/// Rows whose sums share one `log` call in [`finish_log_rows`].
const LOG_BATCH: usize = 64;

/// `y = s - log(sum')` in place for up to [`LOG_BATCH`] whole rows of `n`; `e` is `exp(s)`.
///
/// The sums of the batch go through one `log` call: a call on a single value goes through the
/// padded tail of the vector kernel, which costs several times the `log` itself. The kernel
/// rounds a value the same way at every position, so the batch does not change a result.
#[inline(always)]
fn finish_log_rows<T: Real>(n: usize, s: &mut [T], e: &[T]) {
    let rows = e.len() / n;
    let mut sums = [<T::Wide>::ZERO; LOG_BATCH];
    for (sum, er) in sums.iter_mut().zip(e.chunks(n)) {
        *sum = zip_sum(er, er, KeepAll, |_, v, _| v.widen());
    }
    let mut narrowed = [T::ZERO; LOG_BATCH];
    for (out, &sum) in narrowed.iter_mut().zip(&sums[..rows]) {
        *out = clamp_wide_sum::<T>(sum);
    }
    let mut logs = [MaybeUninit::uninit(); LOG_BATCH];
    let logs = &mut logs[..rows];
    assert!(T::log_into(&narrowed[..rows], logs), "equal lengths");
    // SAFETY: `log_into` returned `true`, so it wrote every element of `logs`.
    let logs = unsafe { init(logs) };
    for (sr, &ls) in s.chunks_mut(n).zip(logs.iter()) {
        shift_back_row(sr, ls);
    }
}

/// `y = s - ls` in place, `ls = log(sum')`.
#[inline(always)]
fn shift_back_row<T: Real>(row: &mut [T], ls: T) {
    for v in row {
        *v = *v - ls;
    }
}

/// `y = e * (1 / sum')` in place.
///
/// Multiplies by the reciprocal of the sum, as PyTorch's CPU softmax does: a per-element divide
/// costs more than the `exp` pass on the measured cores, and the result is within one extra
/// rounding of the true quotient `e / sum'`.
#[inline(always)]
fn scale_row<T: Real>(row: &mut [T], sum: T) {
    let r = T::ONE / sum;
    for v in row {
        *v = *v * r;
    }
}

/// One `(outer slab, column block)` unit of the tiled schedule.
struct TiledUnit {
    slab: usize,
    col: usize,
    width: usize,
    block: usize,
    base: usize,
    inner: usize,
    axis_len: usize,
}

impl TiledUnit {
    fn new(shape: AxisShape, s: &Schedule, u: usize) -> Self {
        let (slab, b) = (u / s.blocks, u % s.blocks);
        let col = b * s.block;
        Self {
            slab,
            col,
            width: s.block.min(shape.inner - col),
            block: s.block,
            base: slab * shape.inner * shape.axis_len + col,
            inner: shape.inner,
            axis_len: shape.axis_len,
        }
    }

    #[inline(always)]
    fn at(&self, j: usize) -> usize {
        self.base + j * self.inner
    }
}

/// Per-column maximum of a tiled unit over `j0..j1`, written into `dst` (length `u.width`).
#[inline(always)]
fn tiled_chunk_max<'a, T: Real>(
    u: &TiledUnit,
    j0: usize,
    j1: usize,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    dst: &'a mut [MaybeUninit<T>],
) -> &'a mut [T] {
    let w = u.width;
    let mx = fill(&mut dst[..w], T::NEG_INFINITY);
    match mask {
        None => {
            for j in j0..j1 {
                let xr = &x[u.at(j)..u.at(j) + w];
                for (m, &v) in mx.iter_mut().zip(xr) {
                    *m = nan_max(*m, v);
                }
            }
        }
        Some(m) if matches!(m.inner, Map::Linear(1)) => {
            for j in j0..j1 {
                let xr = &x[u.at(j)..u.at(j) + w];
                let mb =
                    &m.data[ob + j * m.axis_stride + u.col..ob + j * m.axis_stride + u.col + w];
                for ((mv, &v), &kb) in mx.iter_mut().zip(xr).zip(mb) {
                    *mv = nan_max(*mv, if kb != 0 { v } else { T::NEG_INFINITY });
                }
            }
        }
        Some(m) => {
            for j in j0..j1 {
                let xr = &x[u.at(j)..u.at(j) + w];
                with_keep!(m.col_seg(u.col, w, j, ob), |keep| {
                    if let Some(bytes) = keep.bytes() {
                        for ((mv, &v), &kb) in mx.iter_mut().zip(xr).zip(bytes) {
                            *mv = nan_max(*mv, if kb != 0 { v } else { T::NEG_INFINITY });
                        }
                    } else {
                        for (k, (mv, &v)) in mx.iter_mut().zip(xr).enumerate() {
                            *mv = nan_max(*mv, if keep.keep(k) { v } else { T::NEG_INFINITY });
                        }
                    }
                });
            }
        }
    }
    mx
}

/// Shift, `exp`, and per-column source-order sum in `T::Wide` of a tiled unit over `j0..j1`,
/// written into `dst` (length `u.width`). When `u.width == u.inner` and `stage` holds multiple
/// rows, batches `exp` calls across consecutive `j` rows without changing the per-column
/// summation order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tiled_chunk_exp_sum<'a, T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    j0: usize,
    j1: usize,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    mx: &[T],
    y_ptr: SendPtr<MaybeUninit<T>>,
    stage: &mut [MaybeUninit<T>],
    dst: &'a mut [MaybeUninit<T::Wide>],
) -> &'a mut [T::Wide] {
    let w = u.width;
    let sm = fill(&mut dst[..w], <T::Wide>::ZERO);
    let batch_j = if w == u.inner {
        (stage.len() / w).max(1)
    } else {
        1
    };
    if batch_j > 1 {
        let mut j = j0;
        while j < j1 {
            let bj = batch_j.min(j1 - j);
            let elems = bj * w;
            let x_batch = &x[u.at(j)..u.at(j) + elems];
            // SAFETY: `w == u.inner`, so `j..j + bj` is contiguous inside slab `u.slab`;
            // distinct `(unit, chunk)` spans are disjoint.
            let y_batch = unsafe { slots(y_ptr, u.at(j), elems) };
            let (s_dst, e_dst) = if spec.log {
                (&mut *y_batch, &mut stage[..elems])
            } else {
                (&mut stage[..elems], &mut *y_batch)
            };
            match mask {
                None => {
                    for (s_row, x_row) in s_dst.chunks_exact_mut(w).zip(x_batch.chunks_exact(w)) {
                        for ((slot, &v), &mv) in s_row.iter_mut().zip(x_row).zip(mx.iter()) {
                            slot.write(v - mv);
                        }
                    }
                }
                Some(m) if matches!(m.inner, Map::Linear(1)) => {
                    for (dj, (s_row, x_row)) in s_dst
                        .chunks_exact_mut(w)
                        .zip(x_batch.chunks_exact(w))
                        .enumerate()
                    {
                        let off = ob + (j + dj) * m.axis_stride + u.col;
                        let mb = &m.data[off..off + w];
                        for (((slot, &v), &mv), &kb) in
                            s_row.iter_mut().zip(x_row).zip(mx.iter()).zip(mb)
                        {
                            slot.write(if kb != 0 { v } else { T::NEG_INFINITY } - mv);
                        }
                    }
                }
                Some(m) => {
                    for (dj, (s_row, x_row)) in s_dst
                        .chunks_exact_mut(w)
                        .zip(x_batch.chunks_exact(w))
                        .enumerate()
                    {
                        with_keep!(m.col_seg(u.col, w, j + dj, ob), |keep| {
                            if let Some(bytes) = keep.bytes() {
                                for (((slot, &v), &mv), &kb) in
                                    s_row.iter_mut().zip(x_row).zip(mx.iter()).zip(bytes)
                                {
                                    slot.write(if kb != 0 { v } else { T::NEG_INFINITY } - mv);
                                }
                            } else {
                                for (k, ((slot, &v), &mv)) in
                                    s_row.iter_mut().zip(x_row).zip(mx.iter()).enumerate()
                                {
                                    slot.write(if keep.keep(k) { v } else { T::NEG_INFINITY } - mv);
                                }
                            }
                        });
                    }
                }
            }
            // SAFETY: every slot of `s_dst` was just written.
            let s = unsafe { init(s_dst) };
            let e = exp_slots(s, e_dst);
            for e_row in e.chunks_exact(w) {
                for (a, &v) in sm.iter_mut().zip(e_row) {
                    *a += v.widen();
                }
            }
            j += bj;
        }
        return sm;
    }
    let stage = &mut stage[..w];
    for j in j0..j1 {
        let xr = &x[u.at(j)..u.at(j) + w];
        // SAFETY: `at(j) + w <= len`, distinct `(unit, j)` address disjoint spans.
        let yr = unsafe { slots(y_ptr, u.at(j), w) };
        let (s_dst, e_dst) = if spec.log {
            (&mut *yr, &mut *stage)
        } else {
            (&mut *stage, &mut *yr)
        };
        match mask {
            None => {
                for ((slot, &v), &mv) in s_dst.iter_mut().zip(xr).zip(mx.iter()) {
                    slot.write(v - mv);
                }
            }
            Some(m) if matches!(m.inner, Map::Linear(1)) => {
                let off = ob + j * m.axis_stride + u.col;
                let mb = &m.data[off..off + w];
                for (((slot, &v), &mv), &kb) in s_dst.iter_mut().zip(xr).zip(mx.iter()).zip(mb) {
                    slot.write(if kb != 0 { v } else { T::NEG_INFINITY } - mv);
                }
            }
            Some(m) => {
                with_keep!(m.col_seg(u.col, w, j, ob), |keep| {
                    if let Some(bytes) = keep.bytes() {
                        for (((slot, &v), &mv), &kb) in
                            s_dst.iter_mut().zip(xr).zip(mx.iter()).zip(bytes)
                        {
                            slot.write(if kb != 0 { v } else { T::NEG_INFINITY } - mv);
                        }
                    } else {
                        for (k, ((slot, &v), &mv)) in
                            s_dst.iter_mut().zip(xr).zip(mx.iter()).enumerate()
                        {
                            slot.write(if keep.keep(k) { v } else { T::NEG_INFINITY } - mv);
                        }
                    }
                });
            }
        }
        // SAFETY: every slot of `s_dst` was just written.
        let s = unsafe { init(s_dst) };
        let e = exp_slots(s, e_dst);
        for (a, &v) in sm.iter_mut().zip(e.iter()) {
            *a += v.widen();
        }
    }
    sm
}

/// Apply `factor` (`log(sum)` when `log`, `1 / sum` otherwise) to `y` over `j0..j1`.
#[inline(always)]
fn tiled_chunk_finish<T: Real>(
    log: bool,
    u: &TiledUnit,
    j0: usize,
    j1: usize,
    y_ptr: SendPtr<MaybeUninit<T>>,
    factor: &[T],
) {
    let w = u.width;
    if log {
        for j in j0..j1 {
            // SAFETY: Pass 2 initialized every slot of the chunk; distinct `(unit, j)` are disjoint.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &l) in yr.iter_mut().zip(factor.iter()) {
                *v = *v - l;
            }
        }
    } else {
        for j in j0..j1 {
            // SAFETY: Pass 2 initialized every slot of the chunk; distinct `(unit, j)` are disjoint.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &r) in yr.iter_mut().zip(factor.iter()) {
                *v = *v * r;
            }
        }
    }
}

/// Whole-unit long tiled forward: runs the same per-chunk helpers as [`split_tiled_forward`] and
/// merges chunk partials in ascending order.
#[inline(always)]
fn tiled_long_forward<T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    y_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
) {
    let c = chunk_elems::<T>();
    let w = u.width;
    let wlen = wide_len::<T>(u.block);
    let (mx, rest) = region.split_at_mut(u.block);
    let (sm_raw, rest) = rest.split_at_mut(wlen);
    let (chunk_raw, stage) = rest.split_at_mut(wlen);
    let mx = fill(&mut mx[..w], T::NEG_INFINITY);
    let mut j0 = 0;
    while j0 < u.axis_len {
        let j1 = (j0 + c).min(u.axis_len);
        let p = tiled_chunk_max(u, j0, j1, x, mask, ob, &mut chunk_raw[..w]);
        for (m, &v) in mx.iter_mut().zip(p.iter()) {
            *m = nan_max(*m, v);
        }
        j0 = j1;
    }
    for m in mx.iter_mut() {
        *m = clamp_max(*m);
    }
    let sm = &mut wide_zeros::<T>(sm_raw, u.block)[..w];
    let chunk_acc = &mut wide_slots::<T>(chunk_raw, u.block)[..w];
    let mut j0 = 0;
    while j0 < u.axis_len {
        let j1 = (j0 + c).min(u.axis_len);
        let p = tiled_chunk_exp_sum(spec, u, j0, j1, x, mask, ob, mx, y_ptr, stage, chunk_acc);
        for (a, &v) in sm.iter_mut().zip(p.iter()) {
            *a += v;
        }
        j0 = j1;
    }
    let sums = T::narrow_in_place(sm);
    for a in sums.iter_mut() {
        *a = clamp_sum(*a);
    }
    let factor: &[T] = if spec.log {
        let ls = &mut stage[..w];
        assert!(T::log_into(sums, ls), "equal lengths");
        // SAFETY: `log_into` wrote every slot of `ls`.
        unsafe { init(ls) }
    } else {
        for a in sums.iter_mut() {
            *a = T::ONE / *a;
        }
        sums
    };
    tiled_chunk_finish(spec.log, u, 0, u.axis_len, y_ptr, factor);
}

/// One tiled unit; `seg(j)` is the mask run of the unit's columns at axis index `j`.
#[inline(always)]
fn tiled_forward<'m, T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    x: &[T],
    y_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
    seg: impl Fn(usize) -> Seg<'m>,
) {
    let w = u.width;
    let (mx, rest) = region.split_at_mut(u.block);
    let (sm, tmp) = rest.split_at_mut(wide_len::<T>(u.block));
    let mx = fill(&mut mx[..w], T::NEG_INFINITY);
    for j in 0..u.axis_len {
        let xr = &x[u.at(j)..u.at(j) + w];
        with_keep!(seg(j), |keep| {
            if let Some(bytes) = keep.bytes() {
                for ((m, &v), &kb) in mx.iter_mut().zip(xr).zip(bytes) {
                    *m = nan_max(*m, if kb != 0 { v } else { T::NEG_INFINITY });
                }
            } else {
                for (k, (m, &v)) in mx.iter_mut().zip(xr).enumerate() {
                    *m = nan_max(*m, if keep.keep(k) { v } else { T::NEG_INFINITY });
                }
            }
        });
    }
    for m in mx.iter_mut() {
        *m = clamp_max(*m);
    }
    let sm = wide_zeros::<T>(sm, u.block);
    let sm = &mut sm[..w];
    let tmp = &mut tmp[..w];
    for j in 0..u.axis_len {
        let xr = &x[u.at(j)..u.at(j) + w];
        // SAFETY: `at(j) + w <= len` (the block lies inside its slab), distinct `(unit, j)`
        // address disjoint spans, and each unit belongs to one task.
        let yr = unsafe { slots(y_ptr, u.at(j), w) };
        // The shifted row goes to `y` for `log` (finished in place, so the mask is read in
        // two passes, not three), to `tmp` otherwise (`exp` lands in `y`).
        let (s_dst, e_dst) = if spec.log {
            (&mut *yr, &mut *tmp)
        } else {
            (&mut *tmp, &mut *yr)
        };
        with_keep!(seg(j), |keep| {
            if let Some(bytes) = keep.bytes() {
                for (((slot, &v), &m), &kb) in s_dst.iter_mut().zip(xr).zip(mx.iter()).zip(bytes) {
                    slot.write(if kb != 0 { v } else { T::NEG_INFINITY } - m);
                }
            } else {
                for (k, ((slot, &v), &m)) in s_dst.iter_mut().zip(xr).zip(mx.iter()).enumerate() {
                    slot.write(if keep.keep(k) { v } else { T::NEG_INFINITY } - m);
                }
            }
        });
        // SAFETY: every slot of `s_dst` was just written.
        let s = unsafe { init(s_dst) };
        let e = exp_slots(s, e_dst);
        for (a, &v) in sm.iter_mut().zip(e.iter()) {
            *a += v.widen();
        }
    }
    let sums = T::narrow_in_place(sm);
    for a in sums.iter_mut() {
        *a = clamp_sum(*a);
    }
    if spec.log {
        assert!(T::log_into(sums, tmp), "equal lengths");
        // SAFETY: `log_into` returned `true`, so every slot of `tmp` was written.
        let ls = unsafe { init(tmp) };
        for j in 0..u.axis_len {
            // SAFETY: as in the exp pass; that pass initialized every slot of the row.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &l) in yr.iter_mut().zip(ls.iter()) {
                *v = *v - l;
            }
        }
    } else {
        // Multiply by the reciprocal, as `scale_row`.
        for a in sums.iter_mut() {
            *a = T::ONE / *a;
        }
        for j in 0..u.axis_len {
            // SAFETY: as in the exp pass; the exp pass initialized every slot of the row.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &r) in yr.iter_mut().zip(sums.iter()) {
                *v = *v * r;
            }
        }
    }
}

// ---------------------------------------------------------------------------- VJP

/// VJP of [`softmax_row_forward`] from its output `y`: `dx = y * (dy - sum(y * dy))`, or with
/// `spec.log`, `dx = dy - exp(y) * sum(dy)`.
///
/// The row sums (`sum(y * dy)`, `sum(dy)`) are accumulated in `f64` for `f32` and `f64` alike:
/// plain softmax widens the operands before the product, then narrows the sum once and computes
/// `dx` in `T`. Log-softmax evaluates `exp(y)` in `T`, widens it for the multiply and subtraction,
/// and narrows only the final `dx`.
///
/// With `mask` (the forward's mask), the sums run over kept entries only and a masked entry
/// gets an exact `0` (module docs). `dx` may be uninitialized and is fully written; `scratch`
/// is sized by [`softmax_row_scratch_len`] with [`SoftmaxEntry::Vjp`].
///
/// # Errors
///
/// As [`softmax_row_forward`], with `y` and `dy` checked as inputs and `dx` as the output.
#[allow(clippy::too_many_arguments)]
pub fn softmax_row_vjp<T: RowFloat>(
    spec: SoftmaxRow,
    shape: AxisShape,
    y: &[T],
    mask: Option<MaskRef<'_>>,
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    mut exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let len = check::<T>(shape, &[y.len(), dy.len()], dx.len(), mask.as_ref())?;
    if len == 0 {
        return Ok(());
    }
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let class = if spec.log {
        KernelClass::Transcendental
    } else {
        KernelClass::Reduce
    };
    if !exec.is_serial() && n > c && n > split_min_elems::<T>() {
        // Plain VJP runs a reduction pass (`Reduce`) plus an elementwise apply pass (`Map`);
        // log VJP is dominated by its `exp` pass (`Transcendental`).
        let est = if spec.log {
            KernelClass::Transcendental.estimate(len)
        } else {
            KernelClass::Reduce.estimate(len) + KernelClass::Map.estimate(len)
        };
        let width = split_width(&exec, est, 2);
        if sched.units < width {
            let (fixed, stage) = split_scratch_parts::<T>(spec, shape, SoftmaxEntry::Vjp, &sched);
            let min_need = if stage == 0 {
                fixed
            } else {
                fixed.saturating_add(2usize.saturating_mul(stage))
            };
            if scratch.len() >= min_need {
                let task_cap = (scratch.len() - fixed)
                    .checked_div(stage)
                    .unwrap_or(usize::MAX);
                let chunks = n.div_ceil(c);
                let total_units = sched.units * chunks;
                let eff_width = width.min(task_cap).min(total_units);
                if eff_width > sched.units {
                    if shape.inner == 1 {
                        split_contiguous_vjp(
                            spec,
                            shape,
                            y,
                            mask,
                            dy,
                            dx,
                            scratch,
                            eff_width,
                            true,
                            exec.reborrow(),
                        );
                    } else {
                        split_tiled_vjp(
                            spec,
                            shape,
                            &sched,
                            y,
                            mask,
                            dy,
                            dx,
                            scratch,
                            eff_width,
                            true,
                            exec.reborrow(),
                        );
                    }
                    return Ok(());
                }
            }
        }
    }
    let per = per_task::<T>(spec, shape, SoftmaxEntry::Vjp, &sched);
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    // Dispatch each `(layout, log)` mode in its own small `RowTask` so every AVX2/AVX-512 body
    // stays compact in L1I cache and avoids register spilling across unrelated paths.
    let res = match (shape.inner == 1, spec.log) {
        (true, false) => run_units(
            sched.units,
            len,
            class,
            per,
            scratch.len(),
            exec,
            true,
            #[inline(always)]
            |_, u0, u1| {
                for u in u0..u1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    let (a, b) = (r0 * n, r1 * n);
                    // SAFETY: as in the forward.
                    let dxg = unsafe { slots(dx_ptr, a, b - a) };
                    let (yg, dyg) = (&y[a..b], &dy[a..b]);
                    contiguous_vjp_plain(n, r0, yg, dyg, dxg, |o| row_seg(&mask, o, n));
                }
            },
        ),
        (true, true) => run_units(
            sched.units,
            len,
            class,
            per,
            scratch.len(),
            exec,
            true,
            #[inline(always)]
            |task, u0, u1| {
                // SAFETY: as in the forward.
                let tmp = unsafe { slots(s_ptr, task * per, per) };
                for u in u0..u1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    let (a, b) = (r0 * n, r1 * n);
                    // SAFETY: as in the forward.
                    let dxg = unsafe { slots(dx_ptr, a, b - a) };
                    let (yg, dyg) = (&y[a..b], &dy[a..b]);
                    contiguous_vjp_log(n, r0, yg, dyg, dxg, tmp, |o| row_seg(&mask, o, n));
                }
            },
        ),
        (false, false) => run_units(
            sched.units,
            len,
            class,
            per,
            scratch.len(),
            exec,
            true,
            #[inline(always)]
            |task, u0, u1| {
                // SAFETY: as in the forward.
                let tmp = unsafe { slots(s_ptr, task * per, per) };
                for u in u0..u1 {
                    let unit = TiledUnit::new(shape, &sched, u);
                    let ob = match &mask {
                        None => 0,
                        Some(m) => m.outer.at(unit.slab),
                    };
                    if n > c {
                        tiled_long_vjp(
                            SoftmaxRow { log: false },
                            &unit,
                            y,
                            dy,
                            mask,
                            ob,
                            dx_ptr,
                            tmp,
                        );
                    } else {
                        tiled_short_vjp(
                            SoftmaxRow { log: false },
                            &unit,
                            y,
                            dy,
                            mask,
                            ob,
                            dx_ptr,
                            tmp,
                        );
                    }
                }
            },
        ),
        (false, true) => run_units(
            sched.units,
            len,
            class,
            per,
            scratch.len(),
            exec,
            true,
            #[inline(always)]
            |task, u0, u1| {
                // SAFETY: as in the forward.
                let tmp = unsafe { slots(s_ptr, task * per, per) };
                for u in u0..u1 {
                    let unit = TiledUnit::new(shape, &sched, u);
                    let ob = match &mask {
                        None => 0,
                        Some(m) => m.outer.at(unit.slab),
                    };
                    if n > c {
                        tiled_long_vjp(
                            SoftmaxRow { log: true },
                            &unit,
                            y,
                            dy,
                            mask,
                            ob,
                            dx_ptr,
                            tmp,
                        );
                    } else {
                        tiled_short_vjp(
                            SoftmaxRow { log: true },
                            &unit,
                            y,
                            dy,
                            mask,
                            ob,
                            dx_ptr,
                            tmp,
                        );
                    }
                }
            },
        ),
    };
    res.map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
}

/// `dx = keep ? y * (dy - dot) : 0` over one contiguous run.
#[inline(always)]
fn plain_vjp_apply<'m, T: Real>(
    yr: &[T],
    gr: &[T],
    dr: &mut [MaybeUninit<T>],
    dot: T,
    keep: impl MaskRun<'m>,
) {
    if let Some(bytes) = keep.bytes() {
        for (((slot, &y), &g), &kb) in dr.iter_mut().zip(yr).zip(gr).zip(bytes) {
            slot.write(if kb != 0 { y * (g - dot) } else { T::ZERO });
        }
    } else {
        for (j, ((slot, &y), &g)) in dr.iter_mut().zip(yr).zip(gr).enumerate() {
            slot.write(if keep.keep(j) { y * (g - dot) } else { T::ZERO });
        }
    }
}

/// Split-row contiguous long-row VJP: fans out `(row, chunk)` in two flat passes, merging
/// widened (`f64`) chunk partials in ascending chunk order.
#[allow(clippy::too_many_arguments)]
fn split_contiguous_vjp<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    y: &[T],
    mask: Option<MaskRef<'_>>,
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    width: usize,
    dispatch: bool,
    mut exec: Exec<'_>,
) {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let outer = shape.outer;
    let chunks = n.div_ceil(c);
    let total_chunks = outer * chunks;
    let p_slots = wide_len::<T>(total_chunks);
    let (p_raw, rest) = scratch.split_at_mut(p_slots);
    let partials = wide_slots::<T>(p_raw, total_chunks);
    let p_ptr = SendPtr(partials.as_mut_ptr());
    let dx_ptr = SendPtr(dx.as_mut_ptr());

    // Pass 1: chunk partial sums in `T::Wide`.
    run_flat_units(
        total_chunks,
        width,
        exec.reborrow(),
        dispatch,
        #[inline(always)]
        |_, u0, u1| {
            for u in u0..u1 {
                let (o, ch) = (u / chunks, u % chunks);
                let lo = ch * c;
                let w = c.min(n - lo);
                let yr = &y[o * n + lo..o * n + lo + w];
                let gr = &dy[o * n + lo..o * n + lo + w];
                let partial = with_keep!(row_seg(&mask, o, n), |keep| {
                    let kc = keep.sub(lo, w);
                    if spec.log {
                        zip_sum(
                            gr,
                            gr,
                            kc,
                            |ok, g, _| {
                                if ok {
                                    g.widen()
                                } else {
                                    <T::Wide>::ZERO
                                }
                            },
                        )
                    } else {
                        zip_sum(yr, gr, kc, |ok, y, g| {
                            if ok {
                                y.widen() * g.widen()
                            } else {
                                <T::Wide>::ZERO
                            }
                        })
                    }
                });
                // SAFETY: `u < total_chunks == partials.len()`, disjoint across `u`.
                unsafe { (*p_ptr.as_ptr().add(u)).write(partial) };
            }
        },
    );
    // SAFETY: Pass 1 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };

    if spec.log {
        let exp_cap = log_vjp_exp_elems::<T>();
        let task_stride = log_vjp_task_stride_elems::<T>();
        let r_slots = wide_len::<T>(outer);
        let (r_raw, staging) = rest.split_at_mut(r_slots);
        let r_wide = wide_slots::<T>(r_raw, outer);
        for o in 0..outer {
            let mut total = <T::Wide>::ZERO;
            for &p in &p_init[o * chunks..(o + 1) * chunks] {
                total += p;
            }
            r_wide[o].write(total);
        }
        // SAFETY: every row sum was just written.
        let row_sums: &[T::Wide] = unsafe { init(r_wide) };
        let st_ptr = SendPtr(staging.as_mut_ptr());
        run_flat_units(
            total_chunks,
            width,
            exec,
            dispatch,
            #[inline(always)]
            |task, u0, u1| {
                // SAFETY: `task < width <= staging.len() / task_stride`, disjoint per task.
                let tmp = unsafe { slots(st_ptr, task * task_stride, exp_cap) };
                for u in u0..u1 {
                    let (o, ch) = (u / chunks, u % chunks);
                    let lo = ch * c;
                    let w = c.min(n - lo);
                    let yr = &y[o * n + lo..o * n + lo + w];
                    let gr = &dy[o * n + lo..o * n + lo + w];
                    // SAFETY: `(o, ch)` spans lie inside `dx` and are disjoint across `u`.
                    let dr = unsafe { slots(dx_ptr, o * n + lo, w) };
                    let sm = row_sums[o];
                    with_keep!(row_seg(&mask, o, n), |keep| {
                        let kc = keep.sub(lo, w);
                        let mut off = 0;
                        while off < w {
                            let m = exp_cap.min(w - off);
                            let e = exp_slots(&yr[off..off + m], &mut tmp[..m]);
                            log_vjp_apply(
                                e,
                                &gr[off..off + m],
                                &mut dr[off..off + m],
                                sm,
                                kc.sub(off, m),
                            );
                            off += m;
                        }
                    });
                }
            },
        );
    } else {
        let (r_vals, _) = rest.split_at_mut(outer);
        for o in 0..outer {
            let mut total = <T::Wide>::ZERO;
            for &p in &p_init[o * chunks..(o + 1) * chunks] {
                total += p;
            }
            r_vals[o].write(T::narrow(total));
        }
        // SAFETY: every row dot was just written.
        let row_dots: &[T] = unsafe { init(r_vals) };
        run_flat_units(
            total_chunks,
            width,
            exec,
            dispatch,
            #[inline(always)]
            |_, u0, u1| {
                for u in u0..u1 {
                    let (o, ch) = (u / chunks, u % chunks);
                    let lo = ch * c;
                    let w = c.min(n - lo);
                    let yr = &y[o * n + lo..o * n + lo + w];
                    let gr = &dy[o * n + lo..o * n + lo + w];
                    // SAFETY: `(o, ch)` spans lie inside `dx` and are disjoint across `u`.
                    let dr = unsafe { slots(dx_ptr, o * n + lo, w) };
                    let dot = row_dots[o];
                    with_keep!(row_seg(&mask, o, n), |keep| {
                        plain_vjp_apply(yr, gr, dr, dot, keep.sub(lo, w));
                    });
                }
            },
        );
    }
}

/// Split-row tiled long-row VJP: fans out `(tiled unit, chunk)` in two flat passes, merging
/// widened (`f64`) per-column chunk partials in ascending chunk order.
#[allow(clippy::too_many_arguments)]
fn split_tiled_vjp<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    sched: &Schedule,
    y: &[T],
    mask: Option<MaskRef<'_>>,
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    width: usize,
    dispatch: bool,
    mut exec: Exec<'_>,
) {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let inner = shape.inner;
    let outer = shape.outer;
    let chunks = n.div_ceil(c);
    let rows = outer * inner;
    let stage = tiled_vjp_stage_len::<T>(shape, sched);
    let total_units = sched.units * chunks;
    let p_slots = wide_len::<T>(chunks * rows);
    let (p_raw, rest) = scratch.split_at_mut(p_slots);
    let partials = wide_slots::<T>(p_raw, chunks * rows);
    let p_ptr = SendPtr(partials.as_mut_ptr());
    let dx_ptr = SendPtr(dx.as_mut_ptr());

    // Pass 1: per-chunk per-column sums in `T::Wide`.
    run_flat_units(
        total_units,
        width,
        exec.reborrow(),
        dispatch,
        #[inline(always)]
        |_, u0, u1| {
            for idx in u0..u1 {
                let (tu, ch) = (idx / chunks, idx % chunks);
                let u = TiledUnit::new(shape, sched, tu);
                let j0 = ch * c;
                let j1 = (j0 + c).min(n);
                let ob = mask.as_ref().map_or(0, |m| m.outer.at(u.slab));
                let p_off = (u.slab * chunks + ch) * inner + u.col;
                // SAFETY: `(slab, ch, col..col+width)` spans lie inside `partials` (`chunks *
                // outer * inner`) and are disjoint across `(tu, ch)`.
                let dst = unsafe { slots(p_ptr, p_off, u.width) };
                tiled_chunk_vjp_reduce(spec.log, &u, j0, j1, y, dy, mask, ob, dst);
            }
        },
    );
    // SAFETY: Pass 1 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };

    if spec.log {
        let r_slots = wide_len::<T>(rows);
        let (r_raw, rest) = rest.split_at_mut(r_slots);
        let (_, staging) = rest.split_at_mut(tiled_stage_pad::<T>());
        let row_sums = fill(wide_slots::<T>(r_raw, rows), <T::Wide>::ZERO);
        for slab in 0..outer {
            let sm = &mut row_sums[slab * inner..(slab + 1) * inner];
            for ch in 0..chunks {
                let p = &p_init[(slab * chunks + ch) * inner..(slab * chunks + ch + 1) * inner];
                for (a, &v) in sm.iter_mut().zip(p) {
                    *a += v;
                }
            }
        }
        let st_ptr = SendPtr(staging.as_mut_ptr());
        run_flat_units(
            total_units,
            width,
            exec,
            dispatch,
            #[inline(always)]
            |task, u0, u1| {
                // SAFETY: `task < width <= staging.len() / stage`, disjoint per task.
                let tmp = unsafe { slots(st_ptr, task * stage, stage) };
                for idx in u0..u1 {
                    let (tu, ch) = (idx / chunks, idx % chunks);
                    let u = TiledUnit::new(shape, sched, tu);
                    let j0 = ch * c;
                    let j1 = (j0 + c).min(n);
                    let ob = mask.as_ref().map_or(0, |m| m.outer.at(u.slab));
                    let acc = &row_sums[u.slab * inner + u.col..u.slab * inner + u.col + u.width];
                    tiled_chunk_vjp_apply_log(&u, j0, j1, y, dy, mask, ob, acc, dx_ptr, tmp);
                }
            },
        );
    } else {
        let (r_vals, _) = rest.split_at_mut(rows);
        for slab in 0..outer {
            for i in 0..inner {
                let mut total = <T::Wide>::ZERO;
                for ch in 0..chunks {
                    total += p_init[(slab * chunks + ch) * inner + i];
                }
                r_vals[slab * inner + i].write(T::narrow(total));
            }
        }
        // SAFETY: every narrowed row dot was just written.
        let row_dots: &[T] = unsafe { init(r_vals) };
        run_flat_units(
            total_units,
            width,
            exec,
            dispatch,
            #[inline(always)]
            |_, u0, u1| {
                for idx in u0..u1 {
                    let (tu, ch) = (idx / chunks, idx % chunks);
                    let u = TiledUnit::new(shape, sched, tu);
                    let j0 = ch * c;
                    let j1 = (j0 + c).min(n);
                    let ob = mask.as_ref().map_or(0, |m| m.outer.at(u.slab));
                    let acc = &row_dots[u.slab * inner + u.col..u.slab * inner + u.col + u.width];
                    tiled_chunk_vjp_apply_plain(&u, j0, j1, y, dy, mask, ob, acc, dx_ptr);
                }
            },
        );
    }
}

/// Per-column VJP reduction (`sum(dy)` for `log`, `sum(y * dy)` otherwise) over `j0..j1` in
/// `T::Wide`, written into `dst` (length `u.width`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tiled_chunk_vjp_reduce<'a, T: Real>(
    log: bool,
    u: &TiledUnit,
    j0: usize,
    j1: usize,
    y: &[T],
    dy: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    dst: &'a mut [MaybeUninit<T::Wide>],
) -> &'a mut [T::Wide] {
    let w = u.width;
    let acc = fill(&mut dst[..w], <T::Wide>::ZERO);
    match mask {
        None => {
            if w == u.inner {
                let elems = (j1 - j0) * w;
                if log {
                    for gr in dy[u.at(j0)..u.at(j0) + elems].chunks_exact(w) {
                        for (a, &g) in acc.iter_mut().zip(gr) {
                            *a += g.widen();
                        }
                    }
                } else {
                    for (yr, gr) in y[u.at(j0)..u.at(j0) + elems]
                        .chunks_exact(w)
                        .zip(dy[u.at(j0)..u.at(j0) + elems].chunks_exact(w))
                    {
                        for ((a, &yv), &g) in acc.iter_mut().zip(yr).zip(gr) {
                            *a += yv.widen() * g.widen();
                        }
                    }
                }
            } else if log {
                for j in j0..j1 {
                    let gr = &dy[u.at(j)..u.at(j) + w];
                    for (a, &g) in acc.iter_mut().zip(gr) {
                        *a += g.widen();
                    }
                }
            } else {
                for j in j0..j1 {
                    let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                    for ((a, &yv), &g) in acc.iter_mut().zip(yr).zip(gr) {
                        *a += yv.widen() * g.widen();
                    }
                }
            }
        }
        Some(m) if matches!(m.inner, Map::Linear(1)) => {
            if log {
                for j in j0..j1 {
                    let gr = &dy[u.at(j)..u.at(j) + w];
                    let off = ob + j * m.axis_stride + u.col;
                    let mb = &m.data[off..off + w];
                    for ((a, &g), &kb) in acc.iter_mut().zip(gr).zip(mb) {
                        *a += if kb != 0 { g.widen() } else { <T::Wide>::ZERO };
                    }
                }
            } else {
                for j in j0..j1 {
                    let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                    let off = ob + j * m.axis_stride + u.col;
                    let mb = &m.data[off..off + w];
                    for (((a, &yv), &g), &kb) in acc.iter_mut().zip(yr).zip(gr).zip(mb) {
                        *a += if kb != 0 {
                            yv.widen() * g.widen()
                        } else {
                            <T::Wide>::ZERO
                        };
                    }
                }
            }
        }
        Some(m) => {
            for j in j0..j1 {
                let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                with_keep!(m.col_seg(u.col, w, j, ob), |keep| {
                    if log {
                        if let Some(bytes) = keep.bytes() {
                            for ((a, &g), &kb) in acc.iter_mut().zip(gr).zip(bytes) {
                                *a += if kb != 0 { g.widen() } else { <T::Wide>::ZERO };
                            }
                        } else {
                            for (k, (a, &g)) in acc.iter_mut().zip(gr).enumerate() {
                                *a += if keep.keep(k) {
                                    g.widen()
                                } else {
                                    <T::Wide>::ZERO
                                };
                            }
                        }
                    } else if let Some(bytes) = keep.bytes() {
                        for (((a, &yv), &g), &kb) in acc.iter_mut().zip(yr).zip(gr).zip(bytes) {
                            *a += if kb != 0 {
                                yv.widen() * g.widen()
                            } else {
                                <T::Wide>::ZERO
                            };
                        }
                    } else {
                        for (k, ((a, &yv), &g)) in acc.iter_mut().zip(yr).zip(gr).enumerate() {
                            *a += if keep.keep(k) {
                                yv.widen() * g.widen()
                            } else {
                                <T::Wide>::ZERO
                            };
                        }
                    }
                });
            }
        }
    }
    acc
}

/// Apply plain softmax VJP (`dx = keep ? y * (dy - dot) : 0`) to a tiled unit over `j0..j1`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tiled_chunk_vjp_apply_plain<T: Real>(
    u: &TiledUnit,
    j0: usize,
    j1: usize,
    y: &[T],
    dy: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    acc: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
) {
    let w = u.width;
    match mask {
        None => {
            for j in j0..j1 {
                let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                // SAFETY: distinct `(unit, j)` address disjoint spans inside `dx`.
                let dr = unsafe { slots(dx_ptr, u.at(j), w) };
                for (((slot, &yv), &g), &a) in dr.iter_mut().zip(yr).zip(gr).zip(acc.iter()) {
                    slot.write(yv * (g - a));
                }
            }
        }
        Some(m) if matches!(m.inner, Map::Linear(1)) => {
            for j in j0..j1 {
                let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                // SAFETY: distinct `(unit, j)` address disjoint spans inside `dx`.
                let dr = unsafe { slots(dx_ptr, u.at(j), w) };
                let off = ob + j * m.axis_stride + u.col;
                let mb = &m.data[off..off + w];
                for ((((slot, &yv), &g), &a), &kb) in
                    dr.iter_mut().zip(yr).zip(gr).zip(acc.iter()).zip(mb)
                {
                    slot.write(if kb != 0 { yv * (g - a) } else { T::ZERO });
                }
            }
        }
        Some(m) => {
            for j in j0..j1 {
                let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                // SAFETY: distinct `(unit, j)` address disjoint spans inside `dx`.
                let dr = unsafe { slots(dx_ptr, u.at(j), w) };
                with_keep!(m.col_seg(u.col, w, j, ob), |keep| {
                    if let Some(bytes) = keep.bytes() {
                        for ((((slot, &yv), &g), &a), &kb) in
                            dr.iter_mut().zip(yr).zip(gr).zip(acc.iter()).zip(bytes)
                        {
                            slot.write(if kb != 0 { yv * (g - a) } else { T::ZERO });
                        }
                    } else {
                        for (k, (((slot, &yv), &g), &a)) in
                            dr.iter_mut().zip(yr).zip(gr).zip(acc.iter()).enumerate()
                        {
                            slot.write(if keep.keep(k) { yv * (g - a) } else { T::ZERO });
                        }
                    }
                });
            }
        }
    }
}

/// Apply log-softmax VJP (`dx = keep ? dy - exp(y) * sum : 0`) to a tiled unit over `j0..j1`.
/// Batches `exp` across rows when `u.width == u.inner` and `stage` holds multiple rows.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tiled_chunk_vjp_apply_log<T: Real>(
    u: &TiledUnit,
    j0: usize,
    j1: usize,
    y: &[T],
    dy: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    acc: &[T::Wide],
    dx_ptr: SendPtr<MaybeUninit<T>>,
    stage: &mut [MaybeUninit<T>],
) {
    let w = u.width;
    let batch_j = if w == u.inner {
        (stage.len() / w).max(1)
    } else {
        1
    };
    if batch_j > 1 {
        let mut j = j0;
        while j < j1 {
            let bj = batch_j.min(j1 - j);
            let elems = bj * w;
            let y_batch = &y[u.at(j)..u.at(j) + elems];
            let g_batch = &dy[u.at(j)..u.at(j) + elems];
            // SAFETY: `w == u.inner`, contiguous inside slab, disjoint per `(unit, chunk)`.
            let d_batch = unsafe { slots(dx_ptr, u.at(j), elems) };
            let e_batch = exp_slots(y_batch, &mut stage[..elems]);
            match mask {
                None => {
                    for ((d_row, g_row), e_row) in d_batch
                        .chunks_exact_mut(w)
                        .zip(g_batch.chunks_exact(w))
                        .zip(e_batch.chunks_exact(w))
                    {
                        for (((slot, &g), &e), &a) in
                            d_row.iter_mut().zip(g_row).zip(e_row).zip(acc.iter())
                        {
                            slot.write(T::narrow(g.widen() - e.widen() * a));
                        }
                    }
                }
                Some(m) if matches!(m.inner, Map::Linear(1)) => {
                    for (dj, ((d_row, g_row), e_row)) in d_batch
                        .chunks_exact_mut(w)
                        .zip(g_batch.chunks_exact(w))
                        .zip(e_batch.chunks_exact(w))
                        .enumerate()
                    {
                        let off = ob + (j + dj) * m.axis_stride + u.col;
                        let mb = &m.data[off..off + w];
                        for ((((slot, &g), &e), &a), &kb) in d_row
                            .iter_mut()
                            .zip(g_row)
                            .zip(e_row)
                            .zip(acc.iter())
                            .zip(mb)
                        {
                            slot.write(if kb != 0 {
                                T::narrow(g.widen() - e.widen() * a)
                            } else {
                                T::ZERO
                            });
                        }
                    }
                }
                Some(m) => {
                    for (dj, ((d_row, g_row), e_row)) in d_batch
                        .chunks_exact_mut(w)
                        .zip(g_batch.chunks_exact(w))
                        .zip(e_batch.chunks_exact(w))
                        .enumerate()
                    {
                        with_keep!(m.col_seg(u.col, w, j + dj, ob), |keep| {
                            if let Some(bytes) = keep.bytes() {
                                for ((((slot, &g), &e), &a), &kb) in d_row
                                    .iter_mut()
                                    .zip(g_row)
                                    .zip(e_row)
                                    .zip(acc.iter())
                                    .zip(bytes)
                                {
                                    slot.write(if kb != 0 {
                                        T::narrow(g.widen() - e.widen() * a)
                                    } else {
                                        T::ZERO
                                    });
                                }
                            } else {
                                for (k, (((slot, &g), &e), &a)) in d_row
                                    .iter_mut()
                                    .zip(g_row)
                                    .zip(e_row)
                                    .zip(acc.iter())
                                    .enumerate()
                                {
                                    slot.write(if keep.keep(k) {
                                        T::narrow(g.widen() - e.widen() * a)
                                    } else {
                                        T::ZERO
                                    });
                                }
                            }
                        });
                    }
                }
            }
            j += bj;
        }
        return;
    }
    let exp_cap = log_vjp_exp_elems::<T>().min(stage.len());
    match mask {
        None => {
            if w == u.inner {
                let elems = (j1 - j0) * w;
                let y_span = &y[u.at(j0)..u.at(j0) + elems];
                let g_span = &dy[u.at(j0)..u.at(j0) + elems];
                // SAFETY: `w == u.inner`, contiguous inside slab, disjoint per `(unit, chunk)`.
                let d_span = unsafe { slots(dx_ptr, u.at(j0), elems) };
                for ((dr, yr), gr) in d_span
                    .chunks_exact_mut(w)
                    .zip(y_span.chunks_exact(w))
                    .zip(g_span.chunks_exact(w))
                {
                    let mut lo = 0;
                    while lo < w {
                        let m = exp_cap.min(w - lo);
                        let e = exp_slots(&yr[lo..lo + m], &mut stage[..m]);
                        for (((slot, &g), &ev), &a) in dr[lo..lo + m]
                            .iter_mut()
                            .zip(&gr[lo..lo + m])
                            .zip(e.iter())
                            .zip(&acc[lo..lo + m])
                        {
                            slot.write(T::narrow(g.widen() - ev.widen() * a));
                        }
                        lo += m;
                    }
                }
            } else {
                for j in j0..j1 {
                    let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                    // SAFETY: distinct `(unit, j)` address disjoint spans inside `dx`.
                    let dr = unsafe { slots(dx_ptr, u.at(j), w) };
                    let mut lo = 0;
                    while lo < w {
                        let m = exp_cap.min(w - lo);
                        let e = exp_slots(&yr[lo..lo + m], &mut stage[..m]);
                        for (((slot, &g), &ev), &a) in dr[lo..lo + m]
                            .iter_mut()
                            .zip(&gr[lo..lo + m])
                            .zip(e.iter())
                            .zip(&acc[lo..lo + m])
                        {
                            slot.write(T::narrow(g.widen() - ev.widen() * a));
                        }
                        lo += m;
                    }
                }
            }
        }
        Some(m) if matches!(m.inner, Map::Linear(1)) => {
            for j in j0..j1 {
                let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                // SAFETY: distinct `(unit, j)` address disjoint spans inside `dx`.
                let dr = unsafe { slots(dx_ptr, u.at(j), w) };
                let off = ob + j * m.axis_stride + u.col;
                let mb = &m.data[off..off + w];
                let mut lo = 0;
                while lo < w {
                    let chunk = exp_cap.min(w - lo);
                    let e = exp_slots(&yr[lo..lo + chunk], &mut stage[..chunk]);
                    for ((((slot, &g), &ev), &a), &kb) in dr[lo..lo + chunk]
                        .iter_mut()
                        .zip(&gr[lo..lo + chunk])
                        .zip(e.iter())
                        .zip(&acc[lo..lo + chunk])
                        .zip(&mb[lo..lo + chunk])
                    {
                        slot.write(if kb != 0 {
                            T::narrow(g.widen() - ev.widen() * a)
                        } else {
                            T::ZERO
                        });
                    }
                    lo += chunk;
                }
            }
        }
        Some(m) => {
            for j in j0..j1 {
                let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
                // SAFETY: distinct `(unit, j)` address disjoint spans inside `dx`.
                let dr = unsafe { slots(dx_ptr, u.at(j), w) };
                with_keep!(m.col_seg(u.col, w, j, ob), |keep| {
                    let mut lo = 0;
                    while lo < w {
                        let chunk = exp_cap.min(w - lo);
                        let e = exp_slots(&yr[lo..lo + chunk], &mut stage[..chunk]);
                        let kc = keep.sub(lo, chunk);
                        if let Some(bytes) = kc.bytes() {
                            for ((((slot, &g), &ev), &a), &kb) in dr[lo..lo + chunk]
                                .iter_mut()
                                .zip(&gr[lo..lo + chunk])
                                .zip(e.iter())
                                .zip(&acc[lo..lo + chunk])
                                .zip(bytes)
                            {
                                slot.write(if kb != 0 {
                                    T::narrow(g.widen() - ev.widen() * a)
                                } else {
                                    T::ZERO
                                });
                            }
                        } else {
                            for (k, (((slot, &g), &ev), &a)) in dr[lo..lo + chunk]
                                .iter_mut()
                                .zip(&gr[lo..lo + chunk])
                                .zip(e.iter())
                                .zip(&acc[lo..lo + chunk])
                                .enumerate()
                            {
                                slot.write(if kc.keep(k) {
                                    T::narrow(g.widen() - ev.widen() * a)
                                } else {
                                    T::ZERO
                                });
                            }
                        }
                        lo += chunk;
                    }
                });
            }
        }
    }
}

/// Whole-unit short tiled VJP (`axis_len <= chunk_elems`): shares the hoisted-mask reduction and
/// apply helpers with [`tiled_long_vjp`], padding the `exp` staging buffer away from `acc` to
/// prevent 4 KiB aliasing on page-multiple column blocks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tiled_short_vjp<T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    y: &[T],
    dy: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    dx_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
) {
    let w = u.width;
    let wlen = wide_len::<T>(u.block);
    let (acc_raw, rest) = region.split_at_mut(wlen);
    let acc_slots = &mut wide_slots::<T>(acc_raw, u.block)[..w];
    let acc = tiled_chunk_vjp_reduce(spec.log, u, 0, u.axis_len, y, dy, mask, ob, acc_slots);
    if spec.log {
        let (_, stage) = rest.split_at_mut(tiled_stage_pad::<T>());
        tiled_chunk_vjp_apply_log(u, 0, u.axis_len, y, dy, mask, ob, acc, dx_ptr, stage);
    } else {
        let acc = T::narrow_in_place(acc);
        tiled_chunk_vjp_apply_plain(u, 0, u.axis_len, y, dy, mask, ob, acc, dx_ptr);
    }
}

/// Whole-unit long tiled VJP: runs the same per-chunk helpers as [`split_tiled_vjp`] and merges
/// chunk partials in ascending order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tiled_long_vjp<T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    y: &[T],
    dy: &[T],
    mask: Option<MaskRef<'_>>,
    ob: usize,
    dx_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
) {
    let c = chunk_elems::<T>();
    let w = u.width;
    let wlen = wide_len::<T>(u.block);
    let (acc_raw, rest) = region.split_at_mut(wlen);
    let (chunk_raw, rest) = rest.split_at_mut(wlen);
    let acc = &mut wide_zeros::<T>(acc_raw, u.block)[..w];
    let chunk_acc = &mut wide_slots::<T>(chunk_raw, u.block)[..w];
    let mut j0 = 0;
    while j0 < u.axis_len {
        let j1 = (j0 + c).min(u.axis_len);
        let p = tiled_chunk_vjp_reduce(spec.log, u, j0, j1, y, dy, mask, ob, chunk_acc);
        for (a, &v) in acc.iter_mut().zip(p.iter()) {
            *a += v;
        }
        j0 = j1;
    }
    if spec.log {
        let (_, stage) = rest.split_at_mut(tiled_stage_pad::<T>());
        tiled_chunk_vjp_apply_log(u, 0, u.axis_len, y, dy, mask, ob, acc, dx_ptr, stage);
    } else {
        let acc = T::narrow_in_place(acc);
        tiled_chunk_vjp_apply_plain(u, 0, u.axis_len, y, dy, mask, ob, acc, dx_ptr);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn contiguous_vjp_plain<'m, T: Real>(
    n: usize,
    r0: usize,
    y: &[T],
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    seg: impl Fn(usize) -> Seg<'m>,
) {
    let c = chunk_elems::<T>();
    let rows = y.chunks(n).zip(dy.chunks(n)).zip(dx.chunks_mut(n));
    for (k, ((yr, gr), dr)) in rows.enumerate() {
        with_keep!(seg(r0 + k), |keep| {
            let dot = T::narrow(zip_row_sum(yr, gr, c, keep, |ok, y, g| {
                if ok {
                    y.widen() * g.widen()
                } else {
                    <T::Wide>::ZERO
                }
            }));
            plain_vjp_apply(yr, gr, dr, dot, keep);
        });
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn contiguous_vjp_log<'m, T: Real>(
    n: usize,
    r0: usize,
    y: &[T],
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    seg: impl Fn(usize) -> Seg<'m>,
) {
    let c = chunk_elems::<T>();
    let exp_cap = log_vjp_exp_elems::<T>();
    let rows = y.chunks(n).zip(dy.chunks(n)).zip(dx.chunks_mut(n));
    if n > c {
        for (k, ((yr, gr), dr)) in rows.enumerate() {
            with_keep!(seg(r0 + k), |keep| {
                let sm = zip_row_sum(gr, gr, c, keep, |ok, g, _| {
                    if ok {
                        g.widen()
                    } else {
                        <T::Wide>::ZERO
                    }
                });
                let mut lo = 0;
                while lo < n {
                    let w = exp_cap.min(n - lo);
                    let e = exp_slots(&yr[lo..lo + w], &mut tmp[..w]);
                    log_vjp_apply(e, &gr[lo..lo + w], &mut dr[lo..lo + w], sm, keep.sub(lo, w));
                    lo += w;
                }
            });
        }
        return;
    }
    if n >= exp_cap {
        for (k, ((yr, gr), dr)) in rows.enumerate() {
            with_keep!(seg(r0 + k), |keep| {
                let sm = zip_sum(
                    gr,
                    gr,
                    keep,
                    |ok, g, _| {
                        if ok {
                            g.widen()
                        } else {
                            <T::Wide>::ZERO
                        }
                    },
                );
                let mut lo = 0;
                while lo < n {
                    let w = exp_cap.min(n - lo);
                    let e = exp_slots(&yr[lo..lo + w], &mut tmp[..w]);
                    log_vjp_apply(e, &gr[lo..lo + w], &mut dr[lo..lo + w], sm, keep.sub(lo, w));
                    lo += w;
                }
            });
        }
        return;
    }
    let batch_rows = (log_vjp_batch_elems::<T>() / n).max(1);
    let batch_elems = batch_rows * n;
    let mut base_row = r0;
    for ((yb, dyb), dxb) in y
        .chunks(batch_elems)
        .zip(dy.chunks(batch_elems))
        .zip(dx.chunks_mut(batch_elems))
    {
        let e = exp_slots(yb, &mut tmp[..yb.len()]);
        for (k, ((er, gr), dr)) in e
            .chunks(n)
            .zip(dyb.chunks(n))
            .zip(dxb.chunks_mut(n))
            .enumerate()
        {
            with_keep!(seg(base_row + k), |keep| {
                let sm = zip_sum(
                    gr,
                    gr,
                    keep,
                    |ok, g, _| {
                        if ok {
                            g.widen()
                        } else {
                            <T::Wide>::ZERO
                        }
                    },
                );
                log_vjp_apply(er, gr, dr, sm, keep);
            });
        }
        base_row += yb.len() / n;
    }
}

/// `dx = keep ? dy - exp(y) * sum : 0` over one run.
#[inline(always)]
fn log_vjp_apply<'m, T: Real>(
    e: &[T],
    gr: &[T],
    dr: &mut [MaybeUninit<T>],
    sm: T::Wide,
    keep: impl MaskRun<'m>,
) {
    if let Some(bytes) = keep.bytes() {
        for (((slot, &g), &e), &kb) in dr.iter_mut().zip(gr).zip(e).zip(bytes) {
            slot.write(if kb != 0 {
                T::narrow(g.widen() - e.widen() * sm)
            } else {
                T::ZERO
            });
        }
    } else {
        for (j, ((slot, &g), &e)) in dr.iter_mut().zip(gr).zip(e).enumerate() {
            slot.write(if keep.keep(j) {
                T::narrow(g.widen() - e.widen() * sm)
            } else {
                T::ZERO
            });
        }
    }
}

/// The mask run of contiguous row `o`, or [`Seg::All`] without a mask.
#[inline(always)]
fn row_seg<'m>(mask: &Option<MaskRef<'m>>, o: usize, n: usize) -> Seg<'m> {
    match mask {
        None => Seg::All,
        Some(m) => m.row_seg(o, n),
    }
}

/// The mask run of columns `col..col + w` at axis index `j`, or [`Seg::All`].
#[inline(always)]
fn col_seg<'m>(mask: &Option<MaskRef<'m>>, col: usize, w: usize, j: usize, ob: usize) -> Seg<'m> {
    match mask {
        None => Seg::All,
        Some(m) => m.col_seg(col, w, j, ob),
    }
}

/// Test-only undispatched mirror of [`softmax_row_vjp`] (`dispatch = false`) used to assert
/// exact bitwise identity between runtime SIMD dispatch on and off.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn softmax_row_vjp_undispatched<T: RowFloat>(
    spec: SoftmaxRow,
    shape: AxisShape,
    y: &[T],
    mask: Option<MaskRef<'_>>,
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    mut exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let len = check::<T>(shape, &[y.len(), dy.len()], dx.len(), mask.as_ref())?;
    if len == 0 {
        return Ok(());
    }
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let class = if spec.log {
        KernelClass::Transcendental
    } else {
        KernelClass::Reduce
    };
    if !exec.is_serial() && n > c && n > split_min_elems::<T>() {
        let est = if spec.log {
            KernelClass::Transcendental.estimate(len)
        } else {
            KernelClass::Reduce.estimate(len) + KernelClass::Map.estimate(len)
        };
        let width = split_width(&exec, est, 2);
        if sched.units < width {
            let (fixed, stage) = split_scratch_parts::<T>(spec, shape, SoftmaxEntry::Vjp, &sched);
            let min_need = if stage == 0 {
                fixed
            } else {
                fixed.saturating_add(2usize.saturating_mul(stage))
            };
            if scratch.len() >= min_need {
                let task_cap = (scratch.len() - fixed)
                    .checked_div(stage)
                    .unwrap_or(usize::MAX);
                let chunks = n.div_ceil(c);
                let total_units = sched.units * chunks;
                let eff_width = width.min(task_cap).min(total_units);
                if eff_width > sched.units {
                    if shape.inner == 1 {
                        split_contiguous_vjp(
                            spec,
                            shape,
                            y,
                            mask,
                            dy,
                            dx,
                            scratch,
                            eff_width,
                            false,
                            exec.reborrow(),
                        );
                    } else {
                        split_tiled_vjp(
                            spec,
                            shape,
                            &sched,
                            y,
                            mask,
                            dy,
                            dx,
                            scratch,
                            eff_width,
                            false,
                            exec.reborrow(),
                        );
                    }
                    return Ok(());
                }
            }
        }
    }
    let per = per_task::<T>(spec, shape, SoftmaxEntry::Vjp, &sched);
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    run_units(
        sched.units,
        len,
        class,
        per,
        scratch.len(),
        exec,
        false,
        |task, u0, u1| {
            // SAFETY: as in `softmax_row_vjp`.
            let tmp = unsafe { slots(s_ptr, task * per, per) };
            for u in u0..u1 {
                if shape.inner == 1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    let (a, b) = (r0 * n, r1 * n);
                    // SAFETY: as in `softmax_row_vjp`.
                    let dxg = unsafe { slots(dx_ptr, a, b - a) };
                    let (yg, dyg) = (&y[a..b], &dy[a..b]);
                    if spec.log {
                        contiguous_vjp_log(n, r0, yg, dyg, dxg, tmp, |o| row_seg(&mask, o, n));
                    } else {
                        contiguous_vjp_plain(n, r0, yg, dyg, dxg, |o| row_seg(&mask, o, n));
                    }
                } else {
                    let unit = TiledUnit::new(shape, &sched, u);
                    let ob = match &mask {
                        None => 0,
                        Some(m) => m.outer.at(unit.slab),
                    };
                    if n > c {
                        tiled_long_vjp(spec, &unit, y, dy, mask, ob, dx_ptr, tmp);
                    } else {
                        tiled_short_vjp(spec, &unit, y, dy, mask, ob, dx_ptr, tmp);
                    }
                }
            }
        },
    )
    .map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
}
