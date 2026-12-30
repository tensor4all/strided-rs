//! `SoftmaxRow`: forward and VJP of softmax / log-softmax, optionally masked.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use super::{
    chunk_elems, elements, fill, init, nan_max, run_units, slots, with_keep, AxisShape, KeepAll,
    MaskRef, MaskRun, RowFloat, Schedule, Seg, SoftmaxEntry, SoftmaxRow,
};
use crate::error::SoftmaxError;
use crate::real::{lane_sum, lane_sum3, wide_len, Real};

/// `exp` dominates the forward; the VJP is a reduction plus a map (the log VJP has one `exp`).
const FORWARD_CLASS: KernelClass = KernelClass::Transcendental;

/// Scratch elements one task of `entry` needs.
fn per_task<T: Real>(
    spec: SoftmaxRow,
    shape: AxisShape,
    entry: SoftmaxEntry,
    s: &Schedule,
) -> usize {
    let log = usize::from(spec.log);
    if shape.inner == 1 {
        let c = chunk_elems::<T>();
        let span = if shape.axis_len <= c {
            s.blocks.min(shape.outer) * shape.axis_len
        } else {
            c
        };
        match entry {
            SoftmaxEntry::Forward => span,
            SoftmaxEntry::Vjp => log * span,
        }
    } else {
        match entry {
            SoftmaxEntry::Forward => 2 * s.block + wide_len::<T>(s.block),
            SoftmaxEntry::Vjp => wide_len::<T>(s.block) + log * s.block,
        }
    }
}

/// `len` zeroed `T::Wide` values inside `region` (`wide_len::<T>(len)` slots).
#[inline(always)]
fn wide_zeros<T: Real>(region: &mut [MaybeUninit<T>], len: usize) -> &mut [T::Wide] {
    debug_assert_eq!(region.len(), wide_len::<T>(len));
    let align = core::mem::align_of::<T::Wide>();
    let skip = (region.as_ptr() as usize).wrapping_neg() % align / core::mem::size_of::<T>();
    let region = &mut region[skip..];
    assert!(region.len() * core::mem::size_of::<T>() >= len * core::mem::size_of::<T::Wide>());
    // SAFETY: the start is aligned for `T::Wide`, the length was just checked, and
    // `MaybeUninit` imposes no validity requirement; the borrow of `region` is carried over.
    let wide = unsafe {
        core::slice::from_raw_parts_mut(region.as_mut_ptr().cast::<MaybeUninit<T::Wide>>(), len)
    };
    fill(wide, <T::Wide>::ZERO)
}

/// Elements of caller scratch `entry` of `spec` needs over `shape` when its [`Exec`] has the
/// given `budget`.
///
/// Contiguous rows (`inner == 1`): the forward stages one group of whole short rows (or one
/// [`ROW_CHUNK_BYTES`](super::ROW_CHUNK_BYTES) chunk of a long row) per task; the VJP needs
/// that only for `log`. Tiled rows: two block-width rows of `T` (the running max and the
/// temporary row) plus one `f64` running-sum row per task for the forward. The tiled VJP keeps
/// one `f64` sum per column (for `f32`, two elements per column plus one for alignment) and,
/// with `log`, one more block-width row. A zero-element shape needs none.
///
/// # Examples
///
/// ```
/// use strided_nn::row::{softmax_row_scratch_len, AxisShape, SoftmaxEntry, SoftmaxRow};
/// let shape = AxisShape { inner: 1, axis_len: 4, outer: 2 };
/// // Two short rows of four, staged together.
/// assert_eq!(softmax_row_scratch_len::<f32>(SoftmaxRow { log: false }, shape, SoftmaxEntry::Forward, 1), 8);
/// // The plain VJP of contiguous rows needs no scratch.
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
    let s = Schedule::of::<T>(shape, budget);
    s.scratch_len(per_task::<T>(spec, shape, entry, &s), budget)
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

/// Three sums of a row of `n` terms: eight lanes per chunk of `c`, chunks added in ascending
/// order (same order per component as three [`row_sum`] calls).
#[inline(always)]
pub(crate) fn row_sum3<T: Real>(n: usize, c: usize, f: impl Fn(usize) -> (T, T, T)) -> (T, T, T) {
    if n <= c {
        return lane_sum3(n, f);
    }
    let (mut s0, mut s1, mut s2) = (T::ZERO, T::ZERO, T::ZERO);
    let mut lo = 0;
    while lo < n {
        let m = c.min(n - lo);
        let (p0, p1, p2) = lane_sum3(m, |k| f(lo + k));
        s0 += p0;
        s1 += p1;
        s2 += p2;
        lo += m;
    }
    (s0, s1, s2)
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
    exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let len = check::<T>(shape, &[x.len()], y.len(), mask.as_ref())?;
    if len == 0 {
        return Ok(());
    }
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let per = per_task::<T>(spec, shape, SoftmaxEntry::Forward, &sched);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    let n = shape.axis_len;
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
                    tiled_forward(spec, &unit, x, y_ptr, tmp, |j| {
                        col_seg(&mask, unit.col, unit.width, j, ob)
                    });
                }
            }
        },
    )
    .map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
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

/// One long row: max pass, then chunk by chunk shift, `exp` and partial sum, then finish.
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
    let m = clamp_max(row_max(xr, keep));
    let mut total = <T::Wide>::ZERO;
    let mut lo = 0;
    while lo < n {
        let w = c.min(n - lo);
        let t = &mut tmp[..w];
        let kchunk = keep.sub(lo, w);
        let partial = if spec.log {
            shift_into(&xr[lo..lo + w], &mut yr[lo..lo + w], m, kchunk);
            // SAFETY: every slot of the chunk was just written.
            let s = unsafe { init(&mut yr[lo..lo + w]) };
            let e = exp_slots(s, t);
            zip_sum(e, e, KeepAll, |_, v, _| v.widen())
        } else {
            shift_into(&xr[lo..lo + w], t, m, kchunk);
            // SAFETY: every slot of `t` was just written.
            let s = unsafe { init(t) };
            let e = exp_slots(s, &mut yr[lo..lo + w]);
            zip_sum(e, e, KeepAll, |_, v, _| v.widen())
        };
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
    exec: Exec<'_>,
) -> Result<(), SoftmaxError> {
    let len = check::<T>(shape, &[y.len(), dy.len()], dx.len(), mask.as_ref())?;
    if len == 0 {
        return Ok(());
    }
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let per = per_task::<T>(spec, shape, SoftmaxEntry::Vjp, &sched);
    let class = if spec.log {
        KernelClass::Transcendental
    } else {
        KernelClass::Reduce
    };
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    let n = shape.axis_len;
    run_units(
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
                if shape.inner == 1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    let (a, b) = (r0 * n, r1 * n);
                    // SAFETY: as in the forward.
                    let dxg = unsafe { slots(dx_ptr, a, b - a) };
                    let (yg, dyg) = (&y[a..b], &dy[a..b]);
                    contiguous_vjp(spec, n, r0, yg, dyg, dxg, tmp, |o| row_seg(&mask, o, n));
                } else {
                    let unit = TiledUnit::new(shape, &sched, u);
                    let ob = match &mask {
                        None => 0,
                        Some(m) => m.outer.at(unit.slab),
                    };
                    tiled_vjp(spec, &unit, y, dy, dx_ptr, tmp, |j| {
                        col_seg(&mask, unit.col, unit.width, j, ob)
                    });
                }
            }
        },
    )
    .map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn contiguous_vjp<'m, T: Real>(
    spec: SoftmaxRow,
    n: usize,
    r0: usize,
    y: &[T],
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    seg: impl Fn(usize) -> Seg<'m>,
) {
    let c = chunk_elems::<T>();
    let rows = y.chunks(n).zip(dy.chunks(n)).zip(dx.chunks_mut(n));
    if !spec.log {
        for (k, ((yr, gr), dr)) in rows.enumerate() {
            with_keep!(seg(r0 + k), |keep| {
                let dot = T::narrow(zip_row_sum(yr, gr, c, keep, |ok, y, g| {
                    if ok {
                        y.widen() * g.widen()
                    } else {
                        <T::Wide>::ZERO
                    }
                }));
                if let Some(bytes) = keep.bytes() {
                    for (((slot, &y), &g), &kb) in dr.iter_mut().zip(yr).zip(gr).zip(bytes) {
                        slot.write(if kb != 0 { y * (g - dot) } else { T::ZERO });
                    }
                } else {
                    for (j, ((slot, &y), &g)) in dr.iter_mut().zip(yr).zip(gr).enumerate() {
                        slot.write(if keep.keep(j) { y * (g - dot) } else { T::ZERO });
                    }
                }
            });
        }
        return;
    }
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
                    let w = c.min(n - lo);
                    let e = exp_slots(&yr[lo..lo + w], &mut tmp[..w]);
                    log_vjp_apply(e, &gr[lo..lo + w], &mut dr[lo..lo + w], sm, keep.sub(lo, w));
                    lo += w;
                }
            });
        }
        return;
    }
    let e = exp_slots(y, &mut tmp[..y.len()]);
    for (k, ((er, gr), dr)) in e
        .chunks(n)
        .zip(dy.chunks(n))
        .zip(dx.chunks_mut(n))
        .enumerate()
    {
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
            log_vjp_apply(er, gr, dr, sm, keep);
        });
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

#[inline(always)]
fn tiled_vjp<'m, T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    y: &[T],
    dy: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
    seg: impl Fn(usize) -> Seg<'m>,
) {
    let w = u.width;
    let (acc, rest) = region.split_at_mut(wide_len::<T>(u.block));
    // The last block of a slab may be narrower than `u.block`; the region is sized for `u.block`.
    let acc = &mut wide_zeros::<T>(acc, u.block)[..w];
    for j in 0..u.axis_len {
        let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
        with_keep!(seg(j), |keep| {
            if spec.log {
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
                for (((a, &y), &g), &kb) in acc.iter_mut().zip(yr).zip(gr).zip(bytes) {
                    *a += if kb != 0 {
                        y.widen() * g.widen()
                    } else {
                        <T::Wide>::ZERO
                    };
                }
            } else {
                for (k, ((a, &y), &g)) in acc.iter_mut().zip(yr).zip(gr).enumerate() {
                    *a += if keep.keep(k) {
                        y.widen() * g.widen()
                    } else {
                        <T::Wide>::ZERO
                    };
                }
            }
        });
    }
    if spec.log {
        for j in 0..u.axis_len {
            let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
            // SAFETY: as in the tiled forward.
            let dr = unsafe { slots(dx_ptr, u.at(j), w) };
            let e = exp_slots(yr, &mut rest[..w]);
            with_keep!(seg(j), |keep| {
                if let Some(bytes) = keep.bytes() {
                    let terms = dr
                        .iter_mut()
                        .zip(gr)
                        .zip(e.iter())
                        .zip(acc.iter())
                        .zip(bytes);
                    for ((((slot, &g), &e), &a), &kb) in terms {
                        slot.write(if kb != 0 {
                            T::narrow(g.widen() - e.widen() * a)
                        } else {
                            T::ZERO
                        });
                    }
                } else {
                    let terms = dr.iter_mut().zip(gr).zip(e.iter()).zip(acc.iter());
                    for (k, (((slot, &g), &e), &a)) in terms.enumerate() {
                        slot.write(if keep.keep(k) {
                            T::narrow(g.widen() - e.widen() * a)
                        } else {
                            T::ZERO
                        });
                    }
                }
            });
        }
    } else {
        let acc = T::narrow_in_place(acc);
        for j in 0..u.axis_len {
            let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
            // SAFETY: as in the tiled forward.
            let dr = unsafe { slots(dx_ptr, u.at(j), w) };
            with_keep!(seg(j), |keep| {
                if let Some(bytes) = keep.bytes() {
                    let terms = dr.iter_mut().zip(yr).zip(gr).zip(acc.iter()).zip(bytes);
                    for ((((slot, &y), &g), &a), &kb) in terms {
                        slot.write(if kb != 0 { y * (g - a) } else { T::ZERO });
                    }
                } else {
                    let terms = dr.iter_mut().zip(yr).zip(gr).zip(acc.iter());
                    for (k, (((slot, &y), &g), &a)) in terms.enumerate() {
                        slot.write(if keep.keep(k) { y * (g - a) } else { T::ZERO });
                    }
                }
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
