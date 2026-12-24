//! `SoftmaxRow`: forward and VJP of softmax / log-softmax, optionally masked.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use super::{
    chunk_elems, elements, fill, init, nan_max, run_units, slots, with_keep, AxisShape, MaskRef,
    RowFloat, Schedule, Seg, SoftmaxEntry, SoftmaxRow,
};
use crate::error::SoftmaxError;
use crate::real::{lane_sum, Real};

/// `exp` dominates the forward; the VJP is a reduction plus a map (the log VJP has one `exp`).
const FORWARD_CLASS: KernelClass = KernelClass::Transcendental;

/// `T` scratch slots needed to hold `n` aligned `f64` accumulators.
///
/// `f64` needs `n` slots; `f32` needs `2 * n + 1` so any 4-byte-aligned `&mut [MaybeUninit<f32>]`
/// always contains an 8-byte-aligned `[MaybeUninit<f64>]` subslice of length `n`.
const fn f64_acc_slots<T>(n: usize) -> usize {
    if core::mem::size_of::<T>() >= core::mem::size_of::<f64>()
        && core::mem::align_of::<T>() >= core::mem::align_of::<f64>()
    {
        n
    } else {
        let ratio = core::mem::size_of::<f64>() / core::mem::size_of::<T>();
        n * ratio + (ratio - 1)
    }
}

/// Scratch elements one task of `entry` needs.
fn per_task<T>(spec: SoftmaxRow, shape: AxisShape, entry: SoftmaxEntry, s: &Schedule) -> usize {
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
            SoftmaxEntry::Forward => (3 + log) * s.block,
            SoftmaxEntry::Vjp => f64_acc_slots::<T>(s.block) + log * s.block,
        }
    }
}

/// Elements of caller scratch `entry` of `spec` needs over `shape` when its [`Exec`] has the
/// given `budget`.
///
/// Contiguous rows (`inner == 1`): the forward stages one group of whole short rows (or one
/// [`ROW_CHUNK_BYTES`](super::ROW_CHUNK_BYTES) chunk of a long row) per task; the VJP needs
/// that only for `log`. Tiled rows: `3` (`4` with `log`) block-width rows per task for the
/// forward; for the VJP, enough `T` slots for one block-width row of aligned `f64`
/// accumulators (`block` for `f64`, `2 * block + 1` for `f32`), plus `block` slots with `log`.
/// A zero-element shape needs none.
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

/// `log(v)` through the vector kernel, so it rounds as the `log` of every other path.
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

/// NaN-propagating max of `n` terms over eight independent lanes (a single running max is a
/// loop-carried compare-select chain, one element per latency). A maximum is exact, so the
/// lanes give the value of the serial fold; with a `NaN` among the terms the result is `NaN`.
#[inline(always)]
fn row_max<T: Real>(n: usize, f: impl Fn(usize) -> T) -> T {
    let mut acc = [T::NEG_INFINITY; 8];
    let body = n - n % 8;
    let mut j = 0;
    while j < body {
        for (k, a) in acc.iter_mut().enumerate() {
            *a = nan_max(*a, f(j + k));
        }
        j += 8;
    }
    for (k, a) in acc.iter_mut().enumerate().take(n - body) {
        *a = nan_max(*a, f(body + k));
    }
    nan_max(
        nan_max(nan_max(acc[0], acc[1]), nan_max(acc[2], acc[3])),
        nan_max(nan_max(acc[4], acc[5]), nan_max(acc[6], acc[7])),
    )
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
                    let ob = mask.as_ref().map_or(0, |m| m.outer.at(unit.slab));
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
        for (sr, er) in s.chunks_mut(n).zip(e.chunks(n)) {
            let sum = clamp_sum(lane_sum(n, |j| er[j]));
            finish_row(spec, sr, sum);
        }
    } else {
        for er in e.chunks_mut(n) {
            let sum = clamp_sum(lane_sum(n, |j| er[j]));
            finish_row(spec, er, sum);
        }
    }
}

/// `sr = x' - m'` for one short row, `x'` the masked row.
#[inline(always)]
fn shift_row<T: Real>(xr: &[T], sr: &mut [MaybeUninit<T>], keep: impl Fn(usize) -> bool) {
    let xm = |j: usize| if keep(j) { xr[j] } else { T::NEG_INFINITY };
    let m = clamp_max(row_max(xr.len(), xm));
    for (j, slot) in sr.iter_mut().enumerate() {
        slot.write(xm(j) - m);
    }
}

/// One long row: max pass, then chunk by chunk shift, `exp` and partial sum, then finish.
#[inline(always)]
fn long_row_forward<T: Real>(
    spec: SoftmaxRow,
    c: usize,
    xr: &[T],
    yr: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    keep: impl Fn(usize) -> bool,
) {
    let n = xr.len();
    let xm = |j: usize| if keep(j) { xr[j] } else { T::NEG_INFINITY };
    let m = clamp_max(row_max(n, xm));
    let mut total = T::ZERO;
    let mut lo = 0;
    while lo < n {
        let w = c.min(n - lo);
        let t = &mut tmp[..w];
        let partial = if spec.log {
            for (j, slot) in yr[lo..lo + w].iter_mut().enumerate() {
                slot.write(xm(lo + j) - m);
            }
            // SAFETY: every slot of the chunk was just written.
            let s = unsafe { init(&mut yr[lo..lo + w]) };
            let e = exp_slots(s, t);
            lane_sum(w, |j| e[j])
        } else {
            for (j, slot) in t.iter_mut().enumerate() {
                slot.write(xm(lo + j) - m);
            }
            // SAFETY: every slot of `t` was just written.
            let s = unsafe { init(t) };
            let e = exp_slots(s, &mut yr[lo..lo + w]);
            lane_sum(w, |j| e[j])
        };
        total += partial;
        lo += w;
    }
    // SAFETY: every chunk of the row was written above.
    let yr = unsafe { init(yr) };
    finish_row(spec, yr, clamp_sum(total));
}

/// E2 of one row: `y = e * (1 / sum')` in place, or `y = s - log(sum')` in place.
///
/// The plain variant multiplies by the reciprocal of the sum, as PyTorch's CPU softmax does: a
/// per-element divide costs more than the `exp` pass on the measured cores, and the result is
/// within one extra rounding of the true quotient `e / sum'`.
#[inline(always)]
fn finish_row<T: Real>(spec: SoftmaxRow, row: &mut [T], sum: T) {
    if spec.log {
        let ls = log1(sum);
        for v in row {
            *v = *v - ls;
        }
    } else {
        let r = T::ONE / sum;
        for v in row {
            *v = *v * r;
        }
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
    let (sm, rest) = rest.split_at_mut(u.block);
    let (tmp, rest) = rest.split_at_mut(u.block);
    let mx = fill(&mut mx[..w], T::NEG_INFINITY);
    for j in 0..u.axis_len {
        let xr = &x[u.at(j)..u.at(j) + w];
        with_keep!(seg(j), |keep| {
            for (k, m) in mx.iter_mut().enumerate() {
                *m = nan_max(*m, if keep(k) { xr[k] } else { T::NEG_INFINITY });
            }
        });
    }
    for m in mx.iter_mut() {
        *m = clamp_max(*m);
    }
    let sm = fill(&mut sm[..w], T::ZERO);
    let tmp = &mut tmp[..w];
    for j in 0..u.axis_len {
        let xr = &x[u.at(j)..u.at(j) + w];
        // SAFETY: `at(j) + w <= len` (the block lies inside its slab), distinct `(unit, j)`
        // address disjoint spans, and each unit belongs to one task.
        let yr = unsafe { slots(y_ptr, u.at(j), w) };
        // The shifted row goes to `y` for `log` (finished in place, so the mask is read in
        // two passes, not three), to `tmp` otherwise (`exp` lands in `y`).
        let (s_dst, e_dst) = if spec.log {
            (&mut *yr, &mut rest[..w])
        } else {
            (&mut *tmp, &mut *yr)
        };
        with_keep!(seg(j), |keep| {
            for (k, slot) in s_dst.iter_mut().enumerate() {
                slot.write(if keep(k) { xr[k] } else { T::NEG_INFINITY } - mx[k]);
            }
        });
        // SAFETY: every slot of `s_dst` was just written.
        let s = unsafe { init(s_dst) };
        let e = exp_slots(s, e_dst);
        for (a, &v) in sm.iter_mut().zip(e.iter()) {
            *a += v;
        }
    }
    for a in sm.iter_mut() {
        *a = clamp_sum(*a);
    }
    if spec.log {
        let ls = &mut rest[..w];
        assert!(T::log_into(sm, ls), "equal lengths");
        // SAFETY: `log_into` returned `true`, so every slot of `ls` was written.
        let ls = unsafe { init(ls) };
        for j in 0..u.axis_len {
            // SAFETY: as in the exp pass; that pass initialized every slot of the row.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &l) in yr.iter_mut().zip(ls.iter()) {
                *v = *v - l;
            }
        }
    } else {
        // Multiply by the reciprocal, as `finish_row`.
        for a in sm.iter_mut() {
            *a = T::ONE / *a;
        }
        for j in 0..u.axis_len {
            // SAFETY: as in the exp pass; the exp pass initialized every slot of the row.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &r) in yr.iter_mut().zip(sm.iter()) {
                *v = *v * r;
            }
        }
    }
}

// ---------------------------------------------------------------------------- VJP

/// VJP of [`softmax_row_forward`] from its output `y`: `dx = y * (dy - sum(y * dy))`, or with
/// `spec.log`, `dx = dy - exp(y) * sum(dy)`.
///
/// The row reductions widen `f32` inputs to `f64`, accumulate in `f64`, and cast the reduced
/// sum back to `T` once before forming `dx` (module docs). With `mask` (the forward's mask),
/// the sums run over kept entries only and a masked entry gets an exact `0`. `dx` may be
/// uninitialized and is fully written; `scratch` is sized by [`softmax_row_scratch_len`] with
/// [`SoftmaxEntry::Vjp`].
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
                    let ob = mask.as_ref().map_or(0, |m| m.outer.at(unit.slab));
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
                let dot = T::from_f64(row_sum(n, c, |j| {
                    if keep(j) {
                        yr[j].to_f64() * gr[j].to_f64()
                    } else {
                        0.0
                    }
                }));
                for (j, slot) in dr.iter_mut().enumerate() {
                    slot.write(if keep(j) {
                        yr[j] * (gr[j] - dot)
                    } else {
                        T::ZERO
                    });
                }
            });
        }
        return;
    }
    if n > c {
        for (k, ((yr, gr), dr)) in rows.enumerate() {
            with_keep!(seg(r0 + k), |keep| {
                let sm = T::from_f64(row_sum(
                    n,
                    c,
                    |j| {
                        if keep(j) {
                            gr[j].to_f64()
                        } else {
                            0.0
                        }
                    },
                ));
                let mut lo = 0;
                while lo < n {
                    let w = c.min(n - lo);
                    let e = exp_slots(&yr[lo..lo + w], &mut tmp[..w]);
                    log_vjp_apply(e, &gr[lo..lo + w], &mut dr[lo..lo + w], sm, |j| {
                        keep(lo + j)
                    });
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
            let sm = T::from_f64(lane_sum(n, |j| if keep(j) { gr[j].to_f64() } else { 0.0 }));
            log_vjp_apply(er, gr, dr, sm, keep);
        });
    }
}

/// `dx = keep ? dy - exp(y) * sum : 0` over one run.
#[inline(always)]
fn log_vjp_apply<T: Real>(
    e: &[T],
    gr: &[T],
    dr: &mut [MaybeUninit<T>],
    sm: T,
    keep: impl Fn(usize) -> bool,
) {
    for (j, slot) in dr.iter_mut().enumerate() {
        slot.write(if keep(j) { gr[j] - e[j] * sm } else { T::ZERO });
    }
}

/// Accumulate `w` `f64` values in `acc_raw` and narrow them back to `T` once in `acc_raw[..w]`.
fn accumulate_f64_into_t<T: Real>(
    acc_raw: &mut [MaybeUninit<T>],
    w: usize,
    accumulate: impl FnOnce(&mut [f64]),
) -> &mut [T] {
    let len = acc_raw.len();
    let ratio = core::mem::size_of::<f64>() / core::mem::size_of::<T>();
    let base = acc_raw.as_mut_ptr();
    let offset = base.align_offset(core::mem::align_of::<MaybeUninit<f64>>());
    assert!(
        offset < ratio,
        "scratch alignment offset exceeds f64/T ratio"
    );
    assert!(
        len >= offset + w * ratio,
        "f64 accumulator scratch too small"
    );
    {
        // SAFETY: `offset + w * ratio <= len` and `base.add(offset)` is aligned for
        // `MaybeUninit<f64>`, so the slice lies inside `acc_raw` with valid alignment.
        // `MaybeUninit<T>` and `MaybeUninit<f64>` have no validity invariants.
        let acc_slots = unsafe {
            core::slice::from_raw_parts_mut(base.add(offset).cast::<MaybeUninit<f64>>(), w)
        };
        let acc = fill(acc_slots, 0.0_f64);
        accumulate(acc);
    }
    if core::any::TypeId::of::<T>() != core::any::TypeId::of::<f64>() {
        // SAFETY: `acc` / `acc_slots` have been dropped and `base.add(offset)` holds `w`
        // initialized `f64` values inside `acc_raw`. For each `k` in `0..w`, we read element
        // `k` before writing `T` at `base.add(k)`. Because `size_of::<T>() <= size_of::<f64>()`
        // and `ratio >= 1`, every later read `m > k` starts at byte offset
        // `offset * size_of::<T>() + m * size_of::<f64>() >= (k + 1) * size_of::<f64>()
        // >= (k + 1) * size_of::<T>()`, so writes never overwrite unread accumulators.
        unsafe {
            let src = base.add(offset).cast::<f64>();
            for k in 0..w {
                let v = src.add(k).read();
                base.add(k).write(MaybeUninit::new(T::from_f64(v)));
            }
        }
    }
    // SAFETY: when `T` is `f64`, `offset == 0` and `fill` + `accumulate` already initialized
    // `acc_raw[..w]` as `T`; otherwise the loop above initialized every slot of `acc_raw[..w]`.
    unsafe { init(&mut acc_raw[..w]) }
}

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
    let (acc_raw, rest) = region.split_at_mut(f64_acc_slots::<T>(u.block));
    let acc = accumulate_f64_into_t(acc_raw, w, |acc| {
        for j in 0..u.axis_len {
            let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
            with_keep!(seg(j), |keep| {
                if spec.log {
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a += if keep(k) { gr[k].to_f64() } else { 0.0 };
                    }
                } else {
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a += if keep(k) {
                            yr[k].to_f64() * gr[k].to_f64()
                        } else {
                            0.0
                        };
                    }
                }
            });
        }
    });
    for j in 0..u.axis_len {
        let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
        // SAFETY: as in the tiled forward.
        let dr = unsafe { slots(dx_ptr, u.at(j), w) };
        if spec.log {
            let e = exp_slots(yr, &mut rest[..w]);
            with_keep!(seg(j), |keep| {
                for (k, slot) in dr.iter_mut().enumerate() {
                    slot.write(if keep(k) {
                        gr[k] - e[k] * acc[k]
                    } else {
                        T::ZERO
                    });
                }
            });
        } else {
            with_keep!(seg(j), |keep| {
                for (k, slot) in dr.iter_mut().enumerate() {
                    slot.write(if keep(k) {
                        yr[k] * (gr[k] - acc[k])
                    } else {
                        T::ZERO
                    });
                }
            });
        }
    }
}

/// The mask run of contiguous row `o`, or [`Seg::All`] without a mask.
#[inline(always)]
fn row_seg<'m>(mask: &Option<MaskRef<'m>>, o: usize, n: usize) -> Seg<'m> {
    mask.as_ref().map_or(Seg::All, |m| m.row_seg(o, n))
}

/// The mask run of columns `col..col + w` at axis index `j`, or [`Seg::All`].
#[inline(always)]
fn col_seg<'m>(mask: &Option<MaskRef<'m>>, col: usize, w: usize, j: usize, ob: usize) -> Seg<'m> {
    mask.as_ref().map_or(Seg::All, |m| m.col_seg(col, w, j, ob))
}
