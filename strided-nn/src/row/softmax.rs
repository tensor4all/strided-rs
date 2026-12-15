//! `SoftmaxRow`: forward and VJP of softmax / log-softmax, optionally masked.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use super::{
    chunk_elems, elements, fill, init, nan_max, run_units, slots, AxisShape, MaskRef, RowFloat,
    Schedule, SoftmaxEntry, SoftmaxRow,
};
use crate::error::SoftmaxError;
use crate::real::{lane_sum, Real};

/// `exp` dominates the forward; the VJP is a reduction plus a map (the log VJP has one `exp`).
const FORWARD_CLASS: KernelClass = KernelClass::Transcendental;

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
        let rows = match entry {
            SoftmaxEntry::Forward => 3 + log,
            SoftmaxEntry::Vjp => 1 + log,
        };
        rows * s.block
    }
}

/// Elements of caller scratch `entry` of `spec` needs over `shape` when its [`Exec`] has the
/// given `budget`.
///
/// Contiguous rows (`inner == 1`): the forward stages one group of whole short rows (or one
/// [`ROW_CHUNK_BYTES`](super::ROW_CHUNK_BYTES) chunk of a long row) per task; the VJP needs
/// that only for `log`. Tiled rows: `3` (`4` with `log`) block-width rows per task for the
/// forward, `1` (`2` with `log`) for the VJP. A zero-element shape needs none.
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

/// NaN-propagating max of `n` terms.
#[inline(always)]
fn row_max<T: Real>(n: usize, f: impl Fn(usize) -> T) -> T {
    let mut m = T::NEG_INFINITY;
    for j in 0..n {
        m = nan_max(m, f(j));
    }
    m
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
                    match &mask {
                        None => contiguous_forward(spec, n, r0, xg, yg, tmp, |_, _| true),
                        Some(m) => contiguous_forward(spec, n, r0, xg, yg, tmp, |o, j| {
                            m.keep(m.base(0, o) + j * m.axis_stride)
                        }),
                    }
                } else {
                    let unit = TiledUnit::new(shape, &sched, u);
                    match &mask {
                        None => tiled_forward(spec, &unit, x, y_ptr, tmp, |_, _| true),
                        Some(m) => {
                            let ob = m.outer.at(unit.slab);
                            tiled_forward(spec, &unit, x, y_ptr, tmp, |k, j| {
                                m.keep(m.inner.at(unit.col + k) + j * m.axis_stride + ob)
                            })
                        }
                    }
                }
            }
        },
    )
    .map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
}

/// Rows `r0..` of a contiguous group: `x`/`y` hold whole rows of `n`. `keep(o, j)`.
fn contiguous_forward<T: Real>(
    spec: SoftmaxRow,
    n: usize,
    r0: usize,
    x: &[T],
    y: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    keep: impl Fn(usize, usize) -> bool,
) {
    let c = chunk_elems::<T>();
    let rows = x.len() / n;
    let xm = |o: usize, xr: &[T], j: usize| if keep(o, j) { xr[j] } else { T::NEG_INFINITY };
    if n > c {
        // Long rows: one row per unit, three exact passes over `x`, chunk partials in order.
        for (k, (xr, yr)) in x.chunks(n).zip(y.chunks_mut(n)).enumerate() {
            let o = r0 + k;
            let m = clamp_max(row_max(n, |j| xm(o, xr, j)));
            let mut total = T::ZERO;
            let mut lo = 0;
            while lo < n {
                let w = c.min(n - lo);
                let t = &mut tmp[..w];
                let partial = if spec.log {
                    for (j, slot) in yr[lo..lo + w].iter_mut().enumerate() {
                        slot.write(xm(o, xr, lo + j) - m);
                    }
                    // SAFETY: every slot of the chunk was just written.
                    let s = unsafe { init(&mut yr[lo..lo + w]) };
                    let e = exp_slots(s, t);
                    lane_sum(w, |j| e[j])
                } else {
                    for (j, slot) in t.iter_mut().enumerate() {
                        slot.write(xm(o, xr, lo + j) - m);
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
        let o = r0 + k;
        let m = clamp_max(row_max(n, |j| xm(o, xr, j)));
        for (j, slot) in sr.iter_mut().enumerate() {
            slot.write(xm(o, xr, j) - m);
        }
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

/// E2 of one row: `y = e / sum'` in place, or `y = s - log(sum')` in place.
#[inline(always)]
fn finish_row<T: Real>(spec: SoftmaxRow, row: &mut [T], sum: T) {
    if spec.log {
        let ls = log1(sum);
        for v in row {
            *v = *v - ls;
        }
    } else {
        for v in row {
            *v = *v / sum;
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

/// One tiled unit; `keep(k, j)` for column `col + k`, axis index `j`.
fn tiled_forward<T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    x: &[T],
    y_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
    keep: impl Fn(usize, usize) -> bool,
) {
    let w = u.width;
    let (mx, rest) = region.split_at_mut(u.block);
    let (sm, rest) = rest.split_at_mut(u.block);
    let (tmp, rest) = rest.split_at_mut(u.block);
    let mx = fill(&mut mx[..w], T::NEG_INFINITY);
    let xm = |xr: &[T], k: usize, j: usize| if keep(k, j) { xr[k] } else { T::NEG_INFINITY };
    for j in 0..u.axis_len {
        let xr = &x[u.at(j)..u.at(j) + w];
        for (k, m) in mx.iter_mut().enumerate() {
            *m = nan_max(*m, xm(xr, k, j));
        }
    }
    for m in mx.iter_mut() {
        *m = clamp_max(*m);
    }
    let sm = fill(&mut sm[..w], T::ZERO);
    let tmp = &mut tmp[..w];
    for j in 0..u.axis_len {
        let xr = &x[u.at(j)..u.at(j) + w];
        for (k, slot) in tmp.iter_mut().enumerate() {
            slot.write(xm(xr, k, j) - mx[k]);
        }
        // SAFETY: every slot of `tmp` was just written.
        let s = unsafe { init(tmp) };
        // SAFETY: `at(j) + w <= len` (the block lies inside its slab), distinct `(unit, j)`
        // address disjoint spans, and each unit belongs to one task.
        let yr = unsafe { slots(y_ptr, u.at(j), w) };
        let e = if spec.log {
            exp_slots(s, &mut rest[..w])
        } else {
            exp_slots(s, yr)
        };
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
            let xr = &x[u.at(j)..u.at(j) + w];
            // SAFETY: as in the exp pass.
            let yr = unsafe { slots(y_ptr, u.at(j), w) };
            for (k, slot) in yr.iter_mut().enumerate() {
                slot.write((xm(xr, k, j) - mx[k]) - ls[k]);
            }
        }
    } else {
        for j in 0..u.axis_len {
            // SAFETY: as in the exp pass; the exp pass initialized every slot of the row.
            let yr = unsafe { init(slots(y_ptr, u.at(j), w)) };
            for (v, &s) in yr.iter_mut().zip(sm.iter()) {
                *v = *v / s;
            }
        }
    }
}

// ---------------------------------------------------------------------------- VJP

/// VJP of [`softmax_row_forward`] from its output `y`: `dx = y * (dy - sum(y * dy))`, or with
/// `spec.log`, `dx = dy - exp(y) * sum(dy)`.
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
                    match &mask {
                        None => contiguous_vjp(spec, n, r0, yg, dyg, dxg, tmp, |_, _| true),
                        Some(m) => contiguous_vjp(spec, n, r0, yg, dyg, dxg, tmp, |o, j| {
                            m.keep(m.base(0, o) + j * m.axis_stride)
                        }),
                    }
                } else {
                    let unit = TiledUnit::new(shape, &sched, u);
                    match &mask {
                        None => tiled_vjp(spec, &unit, y, dy, dx_ptr, tmp, |_, _| true),
                        Some(m) => {
                            let ob = m.outer.at(unit.slab);
                            tiled_vjp(spec, &unit, y, dy, dx_ptr, tmp, |k, j| {
                                m.keep(m.inner.at(unit.col + k) + j * m.axis_stride + ob)
                            })
                        }
                    }
                }
            }
        },
    )
    .map_err(|(need, got)| SoftmaxError::ScratchTooSmall { need, got })
}

#[allow(clippy::too_many_arguments)]
fn contiguous_vjp<T: Real>(
    spec: SoftmaxRow,
    n: usize,
    r0: usize,
    y: &[T],
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    tmp: &mut [MaybeUninit<T>],
    keep: impl Fn(usize, usize) -> bool,
) {
    let c = chunk_elems::<T>();
    let rows = y.chunks(n).zip(dy.chunks(n)).zip(dx.chunks_mut(n));
    if !spec.log {
        for (k, ((yr, gr), dr)) in rows.enumerate() {
            let o = r0 + k;
            let dot = row_sum(n, c, |j| if keep(o, j) { yr[j] * gr[j] } else { T::ZERO });
            for (j, slot) in dr.iter_mut().enumerate() {
                slot.write(if keep(o, j) {
                    yr[j] * (gr[j] - dot)
                } else {
                    T::ZERO
                });
            }
        }
        return;
    }
    let apply = |o: usize, lo: usize, e: &[T], gr: &[T], dr: &mut [MaybeUninit<T>], sm: T| {
        for (j, slot) in dr.iter_mut().enumerate() {
            slot.write(if keep(o, lo + j) {
                gr[j] - e[j] * sm
            } else {
                T::ZERO
            });
        }
    };
    if n > c {
        for (k, ((yr, gr), dr)) in rows.enumerate() {
            let o = r0 + k;
            let sm = row_sum(n, c, |j| if keep(o, j) { gr[j] } else { T::ZERO });
            let mut lo = 0;
            while lo < n {
                let w = c.min(n - lo);
                let e = exp_slots(&yr[lo..lo + w], &mut tmp[..w]);
                apply(o, lo, e, &gr[lo..lo + w], &mut dr[lo..lo + w], sm);
                lo += w;
            }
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
        let o = r0 + k;
        let sm = lane_sum(n, |j| if keep(o, j) { gr[j] } else { T::ZERO });
        apply(o, 0, er, gr, dr, sm);
    }
}

fn tiled_vjp<T: Real>(
    spec: SoftmaxRow,
    u: &TiledUnit,
    y: &[T],
    dy: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
    region: &mut [MaybeUninit<T>],
    keep: impl Fn(usize, usize) -> bool,
) {
    let w = u.width;
    let (acc, rest) = region.split_at_mut(u.block);
    let acc = fill(&mut acc[..w], T::ZERO);
    for j in 0..u.axis_len {
        let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
        for (k, a) in acc.iter_mut().enumerate() {
            if keep(k, j) {
                *a += if spec.log { gr[k] } else { yr[k] * gr[k] };
            }
        }
    }
    for j in 0..u.axis_len {
        let (yr, gr) = (&y[u.at(j)..u.at(j) + w], &dy[u.at(j)..u.at(j) + w]);
        // SAFETY: as in the tiled forward.
        let dr = unsafe { slots(dx_ptr, u.at(j), w) };
        if spec.log {
            let e = exp_slots(yr, &mut rest[..w]);
            for (k, slot) in dr.iter_mut().enumerate() {
                slot.write(if keep(k, j) {
                    gr[k] - e[k] * acc[k]
                } else {
                    T::ZERO
                });
            }
        } else {
            for (k, slot) in dr.iter_mut().enumerate() {
                slot.write(if keep(k, j) {
                    yr[k] * (gr[k] - acc[k])
                } else {
                    T::ZERO
                });
            }
        }
    }
}
