//! `NormRow`: forward, input VJP and parameter VJP of LayerNorm / RMSNorm along any axis.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use super::softmax::{row_sum, row_sum3};
use super::{
    chunk_elems, elements, fill, init, run_units, slots, AxisShape, NormEntry, NormRow, NormStats,
    NormStatsRef, RowFloat, Schedule, PARAM_CHUNK,
};
use crate::error::NormError;
use crate::real::{lane_sum, Real};

const CLASS: KernelClass = KernelClass::Reduce;
/// Columns (`j`) per task when the parameter-VJP chunk partials are combined.
const COLUMN_BLOCK: usize = 64;

/// Scratch elements one task needs: `planes` block-width rows for a tiled schedule.
fn per_task(shape: AxisShape, s: &Schedule, planes: usize) -> usize {
    if shape.inner == 1 {
        0
    } else {
        planes * s.block
    }
}

/// Parameter-VJP scratch: one `axis_len` partial per chunk of [`PARAM_CHUNK`] outer slabs, per
/// requested output.
fn params_len(shape: AxisShape, planes: usize) -> Option<usize> {
    shape
        .outer
        .div_ceil(PARAM_CHUNK)
        .checked_mul(shape.axis_len)
        .and_then(|n| n.checked_mul(planes))
}

/// Elements of caller scratch `entry` of `spec` needs over `shape` when its [`Exec`] has the
/// given `budget` (saturating at `usize::MAX`).
///
/// Contiguous rows (`inner == 1`) need none for the forward and the input VJP; tiled rows need
/// two block-width rows of column statistics per task for the forward and three for the input
/// VJP. The parameter VJP needs `ceil(outer / PARAM_CHUNK) * axis_len` per output, reported
/// here for both `dweight` and `dbias` (half is enough when only one is requested).
///
/// # Examples
///
/// ```
/// use strided_nn::row::{norm_row_scratch_len, AxisShape, NormEntry, NormRow};
/// let shape = AxisShape { inner: 1, axis_len: 8, outer: 300 };
/// let spec = NormRow { center: true };
/// assert_eq!(norm_row_scratch_len::<f32>(spec, shape, NormEntry::Forward, 4), 0);
/// // 300 rows are three 128-row chunks; two planes of width 8.
/// assert_eq!(norm_row_scratch_len::<f32>(spec, shape, NormEntry::VjpParams, 4), 48);
/// ```
pub fn norm_row_scratch_len<T: RowFloat>(
    spec: NormRow,
    shape: AxisShape,
    entry: NormEntry,
    budget: usize,
) -> usize {
    let _ = spec;
    if elements::<T>(shape).is_none_or(|n| n == 0) {
        return 0;
    }
    match entry {
        NormEntry::VjpParams => params_len(shape, 2).unwrap_or(usize::MAX),
        NormEntry::Forward => {
            let s = Schedule::of::<T>(shape, budget);
            s.scratch_len(per_task(shape, &s, 2), budget)
        }
        NormEntry::VjpInput => {
            let s = Schedule::of::<T>(shape, budget);
            s.scratch_len(per_task(shape, &s, 3), budget)
        }
    }
}

fn check_len(name: &'static str, expected: usize, got: usize) -> Result<(), NormError> {
    if expected == got {
        Ok(())
    } else {
        Err(NormError::LengthMismatch {
            name,
            expected,
            got,
        })
    }
}

fn check_opt<T>(name: &'static str, expected: usize, v: Option<&[T]>) -> Result<(), NormError> {
    v.map_or(Ok(()), |s| check_len(name, expected, s.len()))
}

/// Validate the shape; returns `(elements, rows)`.
fn shape_of<T>(shape: AxisShape) -> Result<(usize, usize), NormError> {
    let rows = shape.inner.saturating_mul(shape.outer);
    let len = elements::<T>(shape).ok_or(NormError::SizeOverflow {
        rows,
        width: shape.axis_len,
    })?;
    Ok((len, rows))
}

/// `(mean, inv)` of one contiguous row (`mean` is zero for RMSNorm).
#[inline(always)]
fn row_stats<T: Real>(center: bool, x: &[T], eps: T) -> (T, T) {
    let n = x.len();
    let c = chunk_elems::<T>();
    let count = T::from_usize(n);
    if center {
        let mean = row_sum(n, c, |j| x[j]) / count;
        let var = row_sum(n, c, |j| (x[j] - mean) * (x[j] - mean)) / count;
        (mean, T::ONE / (var + eps).sqrt())
    } else {
        (
            T::ZERO,
            T::ONE / (row_sum(n, c, |j| x[j] * x[j]) / count + eps).sqrt(),
        )
    }
}

/// `((v - mean) * inv) * w + b`, with the weight and bias optional.
#[inline(always)]
fn affine<T: Real>(v: T, mean: T, inv: T, w: Option<T>, b: Option<T>) -> T {
    let mut o = (v - mean) * inv;
    if let Some(w) = w {
        o = o * w;
    }
    if let Some(b) = b {
        o += b;
    }
    o
}

// ------------------------------------------------------------------------ forward

/// LayerNorm (`spec.center`) or RMSNorm along the middle axis of `[inner, axis_len, outer]`.
///
/// `weight` and `bias` (each `axis_len` long, indexed by `j`) are optional for both norms.
/// When `stats` is given, `inv` (and `mean`, if present) receive the `inner * outer` row
/// statistics at `r = i + inner * o` for the VJPs. `y` may be uninitialized and is fully
/// written; `scratch` is sized by [`norm_row_scratch_len`] and may be uninitialized.
///
/// # Errors
///
/// [`NormError::SizeOverflow`], [`NormError::LengthMismatch`] for a slice of the wrong length,
/// or [`NormError::ScratchTooSmall`]; all before any output is written.
///
/// # Examples
///
/// ```
/// use core::mem::MaybeUninit;
/// use strided_basic::Exec;
/// use strided_nn::row::{norm_row_forward, AxisShape, NormRow, NormStats};
///
/// // One contiguous row of four; LayerNorm with eps = 0.
/// let shape = AxisShape { inner: 1, axis_len: 4, outer: 1 };
/// let x = [1.0f64, 3.0, 1.0, 3.0];
/// let mut y = [MaybeUninit::uninit(); 4];
/// let (mut mean, mut inv) = ([0.0], [0.0]);
/// let stats = NormStats { mean: Some(&mut mean), inv: &mut inv };
/// norm_row_forward(NormRow { center: true }, shape, 0.0, &x, None, None, &mut y, Some(stats), &mut [], Exec::serial())
///     .unwrap();
/// let y: Vec<f64> = y.iter().map(|v| unsafe { v.assume_init() }).collect();
/// assert_eq!((y, mean, inv), (vec![-1.0, 1.0, -1.0, 1.0], [2.0], [1.0]));
/// ```
#[allow(clippy::too_many_arguments)]
pub fn norm_row_forward<T: RowFloat>(
    spec: NormRow,
    shape: AxisShape,
    eps: T,
    x: &[T],
    weight: Option<&[T]>,
    bias: Option<&[T]>,
    y: &mut [MaybeUninit<T>],
    stats: Option<NormStats<'_, T>>,
    scratch: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let (len, rows) = shape_of::<T>(shape)?;
    check_len("x", len, x.len())?;
    check_len("y", len, y.len())?;
    check_opt("weight", shape.axis_len, weight)?;
    check_opt("bias", shape.axis_len, bias)?;
    let (mean, inv) = match stats {
        Some(NormStats { mean, inv }) => {
            check_len("inv", rows, inv.len())?;
            if let Some(m) = &mean {
                check_len("mean", rows, m.len())?;
            }
            (mean, Some(inv))
        }
        None => (None, None),
    };
    if len == 0 {
        // An empty row has a NaN mean (0 / 0) and so NaN statistics.
        if shape.axis_len == 0 {
            for s in [mean, inv].into_iter().flatten() {
                s.fill(T::NAN);
            }
        }
        return Ok(());
    }
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let per = per_task(shape, &sched, 2);
    let n = shape.axis_len;
    let y_ptr = SendPtr(y.as_mut_ptr());
    let mean_ptr = mean.map(|m| SendPtr(m.as_mut_ptr()));
    let inv_ptr = inv.map(|s| SendPtr(s.as_mut_ptr()));
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    let center = spec.center;
    let write_stat = |p: Option<SendPtr<T>>, r: usize, v: T| {
        if let Some(p) = p {
            // SAFETY: the statistics hold `rows` elements (checked) and `r < rows`; every row
            // belongs to exactly one unit and so to one task.
            unsafe { *p.as_ptr().add(r) = v };
        }
    };
    run_units(
        sched.units,
        len,
        CLASS,
        per,
        scratch.len(),
        exec,
        false,
        |task, u0, u1| {
            // SAFETY: `run_units` hands out disjoint regions `task < scratch.len() / per`.
            let region = unsafe { slots(s_ptr, task * per, per) };
            for u in u0..u1 {
                if shape.inner == 1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    for o in r0..r1 {
                        let xr = &x[o * n..(o + 1) * n];
                        let (m, s) = row_stats(center, xr, eps);
                        write_stat(mean_ptr, o, m);
                        write_stat(inv_ptr, o, s);
                        // SAFETY: row `o < outer` lies inside `y` (checked length); one task per row.
                        let yr = unsafe { slots(y_ptr, o * n, n) };
                        for (j, (slot, &v)) in yr.iter_mut().zip(xr).enumerate() {
                            slot.write(affine(v, m, s, weight.map(|w| w[j]), bias.map(|b| b[j])));
                        }
                    }
                } else {
                    let (slab, b) = (u / sched.blocks, u % sched.blocks);
                    let col = b * sched.block;
                    let w = sched.block.min(shape.inner - col);
                    let base = slab * shape.inner * n + col;
                    let at = |j: usize| base + j * shape.inner;
                    let count = T::from_usize(n);
                    let (mr, sr) = region.split_at_mut(sched.block);
                    let mr = fill(&mut mr[..w], T::ZERO);
                    let sr = fill(&mut sr[..w], T::ZERO);
                    if center {
                        for j in 0..n {
                            for (a, &v) in mr.iter_mut().zip(&x[at(j)..at(j) + w]) {
                                *a += v;
                            }
                        }
                        for a in mr.iter_mut() {
                            *a = *a / count;
                        }
                    }
                    for j in 0..n {
                        for ((a, &m), &v) in sr.iter_mut().zip(mr.iter()).zip(&x[at(j)..at(j) + w])
                        {
                            let d = v - m;
                            *a += d * d;
                        }
                    }
                    for a in sr.iter_mut() {
                        *a = T::ONE / (*a / count + eps).sqrt();
                    }
                    let r0 = slab * shape.inner + col;
                    for k in 0..w {
                        if center {
                            write_stat(mean_ptr, r0 + k, mr[k]);
                        }
                        write_stat(inv_ptr, r0 + k, sr[k]);
                    }
                    for j in 0..n {
                        let (wj, bj) = (weight.map(|v| v[j]), bias.map(|v| v[j]));
                        // SAFETY: the span lies inside its slab and column block, so inside `y`;
                        // distinct `(unit, j)` address disjoint spans, one task per unit.
                        let yr = unsafe { slots(y_ptr, at(j), w) };
                        for (k, (slot, &v)) in yr.iter_mut().zip(&x[at(j)..at(j) + w]).enumerate() {
                            slot.write(affine(v, mr[k], sr[k], wj, bj));
                        }
                    }
                }
            }
        },
    )
    .map_err(|(need, got)| NormError::ScratchTooSmall { need, got })
}

/// Check the saved statistics against `rows`; returns the means (zeros for RMSNorm).
fn check_stats<'a, T>(
    spec: NormRow,
    rows: usize,
    stats: &NormStatsRef<'a, T>,
) -> Result<Option<&'a [T]>, NormError> {
    check_len("inv", rows, stats.inv.len())?;
    if !spec.center {
        return Ok(None);
    }
    match stats.mean {
        Some(m) => check_len("mean", rows, m.len()).map(|()| Some(m)),
        None => Err(NormError::LengthMismatch {
            name: "mean",
            expected: rows,
            got: 0,
        }),
    }
}

// ----------------------------------------------------------------------- VJP input

/// Input VJP of [`norm_row_forward`] from the saved `x` and statistics:
/// `g_c = g - xhat * mean(g * xhat)`, `dx = inv * (g_c - mean(g_c))` with `g = dy * weight`
/// and `xhat = (x - mean) * inv`; RMSNorm drops `mean(g_c)` and uses `mean = 0`.
///
/// LayerNorm needs `stats.mean`. `dx` may be uninitialized and is fully written; `scratch` is
/// sized by [`norm_row_scratch_len`] with [`NormEntry::VjpInput`].
///
/// # Errors
///
/// As [`norm_row_forward`]; a LayerNorm call without `stats.mean` is a
/// [`NormError::LengthMismatch`] on `mean`.
#[allow(clippy::too_many_arguments)]
pub fn norm_row_vjp_input<T: RowFloat>(
    spec: NormRow,
    shape: AxisShape,
    x: &[T],
    stats: NormStatsRef<'_, T>,
    weight: Option<&[T]>,
    dy: &[T],
    dx: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let (len, rows) = shape_of::<T>(shape)?;
    check_len("x", len, x.len())?;
    check_len("dy", len, dy.len())?;
    check_len("dx", len, dx.len())?;
    check_opt("weight", shape.axis_len, weight)?;
    let mean = check_stats(spec, rows, &stats)?;
    if len == 0 {
        return Ok(());
    }
    let inv = stats.inv;
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let per = per_task(shape, &sched, 3);
    let n = shape.axis_len;
    let c = chunk_elems::<T>();
    let count = T::from_usize(n);
    let center = spec.center;
    let mu = |r: usize| mean.map_or(T::ZERO, |m| m[r]);
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    run_units(
        sched.units,
        len,
        CLASS,
        per,
        scratch.len(),
        exec,
        false,
        |task, u0, u1| {
            // SAFETY: as in the forward.
            let region = unsafe { slots(s_ptr, task * per, per) };
            for u in u0..u1 {
                if shape.inner == 1 {
                    let r0 = u * sched.blocks;
                    let r1 = (r0 + sched.blocks).min(shape.outer);
                    for o in r0..r1 {
                        let (xr, gr) = (&x[o * n..(o + 1) * n], &dy[o * n..(o + 1) * n]);
                        let (m, s) = (mu(o), inv[o]);
                        let g = |j: usize| weight.map_or(gr[j], |w| gr[j] * w[j]);
                        let (mean_gx, mean_gc) = if center {
                            // `mean(g_c) = mean(g) - mean(xhat) * mean(g * xhat)`.
                            let (sg, sgx, sx) = row_sum3(n, c, |j| {
                                let xh = (xr[j] - m) * s;
                                let gj = g(j);
                                (gj, gj * xh, xh)
                            });
                            let mean_gx = sgx / count;
                            (mean_gx, (sg - sx * mean_gx) / count)
                        } else {
                            let mean_gx = row_sum(n, c, |j| g(j) * ((xr[j] - m) * s)) / count;
                            (mean_gx, T::ZERO)
                        };
                        // SAFETY: as in the forward.
                        let dr = unsafe { slots(dx_ptr, o * n, n) };
                        for (j, (slot, &v)) in dr.iter_mut().zip(xr).enumerate() {
                            slot.write(s * (g(j) - (v - m) * s * mean_gx - mean_gc));
                        }
                    }
                } else {
                    let (slab, b) = (u / sched.blocks, u % sched.blocks);
                    let col = b * sched.block;
                    let w = sched.block.min(shape.inner - col);
                    let base = slab * shape.inner * n + col;
                    let at = |j: usize| base + j * shape.inner;
                    let r0 = slab * shape.inner + col;
                    let (ag, rest) = region.split_at_mut(sched.block);
                    let (agx, ax) = rest.split_at_mut(sched.block);
                    // Per-column statistics of the block, sliced once. Without a weight
                    // `g = dy * 1` and without a mean `x - 0` are exact, so the loops below
                    // carry no per-element branch.
                    let invs = &inv[r0..r0 + w];
                    let means = mean.map(|m| &m[r0..r0 + w]);
                    let wt = |j: usize| weight.map_or(T::ONE, |v| v[j]);
                    if let Some(ms) = means {
                        let ag = fill(&mut ag[..w], T::ZERO);
                        let agx = fill(&mut agx[..w], T::ZERO);
                        let ax = fill(&mut ax[..w], T::ZERO);
                        // One pass over the block for `sum(g)`, `sum(g * xhat)` and `sum(xhat)`.
                        for j in 0..n {
                            let wj = wt(j);
                            let (xr, gr) = (&x[at(j)..at(j) + w], &dy[at(j)..at(j) + w]);
                            for k in 0..w {
                                let xh = (xr[k] - ms[k]) * invs[k];
                                let g = gr[k] * wj;
                                ag[k] += g;
                                agx[k] += g * xh;
                                ax[k] += xh;
                            }
                        }
                        for k in 0..w {
                            let mean_gx = agx[k] / count;
                            agx[k] = mean_gx;
                            ag[k] = (ag[k] - ax[k] * mean_gx) / count;
                        }
                        for j in 0..n {
                            let wj = wt(j);
                            let (xr, gr) = (&x[at(j)..at(j) + w], &dy[at(j)..at(j) + w]);
                            // SAFETY: as in the forward.
                            let dr = unsafe { slots(dx_ptr, at(j), w) };
                            for (k, slot) in dr.iter_mut().enumerate() {
                                let s = invs[k];
                                let g = gr[k] * wj;
                                slot.write(s * (g - (xr[k] - ms[k]) * s * agx[k] - ag[k]));
                            }
                        }
                    } else {
                        let agx = fill(&mut agx[..w], T::ZERO);
                        for j in 0..n {
                            let wj = wt(j);
                            let (xr, gr) = (&x[at(j)..at(j) + w], &dy[at(j)..at(j) + w]);
                            for k in 0..w {
                                agx[k] += (gr[k] * wj) * (xr[k] * invs[k]);
                            }
                        }
                        for a in agx.iter_mut() {
                            *a = *a / count;
                        }
                        for j in 0..n {
                            let wj = wt(j);
                            let (xr, gr) = (&x[at(j)..at(j) + w], &dy[at(j)..at(j) + w]);
                            // SAFETY: as in the forward.
                            let dr = unsafe { slots(dx_ptr, at(j), w) };
                            for (k, slot) in dr.iter_mut().enumerate() {
                                let s = invs[k];
                                let g = gr[k] * wj;
                                slot.write(s * (g - xr[k] * s * agx[k]));
                            }
                        }
                    }
                }
            }
        },
    )
    .map_err(|(need, got)| NormError::ScratchTooSmall { need, got })
}

// ---------------------------------------------------------------------- VJP params

/// Parameter VJP of [`norm_row_forward`]: overwrites `dweight[j] = sum dy * xhat` and
/// `dbias[j] = sum dy`, summed over every `(i, o)`.
///
/// The sum runs in fixed chunks of [`PARAM_CHUNK`] outer slabs (each slab a lane reduction
/// over `inner`) into `scratch`, then the chunks are added in ascending order, so the result
/// does not depend on the thread count. `scratch` is sized by [`norm_row_scratch_len`] with
/// [`NormEntry::VjpParams`] (half of it when only one output is requested) and may be
/// uninitialized. An empty `inner * outer` writes zeros.
///
/// # Errors
///
/// As [`norm_row_vjp_input`], with `dweight` / `dbias` checked against `axis_len`.
#[allow(clippy::too_many_arguments)]
pub fn norm_row_vjp_params<T: RowFloat>(
    spec: NormRow,
    shape: AxisShape,
    x: &[T],
    stats: NormStatsRef<'_, T>,
    dy: &[T],
    dweight: Option<&mut [T]>,
    dbias: Option<&mut [T]>,
    scratch: &mut [MaybeUninit<T>],
    mut exec: Exec<'_>,
) -> Result<(), NormError> {
    let (len, rows) = shape_of::<T>(shape)?;
    check_len("x", len, x.len())?;
    check_len("dy", len, dy.len())?;
    check_opt("dweight", shape.axis_len, dweight.as_deref())?;
    check_opt("dbias", shape.axis_len, dbias.as_deref())?;
    let mean = check_stats(spec, rows, &stats)?;
    if rows == 0 {
        // Empty sums: zeros, overwritten; a zero-element call needs no scratch.
        for d in [dweight, dbias].into_iter().flatten() {
            d.fill(T::ZERO);
        }
        return Ok(());
    }
    let planes = usize::from(dweight.is_some()) + usize::from(dbias.is_some());
    let need = params_len(shape, planes).ok_or(NormError::SizeOverflow {
        rows,
        width: shape.axis_len,
    })?;
    if scratch.len() < need {
        return Err(NormError::ScratchTooSmall {
            need,
            got: scratch.len(),
        });
    }
    if planes == 0 || shape.axis_len == 0 {
        return Ok(());
    }
    let inv = stats.inv;
    let (n, inner) = (shape.axis_len, shape.inner);
    let chunks = shape.outer.div_ceil(PARAM_CHUNK);
    let plane = chunks * n;
    let (has_w, has_b) = (dweight.is_some(), dbias.is_some());
    let b_off = if has_w { plane } else { 0 };
    let s_ptr = SendPtr(scratch.as_mut_ptr());

    // Stage 1: one partial per chunk of outer slabs; slabs in order, `i` in eight lanes.
    let stage1 = run_units(
        chunks,
        len,
        CLASS,
        0,
        0,
        exec.reborrow(),
        false,
        |_, c0, c1| {
            for c in c0..c1 {
                // SAFETY: `scratch.len() >= planes * chunks * n` (checked) and `c < chunks`; chunk
                // `c` belongs to one task, and the weight and bias planes are disjoint.
                let mut pw = has_w.then(|| fill(unsafe { slots(s_ptr, c * n, n) }, T::ZERO));
                let mut pb =
                    has_b.then(|| fill(unsafe { slots(s_ptr, b_off + c * n, n) }, T::ZERO));
                for o in c * PARAM_CHUNK..((c + 1) * PARAM_CHUNK).min(shape.outer) {
                    if inner == 1 {
                        // One row per slab: the lane reduction over `inner` is its single term,
                        // so accumulate along `j` directly (vectorizable, same values).
                        let (m, s) = (mean.map_or(T::ZERO, |m| m[o]), inv[o]);
                        let (xr, gr) = (&x[o * n..(o + 1) * n], &dy[o * n..(o + 1) * n]);
                        if let Some(p) = pw.as_deref_mut() {
                            for ((a, &g), &v) in p.iter_mut().zip(gr).zip(xr) {
                                *a += g * ((v - m) * s);
                            }
                        }
                        if let Some(p) = pb.as_deref_mut() {
                            for (a, &g) in p.iter_mut().zip(gr) {
                                *a += g;
                            }
                        }
                        continue;
                    }
                    let r = o * inner;
                    for j in 0..n {
                        let at = inner * (j + n * o);
                        if let Some(p) = pw.as_deref_mut() {
                            p[j] += lane_sum(inner, |i| {
                                let m = mean.map_or(T::ZERO, |m| m[r + i]);
                                dy[at + i] * ((x[at + i] - m) * inv[r + i])
                            });
                        }
                        if let Some(p) = pb.as_deref_mut() {
                            p[j] += lane_sum(inner, |i| dy[at + i]);
                        }
                    }
                }
            }
        },
    );
    debug_assert!(stage1.is_ok(), "no per-task scratch");

    // Stage 2: chunks combined in ascending order, one column block per unit.
    let dw_ptr = dweight.map(|d| SendPtr(d.as_mut_ptr()));
    let db_ptr = dbias.map(|d| SendPtr(d.as_mut_ptr()));
    let blocks = n.div_ceil(COLUMN_BLOCK);
    let stage2 = run_units(
        blocks,
        plane * planes,
        CLASS,
        0,
        0,
        exec,
        false,
        |_, b0, b1| {
            let (j0, j1) = (b0 * COLUMN_BLOCK, (b1 * COLUMN_BLOCK).min(n));
            for (out, off) in [(dw_ptr, 0), (db_ptr, b_off)] {
                let Some(out) = out else { continue };
                // SAFETY: the outputs have `n` elements (checked), `j0..j1 <= n`, and column
                // blocks are disjoint across tasks.
                let dst = unsafe { core::slice::from_raw_parts_mut(out.as_ptr().add(j0), j1 - j0) };
                dst.fill(T::ZERO);
                for c in 0..chunks {
                    // SAFETY: stage 1 has joined and initialized every partial; stage 2 only reads.
                    let part = unsafe { init(slots(s_ptr, off + c * n + j0, j1 - j0)) };
                    for (a, &v) in dst.iter_mut().zip(part.iter()) {
                        *a += v;
                    }
                }
            }
        },
    );
    debug_assert!(stage2.is_ok(), "no per-task scratch");
    Ok(())
}
