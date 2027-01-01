//! `NormRow`: forward, input VJP and parameter VJP of LayerNorm / RMSNorm along any axis.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use super::softmax::row_sum;
use super::{
    chunk_elems, elements, fill, init, run_flat_units, run_units, slots, split_min_elems,
    split_width, AxisShape, NormEntry, NormRow, NormStats, NormStatsRef, RowFloat, Schedule,
    PARAM_CHUNK,
};
use crate::error::NormError;
use crate::real::{lane_sum3, Real};

const CLASS: KernelClass = KernelClass::Reduce;
/// Columns (`j`) per task when the parameter-VJP chunk partials are combined, and the minimum
/// parameter-entry block for contiguous (`inner == 1`) parameter-VJP thread splitting.
const COLUMN_BLOCK: usize = 64;
/// Target bytes per output plane of one contiguous parameter-VJP strip (`dweight` + `dbias` <=
/// 16 KiB, keeping `axis_len = 1024` `f64` a single sequential strip while tiling long rows in
/// L1).
const PARAM_STRIP_BYTES: usize = 8 * 1024;

#[inline(always)]
fn param_strip_elems<T>() -> usize {
    (PARAM_STRIP_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

/// Scratch elements one task of `entry` needs in whole-unit mode (forward and input VJP).
fn per_task<T: Real>(shape: AxisShape, entry: NormEntry, s: &Schedule) -> usize {
    if shape.inner == 1 {
        0
    } else {
        match entry {
            NormEntry::Forward if shape.axis_len <= chunk_elems::<T>() => 2 * s.block,
            NormEntry::VjpInput if shape.axis_len > chunk_elems::<T>() => 6 * s.block,
            NormEntry::Forward | NormEntry::VjpInput => 3 * s.block,
            NormEntry::VjpParams => 0,
        }
    }
}

/// Scratch elements for split-row mode on a long row above `split_min_elems::<T>()`.
fn split_scratch_len<T: Real>(spec: NormRow, shape: AxisShape, entry: NormEntry) -> usize {
    let chunks = shape.axis_len.div_ceil(chunk_elems::<T>());
    let rows = shape.inner.saturating_mul(shape.outer);
    let partials = chunks.saturating_mul(rows);
    match entry {
        NormEntry::Forward => partials.saturating_add(rows.saturating_mul(2)),
        NormEntry::VjpInput if spec.center => partials
            .saturating_mul(3)
            .saturating_add(rows.saturating_mul(2)),
        NormEntry::VjpInput => partials.saturating_add(rows),
        NormEntry::VjpParams => 0,
    }
}

/// Parameter-VJP scratch: when `outer > PARAM_CHUNK`, one `axis_len` partial per chunk of
/// [`PARAM_CHUNK`] outer slabs, per requested output; when `outer <= PARAM_CHUNK`, there is a
/// single chunk and outputs are written directly with no scratch.
fn params_len(shape: AxisShape, planes: usize) -> Option<usize> {
    let chunks = shape.outer.div_ceil(PARAM_CHUNK);
    if chunks <= 1 {
        return Some(0);
    }
    chunks
        .checked_mul(shape.axis_len)
        .and_then(|n| n.checked_mul(planes))
}

/// Elements of caller scratch `entry` of `spec` needs over `shape` when its [`Exec`] has the
/// given `budget` (saturating at `usize::MAX`).
///
/// Short contiguous rows (`inner == 1`, `axis_len <= chunk_elems`) need none for the forward and
/// the input VJP; short tiled rows need two block-width rows of column statistics per task for
/// the forward and three for the input VJP. Long rows (`axis_len > chunk_elems`) need six
/// block-width rows per task on tiled rows for the input VJP (three column totals and three chunk
/// accumulators), and extra scratch for chunk partials when `budget` exceeds the whole-unit count
/// and `axis_len > split_min_elems`: three chunk-partial planes plus two per-row values for a
/// LayerNorm input VJP, or one plane plus one per-row value for RMSNorm. The parameter VJP needs
/// no scratch when `outer <= PARAM_CHUNK` (single chunk, written directly to the outputs); for
/// `outer > PARAM_CHUNK` it needs `ceil(outer / PARAM_CHUNK) * axis_len` per output, reported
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
    if elements::<T>(shape).is_none_or(|n| n == 0) {
        return 0;
    }
    match entry {
        NormEntry::VjpParams => params_len(shape, 2).unwrap_or(usize::MAX),
        NormEntry::Forward | NormEntry::VjpInput => {
            let b = budget.max(1);
            let s = Schedule::of::<T>(shape, b);
            let whole = s.scratch_len(per_task::<T>(shape, entry, &s), b);
            if shape.axis_len > split_min_elems::<T>() && s.units < b {
                whole.max(split_scratch_len::<T>(spec, shape, entry))
            } else {
                whole
            }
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

/// `sum_k xs[k]` over eight fixed lanes, identical in order to [`crate::real::lane_sum`].
#[inline(always)]
fn lane_sum_slice<T: Real>(xs: &[T]) -> T {
    let mut acc = [T::ZERO; 8];
    let (chunks, rem) = xs.as_chunks::<8>();
    for ch in chunks {
        for k in 0..8 {
            acc[k] += ch[k];
        }
    }
    for (k, &v) in rem.iter().enumerate() {
        acc[k] += v;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// `sum_k (xs[k] - mean)^2` over eight fixed lanes, identical in order to [`crate::real::lane_sum`].
#[inline(always)]
fn lane_sum_var_slice<T: Real>(xs: &[T], mean: T) -> T {
    let mut acc = [T::ZERO; 8];
    let (chunks, rem) = xs.as_chunks::<8>();
    for ch in chunks {
        for k in 0..8 {
            let d = ch[k] - mean;
            acc[k] += d * d;
        }
    }
    for (k, &v) in rem.iter().enumerate() {
        let d = v - mean;
        acc[k] += d * d;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// `sum_k xs[k]^2` over eight fixed lanes, identical in order to [`crate::real::lane_sum`].
#[inline(always)]
fn lane_sum_sq_slice<T: Real>(xs: &[T]) -> T {
    let mut acc = [T::ZERO; 8];
    let (chunks, rem) = xs.as_chunks::<8>();
    for ch in chunks {
        for k in 0..8 {
            acc[k] += ch[k] * ch[k];
        }
    }
    for (k, &v) in rem.iter().enumerate() {
        acc[k] += v * v;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// Write `affine(x[k], mean, inv, weight, bias)` for one contiguous slice, hoisting the optional
/// weight and bias checks out of the inner loop.
#[inline(always)]
fn write_affine_slice<T: Real>(
    xr: &[T],
    yr: &mut [MaybeUninit<T>],
    mean: T,
    inv: T,
    weight: Option<&[T]>,
    bias: Option<&[T]>,
) {
    match (weight, bias) {
        (Some(w), Some(b)) => {
            for (((slot, &v), &wk), &bk) in yr.iter_mut().zip(xr).zip(w).zip(b) {
                slot.write((v - mean) * inv * wk + bk);
            }
        }
        (Some(w), None) => {
            for ((slot, &v), &wk) in yr.iter_mut().zip(xr).zip(w) {
                slot.write((v - mean) * inv * wk);
            }
        }
        (None, Some(b)) => {
            for ((slot, &v), &bk) in yr.iter_mut().zip(xr).zip(b) {
                slot.write((v - mean) * inv + bk);
            }
        }
        (None, None) => {
            for (slot, &v) in yr.iter_mut().zip(xr) {
                slot.write((v - mean) * inv);
            }
        }
    }
}

/// `sum_k g[k] * ((xr[k] - mean) * inv)` over eight fixed lanes, with `g[k] = gr[k] * weight[k]`
/// (or `gr[k]` when `weight` is `None`). Identical in order to [`crate::real::lane_sum`].
#[inline(always)]
fn lane_sum_vjp_gx_slice<T: Real>(xr: &[T], gr: &[T], weight: Option<&[T]>, mean: T, inv: T) -> T {
    let mut acc = [T::ZERO; 8];
    let (xc, xrem) = xr.as_chunks::<8>();
    let (gc, grem) = gr.as_chunks::<8>();
    match weight {
        Some(wt) => {
            let (wc, wrem) = wt.as_chunks::<8>();
            for ((x, g), w) in xc.iter().zip(gc).zip(wc) {
                for k in 0..8 {
                    acc[k] += (g[k] * w[k]) * ((x[k] - mean) * inv);
                }
            }
            for (k, ((&x, &g), &w)) in xrem.iter().zip(grem).zip(wrem).enumerate() {
                acc[k] += (g * w) * ((x - mean) * inv);
            }
        }
        None => {
            for (x, g) in xc.iter().zip(gc) {
                for k in 0..8 {
                    acc[k] += g[k] * ((x[k] - mean) * inv);
                }
            }
            for (k, (&x, &g)) in xrem.iter().zip(grem).enumerate() {
                acc[k] += g * ((x - mean) * inv);
            }
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// `sum_k g[k]`, `sum_k g[k] * xhat[k]`, `sum_k xhat[k]` over eight fixed lanes, identical in
/// order to three [`crate::real::lane_sum`] calls, with `g[k] = gr[k] * weight[k]` (or `gr[k]` when `weight`
/// is `None`) and `xhat[k] = (xr[k] - mean) * inv`.
///
/// Inlined into the whole-unit loop (the serial row path and rows below the split threshold),
/// which keeps the one-pass chunk loop free of call overhead. The split path uses
/// [`lane_sum3_vjp_slice_split`] instead: the three sets of eight lanes (24 accumulators)
/// spill when inlined into the split task closure, while as an out-of-line leaf function they
/// fit the baseline build's registers.
#[inline(always)]
fn lane_sum3_vjp_slice<T: Real>(
    xr: &[T],
    gr: &[T],
    weight: Option<&[T]>,
    mean: T,
    inv: T,
) -> (T, T, T) {
    let (mut ag, mut agx, mut ax) = ([T::ZERO; 8], [T::ZERO; 8], [T::ZERO; 8]);
    let (xc, xrem) = xr.as_chunks::<8>();
    let (gc, grem) = gr.as_chunks::<8>();
    match weight {
        Some(wt) => {
            let (wc, wrem) = wt.as_chunks::<8>();
            for ((x, g), w) in xc.iter().zip(gc).zip(wc) {
                for k in 0..8 {
                    let xh = (x[k] - mean) * inv;
                    let gk = g[k] * w[k];
                    ag[k] += gk;
                    agx[k] += gk * xh;
                    ax[k] += xh;
                }
            }
            for (k, ((&x, &g), &w)) in xrem.iter().zip(grem).zip(wrem).enumerate() {
                let xh = (x - mean) * inv;
                let gk = g * w;
                ag[k] += gk;
                agx[k] += gk * xh;
                ax[k] += xh;
            }
        }
        None => {
            for (x, g) in xc.iter().zip(gc) {
                for k in 0..8 {
                    let xh = (x[k] - mean) * inv;
                    ag[k] += g[k];
                    agx[k] += g[k] * xh;
                    ax[k] += xh;
                }
            }
            for (k, (&x, &g)) in xrem.iter().zip(grem).enumerate() {
                let xh = (x - mean) * inv;
                ag[k] += g;
                agx[k] += g * xh;
                ax[k] += xh;
            }
        }
    }
    let reduce = |a: [T; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    (reduce(ag), reduce(agx), reduce(ax))
}

/// Out-of-line wrapper of [`lane_sum3_vjp_slice`] for the split task closure, where inlining
/// the 24 accumulators spills registers. Same accumulation order, once per 32 KiB chunk.
#[inline(never)]
fn lane_sum3_vjp_slice_split<T: Real>(
    xr: &[T],
    gr: &[T],
    weight: Option<&[T]>,
    mean: T,
    inv: T,
) -> (T, T, T) {
    lane_sum3_vjp_slice(xr, gr, weight, mean, inv)
}

/// Write `inv * (g[k] - (xr[k] - mean) * inv * mean_gx - mean_gc)` for one contiguous slice,
/// hoisting the optional weight check out of the inner loop.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn write_vjp_dx_slice<T: Real>(
    xr: &[T],
    gr: &[T],
    dr: &mut [MaybeUninit<T>],
    weight: Option<&[T]>,
    mean: T,
    inv: T,
    mean_gx: T,
    mean_gc: T,
) {
    match weight {
        Some(wt) => {
            for (((slot, &v), &g), &wk) in dr.iter_mut().zip(xr).zip(gr).zip(wt) {
                slot.write(inv * (g * wk - (v - mean) * inv * mean_gx - mean_gc));
            }
        }
        None => {
            for ((slot, &v), &g) in dr.iter_mut().zip(xr).zip(gr) {
                slot.write(inv * (g - (v - mean) * inv * mean_gx - mean_gc));
            }
        }
    }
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
    mut exec: Exec<'_>,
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
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let y_ptr = SendPtr(y.as_mut_ptr());
    let mean_ptr = mean.map(|m| SendPtr(m.as_mut_ptr()));
    let inv_ptr = inv.map(|s| SendPtr(s.as_mut_ptr()));
    let center = spec.center;
    if n > c {
        if !exec.is_serial() && n > split_min_elems::<T>() {
            let sections = if center { 3 } else { 2 };
            let red_passes = if center { 2 } else { 1 };
            // One or two reduction passes (`Reduce`) plus the affine output pass (`Map`).
            let est = KernelClass::Reduce.estimate(len.saturating_mul(red_passes))
                + KernelClass::Map.estimate(len);
            let width = split_width(&exec, est, sections);
            let need = split_scratch_len::<T>(spec, shape, NormEntry::Forward);
            if sched.units < width && scratch.len() >= need {
                if shape.inner == 1 {
                    split_contiguous_norm_forward(
                        center,
                        shape,
                        eps,
                        x,
                        weight,
                        bias,
                        y_ptr,
                        mean_ptr,
                        inv_ptr,
                        scratch,
                        width,
                        exec.reborrow(),
                    );
                } else {
                    split_tiled_norm_forward(
                        center,
                        shape,
                        &sched,
                        eps,
                        x,
                        weight,
                        bias,
                        y_ptr,
                        mean_ptr,
                        inv_ptr,
                        scratch,
                        width,
                        exec.reborrow(),
                    );
                }
                return Ok(());
            }
        }
        return if shape.inner == 1 {
            run_contiguous_long_norm_forward(
                center, shape, &sched, len, eps, x, weight, bias, y_ptr, mean_ptr, inv_ptr, exec,
            )
        } else {
            run_tiled_long_norm_forward(
                center, shape, &sched, len, eps, x, weight, bias, y_ptr, mean_ptr, inv_ptr,
                scratch, exec,
            )
        };
    }
    let per = per_task::<T>(shape, NormEntry::Forward, &sched);
    let s_ptr = SendPtr(scratch.as_mut_ptr());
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

/// Whole-unit contiguous long-row `NormRow` forward: accumulates per-chunk eight-lane partials
/// directly in ascending chunk order (no scratch partial round-trip, no flat-pass overhead) with
/// pre-sliced chunk loops and hoisted `weight`/`bias` checks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_contiguous_long_norm_forward<T: Real>(
    center: bool,
    shape: AxisShape,
    sched: &Schedule,
    len: usize,
    eps: T,
    x: &[T],
    weight: Option<&[T]>,
    bias: Option<&[T]>,
    y_ptr: SendPtr<MaybeUninit<T>>,
    mean_ptr: Option<SendPtr<T>>,
    inv_ptr: Option<SendPtr<T>>,
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let count = T::from_usize(n);
    let write_stat = |p: Option<SendPtr<T>>, r: usize, v: T| {
        if let Some(p) = p {
            // SAFETY: the statistics hold `rows` elements (checked) and `r < rows`; every row
            // belongs to exactly one unit and so to one task.
            unsafe { *p.as_ptr().add(r) = v };
        }
    };
    run_units(sched.units, len, CLASS, 0, 0, exec, false, |_, u0, u1| {
        for u in u0..u1 {
            let r0 = u * sched.blocks;
            let r1 = (r0 + sched.blocks).min(shape.outer);
            for o in r0..r1 {
                let xr = &x[o * n..(o + 1) * n];
                let (m, s) = if center {
                    let mut sum = T::ZERO;
                    for ch in xr.chunks(c) {
                        sum += lane_sum_slice(ch);
                    }
                    let mean = sum / count;
                    let mut var_sum = T::ZERO;
                    for ch in xr.chunks(c) {
                        var_sum += lane_sum_var_slice(ch, mean);
                    }
                    (mean, T::ONE / (var_sum / count + eps).sqrt())
                } else {
                    let mut sq_sum = T::ZERO;
                    for ch in xr.chunks(c) {
                        sq_sum += lane_sum_sq_slice(ch);
                    }
                    (T::ZERO, T::ONE / (sq_sum / count + eps).sqrt())
                };
                write_stat(mean_ptr, o, m);
                write_stat(inv_ptr, o, s);
                // SAFETY: row `o < outer` lies inside `y` (checked length); one task per row.
                let yr = unsafe { slots(y_ptr, o * n, n) };
                write_affine_slice(xr, yr, m, s, weight, bias);
            }
        }
    })
    .map_err(|(need, got)| NormError::ScratchTooSmall { need, got })
}

/// Whole-unit tiled long-row `NormRow` forward (kept out of the short/contiguous `run_units`
/// closure so its extra chunk loops do not increase register pressure there).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_tiled_long_norm_forward<T: Real>(
    center: bool,
    shape: AxisShape,
    sched: &Schedule,
    len: usize,
    eps: T,
    x: &[T],
    weight: Option<&[T]>,
    bias: Option<&[T]>,
    y_ptr: SendPtr<MaybeUninit<T>>,
    mean_ptr: Option<SendPtr<T>>,
    inv_ptr: Option<SendPtr<T>>,
    scratch: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let per = 3 * sched.block;
    let s_ptr = SendPtr(scratch.as_mut_ptr());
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
                let (slab, b) = (u / sched.blocks, u % sched.blocks);
                let col = b * sched.block;
                let w = sched.block.min(shape.inner - col);
                let base = slab * shape.inner * n + col;
                let at = |j: usize| base + j * shape.inner;
                let count = T::from_usize(n);
                let (mr, rest) = region.split_at_mut(sched.block);
                let (sr, chunk_p) = rest.split_at_mut(sched.block);
                let mr = fill(&mut mr[..w], T::ZERO);
                let sr = fill(&mut sr[..w], T::ZERO);
                if center {
                    let mut j0 = 0;
                    while j0 < n {
                        let j1 = (j0 + c).min(n);
                        let p = fill(&mut chunk_p[..w], T::ZERO);
                        for j in j0..j1 {
                            for (a, &v) in p.iter_mut().zip(&x[at(j)..at(j) + w]) {
                                *a += v;
                            }
                        }
                        for (a, &v) in mr.iter_mut().zip(p.iter()) {
                            *a += v;
                        }
                        j0 = j1;
                    }
                    for a in mr.iter_mut() {
                        *a = *a / count;
                    }
                }
                let mut j0 = 0;
                while j0 < n {
                    let j1 = (j0 + c).min(n);
                    let p = fill(&mut chunk_p[..w], T::ZERO);
                    for j in j0..j1 {
                        for ((a, &m), &v) in p.iter_mut().zip(mr.iter()).zip(&x[at(j)..at(j) + w]) {
                            let d = v - m;
                            *a += d * d;
                        }
                    }
                    for (a, &v) in sr.iter_mut().zip(p.iter()) {
                        *a += v;
                    }
                    j0 = j1;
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
        },
    )
    .map_err(|(need, got)| NormError::ScratchTooSmall { need, got })
}

/// Split-row contiguous long-row `NormRow` forward.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn split_contiguous_norm_forward<T: Real>(
    center: bool,
    shape: AxisShape,
    eps: T,
    x: &[T],
    weight: Option<&[T]>,
    bias: Option<&[T]>,
    y_ptr: SendPtr<MaybeUninit<T>>,
    mean_ptr: Option<SendPtr<T>>,
    inv_ptr: Option<SendPtr<T>>,
    scratch: &mut [MaybeUninit<T>],
    width: usize,
    mut exec: Exec<'_>,
) {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let outer = shape.outer;
    let chunks = n.div_ceil(c);
    let total_chunks = outer * chunks;
    let count = T::from_usize(n);
    let (partials, rest) = scratch.split_at_mut(total_chunks);
    let (means_raw, rest) = rest.split_at_mut(outer);
    let (invs_raw, _) = rest.split_at_mut(outer);

    let means: &[T] = if center {
        let p_ptr = SendPtr(partials.as_mut_ptr());
        run_flat_units(total_chunks, width, exec.reborrow(), false, |_, u0, u1| {
            for u in u0..u1 {
                let (o, ch) = (u / chunks, u % chunks);
                let lo = ch * c;
                let w = c.min(n - lo);
                let xr = &x[o * n + lo..o * n + lo + w];
                let s = lane_sum_slice(xr);
                // SAFETY: `u < total_chunks == partials.len()`, disjoint across `u`.
                unsafe { (*p_ptr.as_ptr().add(u)).write(s) };
            }
        });
        // SAFETY: every slot of `partials` was written above.
        let p_init = unsafe { init(partials) };
        for o in 0..outer {
            let mut total = T::ZERO;
            for &p in &p_init[o * chunks..(o + 1) * chunks] {
                total += p;
            }
            let m = total / count;
            means_raw[o].write(m);
            if let Some(mp) = mean_ptr {
                // SAFETY: `mean.len() == outer` was checked and `o < outer`.
                unsafe { *mp.as_ptr().add(o) = m };
            }
        }
        // SAFETY: every mean was just written.
        unsafe { init(means_raw) }
    } else {
        let z = fill(means_raw, T::ZERO);
        if let Some(mp) = mean_ptr {
            for o in 0..outer {
                // SAFETY: `mean.len() == outer` was checked and `o < outer`.
                unsafe { *mp.as_ptr().add(o) = T::ZERO };
            }
        }
        z
    };

    let p_ptr = SendPtr(partials.as_mut_ptr());
    run_flat_units(total_chunks, width, exec.reborrow(), false, |_, u0, u1| {
        for u in u0..u1 {
            let (o, ch) = (u / chunks, u % chunks);
            let lo = ch * c;
            let w = c.min(n - lo);
            let xr = &x[o * n + lo..o * n + lo + w];
            let m = means[o];
            let s = if center {
                lane_sum_var_slice(xr, m)
            } else {
                lane_sum_sq_slice(xr)
            };
            // SAFETY: `u < total_chunks == partials.len()`, disjoint across `u`.
            unsafe { (*p_ptr.as_ptr().add(u)).write(s) };
        }
    });
    // SAFETY: every slot of `partials` was written above.
    let p_init = unsafe { init(partials) };
    for o in 0..outer {
        let mut total = T::ZERO;
        for &p in &p_init[o * chunks..(o + 1) * chunks] {
            total += p;
        }
        let inv = T::ONE / (total / count + eps).sqrt();
        invs_raw[o].write(inv);
        if let Some(ip) = inv_ptr {
            // SAFETY: `inv.len() == outer` was checked and `o < outer`.
            unsafe { *ip.as_ptr().add(o) = inv };
        }
    }
    // SAFETY: every inv was just written.
    let invs: &[T] = unsafe { init(invs_raw) };

    run_flat_units(total_chunks, width, exec, false, |_, u0, u1| {
        for u in u0..u1 {
            let (o, ch) = (u / chunks, u % chunks);
            let lo = ch * c;
            let w = c.min(n - lo);
            let xr = &x[o * n + lo..o * n + lo + w];
            let (m, s) = (means[o], invs[o]);
            // SAFETY: `(o, ch)` spans lie inside `y` and are disjoint across `u`.
            let yr = unsafe { slots(y_ptr, o * n + lo, w) };
            write_affine_slice(
                xr,
                yr,
                m,
                s,
                weight.map(|wt| &wt[lo..lo + w]),
                bias.map(|b| &b[lo..lo + w]),
            );
        }
    });
}

/// Split-row tiled long-row `NormRow` forward.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn split_tiled_norm_forward<T: Real>(
    center: bool,
    shape: AxisShape,
    sched: &Schedule,
    eps: T,
    x: &[T],
    weight: Option<&[T]>,
    bias: Option<&[T]>,
    y_ptr: SendPtr<MaybeUninit<T>>,
    mean_ptr: Option<SendPtr<T>>,
    inv_ptr: Option<SendPtr<T>>,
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
    let total_units = sched.units * chunks;
    let count = T::from_usize(n);
    let (partials, rest) = scratch.split_at_mut(chunks * rows);
    let (means_raw, rest) = rest.split_at_mut(rows);
    let (invs_raw, _) = rest.split_at_mut(rows);

    let means: &[T] = if center {
        let p_ptr = SendPtr(partials.as_mut_ptr());
        run_flat_units(total_units, width, exec.reborrow(), false, |_, u0, u1| {
            for idx in u0..u1 {
                let (tu, ch) = (idx / chunks, idx % chunks);
                let (slab, b) = (tu / sched.blocks, tu % sched.blocks);
                let col = b * sched.block;
                let w = sched.block.min(inner - col);
                let base = slab * inner * n + col;
                let j0 = ch * c;
                let j1 = (j0 + c).min(n);
                let p_off = (slab * chunks + ch) * inner + col;
                // SAFETY: disjoint per `(tu, ch)` inside `partials`.
                let p = fill(unsafe { slots(p_ptr, p_off, w) }, T::ZERO);
                for j in j0..j1 {
                    let at = base + j * inner;
                    for (a, &v) in p.iter_mut().zip(&x[at..at + w]) {
                        *a += v;
                    }
                }
            }
        });
        // SAFETY: Pass 1 wrote every slot of `partials`.
        let p_init = unsafe { init(partials) };
        let ms = fill(means_raw, T::ZERO);
        for slab in 0..outer {
            let dst = &mut ms[slab * inner..(slab + 1) * inner];
            for ch in 0..chunks {
                let p = &p_init[(slab * chunks + ch) * inner..(slab * chunks + ch + 1) * inner];
                for (a, &v) in dst.iter_mut().zip(p) {
                    *a += v;
                }
            }
            for a in dst.iter_mut() {
                *a = *a / count;
            }
        }
        if let Some(mp) = mean_ptr {
            for (r, &m) in ms.iter().enumerate() {
                // SAFETY: `mean.len() == rows` was checked.
                unsafe { *mp.as_ptr().add(r) = m };
            }
        }
        ms
    } else {
        fill(means_raw, T::ZERO)
    };

    let p_ptr = SendPtr(partials.as_mut_ptr());
    run_flat_units(total_units, width, exec.reborrow(), false, |_, u0, u1| {
        for idx in u0..u1 {
            let (tu, ch) = (idx / chunks, idx % chunks);
            let (slab, b) = (tu / sched.blocks, tu % sched.blocks);
            let col = b * sched.block;
            let w = sched.block.min(inner - col);
            let base = slab * inner * n + col;
            let j0 = ch * c;
            let j1 = (j0 + c).min(n);
            let mr = &means[slab * inner + col..slab * inner + col + w];
            let p_off = (slab * chunks + ch) * inner + col;
            // SAFETY: disjoint per `(tu, ch)` inside `partials`.
            let p = fill(unsafe { slots(p_ptr, p_off, w) }, T::ZERO);
            for j in j0..j1 {
                let at = base + j * inner;
                for ((a, &m), &v) in p.iter_mut().zip(mr.iter()).zip(&x[at..at + w]) {
                    let d = v - m;
                    *a += d * d;
                }
            }
        }
    });
    // SAFETY: Pass 2 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };
    let invs = fill(invs_raw, T::ZERO);
    for slab in 0..outer {
        let dst = &mut invs[slab * inner..(slab + 1) * inner];
        for ch in 0..chunks {
            let p = &p_init[(slab * chunks + ch) * inner..(slab * chunks + ch + 1) * inner];
            for (a, &v) in dst.iter_mut().zip(p) {
                *a += v;
            }
        }
        for a in dst.iter_mut() {
            *a = T::ONE / (*a / count + eps).sqrt();
        }
    }
    if let Some(ip) = inv_ptr {
        for (r, &s) in invs.iter().enumerate() {
            // SAFETY: `inv.len() == rows` was checked.
            unsafe { *ip.as_ptr().add(r) = s };
        }
    }

    run_flat_units(total_units, width, exec, false, |_, u0, u1| {
        for idx in u0..u1 {
            let (tu, ch) = (idx / chunks, idx % chunks);
            let (slab, b) = (tu / sched.blocks, tu % sched.blocks);
            let col = b * sched.block;
            let w = sched.block.min(inner - col);
            let base = slab * inner * n + col;
            let j0 = ch * c;
            let j1 = (j0 + c).min(n);
            let mr = &means[slab * inner + col..slab * inner + col + w];
            let sr = &invs[slab * inner + col..slab * inner + col + w];
            for j in j0..j1 {
                let at = base + j * inner;
                let (wj, bj) = (weight.map(|v| v[j]), bias.map(|v| v[j]));
                // SAFETY: disjoint per `(tu, ch, j)` inside `y`.
                let yr = unsafe { slots(y_ptr, at, w) };
                for (k, (slot, &v)) in yr.iter_mut().zip(&x[at..at + w]).enumerate() {
                    slot.write(affine(v, mr[k], sr[k], wj, bj));
                }
            }
        }
    });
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
    mut exec: Exec<'_>,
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

    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let sched = Schedule::of::<T>(shape, exec.budget().get());
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    if n > c {
        if !exec.is_serial() && n > split_min_elems::<T>() {
            // One reduction pass (`Reduce`) plus one elementwise output pass (`Map`).
            let est = KernelClass::Reduce.estimate(len) + KernelClass::Map.estimate(len);
            let width = split_width(&exec, est, 2);
            let need = split_scratch_len::<T>(spec, shape, NormEntry::VjpInput);
            if sched.units < width && scratch.len() >= need {
                if shape.inner == 1 {
                    split_contiguous_norm_vjp_input(
                        spec.center,
                        shape,
                        x,
                        mean,
                        inv,
                        weight,
                        dy,
                        dx_ptr,
                        scratch,
                        width,
                        exec.reborrow(),
                    );
                } else {
                    split_tiled_norm_vjp_input(
                        spec.center,
                        shape,
                        &sched,
                        x,
                        mean,
                        inv,
                        weight,
                        dy,
                        dx_ptr,
                        scratch,
                        width,
                        exec.reborrow(),
                    );
                }
                return Ok(());
            }
        }
        return if shape.inner == 1 {
            run_contiguous_long_norm_vjp_input(
                spec.center,
                shape,
                &sched,
                len,
                x,
                mean,
                inv,
                weight,
                dy,
                dx_ptr,
                exec,
            )
        } else {
            run_tiled_long_norm_vjp_input(
                shape, &sched, len, x, mean, inv, weight, dy, dx_ptr, scratch, exec,
            )
        };
    }
    let per = per_task::<T>(shape, NormEntry::VjpInput, &sched);
    let count = T::from_usize(n);
    let center = spec.center;
    let mu = |r: usize| mean.map_or(T::ZERO, |m| m[r]);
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
                            let (sg, sgx, sx) = lane_sum3(n, |j| {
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

/// Whole-unit contiguous long-row `NormRow` input VJP: accumulates per-chunk eight-lane partials
/// directly in ascending chunk order (no scratch partial round-trip, no flat-pass overhead) with
/// pre-sliced chunk loops and hoisted `weight` checks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_contiguous_long_norm_vjp_input<T: Real>(
    center: bool,
    shape: AxisShape,
    sched: &Schedule,
    len: usize,
    x: &[T],
    mean: Option<&[T]>,
    inv: &[T],
    weight: Option<&[T]>,
    dy: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let count = T::from_usize(n);
    run_units(sched.units, len, CLASS, 0, 0, exec, false, |_, u0, u1| {
        for u in u0..u1 {
            let r0 = u * sched.blocks;
            let r1 = (r0 + sched.blocks).min(shape.outer);
            for o in r0..r1 {
                let (xr, gr) = (&x[o * n..(o + 1) * n], &dy[o * n..(o + 1) * n]);
                let (m, s) = (mean.map_or(T::ZERO, |ms| ms[o]), inv[o]);
                let (mut sg, mut sgx, mut sx) = (T::ZERO, T::ZERO, T::ZERO);
                let mut lo = 0;
                while lo < n {
                    let w = c.min(n - lo);
                    if center {
                        let (pg, pgx, px) = lane_sum3_vjp_slice(
                            &xr[lo..lo + w],
                            &gr[lo..lo + w],
                            weight.map(|wt| &wt[lo..lo + w]),
                            m,
                            s,
                        );
                        sg += pg;
                        sgx += pgx;
                        sx += px;
                    } else {
                        sgx += lane_sum_vjp_gx_slice(
                            &xr[lo..lo + w],
                            &gr[lo..lo + w],
                            weight.map(|wt| &wt[lo..lo + w]),
                            m,
                            s,
                        );
                    }
                    lo += w;
                }
                let mean_gx = sgx / count;
                let mean_gc = if center {
                    (sg - sx * mean_gx) / count
                } else {
                    T::ZERO
                };
                // SAFETY: as in the forward.
                let dr = unsafe { slots(dx_ptr, o * n, n) };
                write_vjp_dx_slice(xr, gr, dr, weight, m, s, mean_gx, mean_gc);
            }
        }
    })
    .map_err(|(need, got)| NormError::ScratchTooSmall { need, got })
}

/// Whole-unit tiled long-row `NormRow` input VJP (kept out of the short/contiguous `run_units`
/// closure so its extra chunk loops do not increase register pressure there).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_tiled_long_norm_vjp_input<T: Real>(
    shape: AxisShape,
    sched: &Schedule,
    len: usize,
    x: &[T],
    mean: Option<&[T]>,
    inv: &[T],
    weight: Option<&[T]>,
    dy: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
    scratch: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let per = 6 * sched.block;
    let count = T::from_usize(n);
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
                let (slab, b) = (u / sched.blocks, u % sched.blocks);
                let col = b * sched.block;
                let w = sched.block.min(shape.inner - col);
                let base = slab * shape.inner * n + col;
                let at = |j: usize| base + j * shape.inner;
                let r0 = slab * shape.inner + col;
                let (ag, rest) = region.split_at_mut(sched.block);
                let (agx, rest) = rest.split_at_mut(sched.block);
                let (ax, rest) = rest.split_at_mut(sched.block);
                let (pg, rest) = rest.split_at_mut(sched.block);
                let (pgx, rest) = rest.split_at_mut(sched.block);
                let (px, _) = rest.split_at_mut(sched.block);
                let invs = &inv[r0..r0 + w];
                let wt = |j: usize| weight.map_or(T::ONE, |v| v[j]);
                if let Some(ms) = mean.map(|m| &m[r0..r0 + w]) {
                    let ag = fill(&mut ag[..w], T::ZERO);
                    let agx = fill(&mut agx[..w], T::ZERO);
                    let ax = fill(&mut ax[..w], T::ZERO);
                    let mut j0 = 0;
                    while j0 < n {
                        let j1 = (j0 + c).min(n);
                        let pg = fill(&mut pg[..w], T::ZERO);
                        let pgx = fill(&mut pgx[..w], T::ZERO);
                        let px = fill(&mut px[..w], T::ZERO);
                        for j in j0..j1 {
                            let wj = wt(j);
                            let (xr, gr) = (&x[at(j)..at(j) + w], &dy[at(j)..at(j) + w]);
                            for k in 0..w {
                                let xh = (xr[k] - ms[k]) * invs[k];
                                let g = gr[k] * wj;
                                pg[k] += g;
                                pgx[k] += g * xh;
                                px[k] += xh;
                            }
                        }
                        for k in 0..w {
                            ag[k] += pg[k];
                            agx[k] += pgx[k];
                            ax[k] += px[k];
                        }
                        j0 = j1;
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
                    let mut j0 = 0;
                    while j0 < n {
                        let j1 = (j0 + c).min(n);
                        let pgx = fill(&mut pgx[..w], T::ZERO);
                        for j in j0..j1 {
                            let wj = wt(j);
                            let (xr, gr) = (&x[at(j)..at(j) + w], &dy[at(j)..at(j) + w]);
                            for k in 0..w {
                                pgx[k] += (gr[k] * wj) * (xr[k] * invs[k]);
                            }
                        }
                        for (a, &v) in agx.iter_mut().zip(pgx.iter()) {
                            *a += v;
                        }
                        j0 = j1;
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
        },
    )
    .map_err(|(need, got)| NormError::ScratchTooSmall { need, got })
}

/// Split-row contiguous long-row `NormRow` input VJP.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn split_contiguous_norm_vjp_input<T: Real>(
    center: bool,
    shape: AxisShape,
    x: &[T],
    mean: Option<&[T]>,
    inv: &[T],
    weight: Option<&[T]>,
    dy: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
    scratch: &mut [MaybeUninit<T>],
    width: usize,
    mut exec: Exec<'_>,
) {
    let c = chunk_elems::<T>();
    let n = shape.axis_len;
    let outer = shape.outer;
    let chunks = n.div_ceil(c);
    let total_chunks = outer * chunks;
    let count = T::from_usize(n);
    let planes = if center { 3 } else { 1 };
    let (partials, rest) = scratch.split_at_mut(total_chunks * planes);
    let (m_gx_raw, rest) = rest.split_at_mut(outer);
    let m_gc_raw = if center {
        &mut rest[..outer]
    } else {
        &mut [][..]
    };
    let plane = total_chunks;
    // Pass 1: chunk partials of `sum(g)`, `sum(g * xhat)` and `sum(xhat)`.
    let p_ptr = SendPtr(partials.as_mut_ptr());
    run_flat_units(total_chunks, width, exec.reborrow(), false, |_, u0, u1| {
        for u in u0..u1 {
            let (o, ch) = (u / chunks, u % chunks);
            let lo = ch * c;
            let w = c.min(n - lo);
            let xr = &x[o * n + lo..o * n + lo + w];
            let gr = &dy[o * n + lo..o * n + lo + w];
            let m = mean.map_or(T::ZERO, |ms| ms[o]);
            let s = inv[o];
            let wt = weight.map(|wt| &wt[lo..lo + w]);
            if center {
                let (sg, sgx, sx) = lane_sum3_vjp_slice_split(xr, gr, wt, m, s);
                // SAFETY: `u < total_chunks` and the planes are disjoint across `u`.
                unsafe {
                    (*p_ptr.as_ptr().add(u)).write(sg);
                    (*p_ptr.as_ptr().add(plane + u)).write(sgx);
                    (*p_ptr.as_ptr().add(2 * plane + u)).write(sx);
                }
            } else {
                let sgx = lane_sum_vjp_gx_slice(xr, gr, wt, m, s);
                // SAFETY: `u < total_chunks`, disjoint across `u`.
                unsafe { (*p_ptr.as_ptr().add(u)).write(sgx) };
            }
        }
    });
    // SAFETY: Pass 1 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };
    if center {
        for o in 0..outer {
            let (mut sg, mut sgx, mut sx) = (T::ZERO, T::ZERO, T::ZERO);
            for ch in 0..chunks {
                let i = o * chunks + ch;
                sg += p_init[i];
                sgx += p_init[plane + i];
                sx += p_init[2 * plane + i];
            }
            let mean_gx = sgx / count;
            m_gx_raw[o].write(mean_gx);
            m_gc_raw[o].write((sg - sx * mean_gx) / count);
        }
    } else {
        for o in 0..outer {
            let mut total = T::ZERO;
            for &p in &p_init[o * chunks..(o + 1) * chunks] {
                total += p;
            }
            m_gx_raw[o].write(total / count);
        }
    }
    // SAFETY: every row `mean_gx` and (for LayerNorm) `mean_gc` was just written.
    let mean_gx: &[T] = unsafe { init(m_gx_raw) };
    let mean_gc: &[T] = if center {
        unsafe { init(m_gc_raw) }
    } else {
        &[]
    };

    // Final pass: write `dx`.
    run_flat_units(total_chunks, width, exec, false, |_, u0, u1| {
        for u in u0..u1 {
            let (o, ch) = (u / chunks, u % chunks);
            let lo = ch * c;
            let w = c.min(n - lo);
            let xr = &x[o * n + lo..o * n + lo + w];
            let gr = &dy[o * n + lo..o * n + lo + w];
            let m = mean.map_or(T::ZERO, |ms| ms[o]);
            let s = inv[o];
            let mgc = if center { mean_gc[o] } else { T::ZERO };
            let mgx = mean_gx[o];
            // SAFETY: `(o, ch)` spans lie inside `dx` and are disjoint across `u`.
            let dr = unsafe { slots(dx_ptr, o * n + lo, w) };
            write_vjp_dx_slice(xr, gr, dr, weight.map(|wt| &wt[lo..lo + w]), m, s, mgx, mgc);
        }
    });
}

/// Split-row tiled long-row `NormRow` input VJP.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn split_tiled_norm_vjp_input<T: Real>(
    center: bool,
    shape: AxisShape,
    sched: &Schedule,
    x: &[T],
    mean: Option<&[T]>,
    inv: &[T],
    weight: Option<&[T]>,
    dy: &[T],
    dx_ptr: SendPtr<MaybeUninit<T>>,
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
    let total_units = sched.units * chunks;
    let count = T::from_usize(n);
    let part_len = chunks * rows;
    let planes = if center { 3 } else { 1 };
    let (partials, rest) = scratch.split_at_mut(part_len * planes);
    let (m_gx_raw, rest) = rest.split_at_mut(rows);
    let m_gc_raw = if center {
        &mut rest[..rows]
    } else {
        &mut [][..]
    };
    let wt = |j: usize| weight.map_or(T::ONE, |v| v[j]);

    // Pass 1: chunk partials of `sum(g)`, `sum(g * xhat)` and `sum(xhat)`.
    let p_ptr = SendPtr(partials.as_mut_ptr());
    run_flat_units(total_units, width, exec.reborrow(), false, |_, u0, u1| {
        for idx in u0..u1 {
            let (tu, ch) = (idx / chunks, idx % chunks);
            let (slab, b) = (tu / sched.blocks, tu % sched.blocks);
            let col = b * sched.block;
            let w = sched.block.min(inner - col);
            let base = slab * inner * n + col;
            let r0 = slab * inner + col;
            let j0 = ch * c;
            let j1 = (j0 + c).min(n);
            let p_off = (slab * chunks + ch) * inner + col;
            let invs = &inv[r0..r0 + w];
            let means = mean.map(|m| &m[r0..r0 + w]);
            match means {
                Some(ms) => {
                    // SAFETY: disjoint per `(tu, ch)` inside each plane of `partials`.
                    let (cg, cgx, cx) = unsafe {
                        (
                            fill(slots(p_ptr, p_off, w), T::ZERO),
                            fill(slots(p_ptr, part_len + p_off, w), T::ZERO),
                            fill(slots(p_ptr, 2 * part_len + p_off, w), T::ZERO),
                        )
                    };
                    for j in j0..j1 {
                        let wj = wt(j);
                        let at = base + j * inner;
                        let (xr, gr) = (&x[at..at + w], &dy[at..at + w]);
                        for k in 0..w {
                            let xh = (xr[k] - ms[k]) * invs[k];
                            let g = gr[k] * wj;
                            cg[k] += g;
                            cgx[k] += g * xh;
                            cx[k] += xh;
                        }
                    }
                }
                None => {
                    // SAFETY: disjoint per `(tu, ch)` inside `partials`.
                    let cgx = fill(unsafe { slots(p_ptr, p_off, w) }, T::ZERO);
                    for j in j0..j1 {
                        let wj = wt(j);
                        let at = base + j * inner;
                        let (xr, gr) = (&x[at..at + w], &dy[at..at + w]);
                        for k in 0..w {
                            cgx[k] += (gr[k] * wj) * (xr[k] * invs[k]);
                        }
                    }
                }
            }
        }
    });
    // SAFETY: Pass 1 wrote every slot of `partials`.
    let p_init = unsafe { init(partials) };
    let mean_gx = fill(m_gx_raw, T::ZERO);
    let mean_gc: &mut [T] = if center {
        let mean_gc = fill(m_gc_raw, T::ZERO);
        for slab in 0..outer {
            for k in 0..inner {
                let r = slab * inner + k;
                let (mut sg, mut sgx, mut sx) = (T::ZERO, T::ZERO, T::ZERO);
                for ch in 0..chunks {
                    let i = (slab * chunks + ch) * inner + k;
                    sg += p_init[i];
                    sgx += p_init[part_len + i];
                    sx += p_init[2 * part_len + i];
                }
                let mgx = sgx / count;
                mean_gx[r] = mgx;
                mean_gc[r] = (sg - sx * mgx) / count;
            }
        }
        mean_gc
    } else {
        for slab in 0..outer {
            let dst = &mut mean_gx[slab * inner..(slab + 1) * inner];
            for ch in 0..chunks {
                let p = &p_init[(slab * chunks + ch) * inner..(slab * chunks + ch + 1) * inner];
                for (a, &v) in dst.iter_mut().zip(p) {
                    *a += v;
                }
            }
            for a in dst.iter_mut() {
                *a = *a / count;
            }
        }
        &mut []
    };

    // Final pass: write `dx`.
    run_flat_units(total_units, width, exec, false, |_, u0, u1| {
        for idx in u0..u1 {
            let (tu, ch) = (idx / chunks, idx % chunks);
            let (slab, b) = (tu / sched.blocks, tu % sched.blocks);
            let col = b * sched.block;
            let w = sched.block.min(inner - col);
            let base = slab * inner * n + col;
            let r0 = slab * inner + col;
            let j0 = ch * c;
            let j1 = (j0 + c).min(n);
            let invs = &inv[r0..r0 + w];
            let means = mean.map(|m| &m[r0..r0 + w]);
            let agx = &mean_gx[r0..r0 + w];
            let ag = if center { &mean_gc[r0..r0 + w] } else { &[] };
            for j in j0..j1 {
                let wj = wt(j);
                let at = base + j * inner;
                let (xr, gr) = (&x[at..at + w], &dy[at..at + w]);
                // SAFETY: disjoint per `(tu, ch, j)` inside `dx`.
                let dr = unsafe { slots(dx_ptr, at, w) };
                match means {
                    Some(ms) => {
                        for (k, slot) in dr.iter_mut().enumerate() {
                            let s = invs[k];
                            let g = gr[k] * wj;
                            slot.write(s * (g - (xr[k] - ms[k]) * s * agx[k] - ag[k]));
                        }
                    }
                    None => {
                        for (k, slot) in dr.iter_mut().enumerate() {
                            let s = invs[k];
                            let g = gr[k] * wj;
                            slot.write(s * (g - xr[k] * s * agx[k]));
                        }
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------- VJP params

/// Output slot of a parameter-VJP partial: initialized (`T`, direct output when
/// `outer <= PARAM_CHUNK`) or uninitialized (`MaybeUninit<T>`, caller scratch when
/// `outer > PARAM_CHUNK`).
trait WriteSlot<T: Copy>: Sized {
    fn write_val(&mut self, v: T);

    /// View a slice whose every element has been written by [`write_val`](Self::write_val) as
    /// `&mut [T]`.
    ///
    /// # Safety
    /// Every element of `slice` must have been initialized.
    unsafe fn assume_slice_mut(slice: &mut [Self]) -> &mut [T];
}

impl<T: Copy> WriteSlot<T> for T {
    #[inline(always)]
    fn write_val(&mut self, v: T) {
        *self = v;
    }

    #[inline(always)]
    unsafe fn assume_slice_mut(slice: &mut [Self]) -> &mut [T] {
        slice
    }
}

impl<T: Copy> WriteSlot<T> for MaybeUninit<T> {
    #[inline(always)]
    fn write_val(&mut self, v: T) {
        self.write(v);
    }

    #[inline(always)]
    unsafe fn assume_slice_mut(slice: &mut [Self]) -> &mut [T] {
        // SAFETY: forwarded to the caller.
        unsafe { init(slice) }
    }
}

/// Write the first outer slab `o == o0` of a contiguous parameter-VJP strip (`T::ZERO + term`,
/// bit-identical to zero-filling and `+=` even for `-0.0`).
#[inline(always)]
fn write_param_row<T: Real, S: WriteSlot<T>>(
    xr: &[T],
    gr: &[T],
    m: Option<T>,
    s: T,
    pw: Option<&mut [S]>,
    pb: Option<&mut [S]>,
) {
    match (pw, pb, m) {
        (Some(pw), Some(pb), Some(m)) => {
            for (((aw, ab), &g), &v) in pw.iter_mut().zip(pb).zip(gr).zip(xr) {
                aw.write_val(T::ZERO + g * ((v - m) * s));
                ab.write_val(T::ZERO + g);
            }
        }
        (Some(pw), Some(pb), None) => {
            for (((aw, ab), &g), &v) in pw.iter_mut().zip(pb).zip(gr).zip(xr) {
                aw.write_val(T::ZERO + g * (v * s));
                ab.write_val(T::ZERO + g);
            }
        }
        (Some(pw), None, Some(m)) => {
            for ((aw, &g), &v) in pw.iter_mut().zip(gr).zip(xr) {
                aw.write_val(T::ZERO + g * ((v - m) * s));
            }
        }
        (Some(pw), None, None) => {
            for ((aw, &g), &v) in pw.iter_mut().zip(gr).zip(xr) {
                aw.write_val(T::ZERO + g * (v * s));
            }
        }
        (None, Some(pb), _) => {
            for (ab, &g) in pb.iter_mut().zip(gr) {
                ab.write_val(T::ZERO + g);
            }
        }
        (None, None, _) => {}
    }
}

/// Accumulate a subsequent outer slab `o > o0` of a contiguous parameter-VJP strip.
#[inline(always)]
fn accum_param_row<T: Real>(
    xr: &[T],
    gr: &[T],
    m: Option<T>,
    s: T,
    pw: Option<&mut [T]>,
    pb: Option<&mut [T]>,
) {
    match (pw, pb, m) {
        (Some(pw), Some(pb), Some(m)) => {
            for (((aw, ab), &g), &v) in pw.iter_mut().zip(pb).zip(gr).zip(xr) {
                *aw += g * ((v - m) * s);
                *ab += g;
            }
        }
        (Some(pw), Some(pb), None) => {
            for (((aw, ab), &g), &v) in pw.iter_mut().zip(pb).zip(gr).zip(xr) {
                *aw += g * (v * s);
                *ab += g;
            }
        }
        (Some(pw), None, Some(m)) => {
            for ((aw, &g), &v) in pw.iter_mut().zip(gr).zip(xr) {
                *aw += g * ((v - m) * s);
            }
        }
        (Some(pw), None, None) => {
            for ((aw, &g), &v) in pw.iter_mut().zip(gr).zip(xr) {
                *aw += g * (v * s);
            }
        }
        (None, Some(pb), _) => {
            for (ab, &g) in pb.iter_mut().zip(gr) {
                *ab += g;
            }
        }
        (None, None, _) => {}
    }
}

/// `(sum_i gr[i] * ((xr[i] - m[i]) * inv[i]), sum_i gr[i])` over eight fixed lanes, identical
/// in order to two [`crate::real::lane_sum`] calls.
#[inline(always)]
fn lane_sum_param_wb_slice<T: Real>(
    xr: &[T],
    gr: &[T],
    mean: Option<&[T]>,
    inv: &[T],
) -> (T, T) {
    let (mut aw, mut ab) = ([T::ZERO; 8], [T::ZERO; 8]);
    let (xc, xrem) = xr.as_chunks::<8>();
    let (gc, grem) = gr.as_chunks::<8>();
    let (ic, irem) = inv.as_chunks::<8>();
    match mean {
        Some(ms) => {
            let (mc, mrem) = ms.as_chunks::<8>();
            for (((x, g), m), iv) in xc.iter().zip(gc).zip(mc).zip(ic) {
                for k in 0..8 {
                    aw[k] += g[k] * ((x[k] - m[k]) * iv[k]);
                    ab[k] += g[k];
                }
            }
            for (k, (((&x, &g), &m), &iv)) in
                xrem.iter().zip(grem).zip(mrem).zip(irem).enumerate()
            {
                aw[k] += g * ((x - m) * iv);
                ab[k] += g;
            }
        }
        None => {
            for ((x, g), iv) in xc.iter().zip(gc).zip(ic) {
                for k in 0..8 {
                    aw[k] += g[k] * (x[k] * iv[k]);
                    ab[k] += g[k];
                }
            }
            for (k, ((&x, &g), &iv)) in xrem.iter().zip(grem).zip(irem).enumerate() {
                aw[k] += g * (x * iv);
                ab[k] += g;
            }
        }
    }
    let reduce = |a: [T; 8]| ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    (reduce(aw), reduce(ab))
}

/// `sum_i gr[i] * ((xr[i] - m[i]) * inv[i])` over eight fixed lanes, identical in order to
/// [`crate::real::lane_sum`].
#[inline(always)]
fn lane_sum_param_w_slice<T: Real>(xr: &[T], gr: &[T], mean: Option<&[T]>, inv: &[T]) -> T {
    let mut aw = [T::ZERO; 8];
    let (xc, xrem) = xr.as_chunks::<8>();
    let (gc, grem) = gr.as_chunks::<8>();
    let (ic, irem) = inv.as_chunks::<8>();
    match mean {
        Some(ms) => {
            let (mc, mrem) = ms.as_chunks::<8>();
            for (((x, g), m), iv) in xc.iter().zip(gc).zip(mc).zip(ic) {
                for k in 0..8 {
                    aw[k] += g[k] * ((x[k] - m[k]) * iv[k]);
                }
            }
            for (k, (((&x, &g), &m), &iv)) in
                xrem.iter().zip(grem).zip(mrem).zip(irem).enumerate()
            {
                aw[k] += g * ((x - m) * iv);
            }
        }
        None => {
            for ((x, g), iv) in xc.iter().zip(gc).zip(ic) {
                for k in 0..8 {
                    aw[k] += g[k] * (x[k] * iv[k]);
                }
            }
            for (k, ((&x, &g), &iv)) in xrem.iter().zip(grem).zip(irem).enumerate() {
                aw[k] += g * (x * iv);
            }
        }
    }
    ((aw[0] + aw[1]) + (aw[2] + aw[3])) + ((aw[4] + aw[5]) + (aw[6] + aw[7]))
}

/// Accumulate parameter-VJP chunk `o0..o1` (`o0 < o1`) for parameter entries `j0..j1`
/// (`j0 < j1`) into `pw` and `pb` (each of length `j1 - j0`, when `Some`), overwriting every
/// slot. Returns the initialized views.
#[allow(clippy::too_many_arguments)]
fn accum_param_chunk<'a, T: Real, S: WriteSlot<T>>(
    inner: usize,
    n: usize,
    x: &[T],
    mean: Option<&[T]>,
    inv: &[T],
    dy: &[T],
    o0: usize,
    o1: usize,
    j0: usize,
    j1: usize,
    mut pw: Option<&'a mut [S]>,
    mut pb: Option<&'a mut [S]>,
) -> (Option<&'a mut [T]>, Option<&'a mut [T]>) {
    debug_assert!(o0 < o1);
    debug_assert!(j0 < j1);
    let len = j1 - j0;
    if inner == 1 {
        let strip = if o1 - o0 == 1 {
            len
        } else {
            param_strip_elems::<T>()
        };
        let mut off = 0;
        while off < len {
            let w = strip.min(len - off);
            let s0 = j0 + off;
            let s1 = s0 + w;
            let base = o0 * n;
            write_param_row(
                &x[base + s0..base + s1],
                &dy[base + s0..base + s1],
                mean.map(|ms| ms[o0]),
                inv[o0],
                pw.as_deref_mut().map(|p| &mut p[off..off + w]),
                pb.as_deref_mut().map(|p| &mut p[off..off + w]),
            );
            // SAFETY: `write_param_row` wrote every slot in `off..off + w`.
            let mut pw_s = pw
                .as_deref_mut()
                .map(|p| unsafe { S::assume_slice_mut(&mut p[off..off + w]) });
            let mut pb_s = pb
                .as_deref_mut()
                .map(|p| unsafe { S::assume_slice_mut(&mut p[off..off + w]) });
            for o in o0 + 1..o1 {
                let base = o * n;
                accum_param_row(
                    &x[base + s0..base + s1],
                    &dy[base + s0..base + s1],
                    mean.map(|ms| ms[o]),
                    inv[o],
                    pw_s.as_deref_mut(),
                    pb_s.as_deref_mut(),
                );
            }
            off += w;
        }
        // SAFETY: every strip `0..len` was initialized by `write_param_row`.
        return (
            pw.map(|p| unsafe { S::assume_slice_mut(p) }),
            pb.map(|p| unsafe { S::assume_slice_mut(p) }),
        );
    }

    // `inner > 1`: for each slab `o`, `i in 0..inner` is contiguous at `inner * (j + n * o)`.
    {
        let r = o0 * inner;
        let mean_r = mean.map(|ms| &ms[r..r + inner]);
        let inv_r = &inv[r..r + inner];
        match (pw.as_deref_mut(), pb.as_deref_mut()) {
            (Some(pw), Some(pb)) => {
                for (k, (aw, ab)) in pw.iter_mut().zip(pb).enumerate() {
                    let at = inner * (j0 + k + n * o0);
                    let (sw, sb) = lane_sum_param_wb_slice(
                        &x[at..at + inner],
                        &dy[at..at + inner],
                        mean_r,
                        inv_r,
                    );
                    aw.write_val(T::ZERO + sw);
                    ab.write_val(T::ZERO + sb);
                }
            }
            (Some(pw), None) => {
                for (k, aw) in pw.iter_mut().enumerate() {
                    let at = inner * (j0 + k + n * o0);
                    let sw = lane_sum_param_w_slice(
                        &x[at..at + inner],
                        &dy[at..at + inner],
                        mean_r,
                        inv_r,
                    );
                    aw.write_val(T::ZERO + sw);
                }
            }
            (None, Some(pb)) => {
                for (k, ab) in pb.iter_mut().enumerate() {
                    let at = inner * (j0 + k + n * o0);
                    let sb = lane_sum_slice(&dy[at..at + inner]);
                    ab.write_val(T::ZERO + sb);
                }
            }
            (None, None) => {}
        }
    }
    // SAFETY: the `o0` pass above initialized every slot in `pw` and `pb`.
    let mut pw = pw.map(|p| unsafe { S::assume_slice_mut(p) });
    let mut pb = pb.map(|p| unsafe { S::assume_slice_mut(p) });
    for o in o0 + 1..o1 {
        let r = o * inner;
        let mean_r = mean.map(|ms| &ms[r..r + inner]);
        let inv_r = &inv[r..r + inner];
        match (pw.as_deref_mut(), pb.as_deref_mut()) {
            (Some(pw), Some(pb)) => {
                for (k, (aw, ab)) in pw.iter_mut().zip(pb).enumerate() {
                    let at = inner * (j0 + k + n * o);
                    let (sw, sb) = lane_sum_param_wb_slice(
                        &x[at..at + inner],
                        &dy[at..at + inner],
                        mean_r,
                        inv_r,
                    );
                    *aw += sw;
                    *ab += sb;
                }
            }
            (Some(pw), None) => {
                for (k, aw) in pw.iter_mut().enumerate() {
                    let at = inner * (j0 + k + n * o);
                    *aw += lane_sum_param_w_slice(
                        &x[at..at + inner],
                        &dy[at..at + inner],
                        mean_r,
                        inv_r,
                    );
                }
            }
            (None, Some(pb)) => {
                for (k, ab) in pb.iter_mut().enumerate() {
                    let at = inner * (j0 + k + n * o);
                    *ab += lane_sum_slice(&dy[at..at + inner]);
                }
            }
            (None, None) => {}
        }
    }
    (pw, pb)
}

/// Parameter VJP of [`norm_row_forward`]: overwrites `dweight[j] = sum dy * xhat` and
/// `dbias[j] = sum dy`, summed over every `(i, o)`.
///
/// The sum runs in fixed chunks of [`PARAM_CHUNK`] outer slabs (each slab a lane reduction
/// over `inner`), with chunk partials merged in ascending chunk order so the result does not
/// depend on the thread count. When `outer <= PARAM_CHUNK` (one chunk), parameter entries split
/// directly across threads into `dweight` / `dbias` with no scratch; when `outer > PARAM_CHUNK`,
/// chunks (split further by parameter entry when fewer chunks than workers exist) write partials
/// into `scratch` and a second pass merges them in ascending chunk order. `scratch` is sized by
/// [`norm_row_scratch_len`] with [`NormEntry::VjpParams`] (half of it when only one output is
/// requested) and may be uninitialized. An empty `inner * outer` writes zeros.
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
    let (n, inner, outer) = (shape.axis_len, shape.inner, shape.outer);
    let chunks = outer.div_ceil(PARAM_CHUNK);
    let (has_w, has_b) = (dweight.is_some(), dbias.is_some());
    let j_block = if inner == 1 { COLUMN_BLOCK } else { 1 };
    let j_blocks = n.div_ceil(j_block);

    // Single outer chunk (`outer <= PARAM_CHUNK`): write outputs directly with no scratch and no
    // merge stage, splitting across parameter entries when parallel.
    if chunks == 1 {
        let width = split_width(&exec, CLASS.estimate(len), 1).min(j_blocks);
        if width <= 1 {
            accum_param_chunk(inner, n, x, mean, inv, dy, 0, outer, 0, n, dweight, dbias);
            return Ok(());
        }
        let dw_ptr = dweight.map(|d| SendPtr(d.as_mut_ptr()));
        let db_ptr = dbias.map(|d| SendPtr(d.as_mut_ptr()));
        run_flat_units(j_blocks, width, exec, false, |_, b0, b1| {
            let j0 = b0 * j_block;
            let j1 = (b1 * j_block).min(n);
            // SAFETY: `dweight`/`dbias` have `n` elements (checked), `j0 < j1 <= n`, and parameter
            // block ranges `b0..b1` are disjoint across tasks.
            let dw = dw_ptr
                .map(|p| unsafe { core::slice::from_raw_parts_mut(p.as_ptr().add(j0), j1 - j0) });
            let db = db_ptr
                .map(|p| unsafe { core::slice::from_raw_parts_mut(p.as_ptr().add(j0), j1 - j0) });
            accum_param_chunk(inner, n, x, mean, inv, dy, 0, outer, j0, j1, dw, db);
        });
        return Ok(());
    }

    // Multiple outer chunks (`outer > PARAM_CHUNK`): fixed chunks of `PARAM_CHUNK` outer slabs,
    // partials merged in ascending chunk order so the bits do not depend on the thread count.
    let plane = chunks * n;
    let b_off = if has_w { plane } else { 0 };
    let width = split_width(&exec, CLASS.estimate(len), 1);

    if width <= 1 {
        // Serial multi-chunk: accumulate chunk 0 directly into the outputs, then reuse one
        // L1-sized strip of `scratch` per plane for chunks `1..chunks` and merge in ascending
        // order. Same floating-point summation order as Stage 1 + Stage 2, without a full-plane
        // scratch round-trip.
        let strip = if inner == 1 {
            param_strip_elems::<T>().min(n)
        } else {
            n
        };
        let (mut sw_buf, mut sb_buf) = match (has_w, has_b) {
            (true, true) => {
                let (a, rest) = scratch.split_at_mut(strip);
                (Some(a), Some(&mut rest[..strip]))
            }
            (true, false) => (Some(&mut scratch[..strip]), None),
            (false, true) => (None, Some(&mut scratch[..strip])),
            (false, false) => (None, None),
        };
        let mut dweight = dweight;
        let mut dbias = dbias;
        let mut j0 = 0;
        while j0 < n {
            let j1 = (j0 + strip).min(n);
            let w = j1 - j0;
            accum_param_chunk(
                inner,
                n,
                x,
                mean,
                inv,
                dy,
                0,
                PARAM_CHUNK,
                j0,
                j1,
                dweight.as_deref_mut().map(|d| &mut d[j0..j1]),
                dbias.as_deref_mut().map(|d| &mut d[j0..j1]),
            );
            for c in 1..chunks {
                let o0 = c * PARAM_CHUNK;
                let o1 = (o0 + PARAM_CHUNK).min(outer);
                let (pw, pb) = accum_param_chunk(
                    inner,
                    n,
                    x,
                    mean,
                    inv,
                    dy,
                    o0,
                    o1,
                    j0,
                    j1,
                    sw_buf.as_deref_mut().map(|s| &mut s[..w]),
                    sb_buf.as_deref_mut().map(|s| &mut s[..w]),
                );
                if let (Some(dst), Some(part)) = (dweight.as_deref_mut(), pw) {
                    for (a, &v) in dst[j0..j1].iter_mut().zip(part.iter()) {
                        *a += v;
                    }
                }
                if let (Some(dst), Some(part)) = (dbias.as_deref_mut(), pb) {
                    for (a, &v) in dst[j0..j1].iter_mut().zip(part.iter()) {
                        *a += v;
                    }
                }
            }
            j0 = j1;
        }
        return Ok(());
    }

    // Parallel Stage 1: when `chunks >= width`, each task handles whole outer chunks (sequential
    // slab scans); when `chunks < width`, split each chunk across parameter-entry blocks so all
    // workers stay busy.
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    let (stage1_j_block, stage1_j_blocks) = if chunks >= width {
        (n, 1)
    } else {
        (j_block, j_blocks)
    };
    let stage1_units = chunks * stage1_j_blocks;
    run_flat_units(stage1_units, width, exec.reborrow(), false, |_, u0, u1| {
        let mut u = u0;
        while u < u1 {
            let c = u / stage1_j_blocks;
            let b0 = u % stage1_j_blocks;
            let c_end = ((c + 1) * stage1_j_blocks).min(u1);
            let b1 = b0 + (c_end - u);
            let j0 = b0 * stage1_j_block;
            let j1 = (b1 * stage1_j_block).min(n);
            let o0 = c * PARAM_CHUNK;
            let o1 = (o0 + PARAM_CHUNK).min(outer);
            // SAFETY: `scratch.len() >= planes * chunks * n` (checked), `c < chunks`,
            // `j0 < j1 <= n`, the `(c, j0..j1)` spans are disjoint across tasks, and the weight
            // and bias planes are disjoint (`b_off == plane` when both are present).
            let pw = has_w.then(|| unsafe { slots(s_ptr, c * n + j0, j1 - j0) });
            let pb = has_b.then(|| unsafe { slots(s_ptr, b_off + c * n + j0, j1 - j0) });
            accum_param_chunk(inner, n, x, mean, inv, dy, o0, o1, j0, j1, pw, pb);
            u = c_end;
        }
    });

    // Stage 2: chunks combined in ascending order, one column block per unit.
    let dw_ptr = dweight.map(|d| SendPtr(d.as_mut_ptr()));
    let db_ptr = dbias.map(|d| SendPtr(d.as_mut_ptr()));
    let blocks = n.div_ceil(COLUMN_BLOCK);
    let w2 = split_width(&exec, CLASS.estimate(plane * planes), 1).min(blocks);
    let combine = |b0: usize, b1: usize| {
        let j0 = b0 * COLUMN_BLOCK;
        let j1 = (b1 * COLUMN_BLOCK).min(n);
        let w = j1 - j0;
        for (out, off) in [(dw_ptr, 0), (db_ptr, b_off)] {
            let Some(out) = out else { continue };
            // SAFETY: the outputs have `n` elements (checked), `j0 < j1 <= n`, and column blocks
            // are disjoint across tasks.
            let dst = unsafe { core::slice::from_raw_parts_mut(out.as_ptr().add(j0), w) };
            // SAFETY: stage 1 has joined and initialized every partial; stage 2 only reads.
            let part0 = unsafe { init(slots(s_ptr, off + j0, w)) };
            dst.copy_from_slice(part0);
            for c in 1..chunks {
                // SAFETY: as for `part0`.
                let part = unsafe { init(slots(s_ptr, off + c * n + j0, w)) };
                for (a, &v) in dst.iter_mut().zip(part.iter()) {
                    *a += v;
                }
            }
        }
    };
    if w2 <= 1 {
        combine(0, blocks);
    } else {
        run_flat_units(blocks, w2, exec, false, |_, b0, b1| combine(b0, b1));
    }
    Ok(())
}
