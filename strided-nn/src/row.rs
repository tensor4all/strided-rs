//! Row families: `SoftmaxRow` (softmax, log-softmax, masked variants) and `NormRow`
//! (LayerNorm, RMSNorm), each with its forward and VJP entries, over buffers plus layout.
//!
//! These are the CPU families of tenferro-rs `docs/design/nn-ops-speed.md` §1-§2. The API
//! takes slices, an [`AxisShape`], an optional [`MaskRef`], caller scratch and an explicit
//! [`Exec`] token; it names no tensor, dtype or runtime type of any upper layer.
//!
//! # Layout
//!
//! A tensor reduced along one axis is viewed as the column-major `[inner, axis_len, outer]`
//! ([`AxisShape`]): element `(i, j, o)` sits at `i + inner * (j + axis_len * o)`. A **row** is
//! the `axis_len` elements `j = 0..axis_len` at a fixed `(i, o)`; its per-row statistic lives
//! at `r = i + inner * o`. Any axis of a compact tensor maps to this shape (`inner` is the
//! product of the extents before the axis, `outer` after it), so there is no separate
//! "last axis" entry.
//!
//! - **Contiguous schedule** (`inner == 1`): a row is contiguous (the row-major fast path of
//!   a reduction over the innermost axis). Short rows are handled a group of whole rows at a
//!   time, so one `exp` call covers many rows.
//! - **Tiled schedule** (`inner > 1`): a row is strided by `inner`; the kernel walks the axis
//!   one contiguous run of a column block at a time, keeping per-column statistics in
//!   scratch, with no transpose and no staging copy of `x`.
//!
//! # Numerics
//!
//! `SoftmaxRow` forward (masked entries are read as `-inf` before anything else):
//! `m' = max(max_j x'[j], LOWEST)`, `s = x' - m'`,
//! `sum' = max(sum_j exp(s), MIN_POSITIVE)` (NaN-propagating), then `y = exp(s) * (1 / sum')`
//! (the reciprocal times each element, as PyTorch's CPU softmax: within one extra rounding of
//! the true quotient, and a per-element divide costs more than the `exp` pass) or, with `log`,
//! `y = s - log(sum')`. The forward row sum `sum_j exp(s)` is accumulated in `f64` for `f32`
//! and `f64` alike, then narrowed once to `T` before the clamp, the reciprocal / `log`, and the
//! scaling. An all-masked or all-`-inf` row gives `y = 0` /
//! `-inf`; a participating `NaN` or `+inf` makes the row `NaN` (a `NaN` reaches `sum'` through
//! `exp(s)`, whether or not the maximum skipped it). `exp` and `log` are `elem-simd-math`'s.
//!
//! `SoftmaxRow` VJP, from the saved output `y`: `dx = y * (dy - sum(y * dy))`, or with `log`
//! `dx = dy - exp(y) * sum(dy)`. With a mask, the sums run over the kept entries only and a
//! masked entry gets an exact `0` written by a select (never `0 * dy`), so a `NaN` / `Inf` in
//! `dy` or `y` at a masked entry cannot reach the row. This is option (a) of the open
//! decision D2e of the design document.
//!
//! `NormRow` forward: `mean = sum x / n` (`center`; RMSNorm skips it), `c = x - mean`,
//! `inv = 1 / sqrt(sum c^2 / n + eps)`, `y = ((c * inv) * w) + b` with the weight and bias
//! optional for both norms. The VJPs are the closed forms `dx = inv * (g_c - mean(g_c))` with
//! `g_c = g - xhat * mean(g * xhat)` (RMSNorm drops `mean(g_c)`), `g = dy * w`, `xhat = c * inv`,
//! and `dweight = sum dy * xhat`, `dbias = sum dy` over every axis except the reduced one.
//!
//! # Determinism, long rows and the thread split
//!
//! - A row's reduction order depends on the shape only. Forward row sums accumulate in `f64`
//!   for `f32` and `f64` alike: contiguous rows in eight fixed lane accumulators per chunk; a
//!   **long** row (more than [`ROW_CHUNK_BYTES`] of data, i.e., `axis_len > chunk_elems::<T>()`)
//!   is reduced chunk by chunk of [`ROW_CHUNK_BYTES`], each chunk in eight lanes (contiguous) or
//!   source order per column (tiled), the chunk partials merged in ascending order, and its
//!   passes re-read `x` (exact multi-pass, no online recurrence). Short tiled rows sum per
//!   column in source order `j = 0, 1, ...`. The VJP sums follow the same order in `f64`.
//! - **Thread split.** Short rows are split across threads as groups of whole rows (contiguous)
//!   or `(outer slab, column block)` pairs (tiled). Long rows split whole units across threads
//!   when there are at least as many units as workers; when fewer units than workers exist
//!   (including a single long row or a narrow-`inner` tiled long row), `(unit, chunk)` pairs
//!   fan out across threads at the fixed [`ROW_CHUNK_BYTES`] chunk boundaries and the partials
//!   are merged in ascending chunk order, provided the row is above `ROW_SPLIT_MIN_BYTES` (a
//!   shorter long row stays on the whole-unit path). The entry decides the task count on the
//!   calling thread from the shape, the scratch and `exec`, and never nests parallelism. The
//!   budget changes how
//!   many units or chunks run at once, never what each chunk sums or the ascending merge order,
//!   so results are bitwise identical at every thread count and every SIMD level.
//! - **SIMD level.** The `SoftmaxRow` loops of a task (`f32` and `f64`) run inside one `pulp`
//!   dispatch, so a baseline build uses AVX2 or AVX-512 where the host has them. The level
//!   changes the speed only: the loops are auto-vectorized, which keeps the order of every
//!   floating-point operation.
//! - `NormRow` parameter VJP: fixed chunks of [`PARAM_CHUNK`] outer slabs (each a lane
//!   reduction over `inner`) into caller scratch, combined in ascending chunk order. Shapes the
//!   original schedule split over outer chunks keep that two-stage schedule; shapes where it had
//!   a single part split across threads by disjoint parameter-entry ranges instead, each entry
//!   keeping all outer-chunk partials and the ascending merge on its owning task. The reduction
//!   order is identical to the serial path at every thread count.
//!
//! # Scratch
//!
//! Scratch is explicit and may be uninitialized (`&mut [MaybeUninit<T>]`): every entry writes
//! a scratch element before reading it. Size it with [`softmax_row_scratch_len`] /
//! [`norm_row_scratch_len`] for the budget of the `Exec` the call will use. Each task owns one
//! region of the scratch and reuses it for every unit it handles; the task count is capped by
//! the regions the scratch holds.
//!
//! # Errors
//!
//! Every entry validates its arguments and returns [`SoftmaxError`](crate::SoftmaxError) / [`NormError`](crate::NormError) before
//! touching any output. A zero-element call (`axis_len`, `inner` or `outer` zero) is an `Ok`
//! no-op, except that a `NormRow` forward with `axis_len == 0` writes `NaN` statistics (the
//! mean of an empty row) for its `inner * outer` rows.

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;

use strided_basic::execution::{tree_width, KernelClass, SendPtr};
use strided_basic::Exec;

use crate::softmax::fan_out;
pub use crate::softmax_axis::AxisShape;
use crate::softmax_axis::{block_width, block_within};

mod norm;
mod softmax;

pub use norm::{norm_row_forward, norm_row_scratch_len, norm_row_vjp_input, norm_row_vjp_params};
pub use softmax::{softmax_row_forward, softmax_row_scratch_len, softmax_row_vjp};

#[cfg(test)]
mod tests;

/// Bytes of a row above which it is **long**: reduced in chunks of this many bytes whose
/// partials are added in ascending order. Fixed, so the summation order of a shape never
/// depends on the thread count.
pub const ROW_CHUNK_BYTES: usize = 32 * 1024;

/// Bytes of a long row above which it may be split across threads at its [`ROW_CHUNK_BYTES`]
/// chunks. Shorter long rows run the whole-unit path: the three flat split passes cost more than
/// the parallel reduction saves at 16384 `f32` elements (64 KiB, strided-rs#661), while 100001
/// elements still split.
const ROW_SPLIT_MIN_BYTES: usize = 128 * 1024;

/// Fewest bytes of a row a serial tiled block spans (all of a shorter row). A narrower block of
/// a long `inner` walks the tensor with a large stride: at `1024 x 1024` `f32`, blocks of 512
/// columns made the tiled VJP about 1.35x slower than whole 4 KiB rows. The column block never
/// changes a result, since every column sums in source order.
const ROW_MIN_BLOCK_BYTES: usize = 8 * 1024;

/// Outer slabs per `NormRow` parameter-VJP partial (the 128-row chunk of the contiguous case).
pub const PARAM_CHUNK: usize = 128;

mod sealed {
    /// Seals [`RowFloat`](super::RowFloat); the methods are the crate's private float kernels.
    pub trait Sealed: crate::real::Real {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Element types of the row families: `f32` and `f64`. Sealed.
pub trait RowFloat: sealed::Sealed {}
impl RowFloat for f32 {}
impl RowFloat for f64 {}

/// The softmax family: `log` selects log-softmax. Masking is selected by passing a mask.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SoftmaxRow {
    /// `y = s - log(sum')` instead of `exp(s) / sum'`.
    pub log: bool,
}

/// The normalization family: `center` selects LayerNorm, otherwise RMSNorm. Weight and bias
/// presence is selected by passing them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NormRow {
    /// Subtract the row mean (LayerNorm); `false` is RMSNorm.
    pub center: bool,
}

/// Which entry a scratch size is for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SoftmaxEntry {
    /// [`softmax_row_forward`].
    Forward,
    /// [`softmax_row_vjp`].
    Vjp,
}

/// Which entry a scratch size is for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormEntry {
    /// [`norm_row_forward`].
    Forward,
    /// [`norm_row_vjp_input`].
    VjpInput,
    /// [`norm_row_vjp_params`].
    VjpParams,
}

/// How one group of indices (`i` over `inner`, or `o` over `outer`) maps to a mask offset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Map<'a> {
    /// `offset = index * stride`; a stride of `0` broadcasts the mask over the group.
    Linear(usize),
    /// `offset = table[index]`, one entry per index (a group with broadcast dimensions inside).
    Table(&'a [usize]),
}

impl Map<'_> {
    #[inline(always)]
    fn at(&self, index: usize) -> usize {
        match *self {
            Map::Linear(stride) => index * stride,
            Map::Table(table) => table[index],
        }
    }

    /// The largest offset over `0..n` (`n > 0`), or `None` on overflow; checks a table's length.
    fn max_offset(&self, n: usize) -> Result<Option<usize>, (usize, usize)> {
        match *self {
            Map::Linear(stride) => Ok((n - 1).checked_mul(stride)),
            Map::Table(table) => {
                if table.len() != n {
                    return Err((n, table.len()));
                }
                Ok(Some(table.iter().copied().max().unwrap_or(0)))
            }
        }
    }
}

/// A byte mask in its caller's layout: element `(i, j, o)` is kept when
/// `data[inner.at(i) + j * axis_stride + outer.at(o)] != 0` (`0` = masked out). The mask is
/// never materialized to the shape of `x`; broadcasting is a stride of `0` or a table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskRef<'a> {
    /// One byte per mask element; `0` masks out, any other value keeps.
    pub data: &'a [u8],
    /// Offset of `i`.
    pub inner: Map<'a>,
    /// Offset step of `j`; `0` when the mask broadcasts along the axis.
    pub axis_stride: usize,
    /// Offset of `o`.
    pub outer: Map<'a>,
}

impl MaskRef<'_> {
    /// Check that every offset of `shape` (non-empty) lies inside `data`.
    fn validate(&self, shape: AxisShape) -> Result<(), crate::SoftmaxError> {
        use crate::SoftmaxError::ShapeMismatch;
        let table = |(expected, got)| ShapeMismatch { expected, got };
        let inner = self.inner.max_offset(shape.inner).map_err(table)?;
        let outer = self.outer.max_offset(shape.outer).map_err(table)?;
        let last = inner
            .zip(outer)
            .and_then(|(a, b)| {
                (shape.axis_len - 1)
                    .checked_mul(self.axis_stride)
                    .and_then(|c| c.checked_add(a))
                    .and_then(|c| c.checked_add(b))
            })
            .and_then(|m| m.checked_add(1))
            .unwrap_or(usize::MAX);
        if last > self.data.len() {
            return Err(ShapeMismatch {
                expected: last,
                got: self.data.len(),
            });
        }
        Ok(())
    }

    /// Offset of `(i, 0, o)`.
    #[inline(always)]
    fn base(&self, i: usize, o: usize) -> usize {
        self.inner.at(i) + self.outer.at(o)
    }

    #[inline(always)]
    fn keep(&self, offset: usize) -> bool {
        self.data[offset] != 0
    }
}

/// Saved row statistics, `inner * outer` each, written by [`norm_row_forward`].
#[derive(Debug)]
pub struct NormStats<'a, T> {
    /// Row means; required for LayerNorm when the VJP will consume them, ignored by RMSNorm.
    pub mean: Option<&'a mut [T]>,
    /// `inv_std` (LayerNorm) or `inv_rms` (RMSNorm).
    pub inv: &'a mut [T],
}

/// Saved row statistics read by the `NormRow` VJPs.
#[derive(Clone, Copy, Debug)]
pub struct NormStatsRef<'a, T> {
    /// Row means; required for LayerNorm, ignored by RMSNorm.
    pub mean: Option<&'a [T]>,
    /// `inv_std` (LayerNorm) or `inv_rms` (RMSNorm).
    pub inv: &'a [T],
}

// ------------------------------------------------------------------ shared plumbing

/// Elements of one long-row chunk / one short-row group for `T`.
pub(crate) fn chunk_elems<T>() -> usize {
    (ROW_CHUNK_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

/// Elements of the shortest long row split across threads for `T` (strictly above it).
pub(crate) fn split_min_elems<T>() -> usize {
    (ROW_SPLIT_MIN_BYTES / core::mem::size_of::<T>().max(1)).max(1)
}

/// `inner * axis_len * outer`, or `None` when it (or its byte size) overflows.
pub(crate) fn elements<T>(shape: AxisShape) -> Option<usize> {
    shape
        .inner
        .checked_mul(shape.axis_len)
        .and_then(|n| n.checked_mul(shape.outer))
        .filter(|n| n.checked_mul(core::mem::size_of::<T>()).is_some())
}

/// How one call is cut into units and tasks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Schedule {
    /// Columns per tiled block (`1` for the contiguous schedule).
    pub block: usize,
    /// Column blocks per outer slab (tiled), or rows per unit (contiguous).
    pub blocks: usize,
    /// Work units: groups of rows (contiguous) or `(slab, block)` pairs (tiled).
    pub units: usize,
}

impl Schedule {
    /// Contiguous: a unit is a group of whole rows (one row when rows are long).
    pub(crate) fn contiguous<T>(shape: AxisShape) -> Self {
        let rows_per_unit = (chunk_elems::<T>() / shape.axis_len.max(1)).max(1);
        Self {
            block: 1,
            blocks: rows_per_unit,
            units: shape.outer.div_ceil(rows_per_unit),
        }
    }

    /// Tiled: a unit is one column block of one outer slab.
    pub(crate) fn tiled<T>(shape: AxisShape, budget: usize) -> Self {
        let size = core::mem::size_of::<T>();
        let cache = block_width(shape.inner, shape.axis_len, size)
            .max(shape.inner.min(ROW_MIN_BLOCK_BYTES / size));
        let block = block_within(cache, shape.inner, shape.outer, size, budget);
        let blocks = shape.inner.div_ceil(block);
        Self {
            block,
            blocks,
            units: blocks.saturating_mul(shape.outer),
        }
    }

    pub(crate) fn of<T>(shape: AxisShape, budget: usize) -> Self {
        if shape.inner == 1 {
            Self::contiguous::<T>(shape)
        } else {
            Self::tiled::<T>(shape, budget)
        }
    }

    /// Scratch for at most `budget` tasks of `per_task` elements each.
    pub(crate) fn scratch_len(&self, per_task: usize, budget: usize) -> usize {
        if self.units == 0 {
            return 0;
        }
        per_task.saturating_mul(self.units.min(budget.max(1)))
    }
}

/// Split `units` into tasks and run `body(task, first_unit, end_unit)` once per task through
/// `exec`. A task gets the scratch region `task * per_task .. (task + 1) * per_task`; the task
/// count is capped by the regions `scratch_len` holds. Returns the region count needed when
/// the scratch holds none.
///
/// With `dispatch` each task runs inside one runtime SIMD dispatch. `body` and every helper of
/// it that loops over elements must then be `#[inline(always)]`, or they keep the build target's
/// instructions.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_units<F: Fn(usize, usize, usize) + Sync>(
    units: usize,
    elements: usize,
    class: KernelClass,
    per_task: usize,
    scratch_len: usize,
    exec: Exec<'_>,
    dispatch: bool,
    body: F,
) -> Result<(), (usize, usize)> {
    let capacity = scratch_len.checked_div(per_task).unwrap_or(usize::MAX);
    if capacity == 0 {
        return Err((per_task, scratch_len));
    }
    if units == 0 {
        return Ok(());
    }
    let width = tree_width(&exec, class, elements)
        .get()
        .min(capacity)
        .min(units)
        .max(1);
    let per = units.div_ceil(width);
    let tasks = units.div_ceil(per);
    let limit = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
    fan_out(tasks, exec.limit(limit), |task| {
        let first = task * per;
        let end = (first + per).min(units);
        if dispatch {
            pulp::Arch::new().dispatch(RowTask {
                body: &body,
                task,
                first,
                end,
            });
        } else {
            body(task, first, end);
        }
    });
    Ok(())
}

/// Width of a multi-pass flat entry (`sections` flat `for_ranges` passes) whose serial work
/// takes `estimate`.
pub(crate) fn split_width(exec: &Exec<'_>, estimate: core::time::Duration, sections: u32) -> usize {
    if exec.is_serial() {
        return 1;
    }
    exec.width_for(estimate, sections).get()
}

/// Run `units` work units across at most `width` tasks in one flat section (`Exec::for_ranges`),
/// optionally inside one runtime SIMD dispatch per task. `body(task, first_unit, end_unit)` is
/// called once per task `task in 0..tasks` (`tasks <= width`).
pub(crate) fn run_flat_units<F: Fn(usize, usize, usize) + Sync>(
    units: usize,
    width: usize,
    exec: Exec<'_>,
    dispatch: bool,
    body: F,
) {
    if units == 0 {
        return;
    }
    let width = width.min(units).max(1);
    let per = units.div_ceil(width);
    let tasks = units.div_ceil(per);
    let limit = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
    exec.limit(limit)
        .for_ranges(tasks, NonZeroUsize::MIN, |range| {
            for task in range {
                let first = task * per;
                let end = (first + per).min(units);
                if dispatch {
                    pulp::Arch::new().dispatch(RowTask {
                        body: &body,
                        task,
                        first,
                        end,
                    });
                } else {
                    body(task, first, end);
                }
            }
        });
}

/// `len` uninitialized `T::Wide` slots inside `region` (`region.len() >= wide_len::<T>(len)`).
#[inline(always)]
pub(crate) fn wide_slots<T: crate::real::Real>(
    region: &mut [MaybeUninit<T>],
    len: usize,
) -> &mut [MaybeUninit<T::Wide>] {
    if len == 0 {
        return &mut [];
    }
    let align = core::mem::align_of::<T::Wide>();
    let skip = (region.as_ptr() as usize).wrapping_neg() % align / core::mem::size_of::<T>();
    let region = &mut region[skip..];
    assert!(region.len() * core::mem::size_of::<T>() >= len * core::mem::size_of::<T::Wide>());
    // SAFETY: the start is aligned for `T::Wide`, the length was just checked, and
    // `MaybeUninit` imposes no validity requirement; the borrow of `region` is carried over.
    unsafe {
        core::slice::from_raw_parts_mut(region.as_mut_ptr().cast::<MaybeUninit<T::Wide>>(), len)
    }
}

/// `len` zeroed `T::Wide` values inside `region` (`region.len() >= wide_len::<T>(len)`).
#[inline(always)]
pub(crate) fn wide_zeros<T: crate::real::Real>(
    region: &mut [MaybeUninit<T>],
    len: usize,
) -> &mut [T::Wide] {
    fill(
        wide_slots::<T>(region, len),
        <T::Wide as crate::real::Real>::ZERO,
    )
}

/// One task of [`run_units`] at the dispatched SIMD level.
struct RowTask<'a, F> {
    body: &'a F,
    task: usize,
    first: usize,
    end: usize,
}

impl<F: Fn(usize, usize, usize)> pulp::WithSimd for RowTask<'_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        (self.body)(self.task, self.first, self.end);
    }
}

/// `len` slots of the buffer behind `ptr` starting at `start`.
///
/// # Safety
/// `start..start + len` must lie inside the live `&mut` buffer `ptr` was taken from, and no
/// other live reference or concurrent task may touch that span.
#[inline(always)]
pub(crate) unsafe fn slots<'a, T>(
    ptr: SendPtr<MaybeUninit<T>>,
    start: usize,
    len: usize,
) -> &'a mut [MaybeUninit<T>] {
    // SAFETY: forwarded to the caller.
    unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr().add(start), len) }
}

/// The initialized view of `slots`.
///
/// # Safety
/// Every element of `slots` must have been written.
#[inline(always)]
pub(crate) unsafe fn init<T>(slots: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the caller guarantees initialization.
    unsafe { core::slice::from_raw_parts_mut(slots.as_mut_ptr().cast::<T>(), slots.len()) }
}

/// Write `value` into every slot and return the initialized view.
#[inline(always)]
pub(crate) fn fill<T: Copy>(slots: &mut [MaybeUninit<T>], value: T) -> &mut [T] {
    for s in slots.iter_mut() {
        s.write(value);
    }
    // SAFETY: every slot was just written.
    unsafe { init(slots) }
}

/// NaN-propagating maximum: `NaN` if either argument is `NaN`.
#[inline(always)]
pub(crate) fn nan_max<T: crate::real::Real>(a: T, b: T) -> T {
    if (a > b) | a.is_nan() {
        a
    } else {
        b
    }
}

/// Concrete mask run bound by [`with_keep`] so inner loops see one layout without per-element
/// enum dispatch, and `Bytes` can zip directly without per-element bounds checks.
pub(crate) trait MaskRun<'a>: Copy {
    fn keep(self, k: usize) -> bool;
    fn sub(self, lo: usize, len: usize) -> Self;
    #[inline(always)]
    fn bytes(self) -> Option<&'a [u8]> {
        None
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KeepAll;
impl<'a> MaskRun<'a> for KeepAll {
    #[inline(always)]
    fn keep(self, _: usize) -> bool {
        true
    }
    #[inline(always)]
    fn sub(self, _: usize, _: usize) -> Self {
        self
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KeepBytes<'a>(pub(crate) &'a [u8]);
impl<'a> MaskRun<'a> for KeepBytes<'a> {
    #[inline(always)]
    fn keep(self, k: usize) -> bool {
        self.0[k] != 0
    }
    #[inline(always)]
    fn sub(self, lo: usize, len: usize) -> Self {
        Self(&self.0[lo..lo + len])
    }
    #[inline(always)]
    fn bytes(self) -> Option<&'a [u8]> {
        Some(self.0)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KeepSplat(pub(crate) bool);
impl<'a> MaskRun<'a> for KeepSplat {
    #[inline(always)]
    fn keep(self, _: usize) -> bool {
        self.0
    }
    #[inline(always)]
    fn sub(self, _: usize, _: usize) -> Self {
        self
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KeepStrided<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) base: usize,
    pub(crate) stride: usize,
}
impl<'a> MaskRun<'a> for KeepStrided<'a> {
    #[inline(always)]
    fn keep(self, k: usize) -> bool {
        self.data[self.base + k * self.stride] != 0
    }
    #[inline(always)]
    fn sub(self, lo: usize, _: usize) -> Self {
        Self {
            data: self.data,
            base: self.base + lo * self.stride,
            stride: self.stride,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KeepTable<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) table: &'a [usize],
    pub(crate) add: usize,
}
impl<'a> MaskRun<'a> for KeepTable<'a> {
    #[inline(always)]
    fn keep(self, k: usize) -> bool {
        self.data[self.table[k] + self.add] != 0
    }
    #[inline(always)]
    fn sub(self, lo: usize, len: usize) -> Self {
        Self {
            data: self.data,
            table: &self.table[lo..lo + len],
            add: self.add,
        }
    }
}

/// The kept flags of one run of mask elements, `keep(k)` for `k in 0..len`, with the layout
/// case decided once per run instead of once per element (see [`with_keep`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Seg<'a> {
    /// No mask: every element is kept.
    All,
    /// A contiguous run of `len` mask bytes.
    Bytes(&'a [u8]),
    /// One mask byte broadcast over the run.
    Splat(bool),
    /// `data[base + k * stride]`.
    Strided {
        data: &'a [u8],
        base: usize,
        stride: usize,
    },
    /// `data[table[k] + add]`.
    Table {
        data: &'a [u8],
        table: &'a [usize],
        add: usize,
    },
}

/// Bind `$keep` to the [`MaskRun`] of `$seg` and evaluate `$body` with it; the body is
/// instantiated once per layout case so each inner loop sees a concrete mask type.
macro_rules! with_keep {
    ($seg:expr, |$keep:ident| $body:expr) => {
        match $seg {
            $crate::row::Seg::All => {
                let $keep = $crate::row::KeepAll;
                $body
            }
            $crate::row::Seg::Bytes(bytes) => {
                let $keep = $crate::row::KeepBytes(bytes);
                $body
            }
            $crate::row::Seg::Splat(v) => {
                let $keep = $crate::row::KeepSplat(v);
                $body
            }
            $crate::row::Seg::Strided { data, base, stride } => {
                let $keep = $crate::row::KeepStrided { data, base, stride };
                $body
            }
            $crate::row::Seg::Table { data, table, add } => {
                let $keep = $crate::row::KeepTable { data, table, add };
                $body
            }
        }
    };
}
pub(crate) use with_keep;

impl<'a> MaskRef<'a> {
    /// The run of a contiguous row `o` (`inner == 1`) along the axis, `n` elements.
    /// The offsets were validated, so the slices stay inside `data`.
    #[inline(always)]
    pub(crate) fn row_seg(&self, o: usize, n: usize) -> Seg<'a> {
        let base = self.base(0, o);
        match self.axis_stride {
            0 => Seg::Splat(self.keep(base)),
            1 => Seg::Bytes(&self.data[base..base + n]),
            stride => Seg::Strided {
                data: self.data,
                base,
                stride,
            },
        }
    }

    /// The run of columns `col..col + w` at axis index `j` and outer offset `ob`.
    #[inline(always)]
    pub(crate) fn col_seg(&self, col: usize, w: usize, j: usize, ob: usize) -> Seg<'a> {
        let add = j * self.axis_stride + ob;
        match self.inner {
            Map::Linear(0) => Seg::Splat(self.keep(add)),
            Map::Linear(1) => Seg::Bytes(&self.data[add + col..add + col + w]),
            Map::Linear(stride) => Seg::Strided {
                data: self.data,
                base: add + col * stride,
                stride,
            },
            Map::Table(table) => Seg::Table {
                data: self.data,
                table: &table[col..col + w],
                add,
            },
        }
    }
}
