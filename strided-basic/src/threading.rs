//! Parallel execution for strided operations.
//!
//! Faithfully ports Julia Strided.jl's `_mapreduce_threaded!` recursive
//! dimension-splitting strategy. Every split goes through
//! [`threadteam::Exec::fork`] or [`threadteam::Exec::for_ranges`]: the
//! token carries the budget and the pool, so this module holds no placement
//! state of its own.

use crate::cost::KernelClass;
pub(crate) use crate::cost::{for_len, is_parallel, is_parallel_at_rate};
use crate::inline::InlineVec;
use crate::kernel::for_each_inner_block_preordered;
use crate::Result;
use core::num::NonZeroUsize;
use std::ops::Range;
use strided_view::ElementOpApply;
use threadteam::Exec;

/// Stack-allocated Vec for dims/offsets in recursive threading.
/// 8 elements covers up to 8-dimensional arrays (after fusion, typically 2-4).
type SVec<T> = InlineVec<T>;

const ONE: NonZeroUsize = NonZeroUsize::MIN;

/// A raw pointer wrapper that is `Send` + `Sync`.
///
/// # Safety
/// The caller must guarantee that the pointed-to data is valid for the
/// lifetime of any parallel operation and that no data races occur
/// (e.g., different threads write to disjoint regions).
/// Raw address transport for scoped kernel workers, without dereference or ownership.
/// Storage liveness, aliasing and cross-thread access must be established at use.
///
/// # Examples
/// ```
/// use strided_basic::execution::SendPtr;
/// let mut value = 1_i32;
/// let address = &mut value as *mut i32;
/// assert_eq!(SendPtr(address).as_ptr(), address);
/// ```
pub struct SendPtr<T>(pub *mut T);

impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SendPtr<T> {}

unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    pub fn as_ptr(self) -> *mut T {
        self.0
    }

    pub fn as_const(self) -> *const T {
        self.0 as *const T
    }
}

impl<T> core::fmt::Debug for SendPtr<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("SendPtr").field(&self.0).finish()
    }
}

/// Block sizes handed to the parallel splitter.
///
/// [`split_axis`] declines to split a dimension that fits in one cache block
/// (`dims[i] <= blocks[i].min(1024)`), so a region whose block covers a small
/// whole tensor (for example `1024x64` with `block == dims`) never opens even
/// at four threads. Halving such a block lets the splitter open; the leaf
/// merely walks two tiles instead of one. Dimensions that already exceed the
/// guard are left unchanged so other shapes keep their tiles.
fn scheduler_blocks(dims: &[usize], blocks: &[usize]) -> SVec<usize> {
    dims.iter()
        .zip(blocks)
        .map(|(&dim, &block)| {
            if dim > 1 && dim <= block.min(1024) {
                (dim / 2).max(1)
            } else {
                block
            }
        })
        .collect()
}

/// Runs `left` and `right` as the two halves of `exec` and returns both results.
///
/// Each half receives a child token carrying its share of the budget.
pub(crate) fn fork2<R: Send>(
    exec: Exec<'_>,
    left: impl Fn(Exec<'_>) -> R + Sync,
    right: impl Fn(Exec<'_>) -> R + Sync,
) -> (R, R) {
    // Mutex-free result slots: a `Mutex` allocates its lock on first use on
    // some platforms, which made every call allocate.
    struct Slot<T>(core::cell::UnsafeCell<Option<T>>);
    // SAFETY: job `i` is the only writer of slot `i`, and the slots are read only
    // after `fork` has returned, which waits for every job.
    unsafe impl<T: Send> Sync for Slot<T> {}
    let slots = [Slot(Default::default()), Slot(Default::default())];
    exec.fork(2, |i, child| {
        let value = if i == 0 { left(child) } else { right(child) };
        // SAFETY: see `Slot`; each index is written by exactly one job.
        unsafe { *slots[i].0.get() = Some(value) };
    });
    let [left, right] = slots.map(|slot| {
        slot.0
            .into_inner()
            .expect("every fork job stores its result")
    });
    (left, right)
}

/// Recursive halving map-reduce over `range` within the budget of `exec`.
///
/// `map` runs on the leaf ranges and `reduce` combines two neighbouring
/// results left to right, so the combination order depends only on the budget.
/// A serial token, a budget of one or a single-element range runs `map` on the
/// whole range on the calling thread.
///
/// # Examples
///
/// ```
/// use strided_basic::execution::parallel_map_reduce;
/// use strided_basic::Exec;
///
/// let sum = parallel_map_reduce(0..100, Exec::serial(), &|r| r.sum::<usize>(), &|a, b| a + b);
/// assert_eq!(sum, 4950);
/// ```
pub fn parallel_map_reduce<R, Map, Reduce>(
    range: Range<usize>,
    exec: Exec<'_>,
    map: &Map,
    reduce: &Reduce,
) -> R
where
    R: Send,
    Map: Fn(Range<usize>) -> R + Sync,
    Reduce: Fn(R, R) -> R + Sync,
{
    let len = range.end - range.start;
    let budget = exec.budget().get();
    if budget <= 1 || len <= 1 {
        return map(range);
    }

    let left_threads = budget.div_ceil(2);
    let left_len = len * left_threads / budget;
    let middle = range.start + left_len.max(1).min(len - 1);
    let left_range = range.start..middle;
    let right_range = middle..range.end;

    let (left, right) = fork2(
        exec,
        |child| parallel_map_reduce(left_range.clone(), child, map, reduce),
        |child| parallel_map_reduce(right_range.clone(), child, map, reduce),
    );
    reduce(left, right)
}

/// Runs `operation` over contiguous sub-ranges of `range`, one per slot of
/// `exec` at most.
pub(crate) fn parallel_for_each<F>(range: Range<usize>, exec: Exec<'_>, operation: &F)
where
    F: Fn(Range<usize>) + Sync,
{
    let start = range.start;
    #[cfg(test)]
    let chunks = core::sync::atomic::AtomicUsize::new(0);
    exec.for_ranges(range.end - range.start, ONE, |chunk| {
        #[cfg(test)]
        chunks.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        operation(start + chunk.start..start + chunk.end)
    });
    #[cfg(test)]
    DISPATCHED_CHUNKS.with(|n| n.set(n.get() + chunks.into_inner()));
}

// Ledger high-water marks depend on scheduling; the chunk count that
// `for_ranges` hands out does not. Thread-local on the calling thread so that
// concurrently running tests do not see each other's chunks.
#[cfg(test)]
thread_local! {
    static DISPATCHED_CHUNKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// The chunks every `parallel_for_each` called on this thread has run since
/// the last call, and resets the count.
#[cfg(test)]
pub(crate) fn take_dispatched_chunks() -> usize {
    DISPATCHED_CHUNKS.with(|n| n.replace(0))
}

// The route `strided_basic::copy_conj_into` took is a decision, not an output
// bit: two routes can write the same values. Counted per calling thread for
// the in-crate route tests.
#[cfg(test)]
thread_local! {
    static CONJ_PERMUTED: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// The conjugating permuting copies [`copy_conj_permuted`] has run on this
/// thread since the last call, and resets the count.
#[cfg(test)]
pub(crate) fn take_conj_permuted() -> usize {
    CONJ_PERMUTED.with(|n| n.replace(0))
}

/// One leaf box of a split tiled replay: the destination and source offsets
/// of its origin, and its extents.
#[cfg(test)]
pub(crate) type TiledLeaf = (isize, isize, Vec<usize>);

// Every leaf box of the tiled replays split on this thread, in completion
// order.
#[cfg(test)]
thread_local! {
    static TILED_LEAVES: core::cell::RefCell<Vec<TiledLeaf>> = const { core::cell::RefCell::new(Vec::new()) };
}

/// Records the leaves of one split tiled replay; they also count as
/// dispatched chunks.
#[cfg(test)]
pub(crate) fn record_tiled_leaves(leaves: Vec<TiledLeaf>) {
    DISPATCHED_CHUNKS.with(|n| n.set(n.get() + leaves.len()));
    TILED_LEAVES.with(|all| all.borrow_mut().extend(leaves));
}

/// The leaves every split tiled replay called on this thread has recorded
/// since the last call, and resets them.
#[cfg(test)]
pub(crate) fn take_tiled_leaves() -> Vec<TiledLeaf> {
    TILED_LEAVES.with(|all| all.take())
}

// Cache-tile boxes the tiled box walks visited on this thread. The leaf
// records above only exist when the splitter runs; this counts the walk itself,
// so a test can see the tiled route on a serial token too.
#[cfg(test)]
thread_local! {
    static TILE_BOXES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Records one visited cache-tile box.
#[cfg(test)]
pub(crate) fn record_tile_box() {
    TILE_BOXES.with(|n| n.set(n.get() + 1));
}

/// Records `count` visited cache-tile boxes.
#[cfg(test)]
pub(crate) fn record_tile_boxes(count: usize) {
    TILE_BOXES.with(|n| n.set(n.get() + count));
}

// Per segment, the dispatched ranges of the last whole-plan concatenate replay
// on this thread that walked at least one of that segment's tiles, recorded on
// the calling thread after the dispatch.
#[cfg(test)]
thread_local! {
    static TILED_RANGES: core::cell::RefCell<Vec<usize>> = const { core::cell::RefCell::new(Vec::new()) };
}

/// Records, per segment, the dispatched ranges that walked its tiles,
/// replacing what an earlier replay recorded.
#[cfg(test)]
pub(crate) fn record_tiled_ranges(per_segment: Vec<usize>) {
    TILED_RANGES.with(|all| *all.borrow_mut() = per_segment);
}

/// The per-segment tiled ranges recorded on this thread since the last call
/// (empty when no whole-plan replay ran), and clears them. Only the `parallel`
/// tests read it.
#[cfg(all(test, feature = "parallel"))]
pub(crate) fn take_tiled_ranges() -> Vec<usize> {
    TILED_RANGES.with(|all| all.take())
}

/// The cache-tile boxes visited on this thread since the last call, and resets
/// the count.
#[cfg(test)]
pub(crate) fn take_tile_boxes() -> usize {
    TILE_BOXES.with(|n| n.replace(0))
}

/// Copy `len` contiguous elements, chunked across the budget of `exec` when
/// one section pays for a copy of that size (`KernelClass::Copy`) and as one
/// direct `copy_nonoverlapping` otherwise.
///
/// # Safety
///
/// `src..src + len` must be readable and `dst..dst + len` writable for the
/// whole call, the two ranges must not overlap, and no other thread may
/// access the destination range concurrently.
pub(crate) unsafe fn copy_contiguous<T: Copy + Send + Sync>(
    src: *const T,
    dst: *mut T,
    len: usize,
    exec: Exec<'_>,
) {
    let exec = for_len(exec, KernelClass::Copy, len);
    if !exec.is_serial() {
        let src = SendPtr(src as *mut T);
        let dst = SendPtr(dst);
        parallel_for_each(0..len, exec, &|range| {
            // SAFETY: `range` lies inside `0..len`, and worker ranges are
            // disjoint, so each worker copies an exclusive destination
            // chunk from the caller-validated source range.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_const().add(range.start),
                    dst.as_ptr().add(range.start),
                    range.len(),
                );
            }
        });
        return;
    }
    // SAFETY: the caller guarantees both ranges are valid and disjoint.
    unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
}

/// Fill a contiguous slice, chunked across the budget of `exec` when a section
/// pays for it (`KernelClass::Copy`) and as one serial `fill` otherwise.
pub(crate) fn fill_contiguous<T: Copy + Send + Sync>(dst: &mut [T], value: T, exec: Exec<'_>) {
    let len = dst.len();
    let exec = for_len(exec, KernelClass::Copy, len);
    if !exec.is_serial() {
        let dst = SendPtr(dst.as_mut_ptr());
        parallel_for_each(0..len, exec, &|range| {
            // SAFETY: `range` lies inside the exclusively borrowed slice
            // and worker ranges are disjoint.
            let chunk = unsafe {
                core::slice::from_raw_parts_mut(dst.as_ptr().add(range.start), range.len())
            };
            chunk.fill(value);
        });
        return;
    }
    dst.fill(value);
}

/// Fill `len` contiguous destination elements that may be uninitialized.
///
/// [`fill_contiguous`] forms a `&mut [T]`, which is undefined behaviour over
/// uninitialized storage (for example a fresh `bool` buffer). This sibling
/// views the same span as `[MaybeUninit<T>]`, which has no validity invariant,
/// and reuses the existing chunking.
///
/// # Safety
///
/// `dst..dst + len` must be writable for the whole call and no other thread
/// may access the destination range concurrently.
pub(crate) unsafe fn fill_contiguous_uninit<T: Copy + Send + Sync>(
    dst: *mut T,
    len: usize,
    value: T,
    exec: Exec<'_>,
) {
    // SAFETY: `MaybeUninit<T>` has no validity invariant, so the span is a
    // valid `[MaybeUninit<T>]`; `fill_contiguous` writes every element.
    let span =
        unsafe { core::slice::from_raw_parts_mut(dst.cast::<core::mem::MaybeUninit<T>>(), len) };
    fill_contiguous(span, core::mem::MaybeUninit::new(value), exec);
}

/// Permuting copy into a destination of any layout, split across `exec`.
///
/// The permutation engine decides the width itself (copy class, one section),
/// so this is the only route: a serial token (or a copy too small to repay a
/// section) takes its calling-thread path.
pub(crate) fn copy_permuted<T: Copy + Send + Sync + 'static>(
    dest: &mut crate::StridedViewMut<T>,
    src: &crate::StridedView<T>,
    exec: Exec<'_>,
) -> crate::Result<()> {
    strided_perm::copy_into(dest, src, exec)
}

/// [`copy_permuted`] into an uninitialized destination.
///
/// The permutation engine is entered on the source element type, so its
/// native `f32`/`f64` paths apply: a destination reinterpreted as
/// `MaybeUninit<T>` falls to the generic element path, measured 2.5x slower
/// on a 4096x4096 `f64` transpose.
pub(crate) fn copy_permuted_uninit<T: Copy + Send + Sync + 'static>(
    dest: &mut crate::StridedViewMut<core::mem::MaybeUninit<T>>,
    src: &crate::StridedView<T>,
    exec: Exec<'_>,
) -> crate::Result<()> {
    strided_perm::copy_into_uninit(dest, src, exec)
}

/// [`copy_permuted`] with the conjugation applied on store.
///
/// The permutation engine conjugates each element as it stores it (HPTT's
/// `conjA`), so the copy takes no extra pass over memory. `strided_basic::
/// copy_conj_into` reaches this route only where the engine is measured to beat
/// the element map (the route predicate in `ops_view`). A complex element type
/// never selects the engine's native `f32`/`f64` micro-kernels, so the store is
/// its generic element store: the conjugation is the only difference from
/// [`copy_permuted`].
pub(crate) fn copy_conj_permuted<T: ElementOpApply + Send + Sync + 'static>(
    dest: &mut crate::StridedViewMut<T>,
    src: &crate::StridedView<T>,
    exec: Exec<'_>,
) -> crate::Result<()> {
    #[cfg(test)]
    CONJ_PERMUTED.with(|n| n.set(n.get() + 1));
    strided_perm::copy_conj_into(dest, src, exec)
}

/// Dimension to halve: `_lastargmax((dims .- 1) .* costs)`, or `None` when
/// that dimension is not worth splitting.
///
/// Ties break towards the last index, matching Julia's `_lastargmax`. A
/// dimension is not split when its cost is zero or it fits in one block
/// (`dims[i] <= min(blocks[i], 1024)`). Costs are nonnegative, as
/// `compute_costs` produces them, and the score is exact in `u128`.
fn split_axis(dims: &[usize], blocks: &[usize], costs: &[isize]) -> Option<usize> {
    let (i, _) = dims.iter().zip(costs.iter()).enumerate().fold(
        (0, 0u128),
        |(best_i, best_v), (idx, (&d, &c))| {
            let score = d.saturating_sub(1) as u128 * c as u128;
            if score >= best_v {
                (idx, score)
            } else {
                (best_i, best_v)
            }
        },
    );
    (costs[i] != 0 && dims[i] > blocks[i].min(1024)).then_some(i)
}

/// The two halves of `dims` split at axis `i`: left dims, right dims and the
/// right offsets advanced by the left extent.
fn halves(
    dims: &[usize],
    offsets: &[isize],
    strides_list: &[&[isize]],
    i: usize,
) -> (SVec<usize>, SVec<usize>, SVec<isize>) {
    let di = dims[i];
    let ndi = di / 2;
    let mut left_dims: SVec<usize> = dims.iter().copied().collect();
    left_dims[i] = ndi;
    let mut right_dims: SVec<usize> = dims.iter().copied().collect();
    right_dims[i] = di - ndi;
    let mut right_offsets: SVec<isize> = offsets.iter().copied().collect();
    for (k, strides) in strides_list.iter().enumerate() {
        right_offsets[k] += ndi as isize * strides[i];
    }
    (left_dims, right_dims, right_offsets)
}

/// Recursive dimension-splitting parallel execution.
///
/// Faithfully ports Julia's `_mapreduce_threaded!` (mapreduce.jl L195-227).
///
/// Parameters:
/// - `dims`: Ordered dimensions (after fuse/order/block)
/// - `blocks`: Block sizes per dimension
/// - `strides_list`: Per-array strides, ordered by plan
/// - `offsets`: Per-array byte offsets into the data
/// - `costs`: Per-dimension splitting costs
/// - `exec`: Placement token; its budget is the number of slots the whole
///   region may occupy, divided between the halves at every split
/// - `f`: Leaf function — called when we've reached a single-slot region
///
/// The leaf function `f` receives `(dims, blocks, strides_list, offsets)` describing
/// the sub-region to process.
// The whole traversal: dims, blocks, per-operand strides and offsets, the costs,
// the class, the token and the leaf closure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mapreduce_threaded<S: AsRef<[isize]>, F>(
    dims: &[usize],
    blocks: &[usize],
    strides_list: &[S],
    offsets: &[isize],
    costs: &[isize],
    class: KernelClass,
    exec: Exec<'_>,
    f: &F,
) -> Result<()>
where
    F: Fn(&[usize], &[usize], &[&[isize]], &[isize]) -> Result<()> + Sync,
{
    // The recursive splitter is compiled once; the leaf is `dyn`, called once
    // per leaf region. Borrowed per-operand stride slices are built once here
    // so the splitter and its leaves share them without owning a
    // `Vec<Vec<isize>>` (#306 P1).
    mapreduce_threaded_at_rate(
        dims,
        blocks,
        strides_list,
        offsets,
        costs,
        class.ns_per_element(),
        exec,
        f,
    )
}

/// [`mapreduce_threaded`] at an explicit serial rate per element instead of a
/// class: the gates of the recursive splitter ask `exec.pays` at that rate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mapreduce_threaded_at_rate<S: AsRef<[isize]>, F>(
    dims: &[usize],
    blocks: &[usize],
    strides_list: &[S],
    offsets: &[isize],
    costs: &[isize],
    ns_per_element: f64,
    exec: Exec<'_>,
    f: &F,
) -> Result<()>
where
    F: Fn(&[usize], &[usize], &[&[isize]], &[isize]) -> Result<()> + Sync,
{
    let refs: SVec<&[isize]> = strided_slices(strides_list);
    mapreduce_threaded_dyn(dims, blocks, &refs, offsets, costs, ns_per_element, exec, f)
}

/// Runs `f` over the leaves of one flat split of a tiled box.
///
/// The caller has already made the one width decision and narrowed `exec` to
/// that width. This cuts the box into one contiguous range per slot and runs
/// the ranges in one section, so it never asks a second fork gate at width 2
/// (strided-rs#617). The axis [`split_axis`] picks is split first; when its
/// extent cannot supply the chosen width, the remaining axes take the rest in
/// descending split-score order. A token of budget 1, or a box with no
/// splittable axis, calls `f` once on the whole box.
pub(crate) fn mapreduce_threaded_flat<S, F>(
    dims: &[usize],
    blocks: &[usize],
    strides_list: &[S],
    offsets: &[isize],
    costs: &[isize],
    exec: Exec<'_>,
    f: &F,
) where
    S: AsRef<[isize]>,
    F: Fn(&[usize], &[isize]) + Sync,
{
    let blocks = scheduler_blocks(dims, blocks);
    let refs: SVec<&[isize]> = strided_slices(strides_list);
    let costs = write_split_costs(&refs, costs);
    let Some(first) = split_axis(dims, &blocks, &costs) else {
        f(dims, offsets);
        return;
    };
    let width = exec.budget().get();
    if width <= 1 {
        f(dims, offsets);
        return;
    }
    let mut axes: SVec<usize> = SVec::new();
    axes.push(first);
    let mut leaves = width;
    if dims[first] < width {
        let mut scored: SVec<(u128, usize)> = dims
            .iter()
            .enumerate()
            .filter(|&(axis, &dim)| axis != first && dim > 1)
            .map(|(axis, &dim)| ((dim - 1) as u128 * costs[axis] as u128, axis))
            .collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        axes.extend(scored.iter().map(|&(_, axis)| axis));
        let capacity = axes
            .iter()
            .fold(1u128, |acc, &axis| acc.saturating_mul(dims[axis] as u128));
        leaves = usize::try_from((width as u128).min(capacity)).unwrap_or(width);
    }
    if leaves <= 1 {
        f(dims, offsets);
        return;
    }
    // One flat section at the chosen width: each leaf index names one box.
    exec.for_ranges(leaves, ONE, |range| {
        for leaf in range {
            let mut box_dims: SVec<usize> = dims.iter().copied().collect();
            let mut box_offsets: SVec<isize> = offsets.iter().copied().collect();
            let mut remaining = leaves;
            let mut sub_index = leaf;
            for &axis in axes.iter() {
                if remaining <= 1 {
                    break;
                }
                let extent = dims[axis];
                let chunks = extent.min(remaining);
                if chunks <= 1 {
                    continue;
                }
                // Split the leaves over the chunks, the first `extra` chunks
                // taking one more; each chunk is a balanced range of the axis.
                let per = remaining / chunks;
                let extra = remaining % chunks;
                let first_part = extra * (per + 1);
                let (chunk, next_index) = if sub_index < first_part {
                    (sub_index / (per + 1), sub_index % (per + 1))
                } else {
                    let rest = sub_index - first_part;
                    (extra + rest / per, rest % per)
                };
                let start = (chunk as u128 * extent as u128 / chunks as u128) as usize;
                let end = ((chunk + 1) as u128 * extent as u128 / chunks as u128) as usize;
                box_dims[axis] = end - start;
                for (offset, strides) in box_offsets.iter_mut().zip(&refs) {
                    *offset += start as isize * strides[axis];
                }
                remaining = per + usize::from(chunk < extra);
                sub_index = next_index;
            }
            debug_assert_eq!(remaining, 1, "a leaf must name one box");
            f(&box_dims, &box_offsets);
        }
    });
}

fn strided_slices<S: AsRef<[isize]>>(strides_list: &[S]) -> SVec<&[isize]> {
    strides_list.iter().map(|s| s.as_ref()).collect()
}

/// The leaf callback of a threaded region.
type LeafFn<'a> = &'a (dyn Fn(&[usize], &[usize], &[&[isize]], &[isize]) -> Result<()> + Sync);

// Borrowed-stride form of `mapreduce_threaded`, same arguments plus the leaf.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn mapreduce_threaded_dyn(
    dims: &[usize],
    blocks: &[usize],
    strides_list: &[&[isize]],
    offsets: &[isize],
    costs: &[isize],
    ns_per_element: f64,
    exec: Exec<'_>,
    f: LeafFn<'_>,
) -> Result<()> {
    // Normalize before the splitter: the guard in `split_axis` uses these tile
    // sizes, so a block that covers its whole dimension would otherwise
    // suppress the split. The shared layer applies this for every map, zip and
    // fused caller.
    let blocks = scheduler_blocks(dims, blocks);
    let costs = write_split_costs(strides_list, costs);
    ThreadedMapReduce {
        blocks: &blocks,
        strides_list,
        costs: &costs,
        ns_per_element,
        operation: f,
    }
    .run(dims, offsets, exec)
}

/// Costs for the splitter of a writing region: `costs` with the "do not split"
/// signal (zero, tested by [`split_axis`]) set on every axis where the first
/// operand, the destination, has stride zero.
///
/// `compute_costs` cannot carry that signal itself: it also weights the block
/// sizes, which need a nonzero cost on a broadcast axis, so it maps zero to
/// one. Splitting an axis the destination does not advance along would hand
/// one element to two tasks, a read-modify-write race. The public RMW entries
/// reject such destinations, so this is the second line of defence for the
/// callers that reach the splitter without that check.
fn write_split_costs(strides_list: &[&[isize]], costs: &[isize]) -> SVec<isize> {
    let mut out: SVec<isize> = costs.iter().copied().collect();
    if let Some(dst) = strides_list.first() {
        for (cost, &stride) in out.iter_mut().zip(dst.iter()) {
            if stride == 0 {
                *cost = 0;
            }
        }
    }
    out
}

struct ThreadedMapReduce<'a> {
    blocks: &'a [usize],
    strides_list: &'a [&'a [isize]],
    costs: &'a [isize],
    ns_per_element: f64,
    operation: LeafFn<'a>,
}

impl ThreadedMapReduce<'_> {
    fn run(&self, dims: &[usize], offsets: &[isize], exec: Exec<'_>) -> Result<()> {
        let total = crate::kernel::total_len(dims)?;

        // Base case: a single slot, or a fork of this region does not pay.
        if !is_parallel_at_rate(total, self.ns_per_element, &exec) {
            return (self.operation)(dims, self.blocks, self.strides_list, offsets);
        }
        let Some(i) = split_axis(dims, self.blocks, self.costs) else {
            return (self.operation)(dims, self.blocks, self.strides_list, offsets);
        };

        let (left_dims, right_dims, right_offsets) = halves(dims, offsets, self.strides_list, i);
        let (r1, r2) = fork2(
            exec,
            |child| self.run(&left_dims, offsets, child),
            |child| self.run(&right_dims, &right_offsets, child),
        );
        r1?;
        r2?;
        Ok(())
    }
}

/// Recursive dimension-splitting parallel fold.
///
/// Like [`mapreduce_threaded`], but the leaf returns a partial result and each
/// split combines the two children with `combine`. A full reduction therefore
/// never needs a worker-count-sized output-slot vector (#306 scope addition).
/// `f` must reduce the whole sub-region it is handed, using the supplied
/// `for_each_inner_block_with_offsets` traversal.
// The whole traversal: dims, blocks, per-operand strides, offsets and costs, the
// class, the token and the two closures.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mapreduce_threaded_fold<S, F, C, R>(
    dims: &[usize],
    blocks: &[usize],
    strides_list: &[S],
    offsets: &[isize],
    costs: &[isize],
    class: KernelClass,
    exec: Exec<'_>,
    f: &F,
    combine: &C,
) -> Result<R>
where
    S: AsRef<[isize]>,
    F: Fn(&[usize], &[usize], &[&[isize]], &[isize]) -> Result<R> + Sync,
    C: Fn(R, R) -> R + Sync,
    R: Send,
{
    let refs: SVec<&[isize]> = strided_slices(strides_list);
    // Normalize whole-dimension blocks before splitting, matching the
    // `mapreduce_threaded` path (#313): a block that covers its dimension would
    // otherwise suppress the split for a small whole tensor.
    let blocks = scheduler_blocks(dims, blocks);
    FoldMapReduce {
        blocks: &blocks,
        strides_list: &refs,
        costs,
        class,
        f,
        combine,
    }
    .run(dims, offsets, exec)
}

struct FoldMapReduce<'a, F, C> {
    blocks: &'a [usize],
    strides_list: &'a [&'a [isize]],
    costs: &'a [isize],
    class: KernelClass,
    f: &'a F,
    combine: &'a C,
}

impl<F, C> FoldMapReduce<'_, F, C> {
    fn run<R: Send>(&self, dims: &[usize], offsets: &[isize], exec: Exec<'_>) -> Result<R>
    where
        F: Fn(&[usize], &[usize], &[&[isize]], &[isize]) -> Result<R> + Sync,
        C: Fn(R, R) -> R + Sync,
    {
        let total = crate::kernel::total_len(dims)?;

        // Base case: a single slot, or a fork of this region does not pay.
        if !is_parallel(self.class, total, &exec) {
            return (self.f)(dims, self.blocks, self.strides_list, offsets);
        }
        let Some(i) = split_axis(dims, self.blocks, self.costs) else {
            return (self.f)(dims, self.blocks, self.strides_list, offsets);
        };

        // Split dimension i in half and combine the two partial results.
        let (left_dims, right_dims, right_offsets) = halves(dims, offsets, self.strides_list, i);
        let (r1, r2) = fork2(
            exec,
            |child| self.run(&left_dims, offsets, child),
            |child| self.run(&right_dims, &right_offsets, child),
        );
        Ok((self.combine)(r1?, r2?))
    }
}

/// Execute the kernel on a sub-region defined by initial offsets.
///
/// Delegates to `for_each_inner_block_preordered` which directly calls
/// kernel functions with the initial offsets, avoiding redundant re-ordering
/// and per-callback `Vec` allocation.
pub(crate) fn for_each_inner_block_with_offsets<S: AsRef<[isize]>, F>(
    dims: &[usize],
    blocks: &[usize],
    strides_list: &[S],
    initial_offsets: &[isize],
    f: F,
) -> Result<()>
where
    F: FnMut(&[isize], usize, &[isize]) -> Result<()>,
{
    for_each_inner_block_preordered(dims, blocks, strides_list, initial_offsets, f)
}

/// A pool of `threads` workers for unit tests.
#[cfg(test)]
pub(crate) fn test_pool(threads: usize) -> threadteam::Pool {
    threadteam::Pool::builder()
        .threads(threads)
        .dispatch_costs(test_dispatch_costs())
        .build()
        .unwrap()
}

/// Dispatch costs of the unit-test pools: 100 nanoseconds per section whatever the
/// token, so that regions of a few thousand elements open the parallel branches
/// the tests compare against the serial ones.
#[cfg(test)]
pub(crate) fn test_dispatch_costs() -> threadteam::DispatchCosts {
    use threadteam::{DispatchKind, WidthCosts};
    let cheap = WidthCosts::flat(core::time::Duration::from_nanos(100));
    threadteam::DispatchCosts::for_class(threadteam::HostClass::Generic)
        .with(DispatchKind::Team, cheap)
        .with(DispatchKind::InPool, cheap)
        .with(DispatchKind::Outside, cheap)
}

/// Run `operation` once with a serial token and once with a four-slot token of
/// a four-worker pool, and return both results.
///
/// The parallel run asserts that the gate actually opens for a region of a
/// million elements, so equivalence tests with such sizes exercise the parallel
/// branches. Without the `parallel` feature the pool has
/// width one and both runs are serial.
#[cfg(test)]
pub(crate) fn run_serial_and_parallel<R: Send>(operation: impl Fn(Exec<'_>) -> R + Sync) -> (R, R) {
    let serial = operation(Exec::serial());
    let pool = test_pool(4);
    let exec = Exec::new(&pool, 4).unwrap();
    assert_eq!(
        crate::cost::parallel_width(&exec, KernelClass::Map, 1 << 20).get(),
        exec.budget().get()
    );
    let parallel = operation(exec);
    (serial, parallel)
}

#[cfg(test)]
#[path = "threading/tests/tests.rs"]
mod tests;
