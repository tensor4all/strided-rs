//! Task split of the private candidates: the public pieces `strided-nn`'s own row kernels use.

use strided_basic::execution::{parallel_map_reduce, tree_width, KernelClass, SendPtr};
use strided_basic::Exec;

/// Calls `body(first_unit, end_unit)` once per task, over at most `max_tasks` tasks.
///
/// The width comes from the token's dispatch cost for `elements` of `class`. A unit is always
/// handled whole by one task, so a result that depends on one unit only does not depend on the
/// thread count.
pub fn for_unit_ranges(
    units: usize,
    elements: usize,
    class: KernelClass,
    exec: Exec<'_>,
    max_tasks: usize,
    body: impl Fn(usize, usize) + Sync,
) {
    if units == 0 {
        return;
    }
    let width = tree_width(&exec, class, elements)
        .get()
        .min(max_tasks.max(1));
    let per_task = units.div_ceil(width.min(units));
    let limit = core::num::NonZeroUsize::new(width).unwrap_or(core::num::NonZeroUsize::MIN);
    parallel_map_reduce(
        0..units.div_ceil(per_task),
        exec.limit(limit),
        &|tasks| {
            for task in tasks {
                body(task * per_task, ((task + 1) * per_task).min(units));
            }
        },
        &|(), ()| (),
    );
}

/// `len` elements of the buffer behind `ptr` starting at `start`.
///
/// # Safety
/// `start..start + len` must lie inside the live `&mut` buffer `ptr` was taken from, and no
/// other live reference or concurrent task may touch that span.
pub unsafe fn span_mut<'a, T>(ptr: SendPtr<T>, start: usize, len: usize) -> &'a mut [T] {
    // SAFETY: the caller guarantees the span is in bounds and exclusively owned.
    unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr().add(start), len) }
}
