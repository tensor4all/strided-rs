//! Copy/permutation operations on strided views.

use crate::fuse::FusionPlanError;
use crate::hptt::{build_permute_plan, execute_permute_blocked, ConjStore, PlainStore, Store};
use strided_view::{ElementOpApply, Result, StridedError, StridedView, StridedViewMut};
use threadteam::Exec;

/// Map a permutation planning failure onto the shared view error vocabulary.
///
/// Rank and shape are validated before planning, so a length mismatch cannot
/// reach this point; it still maps to a typed error instead of a panic. An
/// oversized (typically stride-0 broadcast) extent whose fused product cannot
/// be represented is reported as an offset overflow (issue #263).
fn plan_error(err: FusionPlanError) -> StridedError {
    match err {
        FusionPlanError::LengthMismatch { .. } => StridedError::StrideLengthMismatch,
        FusionPlanError::DimensionOverflow => StridedError::OffsetOverflow,
    }
}

fn total_len(dims: &[usize]) -> usize {
    dims.iter().product()
}

/// Check if all strides indicate contiguous column-major or row-major layout.
fn is_both_contiguous(dims: &[usize], dst_strides: &[isize], src_strides: &[isize]) -> bool {
    if dims.is_empty() {
        return true;
    }

    // Check col-major for both
    let mut expected = 1isize;
    let mut col_ok = true;
    for (&d, (&ds, &ss)) in dims.iter().zip(dst_strides.iter().zip(src_strides.iter())) {
        if d <= 1 {
            continue;
        }
        if ds != expected || ss != expected {
            col_ok = false;
            break;
        }
        expected = expected.saturating_mul(d as isize);
    }
    if col_ok {
        return true;
    }

    // Check row-major for both
    let mut expected = 1isize;
    let mut row_ok = true;
    for (&d, (&ds, &ss)) in dims
        .iter()
        .rev()
        .zip(dst_strides.iter().rev().zip(src_strides.iter().rev()))
    {
        if d <= 1 {
            continue;
        }
        if ds != expected || ss != expected {
            row_ok = false;
            break;
        }
        expected = expected.saturating_mul(d as isize);
    }
    row_ok
}

/// The validated raw geometry of one copy: the shared dims, both stride
/// runs and the two origins. `U` is the destination element type: `T` for
/// an initialized destination, `MaybeUninit<T>` for a fresh one.
struct RawCopy<'a, T, U> {
    dims: &'a [usize],
    dst_strides: &'a [isize],
    src_strides: &'a [isize],
    dst: *mut U,
    src: *const T,
}

/// Validates rank and shape and extracts the raw geometry; `None` for a
/// zero-sized copy, which has nothing to write.
///
/// A zero-sized view validates without its other extents or strides forming
/// an in-range product, so neither the contiguous fast path nor the
/// permutation planner may see it.
fn prepare<'a, T, U>(
    dest: &'a mut StridedViewMut<U>,
    src: &'a StridedView<T>,
) -> Result<Option<RawCopy<'a, T, U>>> {
    let dst_dims = dest.dims();
    let src_dims = src.dims();
    if dst_dims.len() != src_dims.len() {
        return Err(StridedError::RankMismatch(dst_dims.len(), src_dims.len()));
    }
    if dst_dims != src_dims {
        return Err(StridedError::ShapeMismatch(
            dst_dims.to_vec(),
            src_dims.to_vec(),
        ));
    }
    if dst_dims.contains(&0) {
        return Ok(None);
    }
    Ok(Some(RawCopy {
        dims: dst_dims,
        dst_strides: dest.strides(),
        src_strides: src.strides(),
        dst: dest.as_mut_ptr(),
        src: src.ptr(),
    }))
}

/// The copy over validated raw geometry, run within the budget of `exec`.
///
/// # Safety
///
/// `raw.dst` must be valid for writes of `T` at every destination offset and
/// `raw.src` valid for reads of initialized `T` at every source offset; the
/// two ranges must not overlap. Every store goes through raw pointers, so the
/// destination may be uninitialized storage.
unsafe fn copy_raw<T: Copy + Send + Sync + 'static, U, S: Store<T>>(
    raw: RawCopy<'_, T, U>,
    exec: Exec<'_>,
) -> Result<()> {
    let dst_ptr = raw.dst.cast::<T>();
    // The width is the token's decision: the serial time of the copy against the
    // dispatch cost of the one section the engine opens (`for_ranges`).
    let exec = match raw.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) {
        Some(_) => {
            let estimate = crate::cost::serial_cost_for_layout::<T, U>(
                crate::HostClass::detect(),
                raw.dims,
                raw.dst_strides,
                raw.src_strides,
            );
            let width = exec.width_for(estimate, 1);
            exec.limit(width)
        }
        // An overflowing count is reported by planning below; run it serially.
        None => exec.limit(std::num::NonZeroUsize::MIN),
    };
    // Fast path: both contiguous. A contiguous layout is injective by
    // construction, so it skips the validation below. A conjugating store must
    // not `memcpy`: it falls through to the planner, which reduces a contiguous
    // layout to `ConstStride1` with unit strides and the store's element loop.
    if S::PLAIN && is_both_contiguous(raw.dims, raw.dst_strides, raw.src_strides) {
        let len = total_len(raw.dims);
        if exec.is_serial() {
            // SAFETY: `prepare` (copy.rs:85) proved `dims`, the strides and the two
            // origins describe the same shape, and each view's construction proved
            // that its reachable offsets stay inside its own slice:
            // `validate_bounds` (strided-view/src/view.rs:187), or for a
            // `StridedArray` view the dense layout argued at `StridedArray::view`
            // (strided-view/src/view.rs:1461). A contiguous layout
            // reaches exactly `total_len(dims)` consecutive elements from that
            // origin, so both ranges are live for `len` elements; the caller holds
            // `&mut StridedViewMut` against a shared `&StridedView`, so they do not
            // overlap.
            unsafe { std::ptr::copy_nonoverlapping(raw.src, dst_ptr, len) };
        } else {
            let src_addr = raw.src as usize;
            let dst_addr = dst_ptr as usize;
            exec.for_ranges(len, std::num::NonZeroUsize::MIN, |range| {
                // SAFETY: the pointers are rebuilt from `as usize` casts of the
                // live `raw.src`/`dst_ptr`, which expose their provenance, so the
                // casts back recover it. `range` is a disjoint subrange of
                // `0..len`, so both
                // `.add(range.start)` pointers stay within the two live `len`-element
                // contiguous ranges justified above; the subranges are disjoint, and
                // raw stores are valid for the uninitialized `U` destination.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (src_addr as *const T).add(range.start),
                        (dst_addr as *mut T).add(range.start),
                        range.len(),
                    );
                }
            });
        }
        return Ok(());
    }

    // HPTT-inspired blocked permutation. Planning runs before the injectivity
    // check so an unrepresentable layout keeps reporting `OffsetOverflow`
    // (issue #263) even when its destination is also non-injective; planning
    // only builds metadata and writes nothing.
    let elem_size = std::mem::size_of::<T>();
    let plan = build_permute_plan(raw.dims, raw.src_strides, raw.dst_strides, elem_size)
        .map_err(plan_error)?;
    // A non-injective destination maps distinct logical elements onto one
    // offset, so the unsafe write loop would produce overlapping writes (and a
    // data race when `exec` fans out). This matches the sibling output-writing
    // APIs (issue #281). The check is global over the destination, so two
    // worker partitions (disjoint logical positions) can never write one
    // offset; no extra per-partition separation proof is needed.
    if !strided_view::is_injective_layout(raw.dims, raw.dst_strides) {
        return Err(StridedError::NonInjectiveOutputLayout);
    }
    // SAFETY: `execute_permute_blocked` (execute.rs:131) needs `src`/`dst` valid at
    // every offset of the layout `plan` was built from, no overlap, no other
    // access to the destination, and an injective destination when `exec` fans
    // out, over a layout with no zero extent. `plan` is `build_permute_plan`
    // over exactly `raw.dims` and the two stride runs, and `raw` is a
    // `RawCopy`, which only `prepare` builds and only after returning `None`
    // for a zero extent (copy.rs:100); validity and non-overlap are this function's `# Safety`
    // (copy.rs:116); the callers hold `&mut StridedViewMut` for the whole call, so
    // nothing else touches the destination; injectivity was checked just
    // above. `dst_ptr` is `raw.dst` cast from `U` to `T`, the same layout for
    // `U = T` and `U = MaybeUninit<T>`, and the engine only stores through it.
    execute_permute_blocked::<T, S>(raw.src, dst_ptr, &plan, exec);
    Ok(())
}

/// Copy elements from source to destination: `dest[i] = src[i]`.
///
/// Uses HPTT-inspired blocked permutation with bilateral dimension fusion,
/// cache-aware blocking, and optimal loop ordering. The permutation is split
/// across the budget of `exec`, at the width the token's dispatch cost
/// justifies for the copy. A single contiguous run uses the `Copy` row
/// ([`copy_ns_per_element`](crate::copy_ns_per_element) times its element count)
/// at every footprint. Other walks use
/// [`copy_ns_per_element_for_plan`](crate::copy_ns_per_element_for_plan);
/// crossing L2 changes only the per-run term on host classes that have one.
/// A small copy stays on the calling thread. To keep a large copy on one
/// thread, pass [`Exec::serial`] or narrow the token with [`Exec::limit`].
/// A contiguous copy uses one `memcpy` per range of the narrowed token, or a
/// single `memcpy` on the calling thread when that token is serial.
///
/// This is a plain copy: no element operation is applied. For a conjugation on
/// the same engine use [`copy_conj_into`]; for other element operations
/// (transpose, scale, ...) use the `strided_kernel` element-map entries.
///
/// # Errors
///
/// Returns [`StridedError::RankMismatch`] or [`StridedError::ShapeMismatch`]
/// when the views describe different extents,
/// [`StridedError::OffsetOverflow`] when the layout cannot be expressed in
/// `isize` stride arithmetic or a fused extent overflows, and
/// [`StridedError::NonInjectiveOutputLayout`] when two destination elements
/// map onto the same memory offset, or the layout span is not representable.
/// Nothing is written unless validation succeeds.
///
/// # Examples
///
/// ```
/// use strided_perm::{copy_into, Exec};
/// use strided_view::StridedArray;
///
/// let src = StridedArray::<f64>::from_fn_col_major(&[2, 3], |idx| (idx[0] * 10 + idx[1]) as f64);
/// let mut dst = StridedArray::<f64>::col_major(&[2, 3]);
/// copy_into(&mut dst.view_mut(), &src.view(), Exec::serial()).unwrap();
/// assert_eq!(dst.get(&[1, 2]), 12.0);
/// ```
pub fn copy_into<T: Copy + Send + Sync + 'static>(
    dest: &mut StridedViewMut<T>,
    src: &StridedView<T>,
    exec: Exec<'_>,
) -> Result<()> {
    match prepare(dest, src)? {
        // SAFETY: `prepare` (copy.rs:85) rejected a rank or shape mismatch and a
        // zero-sized copy, and each view's construction proved its reachable
        // offsets stay inside its slice (`validate_bounds`,
        // strided-view/src/view.rs:187, or the dense `StridedArray` layout).
        // `&mut StridedViewMut` excludes any other
        // borrow of the destination, so the two raw extents cannot overlap.
        Some(raw) => unsafe { copy_raw::<T, T, PlainStore>(raw, exec) },
        None => Ok(()),
    }
}

/// Copy elements into an uninitialized destination: `dest[i] = src[i]`.
///
/// The same permutation engine as [`copy_into`], selected on `T` rather than
/// on `MaybeUninit<T>`: the engine's native `f32`/`f64` kernels are chosen by
/// element type, so a destination reinterpreted as `MaybeUninit<T>` would
/// otherwise fall to the generic element path (about 2.5x slower on a
/// 4096x4096 `f64` transpose). Every destination element the views describe
/// is written exactly once; the stores go through raw pointers only, so no
/// reference to uninitialized storage is formed.
///
/// # Errors
///
/// Same rejection set as [`copy_into`]: [`StridedError::RankMismatch`],
/// [`StridedError::ShapeMismatch`], [`StridedError::OffsetOverflow`] and
/// [`StridedError::NonInjectiveOutputLayout`]. Nothing is written unless
/// validation succeeds.
pub fn copy_into_uninit<T: Copy + Send + Sync + 'static>(
    dest: &mut StridedViewMut<core::mem::MaybeUninit<T>>,
    src: &StridedView<T>,
    exec: Exec<'_>,
) -> Result<()> {
    match prepare(dest, src)? {
        // SAFETY: as `copy_into` (copy.rs:243) — `prepare` matched the shapes and
        // both views proved their bounds at construction. `MaybeUninit<T>` has `T`'s
        // size and alignment, and the engine only stores into the destination, so
        // the uninitialized extent is never read.
        Some(raw) => unsafe { copy_raw::<T, core::mem::MaybeUninit<T>, PlainStore>(raw, exec) },
        None => Ok(()),
    }
}

/// Copy elements with complex conjugation: `dest[i] = conj(src[i])`.
///
/// The same HPTT-inspired blocked permutation as [`copy_into`], with the
/// conjugate applied as each element is stored — HPTT's `conjA`, so conjugation
/// costs no extra pass over memory. The store is monomorphized, so the engine
/// keeps its native `f64`/`f32` micro-kernels for a plain copy and its generic
/// element path for this one. The plan, the layout- and footprint-aware width
/// selection and the error set are those of [`copy_into`].
///
/// `T: ElementOpApply` ([`strided_view::ElementOpApply`]) is the bound
/// `strided_basic::copy_conj_into` uses, so the two entries line up. The
/// operation is meaningful for the complex element types (`Complex<f32>`,
/// `Complex<f64>`). An element type whose `conj` is the identity (every real
/// type) is accepted and copied unchanged through the generic element store,
/// which is slower than the native kernels: use [`copy_into`] for those.
///
/// # Errors
///
/// Same rejection set as [`copy_into`]: [`StridedError::RankMismatch`],
/// [`StridedError::ShapeMismatch`], [`StridedError::OffsetOverflow`] and
/// [`StridedError::NonInjectiveOutputLayout`]. Nothing is written unless
/// validation succeeds.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use strided_perm::{copy_conj_into, Exec};
/// use strided_view::StridedArray;
///
/// let src = StridedArray::<Complex64>::from_fn_col_major(&[2, 3], |idx| {
///     Complex64::new(idx[0] as f64, idx[1] as f64)
/// });
/// let mut dst = StridedArray::<Complex64>::col_major(&[3, 2]);
/// let src_t = src.view().permute(&[1, 0]).unwrap();
/// copy_conj_into(&mut dst.view_mut(), &src_t, Exec::serial()).unwrap();
/// assert_eq!(dst.get(&[2, 1]), Complex64::new(1.0, -2.0));
/// ```
pub fn copy_conj_into<T: ElementOpApply + Send + Sync + 'static>(
    dest: &mut StridedViewMut<T>,
    src: &StridedView<T>,
    exec: Exec<'_>,
) -> Result<()> {
    match prepare(dest, src)? {
        // SAFETY: as `copy_into` (copy.rs:246): `prepare` (copy.rs:85) matched the
        // shapes and both views proved their bounds at construction. `ConjStore`
        // only reads an initialized source element and writes a `T` derived from
        // it.
        Some(raw) => unsafe { copy_raw::<T, T, ConjStore>(raw, exec) },
        None => Ok(()),
    }
}

/// Conjugating copy into an uninitialized destination: `dest[i] = conj(src[i])`.
///
/// The allocation-free sibling of [`copy_conj_into`], selected on `T` for the
/// same reason as [`copy_into_uninit`]: the engine's dispatch keys off the
/// source element type, and the destination is only ever written.
///
/// # Errors
///
/// Same rejection set as [`copy_conj_into`]. Nothing is written unless
/// validation succeeds.
pub fn copy_conj_into_uninit<T: ElementOpApply + Send + Sync + 'static>(
    dest: &mut StridedViewMut<core::mem::MaybeUninit<T>>,
    src: &StridedView<T>,
    exec: Exec<'_>,
) -> Result<()> {
    match prepare(dest, src)? {
        // SAFETY: as `copy_conj_into` (copy.rs:334): `MaybeUninit<T>` has `T`'s
        // size and alignment and the engine only stores into it.
        Some(raw) => unsafe { copy_raw::<T, core::mem::MaybeUninit<T>, ConjStore>(raw, exec) },
        None => Ok(()),
    }
}

/// Copy elements to a col-major destination.
///
/// This delegates to the same HPTT-inspired blocked permutation as
/// [`copy_into`]. The HPTT planner handles the col-major destination case
/// optimally.
///
/// # Errors
///
/// The errors of [`copy_into`]: [`StridedError::RankMismatch`],
/// [`StridedError::ShapeMismatch`], [`StridedError::OffsetOverflow`] and
/// [`StridedError::NonInjectiveOutputLayout`].
pub fn copy_into_col_major<T: Copy + Send + Sync + 'static>(
    dst: &mut StridedViewMut<T>,
    src: &StridedView<T>,
    exec: Exec<'_>,
) -> Result<()> {
    copy_into(dst, src, exec)
}

#[cfg(test)]
mod tests;
