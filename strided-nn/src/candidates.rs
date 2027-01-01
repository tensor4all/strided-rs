//! Private benchmark candidates for strided-rs#669.
//!
//! Two independent comparisons live here, each with the existing composition (using the
//! public `strided-nn` / `strided-basic` primitives) next to a bounded fused candidate:
//!
//! - **G1**: scaled SiLU values and incoming tangents. The composition calls the public
//!   `silu_forward_*` with a caller derivative array, then scales the values and multiplies
//!   the cached derivative by `scale * du`. The candidate evaluates `sigmoid(u)` once per
//!   chunk into the existing activation scratch, writes `y` and `dy` directly, and needs no
//!   derivative array of input length. The value-only route is untouched.
//! - **G2**: row scale and reduction. The composition scales each row with `strided_basic::axpby`
//!   and reduces the dot product with `strided_basic::conj_dot`. The candidate fuses both into
//!   one pass, writes `bar_m` and one scalar `bar_rho = -dot(bar_m, z)` per row, and uses a row
//!   owner with private partial sums and a fixed reduction order.
//!
//! This module is deliberately private: it is compiled into the crate tests and included by
//! the two benchmark targets, never dispatched from the public API. A promotion needs the
//! measured evidence and the API decision recorded in the worklog first.

use core::mem::MaybeUninit;
use core::num::NonZeroUsize;
use core::ops::{Add, Mul, Neg, Sub};

use strided_basic::execution::{parallel_map_reduce, tree_width, KernelClass, SendPtr};
use strided_basic::Exec;

use crate::activation;
use crate::{ActivationError, NormError};

// ------------------------------------------------------------------ shared helpers

fn check_activation(
    name: &'static str,
    expected: usize,
    got: usize,
) -> Result<(), ActivationError> {
    if expected == got {
        Ok(())
    } else {
        Err(ActivationError::LengthMismatch {
            name,
            expected,
            got,
        })
    }
}

fn check_norm(name: &'static str, expected: usize, got: usize) -> Result<(), NormError> {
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

/// Same task split as `crate::par::for_unit_ranges`, written against the public
/// `strided-basic` execution primitives so the private module can be included by a bench.
fn fan_out<F: Fn(usize) + Sync>(tasks: usize, exec: Exec<'_>, body: F) {
    parallel_map_reduce(
        0..tasks,
        exec,
        &|range| {
            for task in range {
                body(task);
            }
        },
        &|(), ()| (),
    );
}

fn for_unit_ranges<F: Fn(usize, usize) + Sync>(
    units: usize,
    elements: usize,
    class: KernelClass,
    exec: Exec<'_>,
    max_tasks: usize,
    body: F,
) {
    if units == 0 {
        return;
    }
    let width = tree_width(&exec, class, elements)
        .get()
        .min(max_tasks.max(1));
    let per_task = units.div_ceil(width.min(units));
    let tasks = units.div_ceil(per_task);
    let limit = NonZeroUsize::new(width).unwrap_or(NonZeroUsize::MIN);
    fan_out(tasks, exec.limit(limit), |task| {
        let start = task * per_task;
        body(start, (start + per_task).min(units));
    });
}

/// # Safety
/// `start..start + len` must lie inside the live `&mut` buffer `ptr` was taken from, and no
/// other live reference or concurrent task may touch that span.
unsafe fn span_mut<'a, T>(ptr: SendPtr<T>, start: usize, len: usize) -> &'a mut [T] {
    // SAFETY: forwarded to the caller.
    unsafe { core::slice::from_raw_parts_mut(ptr.as_ptr().add(start), len) }
}

fn as_slots<T>(y: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the kernels write every slot.
    unsafe { &mut *(core::ptr::from_mut::<[T]>(y) as *mut [MaybeUninit<T>]) }
}

trait CandidateFloat:
    Copy
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + core::fmt::Debug
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    fn sigmoid_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
    fn silu_forward(
        x: &[Self],
        y: &mut [Self],
        deriv: Option<&mut [Self]>,
        scratch: &mut [Self],
        exec: Exec<'_>,
    ) -> Result<(), ActivationError>;
    fn scale_row(alpha: Self, src: &[Self], dst: &mut [Self]);
    fn dot_row(x: &[Self], y: &[Self]) -> Self;
}

macro_rules! candidate_float {
    ($t:ident, $silu:ident) => {
        impl CandidateFloat for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;

            fn sigmoid_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
                elem_simd_math::$t::sigmoid(src, dst).is_ok()
            }

            fn silu_forward(
                x: &[Self],
                y: &mut [Self],
                deriv: Option<&mut [Self]>,
                scratch: &mut [Self],
                exec: Exec<'_>,
            ) -> Result<(), ActivationError> {
                activation::$silu(x, y, deriv, scratch, exec)
            }

            fn scale_row(alpha: Self, src: &[Self], dst: &mut [Self]) {
                strided_basic::axpby(alpha, src, Self::ZERO, dst)
                    .expect("row lengths were validated");
            }

            fn dot_row(x: &[Self], y: &[Self]) -> Self {
                strided_basic::conj_dot(x, y).expect("row lengths were validated")
            }
        }
    };
}

candidate_float!(f32, silu_forward_f32);
candidate_float!(f64, silu_forward_f64);

// ------------------------------------------------------------------------- G1

fn silu_tangent_impl<T: CandidateFloat>(
    u: &[T],
    du: &[T],
    scale: T,
    y: &mut [T],
    dy: &mut [T],
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), ActivationError> {
    check_activation("y", u.len(), y.len())?;
    check_activation("dy", u.len(), dy.len())?;
    check_activation("du", u.len(), du.len())?;
    if u.is_empty() {
        return Ok(());
    }
    // `scratch_len(len, 1)` is `min(CHUNK, len)`, the per-chunk scratch of the existing
    // activation kernel; deriving the chunk size from it keeps the two partitions equal.
    let per = activation::scratch_len(u.len(), 1);
    let capacity = scratch.len() / per;
    if capacity == 0 {
        return Err(ActivationError::ScratchTooSmall {
            need: per,
            got: scratch.len(),
        });
    }
    let chunks = u.len().div_ceil(per);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let dy_ptr = SendPtr(dy.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    let task_chunks = chunks.div_ceil(capacity.min(chunks));
    let tasks = chunks.div_ceil(task_chunks);
    for_unit_ranges(
        tasks,
        u.len(),
        KernelClass::Transcendental,
        exec,
        capacity,
        |t0, t1| {
            for t in t0..t1 {
                // SAFETY: `t < tasks <= capacity` and `capacity * per <= scratch.len()`;
                // task scratch regions are disjoint and `scratch` is borrowed `&mut`.
                let tmp = unsafe { span_mut(s_ptr, t * per, per) };
                for c in t * task_chunks..((t + 1) * task_chunks).min(chunks) {
                    let lo = c * per;
                    let n = per.min(u.len() - lo);
                    // SAFETY: `y`, `dy` and `du` have `u.len()` elements (checked), `lo + n <=
                    // u.len()`, and each chunk belongs to exactly one task.
                    let yc = unsafe { span_mut(y_ptr, lo, n) };
                    let dyc = unsafe { span_mut(dy_ptr, lo, n) };
                    chunk_silu_tangent(
                        &u[lo..lo + n],
                        &du[lo..lo + n],
                        scale,
                        yc,
                        dyc,
                        &mut tmp[..n],
                    );
                }
            }
        },
    );
    Ok(())
}

#[inline(always)]
fn chunk_silu_tangent<T: CandidateFloat>(
    u: &[T],
    du: &[T],
    scale: T,
    y: &mut [T],
    dy: &mut [T],
    sigmoid: &mut [T],
) {
    let ok = T::sigmoid_into(u, as_slots(sigmoid));
    debug_assert!(ok, "chunk lengths are equal");
    let one = T::ONE;
    for ((((o, g), &v), &dv), &s) in y
        .iter_mut()
        .zip(dy.iter_mut())
        .zip(u)
        .zip(du)
        .zip(sigmoid.iter())
    {
        // Same expression order as the composition: silu_forward writes `v * s` and
        // `s * (1 + v * (1 - s))`, then the caller scales and multiplies by `scale * du`.
        // No zero shortcut: `0 * inf` stays `NaN`.
        *o = (v * s) * scale;
        *g = (s * (one + v * (one - s))) * (scale * dv);
    }
}

#[allow(clippy::too_many_arguments)]
fn silu_tangent_baseline_impl<T: CandidateFloat>(
    u: &[T],
    du: &[T],
    scale: T,
    y: &mut [T],
    dy: &mut [T],
    deriv: &mut [T],
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), ActivationError> {
    check_activation("y", u.len(), y.len())?;
    check_activation("dy", u.len(), dy.len())?;
    check_activation("du", u.len(), du.len())?;
    check_activation("deriv", u.len(), deriv.len())?;
    T::silu_forward(u, y, Some(deriv), scratch, exec)?;
    for (((o, g), &d), &dv) in y.iter_mut().zip(dy.iter_mut()).zip(deriv.iter()).zip(du) {
        *o = *o * scale;
        *g = d * (scale * dv);
    }
    Ok(())
}

// ------------------------------------------------------------------------- G2

fn rows_of(width: usize, len: usize) -> Result<usize, NormError> {
    if width == 0 {
        return Err(NormError::EmptyWidth);
    }
    if !len.is_multiple_of(width) {
        return Err(NormError::UnevenRows { len, width });
    }
    Ok(len / width)
}

#[allow(clippy::too_many_arguments)]
fn validate_rows(
    width: usize,
    z: &[impl Copy],
    bar_z: &[impl Copy],
    inv: &[impl Copy],
    bar_m: &[impl Copy],
    bar_rho: &[impl Copy],
) -> Result<usize, NormError> {
    let rows = rows_of(width, z.len())?;
    check_norm("bar_z", z.len(), bar_z.len())?;
    check_norm("bar_m", z.len(), bar_m.len())?;
    check_norm("inv", rows, inv.len())?;
    check_norm("bar_rho", rows, bar_rho.len())?;
    Ok(rows)
}

fn row_scale_reduce_impl<T: CandidateFloat, const K: usize>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &mut [T],
    bar_rho: &mut [T],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let rows = validate_rows(width, z, bar_z, inv, bar_m, bar_rho)?;
    if rows == 0 {
        return Ok(());
    }
    let bm_ptr = SendPtr(bar_m.as_mut_ptr());
    let rho_ptr = SendPtr(bar_rho.as_mut_ptr());
    for_unit_ranges(
        rows,
        z.len(),
        KernelClass::Reduce,
        exec,
        usize::MAX,
        |r0, r1| {
            // One runtime SIMD dispatch per task, matching the existing strided-basic
            // primitives' target-feature context while keeping the exact lane order.
            pulp::Arch::new().dispatch(RowBatch::<T, K> {
                z,
                bar_z,
                inv,
                bm_ptr,
                rho_ptr,
                width,
                r0,
                r1,
            });
        },
    );
    Ok(())
}

struct RowBatch<'a, T, const K: usize> {
    z: &'a [T],
    bar_z: &'a [T],
    inv: &'a [T],
    bm_ptr: SendPtr<T>,
    rho_ptr: SendPtr<T>,
    width: usize,
    r0: usize,
    r1: usize,
}

impl<T: CandidateFloat, const K: usize> pulp::WithSimd for RowBatch<'_, T, K> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        process_rows::<T, K>(
            self.z,
            self.bar_z,
            self.inv,
            self.bm_ptr,
            self.rho_ptr,
            self.width,
            self.r0,
            self.r1,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)] // fixed K lanes index both the slice and the accumulator array
fn process_rows<T: CandidateFloat, const K: usize>(
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bm_ptr: SendPtr<T>,
    rho_ptr: SendPtr<T>,
    width: usize,
    r0: usize,
    r1: usize,
) {
    for (r, &inv_r) in inv.iter().enumerate().take(r1).skip(r0) {
        let span = r * width..(r + 1) * width;
        // SAFETY: `bar_m` and `bar_rho` have `rows * width` / `rows` elements (checked)
        // and `r < rows`; distinct rows belong to distinct tasks.
        let bm = unsafe { span_mut(bm_ptr, r * width, width) };
        let out = unsafe { span_mut(rho_ptr, r, 1) };
        let zr = &z[span.clone()];
        let bz = &bar_z[span];
        let mut acc = [T::ZERO; K];
        let full = width - width % K;
        let mut off = 0;
        while off < full {
            for j in 0..K {
                let i = off + j;
                // Same operation order as `axpby(inv, bar_z, 0, bar_m)` then
                // `conj_dot(bar_m, z)`; the K lanes and left-to-right combine match
                // `strided_basic::conj_dot`'s fixed order.
                let bm_v = inv_r * bz[i];
                bm[i] = bm_v;
                acc[j] = acc[j] + bm_v * zr[i];
            }
            off += K;
        }
        for (j, i) in (full..width).enumerate() {
            let bm_v = inv_r * bz[i];
            bm[i] = bm_v;
            acc[j] = acc[j] + bm_v * zr[i];
        }
        let mut sum = acc[0];
        for &value in &acc[1..] {
            sum = sum + value;
        }
        out[0] = -sum;
    }
}

#[allow(clippy::too_many_arguments)]
fn row_scale_reduce_baseline_impl<T: CandidateFloat>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &mut [T],
    bar_rho: &mut [T],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    let rows = validate_rows(width, z, bar_z, inv, bar_m, bar_rho)?;
    if rows == 0 {
        return Ok(());
    }
    let bm_ptr = SendPtr(bar_m.as_mut_ptr());
    let rho_ptr = SendPtr(bar_rho.as_mut_ptr());
    for_unit_ranges(
        rows,
        z.len(),
        KernelClass::Reduce,
        exec,
        usize::MAX,
        |r0, r1| {
            for (r, &inv_r) in inv.iter().enumerate().take(r1).skip(r0) {
                let span = r * width..(r + 1) * width;
                // SAFETY: as in the fused candidate; each row belongs to one task.
                let bm = unsafe { span_mut(bm_ptr, r * width, width) };
                let out = unsafe { span_mut(rho_ptr, r, 1) };
                T::scale_row(inv_r, &bar_z[span.clone()], bm);
                let dot = T::dot_row(bm, &z[span]);
                out[0] = -dot;
            }
        },
    );
    Ok(())
}

// ------------------------------------------------------------------ typed entries

macro_rules! entries {
    ($t:ty, $silu:ident, $silu_base:ident, $row:ident, $row_base:ident, $lanes:expr) => {
        /// Fused scaled SiLU values and incoming tangents for this element type.
        pub(crate) fn $silu(
            u: &[$t],
            du: &[$t],
            scale: $t,
            y: &mut [$t],
            dy: &mut [$t],
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), ActivationError> {
            silu_tangent_impl(u, du, scale, y, dy, scratch, exec)
        }

        /// Existing composition: `silu_forward_*` with a derivative array, then scale/tangent.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $silu_base(
            u: &[$t],
            du: &[$t],
            scale: $t,
            y: &mut [$t],
            dy: &mut [$t],
            deriv: &mut [$t],
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), ActivationError> {
            silu_tangent_baseline_impl(u, du, scale, y, dy, deriv, scratch, exec)
        }

        /// Fused row scale and reduction: `bar_m = inv * bar_z`, `bar_rho = -dot(bar_m, z)`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $row(
            width: usize,
            z: &[$t],
            bar_z: &[$t],
            inv: &[$t],
            bar_m: &mut [$t],
            bar_rho: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), NormError> {
            row_scale_reduce_impl::<$t, $lanes>(width, z, bar_z, inv, bar_m, bar_rho, exec)
        }

        /// Existing composition: `strided_basic::axpby` per row, then `conj_dot` per row.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $row_base(
            width: usize,
            z: &[$t],
            bar_z: &[$t],
            inv: &[$t],
            bar_m: &mut [$t],
            bar_rho: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), NormError> {
            row_scale_reduce_baseline_impl(width, z, bar_z, inv, bar_m, bar_rho, exec)
        }
    };
}

entries!(
    f32,
    silu_tangent_f32,
    silu_tangent_baseline_f32,
    row_scale_reduce_f32,
    row_scale_reduce_baseline_f32,
    16
);
entries!(
    f64,
    silu_tangent_f64,
    silu_tangent_baseline_f64,
    row_scale_reduce_f64,
    row_scale_reduce_baseline_f64,
    8
);

#[cfg(test)]
#[path = "candidates/tests.rs"]
mod tests;
