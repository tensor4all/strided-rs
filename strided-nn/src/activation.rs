//! SiLU and sigmoid over contiguous slices, with an optionally cached derivative.
//!
//! `sigmoid(x) = 1 / (1 + exp(-x))` and `silu(x) = x * sigmoid(x)` (Elfwing, Uchibe, Doya
//! 2018; Ramachandran, Zoph, Le 2017). The values come from `elem-simd-math`'s one-pass
//! `sigmoid` / `silu` kernels, the overflow-free form `1 / (1 + e)` for `x > 0` and
//! `e / (1 + e)` otherwise with `e = exp(-|x|)`, which is the form tenferro's composite
//! `sigmoid` uses and which keeps the subnormal tail (an `f64` `x` in `[-745, -708]` gives a
//! subnormal, not `0`). With `s = sigmoid(x)` the derivatives are
//! `sigmoid'(x) = s * (1 - s)` and `silu'(x) = s * (1 + x * (1 - s))`.
//!
//! The forward can write `f'(x)` next to `f(x)`; the VJP then only multiplies the upstream
//! gradient by that cached derivative (`dx = dy * f'(x)`), so it needs no `exp`.
//!
//! # Special values
//!
//! `sigmoid(-inf) = 0`, `sigmoid(+inf) = 1`, and `sigmoid'(+-inf) = 0`. `silu(-inf)` is `NaN`
//! (`-inf * 0`), as in the composite `x * sigmoid(x)`; `silu'(+-inf)` is `NaN` too, which is
//! what reverse-mode AD of the composite gives (its `x * dsigmoid` term is `inf * 0`). Both
//! are pinned by tests.
//!
//! # Contract
//!
//! - `sigmoid` and `silu` come from `elem-simd-math`; the derivative of SiLU stages `s`
//!   through caller scratch ([`scratch_len`]); the forward allocates nothing and creates no
//!   pool.
//! - Elements are independent, so results are bitwise identical at every thread count.
//! - Inputs and outputs have equal lengths; a mismatch is an [`ActivationError`] before any
//!   output is written.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::Exec;

use crate::error::ActivationError;
use crate::par::{for_unit_ranges, span_mut};
use crate::real::Real;

#[cfg(test)]
mod tests;

/// Elements one task stages through scratch at a time.
const CHUNK: usize = 1024;

fn check(name: &'static str, expected: usize, got: usize) -> Result<(), ActivationError> {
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

/// Scratch elements a forward over `len` elements needs when its [`Exec`] has `budget`.
///
/// # Examples
///
/// ```
/// assert_eq!(strided_nn::activation::scratch_len(10, 4), 10);
/// assert_eq!(strided_nn::activation::scratch_len(1 << 20, 4), 4 * 1024);
/// ```
pub fn scratch_len(len: usize, budget: usize) -> usize {
    CHUNK.min(len) * len.div_ceil(CHUNK).min(budget.max(1))
}

/// `silu` selects SiLU, otherwise sigmoid.
fn forward<T: Real>(
    silu: bool,
    x: &[T],
    y: &mut [T],
    deriv: Option<&mut [T]>,
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), ActivationError> {
    check("y", x.len(), y.len())?;
    if let Some(d) = &deriv {
        check("deriv", x.len(), d.len())?;
    }
    if x.is_empty() {
        return Ok(());
    }
    let per = CHUNK.min(x.len());
    let capacity = scratch.len() / per;
    if capacity == 0 {
        return Err(ActivationError::ScratchTooSmall {
            need: per,
            got: scratch.len(),
        });
    }
    let chunks = x.len().div_ceil(CHUNK);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let d_ptr = deriv.map(|d| SendPtr(d.as_mut_ptr()));
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    // Tasks own whole chunks; the task count is bounded by the scratch regions, one per task.
    let task_chunks = chunks.div_ceil(capacity.min(chunks));
    let tasks = chunks.div_ceil(task_chunks);
    for_unit_ranges(
        tasks,
        x.len(),
        KernelClass::Transcendental,
        exec,
        capacity,
        |t0, t1| {
            for t in t0..t1 {
                // SAFETY: task `t < tasks <= capacity` (`tasks = ceil(chunks / ceil(chunks /
                // min(capacity, chunks)))`), and `capacity * per <= scratch.len()`, so the region
                // `t * per .. (t + 1) * per` is inside `scratch`; regions of distinct tasks are
                // disjoint and `scratch` is borrowed `&mut` for the call.
                let tmp = unsafe { span_mut(s_ptr, t * per, per) };
                for c in t * task_chunks..((t + 1) * task_chunks).min(chunks) {
                    let lo = c * CHUNK;
                    let n = CHUNK.min(x.len() - lo);
                    // SAFETY: `y` and `deriv` have `x.len()` elements (checked), `lo + n <= x.len()`,
                    // and chunk `c` belongs to exactly one task.
                    let yc = unsafe { span_mut(y_ptr, lo, n) };
                    let dc = d_ptr.map(|p| unsafe { span_mut(p, lo, n) });
                    chunk_forward(silu, &x[lo..lo + n], yc, dc, &mut tmp[..n]);
                }
            }
        },
    );
    Ok(())
}

fn chunk_forward<T: Real>(silu: bool, x: &[T], y: &mut [T], d: Option<&mut [T]>, tmp: &mut [T]) {
    epilogue(silu, x, tmp, y, d);
}

/// View an initialized `&mut [T]` as `&mut [MaybeUninit<T>]` for an `elem-simd-math` call.
///
/// The returned slice must only be written with initialized values; the `elem-simd-math`
/// kernels write every slot with a finished value and never de-initialize one.
fn as_slots<T>(y: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T`; the callers only store initialized `T`.
    unsafe { &mut *(core::ptr::from_mut::<[T]>(y) as *mut [MaybeUninit<T>]) }
}

/// The activation epilogue shared with the fused norm kernels.
///
/// Given the pre-activation `z` (produced by whatever prologue precedes the activation),
/// writes `f(z)` into `y` and, if requested, `f'(z)` into `d`. `tmp` (as long as `z`) stages
/// `sigmoid(z)` for the SiLU derivative and is not read otherwise. This is the only code that
/// rounds the activation; the standalone and the fused kernels both call it.
pub(crate) fn epilogue<T: Real>(
    silu: bool,
    z: &[T],
    tmp: &mut [T],
    y: &mut [T],
    d: Option<&mut [T]>,
) {
    let one = T::ONE;
    match (silu, d) {
        (false, None) => {
            let ok = T::sigmoid_into(z, as_slots(y));
            debug_assert!(ok, "chunk lengths are equal");
        }
        (false, Some(d)) => {
            let ok = T::sigmoid_into(z, as_slots(y));
            debug_assert!(ok, "chunk lengths are equal");
            for (g, &s) in d.iter_mut().zip(y.iter()) {
                *g = s * (one - s);
            }
        }
        (true, None) => {
            let ok = T::silu_into(z, as_slots(y));
            debug_assert!(ok, "chunk lengths are equal");
        }
        (true, Some(d)) => {
            // `elem-simd-math`'s `silu` is `x * sigmoid(x)` with the same `sigmoid`, so
            // `z * s` here is the `silu_into` value bit for bit.
            let ok = T::sigmoid_into(z, as_slots(tmp));
            debug_assert!(ok, "chunk and scratch lengths are equal");
            for (((o, g), &v), &s) in y.iter_mut().zip(d).zip(z).zip(tmp.iter()) {
                *o = v * s;
                *g = s * (one + v * (one - s));
            }
        }
    }
}

fn vjp<T: Real>(
    dy: &[T],
    deriv: &[T],
    dx: &mut [T],
    exec: Exec<'_>,
) -> Result<(), ActivationError> {
    check("deriv", dy.len(), deriv.len())?;
    check("dx", dy.len(), dx.len())?;
    let dx_ptr = SendPtr(dx.as_mut_ptr());
    for_unit_ranges(
        dy.len().div_ceil(CHUNK),
        dy.len(),
        KernelClass::Map,
        exec,
        usize::MAX,
        |c0, c1| {
            let lo = c0 * CHUNK;
            let hi = (c1 * CHUNK).min(dy.len());
            // SAFETY: `dx.len() == dy.len()` (checked) and `lo..hi <= dy.len()`; chunk ranges of
            // distinct tasks are disjoint.
            let out = unsafe { span_mut(dx_ptr, lo, hi - lo) };
            for ((o, &g), &d) in out.iter_mut().zip(&dy[lo..hi]).zip(&deriv[lo..hi]) {
                *o = g * d;
            }
        },
    );
    Ok(())
}

macro_rules! activation_entries {
    ($t:ty, $silu:ident, $sigmoid:ident, $silu_vjp:ident, $sigmoid_vjp:ident) => {
        /// SiLU forward for this element type: `y = x * sigmoid(x)`.
        ///
        /// When `deriv` is `Some`, it receives `silu'(x)` for the VJP. `scratch` must hold
        /// at least one chunk; [`scratch_len`] sizes it for the budget of `exec`.
        ///
        /// # Errors
        ///
        /// [`ActivationError`] for a length mismatch or too little scratch.
        pub fn $silu(
            x: &[$t],
            y: &mut [$t],
            deriv: Option<&mut [$t]>,
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), ActivationError> {
            forward(true, x, y, deriv, scratch, exec)
        }

        /// Sigmoid forward for this element type: `y = 1 / (1 + exp(-x))`.
        ///
        /// When `deriv` is `Some`, it receives `sigmoid'(x)` for the VJP. `scratch` must
        /// hold at least one chunk; [`scratch_len`] sizes it for the budget of `exec`.
        ///
        /// # Errors
        ///
        /// [`ActivationError`] for a length mismatch or too little scratch.
        pub fn $sigmoid(
            x: &[$t],
            y: &mut [$t],
            deriv: Option<&mut [$t]>,
            scratch: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), ActivationError> {
            forward(false, x, y, deriv, scratch, exec)
        }

        /// SiLU VJP: `dx = dy * deriv`, with `deriv` the cached `silu'(x)`.
        ///
        /// # Errors
        ///
        /// [`ActivationError`] for a length mismatch.
        pub fn $silu_vjp(
            dy: &[$t],
            deriv: &[$t],
            dx: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), ActivationError> {
            vjp(dy, deriv, dx, exec)
        }

        /// Sigmoid VJP: `dx = dy * deriv`, with `deriv` the cached `sigmoid'(x)`.
        ///
        /// # Errors
        ///
        /// [`ActivationError`] for a length mismatch.
        pub fn $sigmoid_vjp(
            dy: &[$t],
            deriv: &[$t],
            dx: &mut [$t],
            exec: Exec<'_>,
        ) -> Result<(), ActivationError> {
            vjp(dy, deriv, dx, exec)
        }
    };
}

activation_entries!(
    f32,
    silu_forward_f32,
    sigmoid_forward_f32,
    silu_vjp_f32,
    sigmoid_vjp_f32
);
activation_entries!(
    f64,
    silu_forward_f64,
    sigmoid_forward_f64,
    silu_vjp_f64,
    sigmoid_vjp_f64
);
