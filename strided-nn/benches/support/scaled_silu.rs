//! `y = scale * silu(u)` and `dy = scale * silu'(u) * du`: compositions of existing calls and a
//! private fused candidate (strided-rs#669, G1).
//!
//! Every route evaluates `y = (u * s) * scale` and `dy = (s * (1 + u * (1 - s))) * (scale * du)`
//! with `s = sigmoid(u)`, in that order, so all routes agree bit for bit and keep the special
//! values of `strided_nn::activation`: no zero multiplier is turned into a finite zero, so
//! `scale = 0` or `du = 0` at an infinite `u` stays `NaN`.
//!
//! No route needs a separate derivative vector: the composition writes `silu'(u)` into `dy` and
//! multiplies it in place. The candidate can only save the second pass over `y` and `dy`.

use core::mem::MaybeUninit;

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::{
    map_update_into, zip_update2_into, Exec, Identity, StridedView, StridedViewMut,
};
use strided_nn::activation::{scratch_len, silu_forward_f32, silu_forward_f64};
use strided_nn::ActivationError;

#[path = "fan_out.rs"]
mod fan_out;
use fan_out::{for_unit_ranges, span_mut};

/// The element types of the existing activation entries.
pub trait Element:
    Copy
    + Send
    + Sync
    + core::ops::Add<Output = Self>
    + core::ops::Sub<Output = Self>
    + core::ops::Mul<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    fn silu_forward(
        x: &[Self],
        y: &mut [Self],
        deriv: Option<&mut [Self]>,
        scratch: &mut [Self],
        exec: Exec<'_>,
    ) -> Result<(), ActivationError>;
    fn sigmoid(x: &[Self], out: &mut [MaybeUninit<Self>]);
}

macro_rules! element {
    ($t:ident, $silu:ident) => {
        impl Element for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            fn silu_forward(
                x: &[Self],
                y: &mut [Self],
                deriv: Option<&mut [Self]>,
                scratch: &mut [Self],
                exec: Exec<'_>,
            ) -> Result<(), ActivationError> {
                $silu(x, y, deriv, scratch, exec)
            }
            fn sigmoid(x: &[Self], out: &mut [MaybeUninit<Self>]) {
                elem_simd_math::$t::sigmoid(x, out).expect("equal chunk lengths");
            }
        }
    };
}
element!(f32, silu_forward_f32);
element!(f64, silu_forward_f64);

/// Elements per activation chunk: the partition `scratch_len` describes.
fn chunk_len() -> usize {
    scratch_len(usize::MAX, 1)
}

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

/// Validates every length and the scratch, before any write. `Ok(0)` means nothing to do,
/// otherwise the number of scratch regions, one per task.
fn validate<T>(
    u: &[T],
    du: &[T],
    y: &[T],
    dy: &[T],
    scratch: &[T],
) -> Result<usize, ActivationError> {
    check("du", u.len(), du.len())?;
    check("y", u.len(), y.len())?;
    check("dy", u.len(), dy.len())?;
    if u.is_empty() {
        return Ok(0);
    }
    let per = chunk_len().min(u.len());
    match scratch.len() / per {
        0 => Err(ActivationError::ScratchTooSmall {
            need: per,
            got: scratch.len(),
        }),
        capacity => Ok(capacity),
    }
}

fn scale_in_place<T: Element>(y: &mut [T], scale: T, exec: Exec<'_>) {
    let n = y.len();
    let mut y = StridedViewMut::new(y, &[n], &[1], 0).expect("contiguous view");
    map_update_into::<_, Identity>(&mut y, |v| v * scale, exec).expect("contiguous view");
}

fn apply_tangent<T: Element>(d: &mut [T], du: &[T], scale: T, exec: Exec<'_>) {
    let n = d.len();
    let mut d = StridedViewMut::new(d, &[n], &[1], 0).expect("contiguous view");
    let du = StridedView::<_, Identity>::new(du, &[n], &[1], 0).expect("contiguous view");
    zip_update2_into::<_, _, Identity, Identity>(&mut d, &du, |d, t| d * (scale * t), exec)
        .expect("equal lengths");
}

/// Values only: the existing value-only forward and a scale pass. No tangent work.
pub fn value_only<T: Element>(
    scale: T,
    u: &[T],
    y: &mut [T],
    scratch: &mut [T],
    mut exec: Exec<'_>,
) -> Result<(), ActivationError> {
    T::silu_forward(u, y, None, scratch, exec.reborrow())?;
    scale_in_place(y, scale, exec);
    Ok(())
}

/// Composition over the whole arrays: forward with derivative, then two update passes.
pub fn compose<T: Element>(
    scale: T,
    u: &[T],
    du: &[T],
    y: &mut [T],
    dy: &mut [T],
    scratch: &mut [T],
    mut exec: Exec<'_>,
) -> Result<(), ActivationError> {
    if validate(u, du, y, dy, scratch)? == 0 {
        return Ok(());
    }
    T::silu_forward(u, y, Some(dy), scratch, exec.reborrow())?;
    scale_in_place(y, scale, exec.reborrow());
    apply_tangent(dy, du, scale, exec);
    Ok(())
}

/// One chunk of a per-chunk route: `(scale, u, du, y, dy, tmp)`.
type ChunkFn<T> = fn(T, &[T], &[T], &mut [T], &mut [T], &mut [T]);

/// The same composition run chunk by chunk, so the update passes read L1-resident data.
pub fn compose_chunked<T: Element>(
    scale: T,
    u: &[T],
    du: &[T],
    y: &mut [T],
    dy: &mut [T],
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), ActivationError> {
    by_chunk(scale, u, du, y, dy, scratch, exec, |scale, u, du, y, dy, tmp| {
        T::silu_forward(u, y, Some(dy), tmp, Exec::serial()).expect("equal chunk lengths");
        scale_in_place(y, scale, Exec::serial());
        apply_tangent(dy, du, scale, Exec::serial());
    })
}

/// Private candidate: one epilogue loop applies `scale` and `du` next to the derivative.
///
/// `DISPATCH = false` compiles that loop at the build's baseline like the library epilogue,
/// which isolates the effect of fusing. `DISPATCH = true` runs it under the host's SIMD level.
pub fn fused<T: Element, const DISPATCH: bool>(
    scale: T,
    u: &[T],
    du: &[T],
    y: &mut [T],
    dy: &mut [T],
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), ActivationError> {
    by_chunk(scale, u, du, y, dy, scratch, exec, |scale, u, du, y, dy, tmp| {
        // SAFETY: `MaybeUninit<T>` has the layout of `T`, and `sigmoid` only stores initialized
        // values.
        T::sigmoid(u, unsafe {
            &mut *(core::ptr::from_mut::<[T]>(tmp) as *mut [MaybeUninit<T>])
        });
        let body = Epilogue {
            scale,
            u,
            du,
            s: tmp,
            y,
            dy,
        };
        if DISPATCH {
            pulp::Arch::new().dispatch(body);
        } else {
            body.run();
        }
    })
}

struct Epilogue<'a, T> {
    scale: T,
    u: &'a [T],
    du: &'a [T],
    s: &'a [T],
    y: &'a mut [T],
    dy: &'a mut [T],
}

impl<T: Element> Epilogue<'_, T> {
    #[inline(always)]
    fn run(self) {
        let scale = self.scale;
        for ((((o, g), &v), &t), &s) in self
            .y
            .iter_mut()
            .zip(self.dy)
            .zip(self.u)
            .zip(self.du)
            .zip(self.s)
        {
            *o = v * s * scale;
            *g = s * (T::ONE + v * (T::ONE - s)) * (scale * t);
        }
    }
}

impl<T: Element> pulp::WithSimd for Epilogue<'_, T> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        self.run();
    }
}

/// The driver of the per-chunk routes: the activation's chunk partition, one scratch region per
/// task, disjoint equal-length output chunks.
#[allow(clippy::too_many_arguments)]
fn by_chunk<T: Element>(
    scale: T,
    u: &[T],
    du: &[T],
    y: &mut [T],
    dy: &mut [T],
    scratch: &mut [T],
    exec: Exec<'_>,
    chunk_fn: ChunkFn<T>,
) -> Result<(), ActivationError> {
    let capacity = validate(u, du, y, dy, scratch)?;
    if capacity == 0 {
        return Ok(());
    }
    let len = u.len();
    let chunk = chunk_len();
    let per = chunk.min(len);
    let chunks = len.div_ceil(chunk);
    let task_chunks = chunks.div_ceil(capacity.min(chunks));
    let y_ptr = SendPtr(y.as_mut_ptr());
    let dy_ptr = SendPtr(dy.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    for_unit_ranges(
        chunks.div_ceil(task_chunks),
        len,
        KernelClass::Transcendental,
        exec,
        capacity,
        |t0, t1| {
            for t in t0..t1 {
                // SAFETY: `t < ceil(chunks / task_chunks) <= capacity` and `capacity * per <=
                // scratch.len()`; regions of distinct `t` are disjoint.
                let tmp = unsafe { span_mut(s_ptr, t * per, per) };
                for c in t * task_chunks..((t + 1) * task_chunks).min(chunks) {
                    let lo = c * chunk;
                    let n = chunk.min(len - lo);
                    // SAFETY: both outputs have `len` elements (validated), `lo + n <= len`, and
                    // chunk `c` belongs to exactly one task.
                    let (yc, dyc) = unsafe { (span_mut(y_ptr, lo, n), span_mut(dy_ptr, lo, n)) };
                    chunk_fn(scale, &u[lo..lo + n], &du[lo..lo + n], yc, dyc, &mut tmp[..n]);
                }
            }
        },
    );
    Ok(())
}
