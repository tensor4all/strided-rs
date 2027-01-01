//! Reverse of a row divided by an externally supplied `1 + rho` (strided-rs#669, G2):
//! `bar_m = bar_z * inv` and `bar_rho = -dot(bar_m, z)` per row of a contiguous `[rows, width]`
//! slice (row `r` is `r * width .. (r + 1) * width`).
//!
//! This is not LayerNorm: `inv` comes from the caller, who also owns the density function, its
//! derivative and any singularity or nonfinite policy. The dot product has the fixed lane order
//! of `strided_basic::conj_dot`, so every route agrees bit for bit at every thread count. A zero
//! `inv` times an infinite `bar_z` stays `NaN`. A dot product of `+0` gives `bar_rho = -0`.

use strided_basic::execution::{KernelClass, SendPtr};
use strided_basic::{axpby, conj_dot, mul_into, Exec, Identity, StridedView, StridedViewMut};
use strided_nn::NormError;

#[path = "fan_out.rs"]
mod fan_out;
use fan_out::{for_unit_ranges, span_mut};

/// The element types of the existing row kernels.
pub trait Element:
    Copy
    + Send
    + Sync
    + core::ops::Add<Output = Self>
    + core::ops::Mul<Output = Self>
    + core::ops::Neg<Output = Self>
    + 'static
{
    const ZERO: Self;
    /// `dst = factor * src` (`strided_basic::axpby`, overwriting).
    fn scale_row(factor: Self, src: &[Self], dst: &mut [Self]);
    /// `strided_basic::conj_dot`.
    fn dot(x: &[Self], y: &[Self]) -> Self;
    /// The fused row at the lane count `conj_dot` uses for this type.
    fn fused_row(row: FusedRow<'_, Self>) -> Self;
}

macro_rules! element {
    ($t:ident, $lanes:literal) => {
        impl Element for $t {
            const ZERO: Self = 0.0;
            fn scale_row(factor: Self, src: &[Self], dst: &mut [Self]) {
                axpby(factor, src, 0.0, dst).expect("equal row lengths");
            }
            fn dot(x: &[Self], y: &[Self]) -> Self {
                conj_dot(x, y).expect("equal row lengths")
            }
            #[inline(always)]
            fn fused_row(row: FusedRow<'_, Self>) -> Self {
                row.run::<$lanes>()
            }
        }
    };
}
element!(f32, 16);
element!(f64, 8);

/// Validates every length before any write and returns the row count.
fn validate<T>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &[T],
    bar_rho: &[T],
) -> Result<usize, NormError> {
    if width == 0 {
        return Err(NormError::EmptyWidth);
    }
    if !z.len().is_multiple_of(width) {
        return Err(NormError::UnevenRows {
            len: z.len(),
            width,
        });
    }
    let rows = z.len() / width;
    for (name, expected, got) in [
        ("bar_z", z.len(), bar_z.len()),
        ("inv", rows, inv.len()),
        ("bar_m", z.len(), bar_m.len()),
        ("bar_rho", rows, bar_rho.len()),
    ] {
        if expected != got {
            return Err(NormError::LengthMismatch {
                name,
                expected,
                got,
            });
        }
    }
    Ok(rows)
}

/// Two passes over the whole array: a broadcast multiply, then one dot product per row.
pub fn compose<T: Element>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &mut [T],
    bar_rho: &mut [T],
    mut exec: Exec<'_>,
) -> Result<(), NormError> {
    let rows = validate(width, z, bar_z, inv, bar_m, bar_rho)?;
    if rows == 0 {
        return Ok(());
    }
    let dims = [width, rows];
    let strides = [1, width as isize];
    {
        let src = StridedView::<_, Identity>::new(bar_z, &dims, &strides, 0).expect("in bounds");
        let factor = StridedView::<_, Identity>::new(inv, &dims, &[0, 1], 0).expect("in bounds");
        let mut dst = StridedViewMut::new(bar_m, &dims, &strides, 0).expect("in bounds");
        mul_into(&mut dst, &src, &factor, exec.reborrow()).expect("equal shapes");
    }
    let bar_m = &*bar_m;
    let rho_ptr = SendPtr(bar_rho.as_mut_ptr());
    for_unit_ranges(rows, z.len(), KernelClass::Reduce, exec, usize::MAX, |r0, r1| {
        // SAFETY: `bar_rho` has `rows` elements and each row belongs to exactly one task.
        let out = unsafe { span_mut(rho_ptr, r0, r1 - r0) };
        for (r, o) in (r0..r1).zip(out) {
            let row = r * width..(r + 1) * width;
            *o = -T::dot(&bar_m[row.clone()], &z[row]);
        }
    });
    Ok(())
}

/// The same two calls per row, so the dot product reads the row the scale just wrote.
pub fn compose_by_row<T: Element>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &mut [T],
    bar_rho: &mut [T],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    by_row(width, z, bar_z, inv, bar_m, bar_rho, exec, |row| {
        T::scale_row(row.inv, row.bar_z, row.bar_m);
        -T::dot(row.bar_m, row.z)
    })
}

/// Private candidate: one loop writes the scaled row and accumulates the dot product.
///
/// `DISPATCH` runs that loop under the host's SIMD level, as `axpby` and `conj_dot` do above
/// their length threshold; `false` keeps the build's baseline.
pub fn fused<T: Element, const DISPATCH: bool>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &mut [T],
    bar_rho: &mut [T],
    exec: Exec<'_>,
) -> Result<(), NormError> {
    by_row(width, z, bar_z, inv, bar_m, bar_rho, exec, |row| {
        if DISPATCH {
            pulp::Arch::new().dispatch(row)
        } else {
            T::fused_row(row)
        }
    })
}

/// One row of the reverse pass.
pub struct FusedRow<'a, T> {
    inv: T,
    z: &'a [T],
    bar_z: &'a [T],
    bar_m: &'a mut [T],
}

impl<T: Element> FusedRow<'_, T> {
    #[inline(always)]
    fn run<const K: usize>(self) -> T {
        let inv = self.inv;
        let mut acc = [T::ZERO; K];
        let (z, z_tail) = self.z.as_chunks::<K>();
        let (g, g_tail) = self.bar_z.as_chunks::<K>();
        let (m, m_tail) = self.bar_m.as_chunks_mut::<K>();
        for ((m, g), z) in m.iter_mut().zip(g).zip(z) {
            for j in 0..K {
                m[j] = inv * g[j];
                acc[j] = acc[j] + m[j] * z[j];
            }
        }
        for (((m, &g), &z), a) in m_tail.iter_mut().zip(g_tail).zip(z_tail).zip(&mut acc) {
            *m = inv * g;
            *a = *a + *m * z;
        }
        let mut sum = acc[0];
        for &a in &acc[1..] {
            sum = sum + a;
        }
        -sum
    }
}

impl<T: Element> pulp::WithSimd for FusedRow<'_, T> {
    type Output = T;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> T {
        T::fused_row(self)
    }
}

/// The driver of the per-row routes: one task owns a row and its partial sums.
#[allow(clippy::too_many_arguments)]
fn by_row<T: Element>(
    width: usize,
    z: &[T],
    bar_z: &[T],
    inv: &[T],
    bar_m: &mut [T],
    bar_rho: &mut [T],
    exec: Exec<'_>,
    row_fn: fn(FusedRow<'_, T>) -> T,
) -> Result<(), NormError> {
    let rows = validate(width, z, bar_z, inv, bar_m, bar_rho)?;
    let m_ptr = SendPtr(bar_m.as_mut_ptr());
    let rho_ptr = SendPtr(bar_rho.as_mut_ptr());
    for_unit_ranges(rows, z.len(), KernelClass::Map, exec, usize::MAX, |r0, r1| {
        // SAFETY: `bar_rho` has `rows` elements (validated) and each row belongs to one task.
        let out = unsafe { span_mut(rho_ptr, r0, r1 - r0) };
        for (r, o) in (r0..r1).zip(out) {
            let row = r * width..(r + 1) * width;
            *o = row_fn(FusedRow {
                inv: inv[r],
                z: &z[row.clone()],
                bar_z: &bar_z[row.clone()],
                // SAFETY: `bar_m` has `rows * width` elements (validated) and row `r` belongs to
                // exactly one task.
                bar_m: unsafe { span_mut(m_ptr, row.start, width) },
            });
        }
    });
    Ok(())
}
