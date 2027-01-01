//! Tests of the row families: exact values on constructed inputs, special values, masks,
//! any axis (contiguous and tiled), long rows, thread-count invariance and errors.
//!
//! Exact assertions are used wherever the inputs make every rounding step exact or
//! reproducible (`exp(0) = 1`, `exp(-inf) = 0`, dyadic sums, the same `elem-simd-math` call
//! for `log`). Comparisons against the naive `f64` reference use a tolerance only for general
//! inputs, because `exp` / `log` are 1-ULP kernels and the reference sums in a different
//! order than the kernel's lane / chunk order.

use core::mem::MaybeUninit;

pub(super) use strided_basic::Exec;

use super::*;
use crate::{NormError, SoftmaxError};

mod norm;
mod softmax;

/// Test-side conversions.
pub(super) trait F: RowFloat + Copy + PartialEq + core::fmt::Debug {
    fn f(v: f64) -> Self;
    fn to(self) -> f64;
    fn bits(self) -> u64;
}
impl F for f32 {
    fn f(v: f64) -> Self {
        v as f32
    }
    fn to(self) -> f64 {
        f64::from(self)
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}
impl F for f64 {
    fn f(v: f64) -> Self {
        v
    }
    fn to(self) -> f64 {
        self
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// Assert two slices are bitwise identical via `to_bits()`.
pub(super) fn assert_bits_eq<T: F>(got: &[T], want: &[T], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            g.bits(),
            w.bits(),
            "{ctx}: elem {k} differs ({g:?} [0x{:x}] vs {w:?} [0x{:x}])",
            g.bits(),
            w.bits()
        );
    }
}

pub(super) fn conv<T: F>(v: &[f64]) -> Vec<T> {
    v.iter().map(|&x| T::f(x)).collect()
}

pub(super) fn uninit<T>(n: usize) -> Vec<MaybeUninit<T>> {
    (0..n).map(|_| MaybeUninit::uninit()).collect()
}

/// # Safety
/// Every slot must be initialized.
pub(super) unsafe fn assume<T: Copy>(v: &[MaybeUninit<T>]) -> Vec<T> {
    v.iter().map(|s| unsafe { s.assume_init() }).collect()
}

/// A deterministic pseudo-random sequence in `[-scale, scale)`.
pub(super) fn rand(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) * scale
        })
        .collect()
}

pub(super) fn shape(inner: usize, axis_len: usize, outer: usize) -> AxisShape {
    AxisShape {
        inner,
        axis_len,
        outer,
    }
}

/// Offset of `(i, j, o)`.
pub(super) fn idx(s: AxisShape, i: usize, j: usize, o: usize) -> usize {
    i + s.inner * (j + s.axis_len * o)
}

pub(super) fn close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() {
            assert!(g.is_nan(), "elem {k}: {g} vs NaN");
        } else if w.is_infinite() {
            assert_eq!(g, w, "elem {k}");
        } else {
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "elem {k}: {g} vs {w}"
            );
        }
    }
}

/// Run `f` serially and with a four-thread token.
pub(super) fn both_execs(mut f: impl FnMut(Exec<'_>, usize)) {
    f(Exec::serial(), 1);
    let pool = threadteam::Pool::builder().threads(4).build().unwrap();
    f(Exec::new(&pool, 4).unwrap(), 4);
}

/// A `threads`-worker pool with zero dispatch cost so small, fast regression tests always
/// exercise the multi-thread split-row path at the requested budget.
pub(super) fn zero_cost_pool(threads: usize) -> threadteam::Pool {
    use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};
    let zero = WidthCosts::flat(core::time::Duration::ZERO);
    let costs = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, zero)
        .with(DispatchKind::InPool, zero)
        .with(DispatchKind::Outside, zero);
    threadteam::Pool::builder()
        .threads(threads)
        .dispatch_costs(costs)
        .build()
        .unwrap()
}
