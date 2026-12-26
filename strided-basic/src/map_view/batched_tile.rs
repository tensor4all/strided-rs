//! Dense batches of tiny square blocks, `[n, n, batch]` (strided-rs#590).
//!
//! Every operand stores one block in `n * n` adjacent elements, blocks one
//! after another, either column-major (strides `[1, n, n²]`) or transposed
//! (`[n, 1, n²]`). With `n` known at compile time the block loop unrolls and
//! the batch is walked in memory order, which the offset-table tile walk and
//! the block walk cannot do: they call an inner loop with runtime strides.
//!
//! The kernels are pointwise: every destination element is computed from its
//! own inputs and written once, so the traversal order does not change the
//! result.
//!
//! The loops run without runtime SIMD dispatch. Narrow-element loops (at most
//! 8 bytes) end each element with a compiler fence, which leaves LLVM's SLP
//! vectorization in place where it helps (`f64`). Under rustc 1.100 with
//! `-C target-cpu=znver5`, the SLP vectorizer also regroups the 16-byte
//! (`Complex<f64>`) transposed zip into masked AVX-512 gathers, which runs
//! several times slower than the scalar loop; the zip kernels pass each wide
//! destination slot through an opaque borrow instead, which prevents that
//! regrouping without adding an instruction. Map and copy blocks keep the
//! compiler fence.

use crate::threading::SendPtr;
use crate::Exec;
use std::num::NonZeroUsize;
use std::sync::atomic::{compiler_fence, Ordering};
use strided_view::ElementOp;

/// Shortest batch that takes these kernels. Shorter shapes (`[8, 8, 8]` and
/// the like) are ordinary permutations and keep the planned walk.
const MIN_BATCH: usize = 16;

/// A matched operation: the block extent, the batch length and, per source,
/// whether it is transposed against the destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BatchedTile<const SOURCES: usize> {
    n: usize,
    batch: usize,
    transposed: [bool; SOURCES],
}

impl<const SOURCES: usize> BatchedTile<SOURCES> {
    /// `Some` when `dims` is `[n, n, batch]` with `n` in `{2, 3, 4, 8}`, the
    /// destination is dense column-major, every source is dense column-major
    /// or dense with its two block axes swapped, and at least one is swapped
    /// (otherwise the operands are contiguous, which has its own path).
    pub(super) fn of(dims: &[usize], dst: &[isize], sources: [&[isize]; SOURCES]) -> Option<Self> {
        let &[n, m, batch] = dims else {
            return None;
        };
        if n != m || !matches!(n, 2 | 3 | 4 | 8) || batch < MIN_BATCH {
            return None;
        }
        let straight = [1, n as isize, (n * n) as isize];
        let swapped = [n as isize, 1, (n * n) as isize];
        if dst != straight {
            return None;
        }
        let mut transposed = [false; SOURCES];
        for (flag, strides) in transposed.iter_mut().zip(sources) {
            if strides == swapped {
                *flag = true;
            } else if strides != straight {
                return None;
            }
        }
        if !transposed.contains(&true) {
            return None;
        }
        Some(Self {
            n,
            batch,
            transposed,
        })
    }
}

impl BatchedTile<1> {
    /// `dst[i, j, k] = f(Op(src[j, i, k]))`, the batch split across the
    /// budget of `exec`.
    ///
    /// # Safety
    /// `dst` and `src` must each address the `n * n * batch` elements starting
    /// at the pointer, the layouts must be the ones given to
    /// [`BatchedTile::of`], and `dst` must not overlap `src`.
    pub(super) unsafe fn map<D: Copy, A: Copy, Op: ElementOp<A>>(
        self,
        dst: *mut D,
        src: *const A,
        f: impl Fn(A) -> D + Sync,
        exec: Exec<'_>,
    ) {
        let (dst, src) = (SendPtr(dst), SendPtr(src.cast_mut()));
        exec.for_ranges(self.batch, NonZeroUsize::MIN, |range| {
            let first = range.start * self.n * self.n;
            let part = Self {
                batch: range.len(),
                ..self
            };
            // SAFETY: the ranges partition the batch, so each call addresses
            // its own blocks of the caller's operands.
            unsafe {
                part.map_serial::<D, A, Op>(dst.as_ptr().add(first), src.as_const().add(first), &f)
            };
        });
    }

    unsafe fn map_serial<D: Copy, A: Copy, Op: ElementOp<A>>(
        self,
        dst: *mut D,
        src: *const A,
        f: &impl Fn(A) -> D,
    ) {
        // SAFETY: forwarded from the caller; `N` is the matched extent.
        unsafe {
            match self.n {
                2 => self.map_n::<D, A, Op, 2>(dst, src, f),
                3 => self.map_n::<D, A, Op, 3>(dst, src, f),
                4 => self.map_n::<D, A, Op, 4>(dst, src, f),
                _ => self.map_n::<D, A, Op, 8>(dst, src, f),
            }
        }
    }

    unsafe fn map_n<D: Copy, A: Copy, Op: ElementOp<A>, const N: usize>(
        self,
        dst: *mut D,
        src: *const A,
        f: &impl Fn(A) -> D,
    ) {
        // SAFETY: `batch` blocks of `N * N` elements are the `n * n * batch`
        // elements the caller vouches for, and `dst` is not aliased.
        let (dst, src) = unsafe {
            (
                std::slice::from_raw_parts_mut(dst.cast::<[[D; N]; N]>(), self.batch),
                std::slice::from_raw_parts(src.cast::<[[A; N]; N]>(), self.batch),
            )
        };
        // `of` matched, so the only source is the transposed one.
        map_blocks::<D, A, Op, N>(dst, src, f);
    }
}

impl BatchedTile<2> {
    /// `dst[i, j, k] = f(OpA(a[..]), OpB(b[..]))`.
    ///
    /// # Safety
    /// As [`BatchedTile::<1>::map`], for both sources.
    pub(super) unsafe fn zip_map2<
        D: Copy,
        A: Copy,
        B: Copy,
        OpA: ElementOp<A>,
        OpB: ElementOp<B>,
    >(
        self,
        dst: *mut D,
        a: *const A,
        b: *const B,
        f: impl Fn(A, B) -> D + Sync,
        exec: Exec<'_>,
    ) {
        let (dst, a, b) = (SendPtr(dst), SendPtr(a.cast_mut()), SendPtr(b.cast_mut()));
        exec.for_ranges(self.batch, NonZeroUsize::MIN, |range| {
            let first = range.start * self.n * self.n;
            let part = Self {
                batch: range.len(),
                ..self
            };
            // SAFETY: as in `map`.
            unsafe {
                part.zip_serial::<D, A, B, OpA, OpB>(
                    dst.as_ptr().add(first),
                    a.as_const().add(first),
                    b.as_const().add(first),
                    &f,
                )
            };
        });
    }

    unsafe fn zip_serial<D: Copy, A: Copy, B: Copy, OpA: ElementOp<A>, OpB: ElementOp<B>>(
        self,
        dst: *mut D,
        a: *const A,
        b: *const B,
        f: &impl Fn(A, B) -> D,
    ) {
        // SAFETY: forwarded from the caller; `N` is the matched extent.
        unsafe {
            match self.n {
                2 => self.zip_n::<D, A, B, OpA, OpB, 2>(dst, a, b, f),
                3 => self.zip_n::<D, A, B, OpA, OpB, 3>(dst, a, b, f),
                4 => self.zip_n::<D, A, B, OpA, OpB, 4>(dst, a, b, f),
                _ => self.zip_n::<D, A, B, OpA, OpB, 8>(dst, a, b, f),
            }
        }
    }

    unsafe fn zip_n<
        D: Copy,
        A: Copy,
        B: Copy,
        OpA: ElementOp<A>,
        OpB: ElementOp<B>,
        const N: usize,
    >(
        self,
        dst: *mut D,
        a: *const A,
        b: *const B,
        f: &impl Fn(A, B) -> D,
    ) {
        // SAFETY: as in `map_n`.
        let (dst, a, b) = unsafe {
            (
                std::slice::from_raw_parts_mut(dst.cast::<[[D; N]; N]>(), self.batch),
                std::slice::from_raw_parts(a.cast::<[[A; N]; N]>(), self.batch),
                std::slice::from_raw_parts(b.cast::<[[B; N]; N]>(), self.batch),
            )
        };
        let wide = core::mem::size_of::<D>() > 8
            || core::mem::size_of::<A>() > 8
            || core::mem::size_of::<B>() > 8;
        match self.transposed {
            [false, true] => {
                zip_blocks_by_width::<D, A, B, OpA, OpB, N, false, true>(dst, a, b, f, wide)
            }
            [true, false] => {
                zip_blocks_by_width::<D, A, B, OpA, OpB, N, true, false>(dst, a, b, f, wide)
            }
            // `of` never matches two straight sources.
            _ => zip_blocks_by_width::<D, A, B, OpA, OpB, N, true, true>(dst, a, b, f, wide),
        }
    }
}

/// Inhibits LLVM's loop vectorization of the element loops (see the module
/// docs; narrow-element SLP regrouping remains). It emits no instruction.
#[inline(always)]
fn end_of_element() {
    compiler_fence(Ordering::SeqCst);
}

/// Stops LLVM from SLP-vectorizing a wide element of the zip loops (see the
/// module docs). It emits no instruction.
///
/// For narrow elements (at most 8 bytes) the compiler fence leaves the SLP
/// vectorization in place, which is faster for `f64`. For wider elements
/// (`Complex<f64>`, 16 bytes) rustc 1.100's SLP vectorizer under AVX-512
/// regroups the transposed loads into masked gathers and loses to the scalar
/// loop; the opaque borrow of the destination slot prevents that regrouping
/// without adding an instruction.
#[inline(always)]
fn end_of_wide_element<T>(slot: &mut T) {
    let _ = core::hint::black_box(slot);
}

// Out of line so that the slices keep their no-alias guarantee at a function
// boundary and the caller's other loops keep their code shape.
#[inline(never)]
fn map_blocks<D: Copy, A: Copy, Op: ElementOp<A>, const N: usize>(
    dst: &mut [[[D; N]; N]],
    src: &[[[A; N]; N]],
    f: &impl Fn(A) -> D,
) {
    for (d, s) in dst.iter_mut().zip(src) {
        for j in 0..N {
            for i in 0..N {
                d[j][i] = f(Op::apply(s[i][j]));
                end_of_element();
            }
        }
    }
}

#[inline(always)]
fn zip_blocks_by_width<
    D: Copy,
    A: Copy,
    B: Copy,
    OpA: ElementOp<A>,
    OpB: ElementOp<B>,
    const N: usize,
    const TA: bool,
    const TB: bool,
>(
    dst: &mut [[[D; N]; N]],
    a: &[[[A; N]; N]],
    b: &[[[B; N]; N]],
    f: &impl Fn(A, B) -> D,
    wide: bool,
) {
    if wide {
        zip_blocks::<D, A, B, OpA, OpB, N, TA, TB, true>(dst, a, b, f);
    } else {
        zip_blocks::<D, A, B, OpA, OpB, N, TA, TB, false>(dst, a, b, f);
    }
}

#[inline(never)]
fn zip_blocks<
    D: Copy,
    A: Copy,
    B: Copy,
    OpA: ElementOp<A>,
    OpB: ElementOp<B>,
    const N: usize,
    const TA: bool,
    const TB: bool,
    const WIDE: bool,
>(
    dst: &mut [[[D; N]; N]],
    a: &[[[A; N]; N]],
    b: &[[[B; N]; N]],
    f: &impl Fn(A, B) -> D,
) {
    for ((d, a), b) in dst.iter_mut().zip(a).zip(b) {
        for j in 0..N {
            for i in 0..N {
                let x = if TA { a[i][j] } else { a[j][i] };
                let y = if TB { b[i][j] } else { b[j][i] };
                d[j][i] = f(OpA::apply(x), OpB::apply(y));
                if WIDE {
                    end_of_wide_element(&mut d[j][i]);
                } else {
                    end_of_element();
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "batched_tile/tests.rs"]
mod tests;
