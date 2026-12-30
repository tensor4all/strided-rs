//! Structure-of-arrays `(re, im)` chunked vectorized replay for `Complex32`
//! and `Complex64` fused plans (tensor4all/strided-rs#528).
//!
//! Interleaved complex storage (`[re0, im0, re1, im1, ...]`) forces shuffles on
//! every complex multiply and prevents clean vectorization across chained ops.
//! This module deinterleaves each contiguous input chunk into separate `re` and
//! `im` register planes in L1, replays every instruction over those real planes
//! using the exact scalar formulas (no FMA contraction or reassociation), and
//! interleaves the output planes back to the destination buffers.
//!
//! `Divide` keeps `strided_basic::robust_complex_divide_*` and `Expm1`/`Log1p`
//! use `strided_basic::complex_expm1_*`/`complex_log1p_*`; transcendental ops
//! call the exact `FusedScalar` methods in per-op monomorphized loops so every
//! operation stays bitwise identical to the per-element interpreter.

use core::mem::MaybeUninit;
use num_complex::{Complex, Complex32, Complex64};

use crate::fused::{eval_binary, eval_unary, FusedOp, FusedPlan, FusedScalar};

/// Elements one complex register chunk holds.
///
/// At 512 elements, one `Complex64` `(re, im)` register pair occupies 8 KiB —
/// matching the 8 KiB per-register footprint of `f64` at `FUSED_CHUNK_ELEMS =
/// 1024` — so a 3-operand binary instruction's live planes (24 KiB) fit in a
/// 32 KiB L1d cache.
pub(super) const COMPLEX_CHUNK_ELEMS: usize = 512;

/// Element stride between adjacent `re` and `im` planes in the complex register
/// file.
///
/// Adding 16 elements (128 B for `f64`, 64 B for `f32`) keeps every plane
/// 64-byte aligned relative to the buffer base while shifting consecutive
/// planes across L1d cache sets, avoiding 4 KiB set-conflict / store-forwarding
/// aliasing on `Complex64` (`512 * 8 = 4096` B).
pub(super) const COMPLEX_CHUNK_STRIDE: usize = COMPLEX_CHUNK_ELEMS + 16;

/// Real component type (`f32` or `f64`) of a complex chunk scalar.
pub(super) trait ComplexReal: Copy + Send + Sync + 'static {
    const ZERO: Self;

    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn neg(self) -> Self;
    fn hypot(self, rhs: Self) -> Self;
    fn ge(self, rhs: Self) -> bool;
    fn le(self, rhs: Self) -> bool;
    fn robust_divide(a: Complex<Self>, b: Complex<Self>) -> Complex<Self>;
    fn eval_unary_complex(op: FusedOp, x: Complex<Self>) -> Complex<Self>;
    fn eval_binary_complex(op: FusedOp, a: Complex<Self>, b: Complex<Self>) -> Complex<Self>;
}

impl ComplexReal for f32 {
    const ZERO: Self = 0.0;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }

    #[inline(always)]
    fn hypot(self, rhs: Self) -> Self {
        f32::hypot(self, rhs)
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }

    #[inline(always)]
    fn robust_divide(a: Complex32, b: Complex32) -> Complex32 {
        strided_basic::robust_complex_divide_f32(a, b)
    }

    #[inline(always)]
    fn eval_unary_complex(op: FusedOp, x: Complex32) -> Complex32 {
        eval_unary(op, x)
    }

    #[inline(always)]
    fn eval_binary_complex(op: FusedOp, a: Complex32, b: Complex32) -> Complex32 {
        eval_binary(op, a, b)
    }
}

impl ComplexReal for f64 {
    const ZERO: Self = 0.0;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }

    #[inline(always)]
    fn hypot(self, rhs: Self) -> Self {
        f64::hypot(self, rhs)
    }

    #[inline(always)]
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }

    #[inline(always)]
    fn robust_divide(a: Complex64, b: Complex64) -> Complex64 {
        strided_basic::robust_complex_divide_f64(a, b)
    }

    #[inline(always)]
    fn eval_unary_complex(op: FusedOp, x: Complex64) -> Complex64 {
        eval_unary(op, x)
    }

    #[inline(always)]
    fn eval_binary_complex(op: FusedOp, a: Complex64, b: Complex64) -> Complex64 {
        eval_binary(op, a, b)
    }
}

/// Replay one eligible complex block into initialized destinations.
///
/// # Safety
/// Same contract as [`super::replay_chunked`], with `regs` holding
/// `2 * (plan.input_count + plan.ops.len()) * COMPLEX_CHUNK_STRIDE` real
/// elements that do not overlap any input or destination buffer.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn replay_complex_chunked<R: ComplexReal>(
    dst_ptrs: &[*mut Complex<R>],
    input_ptrs: &[*const Complex<R>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    // One runtime target-feature dispatch per block, outside the chunk and
    // element loops (tensor4all/strided-rs#340).
    #[cfg(feature = "simd")]
    pulp::Arch::new().dispatch(ReplayComplexBlock {
        dst_ptrs,
        input_ptrs,
        plan,
        offsets,
        len,
        strides,
        regs,
    });
    #[cfg(not(feature = "simd"))]
    // SAFETY: `replay_complex_block` has this function's contract, passed on
    // unchanged.
    unsafe {
        replay_complex_block(dst_ptrs, input_ptrs, plan, offsets, len, strides, regs);
    }
}

/// Replay one eligible complex block into uninitialized destinations.
///
/// # Safety
/// Same contract as [`super::replay_chunked_uninit`], with `regs` holding
/// `2 * (plan.input_count + plan.ops.len()) * COMPLEX_CHUNK_STRIDE` real
/// elements that do not overlap any input or destination buffer.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn replay_complex_chunked_uninit<R: ComplexReal>(
    dst_ptrs: &[*mut MaybeUninit<Complex<R>>],
    input_ptrs: &[*const Complex<R>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    #[cfg(feature = "simd")]
    pulp::Arch::new().dispatch(ReplayComplexBlockUninit {
        dst_ptrs,
        input_ptrs,
        plan,
        offsets,
        len,
        strides,
        regs,
    });
    #[cfg(not(feature = "simd"))]
    // SAFETY: `replay_complex_block_uninit` has this function's contract,
    // passed on unchanged.
    unsafe {
        replay_complex_block_uninit(dst_ptrs, input_ptrs, plan, offsets, len, strides, regs);
    }
}

/// Arguments of one complex block replay, dispatched through pulp.
#[cfg(feature = "simd")]
struct ReplayComplexBlock<'a, R> {
    dst_ptrs: &'a [*mut Complex<R>],
    input_ptrs: &'a [*const Complex<R>],
    plan: &'a FusedPlan,
    offsets: &'a [isize],
    len: usize,
    strides: &'a [isize],
    regs: &'a mut [R],
}

#[cfg(feature = "simd")]
impl<R: ComplexReal> pulp::WithSimd for ReplayComplexBlock<'_, R>
where
    Complex<R>: FusedScalar,
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        // SAFETY: `ReplayComplexBlock` is private to this module and built only
        // in `replay_complex_chunked` from arguments meeting its contract.
        unsafe {
            replay_complex_block(
                self.dst_ptrs,
                self.input_ptrs,
                self.plan,
                self.offsets,
                self.len,
                self.strides,
                self.regs,
            );
        }
    }
}

/// Uninitialized-destination sibling of [`ReplayComplexBlock`].
#[cfg(feature = "simd")]
struct ReplayComplexBlockUninit<'a, R> {
    dst_ptrs: &'a [*mut MaybeUninit<Complex<R>>],
    input_ptrs: &'a [*const Complex<R>],
    plan: &'a FusedPlan,
    offsets: &'a [isize],
    len: usize,
    strides: &'a [isize],
    regs: &'a mut [R],
}

#[cfg(feature = "simd")]
impl<R: ComplexReal> pulp::WithSimd for ReplayComplexBlockUninit<'_, R>
where
    Complex<R>: FusedScalar,
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        // SAFETY: `ReplayComplexBlockUninit` is private to this module and
        // built only in `replay_complex_chunked_uninit` from arguments meeting
        // its contract.
        unsafe {
            replay_complex_block_uninit(
                self.dst_ptrs,
                self.input_ptrs,
                self.plan,
                self.offsets,
                self.len,
                self.strides,
                self.regs,
            );
        }
    }
}

/// Body of [`replay_complex_chunked`], inlined into its pulp dispatch.
///
/// # Safety
/// As for [`replay_complex_chunked`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn replay_complex_block<R: ComplexReal>(
    dst_ptrs: &[*mut Complex<R>],
    input_ptrs: &[*const Complex<R>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    let output_count = dst_ptrs.len();
    // SAFETY: every stride-0 input addresses one readable element at its block
    // offset, outside `regs`.
    unsafe { fill_complex_broadcast_inputs(input_ptrs, offsets, output_count, strides, regs) };
    let mut done = 0;
    while done < len {
        let chunk = (len - done).min(COMPLEX_CHUNK_ELEMS);
        // SAFETY: `done + chunk <= len`, so every stride-1 input addresses
        // `offsets + done .. + chunk` readable elements, outside `regs`.
        unsafe {
            load_complex_input_chunks(
                input_ptrs,
                offsets,
                output_count,
                strides,
                done,
                chunk,
                regs,
            );
        }
        run_complex_chunks(plan, chunk, regs);
        // SAFETY: `done + chunk <= len`, so every output addresses
        // `offsets + done .. + chunk` exclusively writable elements.
        unsafe { store_complex_output_chunks(dst_ptrs, plan, offsets, done, chunk, regs) };
        done += chunk;
    }
}

/// Body of [`replay_complex_chunked_uninit`], inlined into its pulp dispatch.
///
/// # Safety
/// As for [`replay_complex_chunked_uninit`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn replay_complex_block_uninit<R: ComplexReal>(
    dst_ptrs: &[*mut MaybeUninit<Complex<R>>],
    input_ptrs: &[*const Complex<R>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    let output_count = dst_ptrs.len();
    // SAFETY: every stride-0 input addresses one readable element at its block
    // offset, outside `regs`.
    unsafe { fill_complex_broadcast_inputs(input_ptrs, offsets, output_count, strides, regs) };
    let mut done = 0;
    while done < len {
        let chunk = (len - done).min(COMPLEX_CHUNK_ELEMS);
        // SAFETY: `done + chunk <= len`, so every stride-1 input addresses
        // `offsets + done .. + chunk` readable elements, outside `regs`.
        unsafe {
            load_complex_input_chunks(
                input_ptrs,
                offsets,
                output_count,
                strides,
                done,
                chunk,
                regs,
            );
        }
        run_complex_chunks(plan, chunk, regs);
        // SAFETY: `done + chunk <= len`, so every output addresses
        // `offsets + done .. + chunk` exclusively writable `MaybeUninit`
        // elements.
        unsafe { store_complex_output_chunks_uninit(dst_ptrs, plan, offsets, done, chunk, regs) };
        done += chunk;
    }
}

/// Fill the `(re, im)` planes of every stride-0 input once per block.
///
/// # Safety
/// Every stride-0 input must address a readable `Complex<R>` at its block
/// offset, outside `regs`.
#[inline(always)]
unsafe fn fill_complex_broadcast_inputs<R: ComplexReal>(
    input_ptrs: &[*const Complex<R>],
    offsets: &[isize],
    first_operand: usize,
    strides: &[isize],
    regs: &mut [R],
) {
    for (index, &ptr) in input_ptrs.iter().enumerate() {
        if strides[first_operand + index] != 0 {
            continue;
        }
        // SAFETY: this operand has stride 0 and addresses one readable element
        // at its block offset, outside `regs`.
        let value = unsafe { *ptr.offset(offsets[first_operand + index]) };
        let base = index * 2 * COMPLEX_CHUNK_STRIDE;
        regs[base..base + COMPLEX_CHUNK_ELEMS].fill(value.re);
        regs[base + COMPLEX_CHUNK_STRIDE..base + COMPLEX_CHUNK_STRIDE + COMPLEX_CHUNK_ELEMS]
            .fill(value.im);
    }
}

/// Deinterleave one chunk of every stride-1 input into its `(re, im)` planes.
///
/// # Safety
/// Every stride-1 input must address `offsets[first_operand + index] + done`
/// plus `chunk` contiguous readable elements, outside `regs`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn load_complex_input_chunks<R: ComplexReal>(
    input_ptrs: &[*const Complex<R>],
    offsets: &[isize],
    first_operand: usize,
    strides: &[isize],
    done: usize,
    chunk: usize,
    regs: &mut [R],
) {
    for (index, &ptr) in input_ptrs.iter().enumerate() {
        if strides[first_operand + index] == 0 {
            continue;
        }
        // SAFETY: this input has stride 1 (stride 0 was skipped above), so
        // `offsets + done .. + chunk` lies inside its contiguous readable
        // block elements, outside `regs`.
        let src = unsafe {
            std::slice::from_raw_parts(
                ptr.offset(offsets[first_operand + index] + done as isize),
                chunk,
            )
        };
        let base = index * 2 * COMPLEX_CHUNK_STRIDE;
        let (reg_re, reg_im) =
            regs[base..base + 2 * COMPLEX_CHUNK_STRIDE].split_at_mut(COMPLEX_CHUNK_STRIDE);
        for ((r, i), &c) in reg_re[..chunk]
            .iter_mut()
            .zip(&mut reg_im[..chunk])
            .zip(src)
        {
            *r = c.re;
            *i = c.im;
        }
    }
}

/// Interleave every output register's `(re, im)` planes into initialized
/// destination slices.
///
/// # Safety
/// Each output must address `offsets[index] + done` plus `chunk` contiguous
/// exclusively writable elements, outside `regs`.
#[inline(always)]
unsafe fn store_complex_output_chunks<R: ComplexReal>(
    dst_ptrs: &[*mut Complex<R>],
    plan: &FusedPlan,
    offsets: &[isize],
    done: usize,
    chunk: usize,
    regs: &[R],
) {
    for (index, &ptr) in dst_ptrs.iter().enumerate() {
        // SAFETY: each output has `len` contiguous writable elements from its
        // offset, `done + chunk <= len`, and no other thread accesses them.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(ptr.offset(offsets[index] + done as isize), chunk)
        };
        let base = plan.outputs[index] * 2 * COMPLEX_CHUNK_STRIDE;
        let reg_re = &regs[base..base + chunk];
        let reg_im = &regs[base + COMPLEX_CHUNK_STRIDE..base + COMPLEX_CHUNK_STRIDE + chunk];
        for ((d, &r), &i) in dst.iter_mut().zip(reg_re).zip(reg_im) {
            *d = Complex::new(r, i);
        }
    }
}

/// Interleave every output register's `(re, im)` planes into uninitialized
/// destination slices.
///
/// # Safety
/// Each output must address `offsets[index] + done` plus `chunk` contiguous
/// exclusively writable `MaybeUninit<Complex<R>>` elements, outside `regs`.
#[inline(always)]
unsafe fn store_complex_output_chunks_uninit<R: ComplexReal>(
    dst_ptrs: &[*mut MaybeUninit<Complex<R>>],
    plan: &FusedPlan,
    offsets: &[isize],
    done: usize,
    chunk: usize,
    regs: &[R],
) {
    for (index, &ptr) in dst_ptrs.iter().enumerate() {
        // SAFETY: each output has `len` contiguous writable `MaybeUninit`
        // elements from its offset, `done + chunk <= len`, and no other thread
        // accesses them.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(ptr.offset(offsets[index] + done as isize), chunk)
        };
        let base = plan.outputs[index] * 2 * COMPLEX_CHUNK_STRIDE;
        let reg_re = &regs[base..base + chunk];
        let reg_im = &regs[base + COMPLEX_CHUNK_STRIDE..base + COMPLEX_CHUNK_STRIDE + chunk];
        for ((slot, &r), &i) in dst.iter_mut().zip(reg_re).zip(reg_im) {
            slot.write(Complex::new(r, i));
        }
    }
}

/// Evaluate every SSA instruction over one chunk of the `(re, im)` register
/// file.
#[inline(always)]
fn run_complex_chunks<R: ComplexReal>(plan: &FusedPlan, chunk: usize, regs: &mut [R])
where
    Complex<R>: FusedScalar,
{
    for (instruction, inst) in plan.ops.iter().enumerate() {
        let output = plan.input_count + instruction;
        let (earlier, rest) = regs.split_at_mut(output * 2 * COMPLEX_CHUNK_STRIDE);
        let (dst_re, dst_im) = rest[..2 * COMPLEX_CHUNK_STRIDE].split_at_mut(COMPLEX_CHUNK_STRIDE);
        let dst_re = &mut dst_re[..chunk];
        let dst_im = &mut dst_im[..chunk];
        let read = |index: usize| -> (&[R], &[R]) {
            let base = index * 2 * COMPLEX_CHUNK_STRIDE;
            (
                &earlier[base..base + chunk],
                &earlier[base + COMPLEX_CHUNK_STRIDE..base + COMPLEX_CHUNK_STRIDE + chunk],
            )
        };
        match inst.inputs.as_slice() {
            [a] => {
                let (ar, ai) = read(*a);
                chunk_complex_unary(inst.op, ar, ai, dst_re, dst_im);
            }
            [a, b] => {
                let (ar, ai) = read(*a);
                let (br, bi) = read(*b);
                chunk_complex_binary(inst.op, ar, ai, br, bi, dst_re, dst_im);
            }
            [a, b, c] => {
                let (ar, ai) = read(*a);
                let (br, bi) = read(*b);
                let (cr, ci) = read(*c);
                chunk_complex_ternary(inst.op, ar, ai, br, bi, cr, ci, dst_re, dst_im);
            }
            _ => unreachable!("a validated fused plan supplies each op's arity"),
        }
    }
}

/// One complex unary instruction over `(re, im)` chunk planes.
#[inline(always)]
fn chunk_complex_unary<R: ComplexReal>(
    op: FusedOp,
    src_re: &[R],
    src_im: &[R],
    dst_re: &mut [R],
    dst_im: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    match op {
        FusedOp::Negate => {
            for (d, &x) in dst_re.iter_mut().zip(src_re) {
                *d = x.neg();
            }
            for (d, &x) in dst_im.iter_mut().zip(src_im) {
                *d = x.neg();
            }
        }
        FusedOp::Conj => {
            dst_re.copy_from_slice(src_re);
            for (d, &x) in dst_im.iter_mut().zip(src_im) {
                *d = x.neg();
            }
        }
        FusedOp::Abs => {
            for ((dr, &xr), &xi) in dst_re.iter_mut().zip(src_re).zip(src_im) {
                *dr = xr.hypot(xi);
            }
            dst_im.fill(R::ZERO);
        }
        _ => chunk_complex_unary_scalar(op, src_re, src_im, dst_re, dst_im),
    }
}

/// Scalar-libm complex unary ops, kept out of line so the pulp-dispatched
/// SIMD body stays small and clean.
#[cold]
#[inline(never)]
fn chunk_complex_unary_scalar<R: ComplexReal>(
    op: FusedOp,
    src_re: &[R],
    src_im: &[R],
    dst_re: &mut [R],
    dst_im: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    macro_rules! unary_loop {
        ($method:ident) => {
            for (((dr, di), &xr), &xi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(src_re)
                .zip(src_im)
            {
                let out = Complex::new(xr, xi).$method();
                *dr = out.re;
                *di = out.im;
            }
        };
    }
    match op {
        FusedOp::Exp => unary_loop!(fused_exp),
        FusedOp::Log => unary_loop!(fused_log),
        FusedOp::Sin => unary_loop!(fused_sin),
        FusedOp::Cos => unary_loop!(fused_cos),
        FusedOp::Tanh => unary_loop!(fused_tanh),
        FusedOp::Sqrt => unary_loop!(fused_sqrt),
        FusedOp::Rsqrt => unary_loop!(fused_rsqrt),
        FusedOp::Expm1 => unary_loop!(fused_expm1),
        FusedOp::Log1p => unary_loop!(fused_log1p),
        _ => {
            for (((dr, di), &xr), &xi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(src_re)
                .zip(src_im)
            {
                let out = R::eval_unary_complex(op, Complex::new(xr, xi));
                *dr = out.re;
                *di = out.im;
            }
        }
    }
}

/// One complex binary instruction over `(re, im)` chunk planes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn chunk_complex_binary<R: ComplexReal>(
    op: FusedOp,
    a_re: &[R],
    a_im: &[R],
    b_re: &[R],
    b_im: &[R],
    dst_re: &mut [R],
    dst_im: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    match op {
        FusedOp::Add => {
            for ((d, &x), &y) in dst_re.iter_mut().zip(a_re).zip(b_re) {
                *d = x.add(y);
            }
            for ((d, &x), &y) in dst_im.iter_mut().zip(a_im).zip(b_im) {
                *d = x.add(y);
            }
        }
        FusedOp::Subtract => {
            for ((d, &x), &y) in dst_re.iter_mut().zip(a_re).zip(b_re) {
                *d = x.sub(y);
            }
            for ((d, &x), &y) in dst_im.iter_mut().zip(a_im).zip(b_im) {
                *d = x.sub(y);
            }
        }
        FusedOp::Multiply => {
            for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(a_re)
                .zip(a_im)
                .zip(b_re)
                .zip(b_im)
            {
                // Exact `num_complex::Complex::mul` formula:
                // `(ar*br - ai*bi) + i*(ar*bi + ai*br)` without FMA or reassociation.
                *dr = ar.mul(br).sub(ai.mul(bi));
                *di = ar.mul(bi).add(ai.mul(br));
            }
        }
        FusedOp::Divide => {
            for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(a_re)
                .zip(a_im)
                .zip(b_re)
                .zip(b_im)
            {
                let q = R::robust_divide(Complex::new(ar, ai), Complex::new(br, bi));
                *dr = q.re;
                *di = q.im;
            }
        }
        FusedOp::Maximum => {
            for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(a_re)
                .zip(a_im)
                .zip(b_re)
                .zip(b_im)
            {
                let an = ar.mul(ar).add(ai.mul(ai));
                let bn = br.mul(br).add(bi.mul(bi));
                let keep_a = an.ge(bn);
                *dr = if keep_a { ar } else { br };
                *di = if keep_a { ai } else { bi };
            }
        }
        FusedOp::Minimum => {
            for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(a_re)
                .zip(a_im)
                .zip(b_re)
                .zip(b_im)
            {
                let an = ar.mul(ar).add(ai.mul(ai));
                let bn = br.mul(br).add(bi.mul(bi));
                let keep_a = an.le(bn);
                *dr = if keep_a { ar } else { br };
                *di = if keep_a { ai } else { bi };
            }
        }
        FusedOp::Pow => chunk_complex_pow(a_re, a_im, b_re, b_im, dst_re, dst_im),
        _ => chunk_complex_binary_fallback(op, a_re, a_im, b_re, b_im, dst_re, dst_im),
    }
}

#[cold]
#[inline(never)]
fn chunk_complex_pow<R: ComplexReal>(
    a_re: &[R],
    a_im: &[R],
    b_re: &[R],
    b_im: &[R],
    dst_re: &mut [R],
    dst_im: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
        .iter_mut()
        .zip(dst_im.iter_mut())
        .zip(a_re)
        .zip(a_im)
        .zip(b_re)
        .zip(b_im)
    {
        let out = Complex::new(ar, ai).fused_pow(Complex::new(br, bi));
        *dr = out.re;
        *di = out.im;
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn chunk_complex_binary_fallback<R: ComplexReal>(
    op: FusedOp,
    a_re: &[R],
    a_im: &[R],
    b_re: &[R],
    b_im: &[R],
    dst_re: &mut [R],
    dst_im: &mut [R],
) {
    for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
        .iter_mut()
        .zip(dst_im.iter_mut())
        .zip(a_re)
        .zip(a_im)
        .zip(b_re)
        .zip(b_im)
    {
        let out = R::eval_binary_complex(op, Complex::new(ar, ai), Complex::new(br, bi));
        *dr = out.re;
        *di = out.im;
    }
}

/// One complex ternary instruction (`Clamp`) over `(re, im)` chunk planes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn chunk_complex_ternary<R: ComplexReal>(
    op: FusedOp,
    a_re: &[R],
    a_im: &[R],
    b_re: &[R],
    b_im: &[R],
    c_re: &[R],
    c_im: &[R],
    dst_re: &mut [R],
    dst_im: &mut [R],
) where
    Complex<R>: FusedScalar,
{
    if op == FusedOp::Clamp {
        for (((((((dr, di), &xr), &xi), &lor), &loi), &hir), &hii) in dst_re
            .iter_mut()
            .zip(dst_im.iter_mut())
            .zip(a_re)
            .zip(a_im)
            .zip(b_re)
            .zip(b_im)
            .zip(c_re)
            .zip(c_im)
        {
            let xn = xr.mul(xr).add(xi.mul(xi));
            let lon = lor.mul(lor).add(loi.mul(loi));
            let keep_x = xn.ge(lon);
            let mr = if keep_x { xr } else { lor };
            let mi = if keep_x { xi } else { loi };
            let mn = if keep_x { xn } else { lon };
            let hin = hir.mul(hir).add(hii.mul(hii));
            let keep_m = mn.le(hin);
            *dr = if keep_m { mr } else { hir };
            *di = if keep_m { mi } else { hii };
        }
        return;
    }
    for index in 0..dst_re.len() {
        let out = crate::fused::eval_ternary(
            op,
            Complex::new(a_re[index], a_im[index]),
            Complex::new(b_re[index], b_im[index]),
            Complex::new(c_re[index], c_im[index]),
        );
        dst_re[index] = out.re;
        dst_im[index] = out.im;
    }
}
