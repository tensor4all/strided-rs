//! Deinterleaved `(re, im)` register-pair chunk replay for `Complex32` and `Complex64`.
//!
//! Each SSA register holds two contiguous real slices of length
//! [`FUSED_COMPLEX_CHUNK_ELEMS`]: `re` followed by `im`. Stride-1 complex
//! inputs are deinterleaved into their `(re, im)` pair once per chunk, stride-0
//! broadcast inputs are filled once per block, arithmetic instructions run over
//! the contiguous real slices with their exact IEEE component formulas (and
//! `Divide` keeps `robust_complex_divide_*`), and outputs are interleaved back
//! on store.

use core::mem::{align_of, size_of, MaybeUninit};
use num_complex::{Complex, Complex32, Complex64};

use super::{FusedOp, FusedPlan, FusedScalar};

/// Complex elements one `(re, im)` register pair holds.
///
/// 320 `Complex64` values occupy 2560 bytes per component (5120 bytes per
/// register pair): an exact multiple of 64 (aligned to AVX2/AVX-512 lanes and
/// 64-byte cache lines) while avoiding the 4096-byte 4K-aliasing / L1D
/// set-associativity stride that 512 `f64` elements (`512 * 8 = 4096` bytes)
/// hits on Intel/AMD L1 data caches. Eight register pairs (the 5-op chain)
/// take 40 KiB for `Complex64` and 20 KiB for `Complex32`, keeping active
/// registers in L1D.
pub(super) const FUSED_COMPLEX_CHUNK_ELEMS: usize = 320;

/// Real component type paired into `Complex<Self>` for chunked replay.
pub(super) trait ComplexFloat: Copy + Send + Sync + 'static
where
    Complex<Self>: FusedScalar,
{
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn neg(self) -> Self;
    fn ge(self, rhs: Self) -> bool;
    fn le(self, rhs: Self) -> bool;
}

impl ComplexFloat for f32 {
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
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }
}

impl ComplexFloat for f64 {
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
    fn ge(self, rhs: Self) -> bool {
        self >= rhs
    }

    #[inline(always)]
    fn le(self, rhs: Self) -> bool {
        self <= rhs
    }
}

/// Reinterpret an initialized complex register file as flat `2 * regs.len()`
/// real slots so each complex register becomes a `(re, im)` pair.
#[inline(always)]
fn regs_as_real_mut<F: ComplexFloat>(regs: &mut [Complex<F>]) -> &mut [F]
where
    Complex<F>: FusedScalar,
{
    debug_assert_eq!(size_of::<Complex<F>>(), 2 * size_of::<F>());
    debug_assert_eq!(align_of::<Complex<F>>(), align_of::<F>());
    // SAFETY: `num_complex::Complex<F>` is `#[repr(C)]` with two contiguous `F`
    // fields (`re`, `im`) and no padding, so `regs` holds `2 * regs.len()`
    // initialized, properly aligned `F` values under an exclusive `&mut` borrow.
    unsafe { core::slice::from_raw_parts_mut(regs.as_mut_ptr().cast::<F>(), regs.len() * 2) }
}

/// Replay one eligible complex block into initialized destinations.
///
/// # Safety
/// Same contract as [`super::replay_chunked`], with `regs` holding
/// `(plan.input_count + plan.ops.len()) * FUSED_COMPLEX_CHUNK_ELEMS` elements.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn replay_complex_chunked<F: ComplexFloat>(
    dst_ptrs: &[*mut Complex<F>],
    input_ptrs: &[*const Complex<F>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [Complex<F>],
) where
    Complex<F>: FusedScalar,
{
    let f_regs = regs_as_real_mut(regs);
    #[cfg(feature = "simd")]
    pulp::Arch::new().dispatch(ReplayComplexBlock {
        dst_ptrs,
        input_ptrs,
        plan,
        offsets,
        len,
        strides,
        f_regs,
    });
    #[cfg(not(feature = "simd"))]
    // SAFETY: `replay_complex_block` shares this function's contract.
    unsafe {
        replay_complex_block(dst_ptrs, input_ptrs, plan, offsets, len, strides, f_regs);
    }
}

/// Replay one eligible complex block into uninitialized destinations.
///
/// # Safety
/// Same contract as [`super::replay_chunked_uninit`], with `regs` holding
/// `(plan.input_count + plan.ops.len()) * FUSED_COMPLEX_CHUNK_ELEMS` elements.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn replay_complex_chunked_uninit<F: ComplexFloat>(
    dst_ptrs: &[*mut MaybeUninit<Complex<F>>],
    input_ptrs: &[*const Complex<F>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [Complex<F>],
) where
    Complex<F>: FusedScalar,
{
    let f_regs = regs_as_real_mut(regs);
    #[cfg(feature = "simd")]
    pulp::Arch::new().dispatch(ReplayComplexBlockUninit {
        dst_ptrs,
        input_ptrs,
        plan,
        offsets,
        len,
        strides,
        f_regs,
    });
    #[cfg(not(feature = "simd"))]
    // SAFETY: `replay_complex_block_uninit` shares this function's contract.
    unsafe {
        replay_complex_block_uninit(dst_ptrs, input_ptrs, plan, offsets, len, strides, f_regs);
    }
}

#[cfg(feature = "simd")]
struct ReplayComplexBlock<'a, F> {
    dst_ptrs: &'a [*mut Complex<F>],
    input_ptrs: &'a [*const Complex<F>],
    plan: &'a FusedPlan,
    offsets: &'a [isize],
    len: usize,
    strides: &'a [isize],
    f_regs: &'a mut [F],
}

#[cfg(feature = "simd")]
impl<F: ComplexFloat> pulp::WithSimd for ReplayComplexBlock<'_, F>
where
    Complex<F>: FusedScalar,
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
                self.f_regs,
            );
        }
    }
}

#[cfg(feature = "simd")]
struct ReplayComplexBlockUninit<'a, F> {
    dst_ptrs: &'a [*mut MaybeUninit<Complex<F>>],
    input_ptrs: &'a [*const Complex<F>],
    plan: &'a FusedPlan,
    offsets: &'a [isize],
    len: usize,
    strides: &'a [isize],
    f_regs: &'a mut [F],
}

#[cfg(feature = "simd")]
impl<F: ComplexFloat> pulp::WithSimd for ReplayComplexBlockUninit<'_, F>
where
    Complex<F>: FusedScalar,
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
                self.f_regs,
            );
        }
    }
}

#[inline(always)]
unsafe fn replay_complex_block<F: ComplexFloat>(
    dst_ptrs: &[*mut Complex<F>],
    input_ptrs: &[*const Complex<F>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    f_regs: &mut [F],
) where
    Complex<F>: FusedScalar,
{
    let output_count = dst_ptrs.len();
    // SAFETY: each stride-0 input is readable at its block offset and disjoint
    // from `f_regs` by `replay_complex_chunked`'s contract.
    unsafe { fill_broadcast_inputs_complex(input_ptrs, offsets, output_count, strides, f_regs) };
    let mut done = 0;
    while done < len {
        let chunk = (len - done).min(FUSED_COMPLEX_CHUNK_ELEMS);
        // SAFETY: `done + chunk <= len`, so every stride-1 input addresses
        // `offsets + done .. + chunk` readable elements outside `f_regs`.
        unsafe {
            load_input_chunks_complex(
                input_ptrs,
                offsets,
                output_count,
                strides,
                done,
                chunk,
                f_regs,
            );
        }
        run_chunks_complex(plan, chunk, f_regs);
        // SAFETY: `done + chunk <= len`, so every destination addresses
        // `offsets + done .. + chunk` exclusive writable elements outside `f_regs`.
        unsafe { store_output_chunks_complex(dst_ptrs, plan, offsets, done, chunk, f_regs) };
        done += chunk;
    }
}

#[inline(always)]
unsafe fn replay_complex_block_uninit<F: ComplexFloat>(
    dst_ptrs: &[*mut MaybeUninit<Complex<F>>],
    input_ptrs: &[*const Complex<F>],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    f_regs: &mut [F],
) where
    Complex<F>: FusedScalar,
{
    let output_count = dst_ptrs.len();
    // SAFETY: each stride-0 input is readable at its block offset and disjoint
    // from `f_regs` by `replay_complex_chunked_uninit`'s contract.
    unsafe { fill_broadcast_inputs_complex(input_ptrs, offsets, output_count, strides, f_regs) };
    let mut done = 0;
    while done < len {
        let chunk = (len - done).min(FUSED_COMPLEX_CHUNK_ELEMS);
        // SAFETY: `done + chunk <= len`, so every stride-1 input addresses
        // `offsets + done .. + chunk` readable elements outside `f_regs`.
        unsafe {
            load_input_chunks_complex(
                input_ptrs,
                offsets,
                output_count,
                strides,
                done,
                chunk,
                f_regs,
            );
        }
        run_chunks_complex(plan, chunk, f_regs);
        // SAFETY: `done + chunk <= len`, so every destination addresses
        // `offsets + done .. + chunk` exclusive writable `MaybeUninit` elements.
        unsafe { store_output_chunks_uninit_complex(dst_ptrs, plan, offsets, done, chunk, f_regs) };
        done += chunk;
    }
}

#[inline(always)]
unsafe fn fill_broadcast_inputs_complex<F: ComplexFloat>(
    input_ptrs: &[*const Complex<F>],
    offsets: &[isize],
    first_operand: usize,
    strides: &[isize],
    f_regs: &mut [F],
) where
    Complex<F>: FusedScalar,
{
    let reg_stride = 2 * FUSED_COMPLEX_CHUNK_ELEMS;
    for (index, &ptr) in input_ptrs.iter().enumerate() {
        if strides[first_operand + index] != 0 {
            continue;
        }
        // SAFETY: stride-0 input is readable at `offsets[first_operand + index]`
        // and does not overlap `f_regs`.
        let value = unsafe { *ptr.offset(offsets[first_operand + index]) };
        let base = index * reg_stride;
        f_regs[base..base + FUSED_COMPLEX_CHUNK_ELEMS].fill(value.re);
        f_regs[base + FUSED_COMPLEX_CHUNK_ELEMS..base + reg_stride].fill(value.im);
    }
}

#[inline(always)]
unsafe fn load_input_chunks_complex<F: ComplexFloat>(
    input_ptrs: &[*const Complex<F>],
    offsets: &[isize],
    first_operand: usize,
    strides: &[isize],
    done: usize,
    chunk: usize,
    f_regs: &mut [F],
) where
    Complex<F>: FusedScalar,
{
    let reg_stride = 2 * FUSED_COMPLEX_CHUNK_ELEMS;
    for (index, &ptr) in input_ptrs.iter().enumerate() {
        if strides[first_operand + index] == 0 {
            continue;
        }
        // SAFETY: stride-1 input addresses `offsets + done .. + chunk` readable
        // elements outside `f_regs`.
        let src = unsafe {
            core::slice::from_raw_parts(
                ptr.offset(offsets[first_operand + index] + done as isize),
                chunk,
            )
        };
        let base = index * reg_stride;
        let (dst_re_full, dst_im_full) =
            f_regs[base..base + reg_stride].split_at_mut(FUSED_COMPLEX_CHUNK_ELEMS);
        let dst_re = &mut dst_re_full[..chunk];
        let dst_im = &mut dst_im_full[..chunk];
        for ((re, im), &z) in dst_re.iter_mut().zip(dst_im.iter_mut()).zip(src) {
            *re = z.re;
            *im = z.im;
        }
    }
}

#[inline(always)]
unsafe fn store_output_chunks_complex<F: ComplexFloat>(
    dst_ptrs: &[*mut Complex<F>],
    plan: &FusedPlan,
    offsets: &[isize],
    done: usize,
    chunk: usize,
    f_regs: &[F],
) where
    Complex<F>: FusedScalar,
{
    let reg_stride = 2 * FUSED_COMPLEX_CHUNK_ELEMS;
    for (index, &ptr) in dst_ptrs.iter().enumerate() {
        // SAFETY: destination addresses `offsets + done .. + chunk` exclusive
        // writable elements outside `f_regs`.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(ptr.offset(offsets[index] + done as isize), chunk)
        };
        let base = plan.outputs[index] * reg_stride;
        let src_re = &f_regs[base..base + chunk];
        let src_im =
            &f_regs[base + FUSED_COMPLEX_CHUNK_ELEMS..base + FUSED_COMPLEX_CHUNK_ELEMS + chunk];
        for (slot, (&re, &im)) in dst.iter_mut().zip(src_re.iter().zip(src_im)) {
            *slot = Complex::new(re, im);
        }
    }
}

#[inline(always)]
unsafe fn store_output_chunks_uninit_complex<F: ComplexFloat>(
    dst_ptrs: &[*mut MaybeUninit<Complex<F>>],
    plan: &FusedPlan,
    offsets: &[isize],
    done: usize,
    chunk: usize,
    f_regs: &[F],
) where
    Complex<F>: FusedScalar,
{
    let reg_stride = 2 * FUSED_COMPLEX_CHUNK_ELEMS;
    for (index, &ptr) in dst_ptrs.iter().enumerate() {
        // SAFETY: destination addresses `offsets + done .. + chunk` exclusive
        // writable `MaybeUninit` elements outside `f_regs`.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(ptr.offset(offsets[index] + done as isize), chunk)
        };
        let base = plan.outputs[index] * reg_stride;
        let src_re = &f_regs[base..base + chunk];
        let src_im =
            &f_regs[base + FUSED_COMPLEX_CHUNK_ELEMS..base + FUSED_COMPLEX_CHUNK_ELEMS + chunk];
        for (slot, (&re, &im)) in dst.iter_mut().zip(src_re.iter().zip(src_im)) {
            slot.write(Complex::new(re, im));
        }
    }
}

#[inline(always)]
fn run_chunks_complex<F: ComplexFloat>(plan: &FusedPlan, chunk: usize, f_regs: &mut [F])
where
    Complex<F>: FusedScalar,
{
    let reg_stride = 2 * FUSED_COMPLEX_CHUNK_ELEMS;
    for (instruction, inst) in plan.ops.iter().enumerate() {
        let output = plan.input_count + instruction;
        let (earlier, rest) = f_regs.split_at_mut(output * reg_stride);
        let (dst_re_full, dst_im_full) = rest.split_at_mut(FUSED_COMPLEX_CHUNK_ELEMS);
        let dst_re = &mut dst_re_full[..chunk];
        let dst_im = &mut dst_im_full[..chunk];
        let read = |index: usize| -> (&[F], &[F]) {
            let base = index * reg_stride;
            (
                &earlier[base..base + chunk],
                &earlier
                    [base + FUSED_COMPLEX_CHUNK_ELEMS..base + FUSED_COMPLEX_CHUNK_ELEMS + chunk],
            )
        };
        match inst.inputs.as_slice() {
            [a] => {
                let (a_re, a_im) = read(*a);
                chunk_unary_complex(inst.op, a_re, a_im, dst_re, dst_im);
            }
            [a, b] => {
                let (a_re, a_im) = read(*a);
                let (b_re, b_im) = read(*b);
                chunk_binary_complex(inst.op, a_re, a_im, b_re, b_im, dst_re, dst_im);
            }
            [a, b, c] => {
                let (a_re, a_im) = read(*a);
                let (b_re, b_im) = read(*b);
                let (c_re, c_im) = read(*c);
                chunk_ternary_complex(inst.op, a_re, a_im, b_re, b_im, c_re, c_im, dst_re, dst_im);
            }
            _ => unreachable!("a validated fused plan supplies each op's arity"),
        }
    }
}

#[inline(always)]
fn chunk_unary_complex<F: ComplexFloat>(
    op: FusedOp,
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
) where
    Complex<F>: FusedScalar,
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
        _ => chunk_unary_complex_scalar(op, src_re, src_im, dst_re, dst_im),
    }
}

/// Scalar-libm unary ops over a complex chunk, kept out of line so pulp does
/// not duplicate non-vectorizable complex transcendentals per SIMD target.
#[inline(never)]
fn chunk_unary_complex_scalar<F: ComplexFloat>(
    op: FusedOp,
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
) where
    Complex<F>: FusedScalar,
{
    macro_rules! apply {
        ($method:ident) => {
            for (((dr, di), &r), &i) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(src_re)
                .zip(src_im)
            {
                let out = Complex::new(r, i).$method();
                *dr = out.re;
                *di = out.im;
            }
        };
    }
    match op {
        FusedOp::Abs => apply!(fused_abs),
        FusedOp::Exp => apply!(fused_exp),
        FusedOp::Log => apply!(fused_log),
        FusedOp::Sin => apply!(fused_sin),
        FusedOp::Cos => apply!(fused_cos),
        FusedOp::Tanh => apply!(fused_tanh),
        FusedOp::Sqrt => apply!(fused_sqrt),
        FusedOp::Rsqrt => apply!(fused_rsqrt),
        FusedOp::Expm1 => apply!(fused_expm1),
        FusedOp::Log1p => apply!(fused_log1p),
        _ => unreachable!("not a unary fused op: {op:?}"),
    }
}

#[inline(always)]
fn chunk_binary_complex<F: ComplexFloat>(
    op: FusedOp,
    a_re: &[F],
    a_im: &[F],
    b_re: &[F],
    b_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
) where
    Complex<F>: FusedScalar,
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
            // Exact `num_complex::Complex::mul` operand order:
            // re = ar*br - ai*bi, im = ar*bi + ai*br (no FMA contraction).
            for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(a_re)
                .zip(a_im)
                .zip(b_re)
                .zip(b_im)
            {
                *dr = ar.mul(br).sub(ai.mul(bi));
                *di = ar.mul(bi).add(ai.mul(br));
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
                let a_ns = ar.mul(ar).add(ai.mul(ai));
                let b_ns = br.mul(br).add(bi.mul(bi));
                if a_ns.ge(b_ns) {
                    *dr = ar;
                    *di = ai;
                } else {
                    *dr = br;
                    *di = bi;
                }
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
                let a_ns = ar.mul(ar).add(ai.mul(ai));
                let b_ns = br.mul(br).add(bi.mul(bi));
                if a_ns.le(b_ns) {
                    *dr = ar;
                    *di = ai;
                } else {
                    *dr = br;
                    *di = bi;
                }
            }
        }
        FusedOp::Divide => {
            // Preserves `robust_complex_divide_f32` / `robust_complex_divide_f64`.
            for (((((dr, di), &ar), &ai), &br), &bi) in dst_re
                .iter_mut()
                .zip(dst_im.iter_mut())
                .zip(a_re)
                .zip(a_im)
                .zip(b_re)
                .zip(b_im)
            {
                let out = Complex::new(ar, ai).fused_divide(Complex::new(br, bi));
                *dr = out.re;
                *di = out.im;
            }
        }
        FusedOp::Pow => chunk_pow_complex(a_re, a_im, b_re, b_im, dst_re, dst_im),
        _ => unreachable!("not a binary fused op: {op:?}"),
    }
}

#[inline(never)]
fn chunk_pow_complex<F: ComplexFloat>(
    a_re: &[F],
    a_im: &[F],
    b_re: &[F],
    b_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
) where
    Complex<F>: FusedScalar,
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

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn chunk_ternary_complex<F: ComplexFloat>(
    op: FusedOp,
    x_re: &[F],
    x_im: &[F],
    lo_re: &[F],
    lo_im: &[F],
    hi_re: &[F],
    hi_im: &[F],
    dst_re: &mut [F],
    dst_im: &mut [F],
) where
    Complex<F>: FusedScalar,
{
    if op == FusedOp::Clamp {
        for (((((((dr, di), &xr), &xi), &lor), &loi), &hir), &hi_i) in dst_re
            .iter_mut()
            .zip(dst_im.iter_mut())
            .zip(x_re)
            .zip(x_im)
            .zip(lo_re)
            .zip(lo_im)
            .zip(hi_re)
            .zip(hi_im)
        {
            let x_ns = xr.mul(xr).add(xi.mul(xi));
            let lo_ns = lor.mul(lor).add(loi.mul(loi));
            let (mr, mi) = if x_ns.ge(lo_ns) { (xr, xi) } else { (lor, loi) };
            let m_ns = mr.mul(mr).add(mi.mul(mi));
            let hi_ns = hir.mul(hir).add(hi_i.mul(hi_i));
            if m_ns.le(hi_ns) {
                *dr = mr;
                *di = mi;
            } else {
                *dr = hir;
                *di = hi_i;
            }
        }
        return;
    }
    unreachable!("not a ternary fused op: {op:?}");
}

/// Dispatch `replay_chunked` to the complex `(re, im)` path when `T` is
/// `Complex32` or `Complex64`, returning `true` if handled.
///
/// # Safety
/// Same contract as [`super::replay_chunked`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_replay_complex_chunked<T: FusedScalar>(
    dst_ptrs: &[*mut T],
    input_ptrs: &[*const T],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [T],
) -> bool {
    use core::any::TypeId;

    if TypeId::of::<T>() == TypeId::of::<Complex64>() {
        // SAFETY: `TypeId` proves `T == Complex64`, so the pointer slices and
        // register slice have identical element type, layout, and borrow rules.
        unsafe {
            let dst = core::slice::from_raw_parts(
                dst_ptrs.as_ptr().cast::<*mut Complex64>(),
                dst_ptrs.len(),
            );
            let inp = core::slice::from_raw_parts(
                input_ptrs.as_ptr().cast::<*const Complex64>(),
                input_ptrs.len(),
            );
            let regs =
                core::slice::from_raw_parts_mut(regs.as_mut_ptr().cast::<Complex64>(), regs.len());
            replay_complex_chunked::<f64>(dst, inp, plan, offsets, len, strides, regs);
        }
        return true;
    }
    if TypeId::of::<T>() == TypeId::of::<Complex32>() {
        // SAFETY: `TypeId` proves `T == Complex32`, so the pointer slices and
        // register slice have identical element type, layout, and borrow rules.
        unsafe {
            let dst = core::slice::from_raw_parts(
                dst_ptrs.as_ptr().cast::<*mut Complex32>(),
                dst_ptrs.len(),
            );
            let inp = core::slice::from_raw_parts(
                input_ptrs.as_ptr().cast::<*const Complex32>(),
                input_ptrs.len(),
            );
            let regs =
                core::slice::from_raw_parts_mut(regs.as_mut_ptr().cast::<Complex32>(), regs.len());
            replay_complex_chunked::<f32>(dst, inp, plan, offsets, len, strides, regs);
        }
        return true;
    }
    false
}

/// Dispatch `replay_chunked_uninit` to the complex `(re, im)` path when `T` is
/// `Complex32` or `Complex64`, returning `true` if handled.
///
/// # Safety
/// Same contract as [`super::replay_chunked_uninit`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn try_replay_complex_chunked_uninit<T: FusedScalar>(
    dst_ptrs: &[*mut MaybeUninit<T>],
    input_ptrs: &[*const T],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [T],
) -> bool {
    use core::any::TypeId;

    if TypeId::of::<T>() == TypeId::of::<Complex64>() {
        // SAFETY: `TypeId` proves `T == Complex64`, so the pointer slices and
        // register slice have identical element type, layout, and borrow rules.
        unsafe {
            let dst = core::slice::from_raw_parts(
                dst_ptrs.as_ptr().cast::<*mut MaybeUninit<Complex64>>(),
                dst_ptrs.len(),
            );
            let inp = core::slice::from_raw_parts(
                input_ptrs.as_ptr().cast::<*const Complex64>(),
                input_ptrs.len(),
            );
            let regs =
                core::slice::from_raw_parts_mut(regs.as_mut_ptr().cast::<Complex64>(), regs.len());
            replay_complex_chunked_uninit::<f64>(dst, inp, plan, offsets, len, strides, regs);
        }
        return true;
    }
    if TypeId::of::<T>() == TypeId::of::<Complex32>() {
        // SAFETY: `TypeId` proves `T == Complex32`, so the pointer slices and
        // register slice have identical element type, layout, and borrow rules.
        unsafe {
            let dst = core::slice::from_raw_parts(
                dst_ptrs.as_ptr().cast::<*mut MaybeUninit<Complex32>>(),
                dst_ptrs.len(),
            );
            let inp = core::slice::from_raw_parts(
                input_ptrs.as_ptr().cast::<*const Complex32>(),
                input_ptrs.len(),
            );
            let regs =
                core::slice::from_raw_parts_mut(regs.as_mut_ptr().cast::<Complex32>(), regs.len());
            replay_complex_chunked_uninit::<f32>(dst, inp, plan, offsets, len, strides, regs);
        }
        return true;
    }
    false
}
