// Exercises Complex32 and Complex64 chunked replay (tensor4all/strided-rs#528).
#![cfg(all(feature = "dtype-c64", feature = "dtype-c32"))]

//! Complex `(re, im)` chunked replay against the per-element interpreter and
//! op-by-op scalar references (tensor4all/strided-rs#528).

use core::mem::MaybeUninit;
use num_complex::{Complex, Complex32, Complex64};
use num_traits::Float;
use std::hint::black_box;
use strided_basic::{
    complex_expm1_f32, complex_expm1_f64, complex_log1p_f32, complex_log1p_f64,
    robust_complex_divide_f32, robust_complex_divide_f64, ErasedRawStridedMut, ErasedRawStridedPtr,
    ErasedRawStridedRef, ErasedRawStridedUninitMut, Exec, KernelDType, StridedView, StridedViewMut,
};
use strided_fused::{
    fused_elementwise_into, ErasedFusedPlan, FusedInst, FusedOp, FusedPlan, FusedScalar,
};

trait ComplexBits: Copy {
    type Raw: Eq + std::fmt::Debug;
    fn bits(self) -> (Self::Raw, Self::Raw);
}

impl ComplexBits for Complex32 {
    type Raw = u32;
    fn bits(self) -> (u32, u32) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

impl ComplexBits for Complex64 {
    type Raw = u64;
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

fn assert_complex_bits_eq<T: ComplexBits>(got: &[T], want: &[T], what: &str) {
    assert_eq!(got.len(), want.len());
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.bits(), w.bits(), "{what}: element {index}");
    }
}

/// Lay out `values` with stride 2 so the block fails `block_replay_eligible`
/// and runs the per-element interpreter.
fn gapped<T: Copy>(values: &[T]) -> Vec<T> {
    let mut buffer = values.to_vec();
    buffer.resize(values.len() * 2 - 1, values[0]);
    for index in (0..values.len()).rev() {
        buffer[index * 2] = values[index];
    }
    buffer
}

/// Replay `plan` over 1-D operands with explicit element strides.
fn replay<T: FusedScalar>(plan: &FusedPlan, len: usize, operands: &[(&[T], isize)]) -> Vec<T> {
    let dims = [len];
    let views: Vec<StridedView<'_, T>> = operands
        .iter()
        .map(|(data, stride)| StridedView::new(data, &dims, &[*stride], 0).unwrap())
        .collect();
    let mut output = vec![operands[0].0[0]; len];
    {
        let dest = StridedViewMut::new(&mut output, &dims, &[1isize], 0).unwrap();
        fused_elementwise_into(&mut [dest], &views, plan, Exec::serial()).unwrap();
    }
    output
}

/// Two-instruction plan: double-`Conj` on input 0 followed by `op` so the plan
/// never matches a static specialization and preserves input 0's exact value
/// (`conj(conj(z)) == z`, bit for bit).
fn unspecialized_complex(op: FusedOp, arity: usize) -> FusedPlan {
    let c1 = arity;
    let c2 = arity + 1;
    let inputs: Vec<usize> = (0..arity)
        .map(|index| if index == 0 { c2 } else { index })
        .collect();
    FusedPlan::new(
        arity,
        vec![c2 + 1],
        vec![
            FusedInst::new(FusedOp::Conj, [0]),
            FusedInst::new(FusedOp::Conj, [c1]),
            FusedInst::new(op, inputs),
        ],
    )
}

/// Lengths below, at, just above, and well above `COMPLEX_CHUNK_ELEMS = 512`.
const COMPLEX_LENGTHS: [usize; 7] = [63, 64, 65, 511, 512, 513, 1025];

fn check_all_ops_bitwise_identical<R>()
where
    R: Float + 'static,
    Complex<R>: FusedScalar + ComplexBits,
{
    let make = |idx: usize, shift: usize| -> Complex<R> {
        let a = R::from(((idx * 7 + shift) % 19) as f64 * 0.125 + 0.375).unwrap();
        let b = R::from(((idx * 5 + shift * 3) % 17) as f64 * 0.125 - 0.75).unwrap();
        Complex::new(a, b)
    };

    let unary_ops = [
        FusedOp::Negate,
        FusedOp::Conj,
        FusedOp::Abs,
        FusedOp::Exp,
        FusedOp::Log,
        FusedOp::Sin,
        FusedOp::Cos,
        FusedOp::Tanh,
        FusedOp::Sqrt,
        FusedOp::Rsqrt,
        FusedOp::Expm1,
        FusedOp::Log1p,
    ];
    let binary_ops = [
        FusedOp::Add,
        FusedOp::Subtract,
        FusedOp::Multiply,
        FusedOp::Divide,
        FusedOp::Maximum,
        FusedOp::Minimum,
        FusedOp::Pow,
    ];

    for len in COMPLEX_LENGTHS {
        let a: Vec<Complex<R>> = (0..len).map(|i| make(i, 1)).collect();
        let b: Vec<Complex<R>> = (0..len).map(|i| make(i, 4)).collect();
        let c: Vec<Complex<R>> = (0..len).map(|i| make(i, 9)).collect();
        let gapped_a = gapped(&a);

        for op in unary_ops {
            let plan = unspecialized_complex(op, 1);
            let chunked = replay(&plan, len, &[(&a, 1)]);
            let scalar = replay(&plan, len, &[(&gapped_a, 2)]);
            assert_complex_bits_eq(&chunked, &scalar, &format!("unary {op:?} len={len}"));
        }

        for op in binary_ops {
            let plan = unspecialized_complex(op, 2);
            let chunked = replay(&plan, len, &[(&a, 1), (&b, 1)]);
            let scalar = replay(&plan, len, &[(&gapped_a, 2), (&b, 1)]);
            assert_complex_bits_eq(&chunked, &scalar, &format!("binary {op:?} len={len}"));
        }

        let clamp_plan = unspecialized_complex(FusedOp::Clamp, 3);
        let chunked = replay(&clamp_plan, len, &[(&a, 1), (&b, 1), (&c, 1)]);
        let scalar = replay(&clamp_plan, len, &[(&gapped_a, 2), (&b, 1), (&c, 1)]);
        assert_complex_bits_eq(&chunked, &scalar, &format!("ternary Clamp len={len}"));
    }
}

#[test]
fn complex_chunked_replay_is_bitwise_identical_for_all_ops_c64() {
    check_all_ops_bitwise_identical::<f64>();
}

#[test]
fn complex_chunked_replay_is_bitwise_identical_for_all_ops_c32() {
    check_all_ops_bitwise_identical::<f32>();
}

fn special_reals<R: Float>() -> Vec<R> {
    let nan = black_box(R::nan());
    [
        R::from(1.5).unwrap(),
        R::from(-2.0).unwrap(),
        R::zero(),
        -R::zero(),
        R::infinity(),
        R::neg_infinity(),
        nan,
        -nan,
    ]
    .into_iter()
    .map(black_box)
    .collect()
}

fn special_complex_triples<R: Float>(len: usize) -> [Vec<Complex<R>>; 3] {
    let vals = special_reals::<R>();
    let n = vals.len();
    let x = (0..len)
        .map(|i| Complex::new(vals[i % n], vals[(i / n) % n]))
        .collect();
    let y = (0..len)
        .map(|i| Complex::new(vals[(i * 3 + 1) % n], vals[(i / n + 2) % n]))
        .collect();
    let z = (0..len)
        .map(|i| Complex::new(vals[(i * 5 + 3) % n], vals[(i * 7 + 5) % n]))
        .collect();
    [x, y, z]
}

fn issue_528_chain(use_subtract: bool) -> FusedPlan {
    // ((x*y + z) +/- x)*z + y
    FusedPlan::new(
        3,
        vec![7],
        vec![
            FusedInst::new(FusedOp::Multiply, [0, 1]),
            FusedInst::new(FusedOp::Add, [3, 2]),
            FusedInst::new(
                if use_subtract {
                    FusedOp::Subtract
                } else {
                    FusedOp::Add
                },
                [4, 0],
            ),
            FusedInst::new(FusedOp::Multiply, [5, 2]),
            FusedInst::new(FusedOp::Add, [6, 1]),
        ],
    )
}

fn issue_528_reference<R: Float>(
    x: &[Complex<R>],
    y: &[Complex<R>],
    z: &[Complex<R>],
    use_subtract: bool,
) -> Vec<Complex<R>> {
    let pass = |l: &[Complex<R>],
                r: &[Complex<R>],
                f: &dyn Fn(Complex<R>, Complex<R>) -> Complex<R>|
     -> Vec<Complex<R>> {
        l.iter()
            .zip(r)
            .map(|(&a, &b)| f(black_box(a), black_box(b)))
            .collect()
    };
    let t3 = pass(x, y, &|a, b| a * b);
    let t4 = pass(&t3, z, &|a, b| a + b);
    let t5 = if use_subtract {
        pass(&t4, x, &|a, b| a - b)
    } else {
        pass(&t4, x, &|a, b| a + b)
    };
    let t6 = pass(&t5, z, &|a, b| a * b);
    pass(&t6, y, &|a, b| a + b)
}

fn check_special_chains<R>()
where
    R: Float + 'static,
    Complex<R>: FusedScalar + ComplexBits,
{
    // 1539 elements = three full 512-element chunks plus a 3-element tail.
    let len = 1539;
    let [x, y, z] = special_complex_triples::<R>(len);
    let gapped_x = gapped(&x);

    for use_subtract in [false, true] {
        let plan = issue_528_chain(use_subtract);
        let want = issue_528_reference(&x, &y, &z, use_subtract);
        let chunked = replay(&plan, len, &[(&x, 1), (&y, 1), (&z, 1)]);
        let scalar = replay(&plan, len, &[(&gapped_x, 2), (&y, 1), (&z, 1)]);
        let tag = if use_subtract { "subtract" } else { "add" };
        assert_complex_bits_eq(&chunked, &want, &format!("chunked vs ref ({tag})"));
        assert_complex_bits_eq(&scalar, &want, &format!("scalar vs ref ({tag})"));
        assert_complex_bits_eq(&chunked, &scalar, &format!("chunked vs scalar ({tag})"));
    }
}

#[test]
fn complex_reproducer_and_subtract_chains_are_bitwise_equal_c64() {
    check_special_chains::<f64>();
}

#[test]
fn complex_reproducer_and_subtract_chains_are_bitwise_equal_c32() {
    check_special_chains::<f32>();
}

/// Complex `Subtract` must not be lowered to `Negate` + `Add`: a NaN component
/// in the right-hand operand keeps its sign bit.
fn check_complex_subtract_not_negate_add<R>()
where
    R: Float + 'static,
    Complex<R>: FusedScalar + ComplexBits,
{
    let len = 1025;
    let [a, b, _] = special_complex_triples::<R>(len);
    let gapped_a = gapped(&a);

    let sub_plan = unspecialized_complex(FusedOp::Subtract, 2);
    let neg_add_plan = FusedPlan::new(
        2,
        vec![4],
        vec![
            FusedInst::new(FusedOp::Negate, [1]),
            FusedInst::new(FusedOp::Add, [0, 2]),
            FusedInst::new(FusedOp::Conj, [3]),
            FusedInst::new(FusedOp::Conj, [4]),
        ],
    );
    let neg_add_plan = FusedPlan::new(2, vec![5], neg_add_plan.ops);

    let want: Vec<Complex<R>> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| black_box(x) - black_box(y))
        .collect();
    let lowered: Vec<Complex<R>> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| black_box(x) + black_box(-black_box(y)))
        .collect();

    let sub_chunked = replay(&sub_plan, len, &[(&a, 1), (&b, 1)]);
    let sub_scalar = replay(&sub_plan, len, &[(&gapped_a, 2), (&b, 1)]);
    assert_complex_bits_eq(&sub_chunked, &want, "complex Subtract chunked");
    assert_complex_bits_eq(&sub_scalar, &want, "complex Subtract scalar");

    let lowered_chunked = replay(&neg_add_plan, len, &[(&a, 1), (&b, 1)]);
    assert_complex_bits_eq(&lowered_chunked, &lowered, "complex Negate+Add chunked");

    let mut differing = 0usize;
    for index in 0..len {
        if b[index].re.is_nan() && !a[index].re.is_nan() {
            assert_eq!(
                sub_chunked[index].re.is_sign_negative(),
                b[index].re.is_sign_negative(),
                "element {index}: re NaN sign must be preserved"
            );
            if sub_chunked[index].bits() != lowered_chunked[index].bits() {
                differing += 1;
            }
        }
        if b[index].im.is_nan() && !a[index].im.is_nan() {
            assert_eq!(
                sub_chunked[index].im.is_sign_negative(),
                b[index].im.is_sign_negative(),
                "element {index}: im NaN sign must be preserved"
            );
            if sub_chunked[index].bits() != lowered_chunked[index].bits() {
                differing += 1;
            }
        }
    }
    if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        assert!(
            differing > 0,
            "complex Negate+Add never differed from Subtract"
        );
    }
}

#[test]
fn complex_subtract_is_not_lowered_to_negate_add_c64() {
    check_complex_subtract_not_negate_add::<f64>();
}

#[test]
fn complex_subtract_is_not_lowered_to_negate_add_c32() {
    check_complex_subtract_not_negate_add::<f32>();
}

#[test]
fn complex_chunked_divide_keeps_robust_scaling() {
    // Extreme magnitudes that overflow or underflow the textbook `|b|^2`
    // denominator, plus infinities, zeros, and NaNs, tiled across >1 chunk.
    let base_a64 = [
        Complex64::new(1e300, -1e300),
        Complex64::new(1e-300, 2e-300),
        Complex64::new(f64::MAX * 0.75, f64::MAX * 0.25),
        Complex64::new(f64::MIN_POSITIVE, -f64::MIN_POSITIVE),
        Complex64::new(1.0, 2.0),
        Complex64::new(f64::INFINITY, 1.0),
        Complex64::new(f64::NAN, 1.0),
        Complex64::new(0.0, -0.0),
    ];
    let base_b64 = [
        Complex64::new(1e300, 1e300),
        Complex64::new(1e-300, -1e-300),
        Complex64::new(f64::MAX * 0.5, f64::MAX * 0.5),
        Complex64::new(f64::MIN_POSITIVE, f64::MIN_POSITIVE),
        Complex64::new(f64::INFINITY, 1.0),
        Complex64::new(f64::INFINITY, 2.0),
        Complex64::new(1.0, 2.0),
        Complex64::new(0.0, 0.0),
    ];
    let len = 530;
    let a64: Vec<Complex64> = base_a64.iter().copied().cycle().take(len).collect();
    let b64: Vec<Complex64> = base_b64.iter().copied().cycle().take(len).collect();
    let plan = unspecialized_complex(FusedOp::Divide, 2);
    let chunked = replay(&plan, len, &[(&a64, 1), (&b64, 1)]);
    let scalar = replay(&plan, len, &[(&gapped(&a64), 2), (&b64, 1)]);
    let want: Vec<Complex64> = a64
        .iter()
        .zip(&b64)
        .map(|(&a, &b)| robust_complex_divide_f64(a, b))
        .collect();
    assert_complex_bits_eq(&chunked, &want, "c64 robust divide vs direct");
    assert_complex_bits_eq(&chunked, &scalar, "c64 robust divide vs scalar");
    assert!(chunked[0].re.is_finite() && chunked[0].im.is_finite());
    assert!(chunked[1].re.is_finite() && chunked[1].im.is_finite());

    let base_a32 = [
        Complex32::new(1e35, -1e35),
        Complex32::new(1e-35, 2e-35),
        Complex32::new(f32::MAX * 0.75, f32::MAX * 0.25),
        Complex32::new(f32::MIN_POSITIVE, -f32::MIN_POSITIVE),
        Complex32::new(1.0, 2.0),
        Complex32::new(f32::INFINITY, 1.0),
        Complex32::new(f32::NAN, 1.0),
        Complex32::new(0.0, -0.0),
    ];
    let base_b32 = [
        Complex32::new(1e35, 1e35),
        Complex32::new(1e-35, -1e-35),
        Complex32::new(f32::MAX * 0.5, f32::MAX * 0.5),
        Complex32::new(f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        Complex32::new(f32::INFINITY, 1.0),
        Complex32::new(f32::INFINITY, 2.0),
        Complex32::new(1.0, 2.0),
        Complex32::new(0.0, 0.0),
    ];
    let a32: Vec<Complex32> = base_a32.iter().copied().cycle().take(len).collect();
    let b32: Vec<Complex32> = base_b32.iter().copied().cycle().take(len).collect();
    let chunked32 = replay(&plan, len, &[(&a32, 1), (&b32, 1)]);
    let scalar32 = replay(&plan, len, &[(&gapped(&a32), 2), (&b32, 1)]);
    let want32: Vec<Complex32> = a32
        .iter()
        .zip(&b32)
        .map(|(&a, &b)| robust_complex_divide_f32(a, b))
        .collect();
    assert_complex_bits_eq(&chunked32, &want32, "c32 robust divide vs direct");
    assert_complex_bits_eq(&chunked32, &scalar32, "c32 robust divide vs scalar");
    assert!(chunked32[0].re.is_finite() && chunked32[0].im.is_finite());
    assert!(chunked32[1].re.is_finite() && chunked32[1].im.is_finite());
}

#[test]
fn complex_chunked_replay_handles_broadcast_multi_output_and_uninit() {
    let (rows, cols) = (530usize, 3usize);
    let dims = [rows, cols];
    let col_major = [1isize, rows as isize];
    let broadcast_row = [0isize, 1isize];
    let gap = rows + 2;
    let padded_strides = [1isize, gap as isize];

    let row: Vec<Complex64> = (0..cols)
        .map(|c| Complex64::new(c as f64 + 1.5, -(c as f64) - 0.5))
        .collect();
    let mat: Vec<Complex64> = (0..rows * cols)
        .map(|i| Complex64::new((i % 23) as f64 * 0.25, (i % 13) as f64 * 0.5 - 2.0))
        .collect();

    // Outputs: [0 (broadcast pass-through), 2 (conj(0)*1), 3 (2 - 1)]
    let plan = FusedPlan::new(
        2,
        vec![0, 3, 4],
        vec![
            FusedInst::new(FusedOp::Conj, [0]),
            FusedInst::new(FusedOp::Multiply, [2, 1]),
            FusedInst::new(FusedOp::Subtract, [3, 1]),
        ],
    );

    // Typed initialized multi-output with distinct outer strides.
    let mut out0 = vec![Complex64::new(0.0, 0.0); rows * cols];
    let mut out1 = vec![Complex64::new(0.0, 0.0); gap * cols];
    let mut out2 = vec![Complex64::new(0.0, 0.0); rows * cols];
    {
        let inputs = [
            StridedView::new(&row, &dims, &broadcast_row, 0).unwrap(),
            StridedView::new(&mat, &dims, &col_major, 0).unwrap(),
        ];
        let mut dests = [
            StridedViewMut::new(&mut out0, &dims, &col_major, 0).unwrap(),
            StridedViewMut::new(&mut out1, &dims, &padded_strides, 0).unwrap(),
            StridedViewMut::new(&mut out2, &dims, &col_major, 0).unwrap(),
        ];
        fused_elementwise_into(&mut dests, &inputs, &plan, Exec::serial()).unwrap();
    }

    // Erased initialized and uninitialized multi-output.
    let erased = ErasedFusedPlan::compile(KernelDType::C64, plan).unwrap();
    let mut e_out0 = vec![Complex64::new(0.0, 0.0); rows * cols];
    let mut e_out1 = vec![Complex64::new(0.0, 0.0); gap * cols];
    let mut e_out2 = vec![Complex64::new(0.0, 0.0); rows * cols];
    {
        let r0 = ErasedRawStridedRef::from_slice(&row, &dims, &broadcast_row, 0).unwrap();
        let r1 = ErasedRawStridedRef::from_slice(&mat, &dims, &col_major, 0).unwrap();
        let mut dests = [
            ErasedRawStridedMut::from_slice_mut(&mut e_out0, &dims, &col_major, 0).unwrap(),
            ErasedRawStridedMut::from_slice_mut(&mut e_out1, &dims, &padded_strides, 0).unwrap(),
            ErasedRawStridedMut::from_slice_mut(&mut e_out2, &dims, &col_major, 0).unwrap(),
        ];
        erased
            .execute_outputs(&mut dests, &[r0, r1], Exec::serial())
            .unwrap();
    }

    let mut u_out0 = vec![MaybeUninit::<Complex64>::uninit(); rows * cols];
    let mut u_out1 = vec![MaybeUninit::<Complex64>::uninit(); gap * cols];
    let mut u_out2 = vec![MaybeUninit::<Complex64>::uninit(); rows * cols];
    {
        let r0 = ErasedRawStridedRef::from_slice(&row, &dims, &broadcast_row, 0).unwrap();
        let r1 = ErasedRawStridedRef::from_slice(&mat, &dims, &col_major, 0).unwrap();
        let ptrs = [
            ErasedRawStridedPtr::from_ref(&r0),
            ErasedRawStridedPtr::from_ref(&r1),
        ];
        let mut dests = [
            ErasedRawStridedUninitMut::from_uninit_slice(&mut u_out0, &dims, &col_major, 0)
                .unwrap(),
            ErasedRawStridedUninitMut::from_uninit_slice(&mut u_out1, &dims, &padded_strides, 0)
                .unwrap(),
            ErasedRawStridedUninitMut::from_uninit_slice(&mut u_out2, &dims, &col_major, 0)
                .unwrap(),
        ];
        erased
            .execute_outputs_uninit(&mut dests, &ptrs, Exec::serial())
            .unwrap();
    }

    for (c, &row_val) in row.iter().enumerate() {
        for r in 0..rows {
            let idx = c * rows + r;
            let pidx = c * gap + r;
            let want0 = row_val;
            let want1 = row_val.conj() * mat[idx];
            let want2 = want1 - mat[idx];
            assert_eq!(out0[idx].bits(), want0.bits());
            assert_eq!(out1[pidx].bits(), want1.bits());
            assert_eq!(out2[idx].bits(), want2.bits());
            assert_eq!(e_out0[idx].bits(), want0.bits());
            assert_eq!(e_out1[pidx].bits(), want1.bits());
            assert_eq!(e_out2[idx].bits(), want2.bits());
            // SAFETY: `execute_outputs_uninit` returned `Ok` and initialized every
            // reachable element of each destination layout.
            unsafe {
                assert_eq!(u_out0[idx].assume_init().bits(), want0.bits());
                assert_eq!(u_out1[pidx].assume_init().bits(), want1.bits());
                assert_eq!(u_out2[idx].assume_init().bits(), want2.bits());
            }
        }
    }
}

#[test]
fn complex_chunked_replay_handles_rank_zero_and_fallback_strides() {
    // Rank-zero multi-output.
    let dims0: [usize; 0] = [];
    let a = [Complex32::new(2.0, -3.0)];
    let plan0 = FusedPlan::new(1, vec![0, 1], vec![FusedInst::new(FusedOp::Conj, [0])]);
    let mut p0 = [Complex32::new(0.0, 0.0); 1];
    let mut p1 = [Complex32::new(0.0, 0.0); 1];
    {
        let views = [StridedView::new(&a, &dims0, &[], 0).unwrap()];
        let mut dests = [
            StridedViewMut::new(&mut p0, &dims0, &[], 0).unwrap(),
            StridedViewMut::new(&mut p1, &dims0, &[], 0).unwrap(),
        ];
        fused_elementwise_into(&mut dests, &views, &plan0, Exec::serial()).unwrap();
    }
    assert_eq!(p0[0].bits(), a[0].bits());
    assert_eq!(p1[0].bits(), a[0].conj().bits());

    // Differing output inner strides fall back to per-element interpreter.
    let (rows, cols) = (4usize, 66usize);
    let dims = [rows, cols];
    let col_major = [1isize, rows as isize];
    let row_major = [cols as isize, 1isize];
    let input: Vec<Complex32> = (0..rows * cols)
        .map(|i| Complex32::new(i as f32 * 0.25, -(i as f32) * 0.5))
        .collect();
    let mut out_col = vec![Complex32::new(0.0, 0.0); rows * cols];
    let mut out_row = vec![Complex32::new(0.0, 0.0); rows * cols];
    {
        let views = [StridedView::new(&input, &dims, &col_major, 0).unwrap()];
        let mut dests = [
            StridedViewMut::new(&mut out_col, &dims, &col_major, 0).unwrap(),
            StridedViewMut::new(&mut out_row, &dims, &row_major, 0).unwrap(),
        ];
        fused_elementwise_into(&mut dests, &views, &plan0, Exec::serial()).unwrap();
    }
    for r in 0..rows {
        for c in 0..cols {
            let src = input[c * rows + r];
            assert_eq!(out_col[c * rows + r].bits(), src.bits());
            assert_eq!(out_row[r * cols + c].bits(), src.conj().bits());
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn complex_chunked_replay_parallel_pool_matches_reference() {
    use strided_basic::Pool;
    use threadteam::{DispatchKind, WidthCosts};

    let cheap = WidthCosts::flat(std::time::Duration::from_nanos(100));
    let costs = threadteam::DispatchCosts::for_class(threadteam::HostClass::Generic)
        .with(DispatchKind::Team, cheap)
        .with(DispatchKind::InPool, cheap)
        .with(DispatchKind::Outside, cheap);
    let pool = Pool::builder()
        .dispatch_costs(costs)
        .threads(2)
        .build()
        .unwrap();

    let len = (1 << 16) + 65;
    let a = [Complex64::new(1.5, -0.75)];
    let b: Vec<Complex64> = (0..len)
        .map(|i| Complex64::new((i % 29) as f64 - 14.0, (i % 13) as f64 * 0.25))
        .collect();
    let plan = FusedPlan::new(
        2,
        vec![0, 4],
        vec![
            FusedInst::new(FusedOp::Conj, [0]),
            FusedInst::new(FusedOp::Multiply, [2, 1]),
            FusedInst::new(FusedOp::Subtract, [3, 1]),
        ],
    );
    let erased = ErasedFusedPlan::compile(KernelDType::C64, plan).unwrap();
    let dims = [len];
    let unit = [1isize];
    let broadcast = [0isize];
    let mut pass_through = vec![MaybeUninit::<Complex64>::uninit(); len];
    let mut out = vec![MaybeUninit::<Complex64>::uninit(); len];

    let exec = Exec::new(&pool, 2).unwrap();
    assert_eq!(exec.budget().get(), 2);
    let root = exec.ledger_root().unwrap();
    {
        let a_ref = ErasedRawStridedRef::from_slice(&a, &dims, &broadcast, 0).unwrap();
        let b_ref = ErasedRawStridedRef::from_slice(&b, &dims, &unit, 0).unwrap();
        let pointers = [
            ErasedRawStridedPtr::from_ref(&a_ref),
            ErasedRawStridedPtr::from_ref(&b_ref),
        ];
        let mut dests = [
            ErasedRawStridedUninitMut::from_uninit_slice(&mut pass_through, &dims, &unit, 0)
                .unwrap(),
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &dims, &unit, 0).unwrap(),
        ];
        erased
            .execute_outputs_uninit(&mut dests, &pointers, exec)
            .unwrap();
    }
    assert!(threadteam::ledger::max_live(root) <= 2);

    let a_conj = a[0].conj();
    for index in 0..len {
        // SAFETY: `execute_outputs_uninit` returned `Ok` and initialized every
        // slot in `[len]`/`[1]`.
        let got_pass = unsafe { pass_through[index].assume_init() };
        let got_out = unsafe { out[index].assume_init() };
        let want_out = a_conj * b[index] - b[index];
        assert_eq!(got_pass.bits(), a[0].bits(), "pass-through {index}");
        assert_eq!(got_out.bits(), want_out.bits(), "output {index}");
    }
}

/// Fused `Expm1`/`Log1p` (single-op specialization and chunked replay) must
/// equal the shared `strided-basic` helpers and an unfused `map_into` pass bit
/// for bit, including tiny, near `-1`, large, signed-zero, NaN, and infinite
/// inputs.
fn check_expm1_log1p_fused_vs_unfused<T>(
    values: &[T],
    expm1: fn(T) -> T,
    log1p: fn(T) -> T,
    tag: &str,
) where
    T: FusedScalar + ComplexBits,
{
    let len = values.len();
    let gapped_values = gapped(values);
    let dims = [len];
    let unit = [1isize];
    for (op, apply) in [
        (FusedOp::Expm1, expm1 as fn(T) -> T),
        (FusedOp::Log1p, log1p as fn(T) -> T),
    ] {
        let unfused: Vec<T> = values.iter().map(|&x| apply(x)).collect();

        let mut mapped = vec![values[0]; len];
        {
            let src: StridedView<'_, T> = StridedView::new(values, &dims, &unit, 0).unwrap();
            let mut dest: StridedViewMut<'_, T> =
                StridedViewMut::new(&mut mapped, &dims, &unit, 0).unwrap();
            strided_basic::map_into(&mut dest, &src, |x: T| apply(x), Exec::serial()).unwrap();
        }
        assert_complex_bits_eq(&mapped, &unfused, &format!("{tag} unfused map_into {op:?}"));

        let single = FusedPlan::new(1, vec![1], vec![FusedInst::new(op, [0])]);
        let fused_single = replay(&single, len, &[(values, 1)]);
        assert_complex_bits_eq(
            &fused_single,
            &unfused,
            &format!("{tag} fused single {op:?}"),
        );

        let chunked_plan = unspecialized_complex(op, 1);
        let fused_chunked = replay(&chunked_plan, len, &[(values, 1)]);
        let fused_scalar = replay(&chunked_plan, len, &[(&gapped_values, 2)]);
        assert_complex_bits_eq(
            &fused_chunked,
            &unfused,
            &format!("{tag} fused chunked {op:?}"),
        );
        assert_complex_bits_eq(
            &fused_scalar,
            &unfused,
            &format!("{tag} fused scalar {op:?}"),
        );
    }
}

#[test]
fn fused_complex_expm1_log1p_matches_unfused_helpers_c64() {
    let near_one = 2.0_f64.powi(-20);
    let base = [
        Complex64::new(1.0e-20, 0.0),
        Complex64::new(0.0, 1.0e-20),
        Complex64::new(1.0e-20, 1.0e-20),
        Complex64::new(-1.0, 1.0e-8),
        Complex64::new(-1.0 + near_one, near_one),
        Complex64::new(-1.0, 1.0e-300),
        Complex64::new(1.5, 2.5),
        Complex64::new(100.0, 0.75),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, -0.0),
        Complex64::new(-0.0, 0.0),
        Complex64::new(-0.0, -0.0),
        Complex64::new(-1.0, 0.0),
        Complex64::new(-1.0, -0.0),
        Complex64::new(f64::INFINITY, 0.0),
        Complex64::new(f64::NEG_INFINITY, 1.0),
        Complex64::new(0.0, f64::INFINITY),
        Complex64::new(1.0, f64::NAN),
        Complex64::new(f64::NAN, 0.0),
    ];
    let values: Vec<Complex64> = base.iter().copied().cycle().take(530).collect();
    check_expm1_log1p_fused_vs_unfused(&values, complex_expm1_f64, complex_log1p_f64, "c64");
}

#[test]
fn fused_complex_expm1_log1p_matches_unfused_helpers_c32() {
    let near_one = 2.0_f32.powi(-10);
    let base = [
        Complex32::new(1.0e-10, 0.0),
        Complex32::new(0.0, 1.0e-10),
        Complex32::new(-1.0, 1.0e-4),
        Complex32::new(-1.0 + near_one, near_one),
        Complex32::new(-1.0, 1.0e-30),
        Complex32::new(1.5, 2.5),
        Complex32::new(0.0, 0.0),
        Complex32::new(-0.0, -0.0),
        Complex32::new(-1.0, -0.0),
        Complex32::new(f32::INFINITY, 0.0),
        Complex32::new(f32::NEG_INFINITY, 1.0),
        Complex32::new(1.0, f32::NAN),
    ];
    let values: Vec<Complex32> = base.iter().copied().cycle().take(530).collect();
    check_expm1_log1p_fused_vs_unfused(&values, complex_expm1_f32, complex_log1p_f32, "c32");
}
