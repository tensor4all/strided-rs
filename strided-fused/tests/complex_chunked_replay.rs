// Exercises complex chunked replay for Complex32 and Complex64; reduced dtype
// sets without both complex features skip this binary.
#![cfg(all(feature = "dtype-c64", feature = "dtype-c32"))]
//! Bitwise equality tests for the complex `(re, im)` chunked replay against
//! the per-element interpreter (tensor4all/strided-rs#528).

use core::mem::MaybeUninit;
use num_complex::{Complex, Complex32, Complex64};
use num_traits::Float;
use std::hint::black_box;
use strided_basic::{
    zip_map2_into, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut, Exec,
    KernelDType, KernelStorageElement, StridedView, StridedViewMut,
};
use strided_fused::{
    fused_elementwise_into, ErasedFusedPlan, FusedInst, FusedOp, FusedPlan, FusedScalar,
};

/// Test length spanning two full 512-element complex chunks plus a ragged tail,
/// large enough to cover every pair of the 22 special values (484 pairs).
const SPECIAL_LEN: usize = 1061;

trait ComplexBits: Copy {
    type Raw: Eq + std::fmt::Debug;
    fn re_bits(self) -> Self::Raw;
    fn im_bits(self) -> Self::Raw;
    fn re_is_nan(self) -> bool;
    fn im_is_nan(self) -> bool;
}

impl ComplexBits for Complex32 {
    type Raw = u32;

    fn re_bits(self) -> u32 {
        self.re.to_bits()
    }

    fn im_bits(self) -> u32 {
        self.im.to_bits()
    }

    fn re_is_nan(self) -> bool {
        self.re.is_nan()
    }

    fn im_is_nan(self) -> bool {
        self.im.is_nan()
    }
}

impl ComplexBits for Complex64 {
    type Raw = u64;

    fn re_bits(self) -> u64 {
        self.re.to_bits()
    }

    fn im_bits(self) -> u64 {
        self.im.to_bits()
    }

    fn re_is_nan(self) -> bool {
        self.re.is_nan()
    }

    fn im_is_nan(self) -> bool {
        self.im.is_nan()
    }
}

trait TestComplex: FusedScalar + KernelStorageElement + ComplexBits + std::fmt::Debug {
    type Real: Float;
    fn dtype() -> KernelDType;
    fn special_values() -> Vec<Self>;
}

fn build_special_values<F: Float>(big: F, tiny: F) -> Vec<Complex<F>> {
    let f = |v: f64| F::from(v).unwrap();
    let zero = F::zero();
    let neg_zero = -F::zero();
    let inf = F::infinity();
    let neg_inf = F::neg_infinity();
    let nan = black_box(F::nan());
    let neg_nan = black_box(-nan);
    let raw = [
        Complex::new(f(1.5), f(-0.75)),
        Complex::new(f(-2.25), f(3.5)),
        Complex::new(f(0.5), f(0.25)),
        Complex::new(f(3.0), f(4.0)),
        Complex::new(f(4.0), f(-3.0)),
        Complex::new(zero, zero),
        Complex::new(neg_zero, zero),
        Complex::new(zero, neg_zero),
        Complex::new(neg_zero, neg_zero),
        Complex::new(inf, zero),
        Complex::new(neg_inf, f(1.0)),
        Complex::new(f(1.0), inf),
        Complex::new(zero, neg_inf),
        Complex::new(inf, neg_inf),
        Complex::new(neg_inf, neg_inf),
        Complex::new(nan, zero),
        Complex::new(neg_nan, f(1.0)),
        Complex::new(f(1.0), nan),
        Complex::new(zero, neg_nan),
        Complex::new(nan, neg_nan),
        Complex::new(big, tiny),
        Complex::new(tiny, -big),
    ];
    raw.into_iter().map(black_box).collect()
}

impl TestComplex for Complex64 {
    type Real = f64;

    fn dtype() -> KernelDType {
        KernelDType::C64
    }

    fn special_values() -> Vec<Self> {
        build_special_values(f64::MAX * 0.6, f64::MIN_POSITIVE)
    }
}

impl TestComplex for Complex32 {
    type Real = f32;

    fn dtype() -> KernelDType {
        KernelDType::C32
    }

    fn special_values() -> Vec<Self> {
        build_special_values(f32::MAX * 0.6, f32::MIN_POSITIVE)
    }
}

/// Bitwise equality on every finite, infinite, and signed-zero component; when
/// both sides are NaN, accept any NaN payload/sign (IEEE 754 / Rust RFC 3514
/// leave NaN payload selection unspecified when a binary op receives two NaNs,
/// e.g. `ar*bi + ai*br` on `(nan, -nan)`). Single-NaN sign preservation is
/// additionally asserted strictly with `assert_complex_raw_bits_eq`.
fn assert_complex_bits_eq<T: ComplexBits + std::fmt::Debug>(got: &[T], want: &[T], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.re_is_nan() {
            assert!(
                g.re_is_nan(),
                "{what}: element {index} re: got {g:?} vs want {w:?}"
            );
        } else {
            assert_eq!(
                g.re_bits(),
                w.re_bits(),
                "{what}: element {index} re: got {g:?} vs want {w:?}"
            );
        }
        if w.im_is_nan() {
            assert!(
                g.im_is_nan(),
                "{what}: element {index} im: got {g:?} vs want {w:?}"
            );
        } else {
            assert_eq!(
                g.im_bits(),
                w.im_bits(),
                "{what}: element {index} im: got {g:?} vs want {w:?}"
            );
        }
    }
}

/// Strict raw bit equality including NaN sign and payload bits.
fn assert_complex_raw_bits_eq<T: ComplexBits + std::fmt::Debug>(got: &[T], want: &[T], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            (g.re_bits(), g.im_bits()),
            (w.re_bits(), w.im_bits()),
            "{what}: element {index}: got {g:?} vs want {w:?}"
        );
    }
}

/// Lay out `values` with stride 2 so `block_replay_eligible` declines the block
/// and forces the per-element interpreter.
fn gapped<T: Copy>(values: &[T]) -> Vec<T> {
    let mut buffer = vec![values[0]; values.len() * 2 - 1];
    for (index, &v) in values.iter().enumerate() {
        buffer[index * 2] = v;
    }
    buffer
}

/// A two-output plan `[0, arity]` executing `op` directly on inputs `0..arity`.
/// Having two outputs bypasses `try_static_specialization` without altering
/// input 0's sign bits or NaNs before `op` sees them.
fn direct_op_plan(op: FusedOp, arity: usize) -> FusedPlan {
    FusedPlan::new(arity, [0, arity], [FusedInst::new(op, 0..arity)])
}

fn replay_multi<T: FusedScalar>(
    plan: &FusedPlan,
    len: usize,
    operands: &[(&[T], isize)],
) -> Vec<Vec<T>> {
    let dims = [len];
    let views: Vec<StridedView<'_, T>> = operands
        .iter()
        .map(|(data, stride)| StridedView::new(data, &dims, &[*stride], 0).unwrap())
        .collect();
    let mut outputs: Vec<Vec<T>> = (0..plan.outputs.len())
        .map(|_| vec![operands[0].0[0]; len])
        .collect();
    {
        let mut dests: Vec<StridedViewMut<'_, T>> = outputs
            .iter_mut()
            .map(|data| StridedViewMut::new(data, &dims, &[1isize], 0).unwrap())
            .collect();
        fused_elementwise_into(&mut dests, &views, plan, Exec::serial()).unwrap();
    }
    outputs
}

fn replay_multi_uninit<T: TestComplex>(
    plan: &FusedPlan,
    len: usize,
    operands: &[(&[T], isize)],
) -> Vec<Vec<T>> {
    let dims = [len];
    let erased = ErasedFusedPlan::compile(T::dtype(), plan.clone()).unwrap();
    let stride_arrays: Vec<[isize; 1]> = operands.iter().map(|(_, stride)| [*stride]).collect();
    let refs: Vec<ErasedRawStridedRef<'_>> = operands
        .iter()
        .zip(&stride_arrays)
        .map(|((data, _), stride)| ErasedRawStridedRef::from_slice(data, &dims, stride, 0).unwrap())
        .collect();
    let ptrs: Vec<ErasedRawStridedPtr<'_>> =
        refs.iter().map(ErasedRawStridedPtr::from_ref).collect();
    let mut outputs: Vec<Vec<MaybeUninit<T>>> = (0..plan.outputs.len())
        .map(|_| vec![MaybeUninit::<T>::uninit(); len])
        .collect();
    {
        let mut dests: Vec<ErasedRawStridedUninitMut<'_>> = outputs
            .iter_mut()
            .map(|buf| {
                ErasedRawStridedUninitMut::from_uninit_slice(buf, &dims, &[1isize], 0).unwrap()
            })
            .collect();
        erased
            .execute_outputs_uninit(&mut dests, &ptrs, Exec::serial())
            .unwrap();
    }
    outputs
        .into_iter()
        .map(|buf| {
            buf.into_iter()
                // SAFETY: `execute_outputs_uninit` returned `Ok`, initializing every slot.
                .map(|slot| unsafe { slot.assume_init() })
                .collect()
        })
        .collect()
}

fn make_unary_input<T: TestComplex>(len: usize) -> Vec<T> {
    let vals = T::special_values();
    (0..len).map(|i| vals[i % vals.len()]).collect()
}

fn make_binary_inputs<T: TestComplex>(len: usize) -> (Vec<T>, Vec<T>) {
    let vals = T::special_values();
    let n = vals.len();
    let a = (0..len).map(|i| vals[i % n]).collect();
    let b = (0..len).map(|i| vals[(i / n) % n]).collect();
    (a, b)
}

fn make_ternary_inputs<T: TestComplex>(len: usize) -> (Vec<T>, Vec<T>, Vec<T>) {
    let vals = T::special_values();
    let n = vals.len();
    let a = (0..len).map(|i| vals[i % n]).collect();
    let b = (0..len).map(|i| vals[(i / n) % n]).collect();
    let c = (0..len).map(|i| vals[(i * 7 + 3) % n]).collect();
    (a, b, c)
}

fn check_unary_op<T: TestComplex>(op: FusedOp) {
    let a = make_unary_input::<T>(SPECIAL_LEN);
    let gapped_a = gapped(&a);
    let plan = direct_op_plan(op, 1);

    let chunked = replay_multi(&plan, SPECIAL_LEN, &[(&a, 1)]);
    let uninit = replay_multi_uninit(&plan, SPECIAL_LEN, &[(&a, 1)]);
    let scalar = replay_multi(&plan, SPECIAL_LEN, &[(&gapped_a, 2)]);

    assert_complex_bits_eq(&chunked[0], &a, &format!("{op:?} pass-through"));
    assert_complex_bits_eq(
        &chunked[1],
        &scalar[1],
        &format!("{op:?} chunked vs interpreter"),
    );
    assert_complex_bits_eq(&uninit[0], &a, &format!("{op:?} uninit pass-through"));
    assert_complex_bits_eq(
        &uninit[1],
        &scalar[1],
        &format!("{op:?} uninit vs interpreter"),
    );
}

fn check_binary_op<T: TestComplex>(op: FusedOp) {
    let (a, b) = make_binary_inputs::<T>(SPECIAL_LEN);
    let gapped_a = gapped(&a);
    let plan = direct_op_plan(op, 2);

    let chunked = replay_multi(&plan, SPECIAL_LEN, &[(&a, 1), (&b, 1)]);
    let uninit = replay_multi_uninit(&plan, SPECIAL_LEN, &[(&a, 1), (&b, 1)]);
    let scalar = replay_multi(&plan, SPECIAL_LEN, &[(&gapped_a, 2), (&b, 1)]);

    assert_complex_bits_eq(&chunked[0], &a, &format!("{op:?} pass-through"));
    assert_complex_bits_eq(
        &chunked[1],
        &scalar[1],
        &format!("{op:?} chunked vs interpreter"),
    );
    assert_complex_bits_eq(&uninit[0], &a, &format!("{op:?} uninit pass-through"));
    assert_complex_bits_eq(
        &uninit[1],
        &scalar[1],
        &format!("{op:?} uninit vs interpreter"),
    );
}

fn check_ternary_op<T: TestComplex>(op: FusedOp) {
    let (a, b, c) = make_ternary_inputs::<T>(SPECIAL_LEN);
    let gapped_a = gapped(&a);
    let plan = direct_op_plan(op, 3);

    let chunked = replay_multi(&plan, SPECIAL_LEN, &[(&a, 1), (&b, 1), (&c, 1)]);
    let uninit = replay_multi_uninit(&plan, SPECIAL_LEN, &[(&a, 1), (&b, 1), (&c, 1)]);
    let scalar = replay_multi(&plan, SPECIAL_LEN, &[(&gapped_a, 2), (&b, 1), (&c, 1)]);

    assert_complex_bits_eq(&chunked[0], &a, &format!("{op:?} pass-through"));
    assert_complex_bits_eq(
        &chunked[1],
        &scalar[1],
        &format!("{op:?} chunked vs interpreter"),
    );
    assert_complex_bits_eq(&uninit[0], &a, &format!("{op:?} uninit pass-through"));
    assert_complex_bits_eq(
        &uninit[1],
        &scalar[1],
        &format!("{op:?} uninit vs interpreter"),
    );
}

// One dedicated bitwise test per FusedOp (all 20 ops), covering both Complex64 and Complex32.

#[test]
fn complex_chunked_bitwise_add() {
    check_binary_op::<Complex64>(FusedOp::Add);
    check_binary_op::<Complex32>(FusedOp::Add);
}

#[test]
fn complex_chunked_bitwise_subtract() {
    check_binary_op::<Complex64>(FusedOp::Subtract);
    check_binary_op::<Complex32>(FusedOp::Subtract);
}

#[test]
fn complex_chunked_bitwise_multiply() {
    check_binary_op::<Complex64>(FusedOp::Multiply);
    check_binary_op::<Complex32>(FusedOp::Multiply);
}

#[test]
fn complex_chunked_bitwise_negate() {
    check_unary_op::<Complex64>(FusedOp::Negate);
    check_unary_op::<Complex32>(FusedOp::Negate);
}

#[test]
fn complex_chunked_bitwise_conj() {
    check_unary_op::<Complex64>(FusedOp::Conj);
    check_unary_op::<Complex32>(FusedOp::Conj);
}

#[test]
fn complex_chunked_bitwise_divide() {
    check_binary_op::<Complex64>(FusedOp::Divide);
    check_binary_op::<Complex32>(FusedOp::Divide);
}

#[test]
fn complex_chunked_bitwise_abs() {
    check_unary_op::<Complex64>(FusedOp::Abs);
    check_unary_op::<Complex32>(FusedOp::Abs);
}

#[test]
fn complex_chunked_bitwise_maximum() {
    check_binary_op::<Complex64>(FusedOp::Maximum);
    check_binary_op::<Complex32>(FusedOp::Maximum);
}

#[test]
fn complex_chunked_bitwise_minimum() {
    check_binary_op::<Complex64>(FusedOp::Minimum);
    check_binary_op::<Complex32>(FusedOp::Minimum);
}

#[test]
fn complex_chunked_bitwise_clamp() {
    check_ternary_op::<Complex64>(FusedOp::Clamp);
    check_ternary_op::<Complex32>(FusedOp::Clamp);
}

#[test]
fn complex_chunked_bitwise_exp() {
    check_unary_op::<Complex64>(FusedOp::Exp);
    check_unary_op::<Complex32>(FusedOp::Exp);
}

#[test]
fn complex_chunked_bitwise_log() {
    check_unary_op::<Complex64>(FusedOp::Log);
    check_unary_op::<Complex32>(FusedOp::Log);
}

#[test]
fn complex_chunked_bitwise_sin() {
    check_unary_op::<Complex64>(FusedOp::Sin);
    check_unary_op::<Complex32>(FusedOp::Sin);
}

#[test]
fn complex_chunked_bitwise_cos() {
    check_unary_op::<Complex64>(FusedOp::Cos);
    check_unary_op::<Complex32>(FusedOp::Cos);
}

#[test]
fn complex_chunked_bitwise_tanh() {
    check_unary_op::<Complex64>(FusedOp::Tanh);
    check_unary_op::<Complex32>(FusedOp::Tanh);
}

#[test]
fn complex_chunked_bitwise_sqrt() {
    check_unary_op::<Complex64>(FusedOp::Sqrt);
    check_unary_op::<Complex32>(FusedOp::Sqrt);
}

#[test]
fn complex_chunked_bitwise_rsqrt() {
    check_unary_op::<Complex64>(FusedOp::Rsqrt);
    check_unary_op::<Complex32>(FusedOp::Rsqrt);
}

#[test]
fn complex_chunked_bitwise_pow() {
    check_binary_op::<Complex64>(FusedOp::Pow);
    check_binary_op::<Complex32>(FusedOp::Pow);
}

#[test]
fn complex_chunked_bitwise_expm1() {
    check_unary_op::<Complex64>(FusedOp::Expm1);
    check_unary_op::<Complex32>(FusedOp::Expm1);
}

#[test]
fn complex_chunked_bitwise_log1p() {
    check_unary_op::<Complex64>(FusedOp::Log1p);
    check_unary_op::<Complex32>(FusedOp::Log1p);
}

/// The 5-op chain from issue #528: `((x*y + z) + x)*z + y`.
fn issue_528_chain() -> FusedPlan {
    FusedPlan::new(
        3,
        [7],
        [
            FusedInst::new(FusedOp::Multiply, [0, 1]),
            FusedInst::new(FusedOp::Add, [3, 2]),
            FusedInst::new(FusedOp::Add, [4, 0]),
            FusedInst::new(FusedOp::Multiply, [5, 2]),
            FusedInst::new(FusedOp::Add, [6, 1]),
        ],
    )
}

fn check_issue_528_chain<T>()
where
    T: TestComplex + Default + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
{
    let plan = issue_528_chain();
    for len in [1usize, 63, 64, 511, 512, 513, SPECIAL_LEN] {
        let (x, y, z) = make_ternary_inputs::<T>(len);
        let gapped_x = gapped(&x);

        let chunked = replay_multi(&plan, len, &[(&x, 1), (&y, 1), (&z, 1)]);
        let uninit = replay_multi_uninit(&plan, len, &[(&x, 1), (&y, 1), (&z, 1)]);
        let scalar = replay_multi(&plan, len, &[(&gapped_x, 2), (&y, 1), (&z, 1)]);

        // Also compare against five separate `zip_map2_into` passes.
        fn view<T>(s: &[T]) -> StridedView<'_, T> {
            StridedView::new(s, &[s.len()], &[1], 0).unwrap()
        }
        let (mut t1, mut t2) = (vec![T::default(); len], vec![T::default(); len]);
        let zip = |dst: &mut [T], a: &[T], b: &[T], f: fn(T, T) -> T| {
            let mut d = StridedViewMut::new(dst, &[len], &[1], 0).unwrap();
            zip_map2_into(&mut d, &view(a), &view(b), f, Exec::serial()).unwrap();
        };
        zip(&mut t1, &x, &y, |a, b| a * b);
        zip(&mut t2, &t1, &z, |a, b| a + b);
        zip(&mut t1, &t2, &x, |a, b| a + b);
        zip(&mut t2, &t1, &z, |a, b| a * b);
        zip(&mut t1, &t2, &y, |a, b| a + b);

        assert_complex_bits_eq(
            &chunked[0],
            &scalar[0],
            &format!("5-op chain len={len} chunked vs interpreter"),
        );
        assert_complex_bits_eq(
            &uninit[0],
            &scalar[0],
            &format!("5-op chain len={len} uninit vs interpreter"),
        );
        assert_complex_bits_eq(
            &chunked[0],
            &t1,
            &format!("5-op chain len={len} chunked vs 5x zip_map2_into"),
        );
    }
}

#[test]
fn complex_chunked_bitwise_issue_528_five_op_chain() {
    check_issue_528_chain::<Complex64>();
    check_issue_528_chain::<Complex32>();
}

/// Verify `FusedOp::Subtract` in a multi-op complex chain preserves NaN sign
/// bits (i.e. componentwise `a - b`, not `Negate + Add`).
#[test]
fn complex_chunked_subtract_chain_and_nan_sign() {
    let plan = FusedPlan::new(
        3,
        [7],
        [
            FusedInst::new(FusedOp::Multiply, [0, 1]),
            FusedInst::new(FusedOp::Add, [3, 2]),
            FusedInst::new(FusedOp::Subtract, [4, 0]),
            FusedInst::new(FusedOp::Multiply, [5, 2]),
            FusedInst::new(FusedOp::Add, [6, 1]),
        ],
    );
    for (label, ok) in [
        ("c64", {
            let (x, y, z) = make_ternary_inputs::<Complex64>(SPECIAL_LEN);
            let gapped_x = gapped(&x);
            let chunked = replay_multi(&plan, SPECIAL_LEN, &[(&x, 1), (&y, 1), (&z, 1)]);
            let scalar = replay_multi(&plan, SPECIAL_LEN, &[(&gapped_x, 2), (&y, 1), (&z, 1)]);
            assert_complex_bits_eq(&chunked[0], &scalar[0], "c64 subtract chain");
            true
        }),
        ("c32", {
            let (x, y, z) = make_ternary_inputs::<Complex32>(SPECIAL_LEN);
            let gapped_x = gapped(&x);
            let chunked = replay_multi(&plan, SPECIAL_LEN, &[(&x, 1), (&y, 1), (&z, 1)]);
            let scalar = replay_multi(&plan, SPECIAL_LEN, &[(&gapped_x, 2), (&y, 1), (&z, 1)]);
            assert_complex_bits_eq(&chunked[0], &scalar[0], "c32 subtract chain");
            true
        }),
    ] {
        assert!(ok, "{label}");
    }

    // Direct check: `(1.0, 2.0) - (nan, -nan)` keeps NaN sign bits verbatim.
    let nan = black_box(f64::NAN);
    let neg_nan = black_box(-nan);
    let a = vec![Complex64::new(1.0, 2.0); 520];
    let b = vec![Complex64::new(nan, neg_nan); 520];
    let gapped_a = gapped(&a);
    let sub_plan = direct_op_plan(FusedOp::Subtract, 2);
    let got = replay_multi(&sub_plan, a.len(), &[(&a, 1), (&b, 1)]);
    let scalar = replay_multi(&sub_plan, a.len(), &[(&gapped_a, 2), (&b, 1)]);
    assert_complex_raw_bits_eq(&got[1], &scalar[1], "c64 subtract raw NaN bits");
    for (i, &v) in got[1].iter().enumerate() {
        assert!(v.re.is_nan() && !v.re.is_sign_negative(), "re sign at {i}");
        assert!(v.im.is_nan() && v.im.is_sign_negative(), "im sign at {i}");
    }
}

/// Broadcast stride-0 inputs and multi-output pass-through for complex plans.
#[test]
fn complex_chunked_broadcast_and_multi_output() {
    let len = 550;
    let a = [Complex64::new(2.5, -1.25)];
    let b: Vec<Complex64> = (0..len)
        .map(|i| Complex64::new((i % 13) as f64 - 6.0, (i % 7) as f64 * 0.5))
        .collect();
    let gapped_b = gapped(&b);
    let plan = FusedPlan::new(
        2,
        [0, 3],
        [
            FusedInst::new(FusedOp::Conj, [0]),
            FusedInst::new(FusedOp::Multiply, [2, 1]),
        ],
    );
    let chunked = replay_multi(&plan, len, &[(&a, 0), (&b, 1)]);
    let scalar = replay_multi(&plan, len, &[(&a, 0), (&gapped_b, 2)]);
    assert_complex_bits_eq(&chunked[0], &scalar[0], "broadcast pass-through");
    assert_complex_bits_eq(&chunked[1], &scalar[1], "broadcast conj*b");
}

#[cfg(feature = "parallel")]
#[test]
fn complex_chunked_parallel_matches_serial_bitwise() {
    use strided_basic::Pool;
    use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};

    let cheap = WidthCosts::flat(std::time::Duration::from_nanos(100));
    let costs = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, cheap)
        .with(DispatchKind::InPool, cheap)
        .with(DispatchKind::Outside, cheap);
    let pool = Pool::builder()
        .dispatch_costs(costs)
        .threads(2)
        .build()
        .unwrap();

    let len = (1 << 16) + 65;
    let (x, y, z) = make_ternary_inputs::<Complex64>(len);
    let plan = issue_528_chain();
    let dims = [len];
    let unit = [1isize];
    let views = [
        StridedView::new(&x, &dims, &unit, 0).unwrap(),
        StridedView::new(&y, &dims, &unit, 0).unwrap(),
        StridedView::new(&z, &dims, &unit, 0).unwrap(),
    ];

    let mut serial_out = vec![Complex64::default(); len];
    {
        let dest = StridedViewMut::new(&mut serial_out, &dims, &unit, 0).unwrap();
        fused_elementwise_into(&mut [dest], &views, &plan, Exec::serial()).unwrap();
    }

    let mut parallel_out = vec![Complex64::default(); len];
    {
        let dest = StridedViewMut::new(&mut parallel_out, &dims, &unit, 0).unwrap();
        let exec = Exec::new(&pool, 2).unwrap();
        fused_elementwise_into(&mut [dest], &views, &plan, exec).unwrap();
    }

    assert_complex_bits_eq(&parallel_out, &serial_out, "parallel vs serial c64 5-op");
}
