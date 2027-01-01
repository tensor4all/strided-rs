//! Probe for `scripts/check-runtime-simd-dispatch.py` (tensor4all/strided-rs#340).
//!
//! It runs one representative arithmetic body of each runtime-dispatched SIMD
//! path: a `map_into` square root (the path tenferro's `sqrt` takes), a
//! `zip_map2_into` sum, the contiguous-slice BLAS-1 kernels (`axpby`,
//! `conj_dot`, `squared_norm` for all four dtypes), the norm-reduction full
//! and sweep kernels, a chunk-replayed fused chain, the four-input fused
//! `sqrt`/`rsqrt` specialization, both softmax dtypes and the `f32`/`f64`
//! softmax row entries. A
//! baseline release build (no `-C target-cpu`) must hold AVX2 and AVX-512
//! versions of each body; the script checks that in the disassembly. Running the
//! binary checks only the results.

use num_complex::{Complex32, Complex64};
use strided_fused::{fused_elementwise_into, FusedInst, FusedOp, FusedPlan};
use strided_kernel::{
    abs_sum, axpby, conj_dot, map_into, norm, reduce, reduce_axis_into, squared_norm,
    zip_map2_into, ErasedRawStridedMut, ErasedRawStridedRef, ErasedReducePlan, Exec, KernelDType,
    ReduceOp, StridedView, StridedViewMut,
};

#[inline(always)]
fn select_max_f64(lhs: f64, rhs: f64) -> f64 {
    if (lhs > rhs) | lhs.is_nan() {
        lhs
    } else {
        rhs
    }
}

#[inline(always)]
fn select_min_f64(lhs: f64, rhs: f64) -> f64 {
    if (lhs < rhs) | lhs.is_nan() {
        lhs
    } else {
        rhs
    }
}

fn main() {
    let n = 4096;
    let x: Vec<f64> = (0..n)
        .map(|index| ((index % 64) * (index % 64)) as f64)
        .collect();
    let source = StridedView::<f64>::new(&x, &[n], &[1], 0).unwrap();

    let mut roots = vec![0.0f64; n];
    let mut dest = StridedViewMut::new(&mut roots, &[n], &[1], 0).unwrap();
    map_into(
        &mut dest,
        &source,
        |value: f64| value.sqrt(),
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(roots[67], 3.0);

    // Contiguous-slice BLAS-1 kernels (issue #514): runtime-dispatched axpby,
    // conjugate dot and squared norm for f32/f64/c32/c64.
    let mut axpby_y = vec![1.0f64; n];
    axpby(2.0f64, &x, 0.5f64, &mut axpby_y).unwrap();
    assert_eq!(axpby_y[3], 2.0 * x[3] + 0.5);
    let mut axpby_y_zero = vec![f64::NAN; n];
    axpby(2.0f64, &x, 0.0f64, &mut axpby_y_zero).unwrap();
    assert_eq!(axpby_y_zero[3], 2.0 * x[3]);
    let mut axpby_y_one = vec![1.0f64; n];
    axpby(2.0f64, &x, 1.0f64, &mut axpby_y_one).unwrap();
    assert_eq!(axpby_y_one[3], 2.0 * x[3] + 1.0);
    assert_eq!(
        conj_dot(&x, &x).unwrap(),
        x.iter().map(|v| v * v).sum::<f64>()
    );
    assert_eq!(squared_norm(&x), x.iter().map(|v| v * v).sum::<f64>());
    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let mut axpby_y32 = vec![1.0f32; n];
    axpby(2.0f32, &x32, 0.5f32, &mut axpby_y32).unwrap();
    assert_eq!(axpby_y32[3], 2.0 * x32[3] + 0.5);
    let mut axpby_y32_zero = vec![f32::NAN; n];
    axpby(2.0f32, &x32, 0.0f32, &mut axpby_y32_zero).unwrap();
    assert_eq!(axpby_y32_zero[3], 2.0 * x32[3]);
    let mut axpby_y32_one = vec![1.0f32; n];
    axpby(2.0f32, &x32, 1.0f32, &mut axpby_y32_one).unwrap();
    assert_eq!(axpby_y32_one[3], 2.0 * x32[3] + 1.0);
    assert!(conj_dot(&x32, &x32).unwrap() > 0.0);
    assert!(squared_norm(&x32) > 0.0);
    let xc: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((i % 13) as f64 * 0.25, (i % 7) as f64 * 0.5))
        .collect();
    let mut axpby_yc = vec![Complex64::new(1.0, -0.5); n];
    let alpha_c = Complex64::new(0.5, -0.25);
    let beta_c = Complex64::new(-1.0, 0.75);
    axpby(alpha_c, &xc, beta_c, &mut axpby_yc).unwrap();
    assert_eq!(
        axpby_yc[3],
        alpha_c * xc[3] + beta_c * Complex64::new(1.0, -0.5)
    );
    let mut axpby_yc_zero = vec![Complex64::new(f64::NAN, f64::INFINITY); n];
    axpby(alpha_c, &xc, Complex64::new(0.0, 0.0), &mut axpby_yc_zero).unwrap();
    assert_eq!(axpby_yc_zero[3], alpha_c * xc[3]);
    let mut axpby_yc_one = vec![Complex64::new(1.0, -0.5); n];
    axpby(alpha_c, &xc, Complex64::new(1.0, 0.0), &mut axpby_yc_one).unwrap();
    assert_eq!(axpby_yc_one[3], alpha_c * xc[3] + Complex64::new(1.0, -0.5));
    let dot_c = conj_dot(&xc, &xc).unwrap();
    assert!(dot_c.re > 0.0 && dot_c.im == 0.0);
    assert!(squared_norm(&xc) > 0.0);
    let xc32: Vec<Complex32> = xc
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();
    let mut axpby_yc32 = vec![Complex32::new(1.0, -0.5); n];
    let alpha_c32 = Complex32::new(0.5, -0.25);
    let beta_c32 = Complex32::new(-1.0, 0.75);
    axpby(alpha_c32, &xc32, beta_c32, &mut axpby_yc32).unwrap();
    assert_eq!(
        axpby_yc32[3],
        alpha_c32 * xc32[3] + beta_c32 * Complex32::new(1.0, -0.5)
    );
    let mut axpby_yc32_zero = vec![Complex32::new(f32::NAN, f32::INFINITY); n];
    axpby(
        alpha_c32,
        &xc32,
        Complex32::new(0.0, 0.0),
        &mut axpby_yc32_zero,
    )
    .unwrap();
    assert_eq!(axpby_yc32_zero[3], alpha_c32 * xc32[3]);
    let mut axpby_yc32_one = vec![Complex32::new(1.0, -0.5); n];
    axpby(
        alpha_c32,
        &xc32,
        Complex32::new(1.0, 0.0),
        &mut axpby_yc32_one,
    )
    .unwrap();
    assert_eq!(
        axpby_yc32_one[3],
        alpha_c32 * xc32[3] + Complex32::new(1.0, -0.5)
    );
    let dot_c32 = conj_dot(&xc32, &xc32).unwrap();
    assert!(dot_c32.re > 0.0 && dot_c32.im == 0.0);
    assert!(squared_norm(&xc32) > 0.0);

    let mut sums = vec![0.0f64; n];
    let mut dest = StridedViewMut::new(&mut sums, &[n], &[1], 0).unwrap();
    zip_map2_into(
        &mut dest,
        &source,
        &source,
        |a: f64, b: f64| a + b,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(sums[3], 18.0);

    // sqrt(x) * x + x: three instructions, so no static specialization takes the
    // plan and the contiguous block goes through the chunk replay.
    let plan = FusedPlan {
        input_count: 1,
        outputs: vec![3].into_iter().collect(),
        ops: vec![
            FusedInst::new(FusedOp::Sqrt, [0]),
            FusedInst::new(FusedOp::Multiply, [1, 0]),
            FusedInst::new(FusedOp::Add, [2, 0]),
        ]
        .into_iter()
        .collect(),
    };
    let mut fused = vec![0.0f64; n];
    let dest = StridedViewMut::new(&mut fused, &[n], &[1], 0).unwrap();
    let views = [StridedView::<f64>::new(&x, &[n], &[1], 0).unwrap()];
    fused_elementwise_into(&mut [dest], &views, &plan, Exec::serial()).unwrap();
    assert_eq!(fused[2], 4.0 * 2.0 + 4.0);

    // Complex64 and Complex32 multi-op chains go through the complex chunk replay.
    let complex_plan = FusedPlan::new(
        3,
        vec![7],
        vec![
            FusedInst::new(FusedOp::Multiply, [0, 1]),
            FusedInst::new(FusedOp::Add, [3, 2]),
            FusedInst::new(FusedOp::Subtract, [4, 0]),
            FusedInst::new(FusedOp::Multiply, [5, 2]),
            FusedInst::new(FusedOp::Add, [6, 1]),
        ],
    );
    let cx64: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((i % 13) as f64 * 0.25, (i % 7) as f64 * 0.5))
        .collect();
    let cy64: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((i % 11) as f64 * 0.5, -((i % 5) as f64) * 0.25))
        .collect();
    let cz64: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(1.0 + (i % 3) as f64 * 0.25, (i % 9) as f64 * 0.125))
        .collect();
    let mut cfused64 = vec![Complex64::new(0.0, 0.0); n];
    {
        let dest = StridedViewMut::new(&mut cfused64, &[n], &[1], 0).unwrap();
        let views = [
            StridedView::new(&cx64, &[n], &[1], 0).unwrap(),
            StridedView::new(&cy64, &[n], &[1], 0).unwrap(),
            StridedView::new(&cz64, &[n], &[1], 0).unwrap(),
        ];
        fused_elementwise_into(&mut [dest], &views, &complex_plan, Exec::serial()).unwrap();
    }
    assert_eq!(
        cfused64[2],
        ((cx64[2] * cy64[2] + cz64[2]) - cx64[2]) * cz64[2] + cy64[2]
    );
    let cx32: Vec<Complex32> = cx64
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();
    let cy32: Vec<Complex32> = cy64
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();
    let cz32: Vec<Complex32> = cz64
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();
    let mut cfused32 = vec![Complex32::new(0.0, 0.0); n];
    {
        let dest = StridedViewMut::new(&mut cfused32, &[n], &[1], 0).unwrap();
        let views = [
            StridedView::new(&cx32, &[n], &[1], 0).unwrap(),
            StridedView::new(&cy32, &[n], &[1], 0).unwrap(),
            StridedView::new(&cz32, &[n], &[1], 0).unwrap(),
        ];
        fused_elementwise_into(&mut [dest], &views, &complex_plan, Exec::serial()).unwrap();
    }
    assert_eq!(
        cfused32[2],
        ((cx32[2] * cy32[2] + cz32[2]) - cx32[2]) * cz32[2] + cy32[2]
    );

    // rsqrt(sqrt(clamp(x / y, lo, hi))): the four-input static specialization
    // runs a contiguous `zip_map4` leaf.
    let plan = FusedPlan {
        input_count: 4,
        outputs: vec![8].into_iter().collect(),
        ops: vec![
            FusedInst::new(FusedOp::Divide, [0, 1]),
            FusedInst::new(FusedOp::Maximum, [4, 2]),
            FusedInst::new(FusedOp::Minimum, [5, 3]),
            FusedInst::new(FusedOp::Sqrt, [6]),
            FusedInst::new(FusedOp::Rsqrt, [7]),
        ]
        .into_iter()
        .collect(),
    };
    let ones = vec![1.0f64; n];
    let lo = vec![1.0f64; n];
    let hi = vec![16.0f64; n];
    let views = [
        source,
        StridedView::<f64>::new(&ones, &[n], &[1], 0).unwrap(),
        StridedView::<f64>::new(&lo, &[n], &[1], 0).unwrap(),
        StridedView::<f64>::new(&hi, &[n], &[1], 0).unwrap(),
    ];
    let mut clamped = vec![0.0f64; n];
    let dest = StridedViewMut::new(&mut clamped, &[n], &[1], 0).unwrap();
    fused_elementwise_into(&mut [dest], &views, &plan, Exec::serial()).unwrap();
    // x[3] = 9 stays inside [1, 16]: rsqrt(sqrt(9)) = 1/sqrt(3).
    assert!((clamped[3] - 1.0 / 3.0f64.sqrt()).abs() < 1e-15);

    let axis_len = 64;
    let logits32: Vec<f32> = (0..n).map(|index| (index % 7) as f32).collect();
    let mut probs32 = vec![core::mem::MaybeUninit::<f32>::uninit(); n];
    let mut scratch32 = vec![0.0f32; strided_nn::scratch_len::<f32>(axis_len, n, 1)];
    strided_nn::softmax_axis0_f32(
        axis_len,
        &logits32,
        &mut probs32,
        &mut scratch32,
        Exec::serial(),
    )
    .unwrap();
    let logits64: Vec<f64> = logits32.iter().map(|&value| f64::from(value)).collect();
    let mut probs64 = vec![core::mem::MaybeUninit::<f64>::uninit(); n];
    let mut scratch64 = vec![0.0f64; strided_nn::scratch_len::<f64>(axis_len, n, 1)];
    strided_nn::softmax_axis0_f64(
        axis_len,
        &logits64,
        &mut probs64,
        &mut scratch64,
        Exec::serial(),
    )
    .unwrap();
    // SAFETY: the kernels wrote every element.
    let column: f64 = probs64[..axis_len]
        .iter()
        .map(|value| unsafe { value.assume_init() })
        .sum();
    assert!((column - 1.0).abs() < 1e-12);
    // Strided-axis softmax and its VJP: [inner = 64, axis_len = 64].
    let shape = strided_nn::AxisShape {
        inner: 64,
        axis_len: 64,
        outer: 1,
    };
    let mut axis32 = vec![core::mem::MaybeUninit::<f32>::uninit(); n];
    let mut axis_scratch32 = vec![0.0f32; strided_nn::softmax_axis_scratch_len::<f32>(shape, 1)];
    strided_nn::softmax_axis_f32(
        shape,
        &logits32,
        &mut axis32,
        &mut axis_scratch32,
        Exec::serial(),
    )
    .unwrap();
    let mut axis64 = vec![core::mem::MaybeUninit::<f64>::uninit(); n];
    let mut axis_scratch64 = vec![0.0f64; strided_nn::softmax_axis_scratch_len::<f64>(shape, 1)];
    strided_nn::softmax_axis_f64(
        shape,
        &logits64,
        &mut axis64,
        &mut axis_scratch64,
        Exec::serial(),
    )
    .unwrap();
    // `+ eps` entries: the added pass runs the `add_scalar` leaf (own outputs, `y` stays plain).
    let mut eps32 = vec![core::mem::MaybeUninit::<f32>::uninit(); n];
    let mut eps64 = vec![core::mem::MaybeUninit::<f64>::uninit(); n];
    strided_nn::softmax_plus_eps_axis_f32(
        shape,
        1e-6,
        &logits32,
        &mut eps32,
        &mut axis_scratch32,
        Exec::serial(),
    )
    .unwrap();
    strided_nn::softmax_plus_eps_axis_f64(
        shape,
        1e-6,
        &logits64,
        &mut eps64,
        &mut axis_scratch64,
        Exec::serial(),
    )
    .unwrap();
    // SAFETY: the `+ eps` kernels wrote every element.
    let (e32, e64) = unsafe { (eps32[0].assume_init(), eps64[0].assume_init()) };
    // SAFETY: the kernels wrote every element.
    let (p32, p64) = unsafe { (axis32[0].assume_init(), axis64[0].assume_init()) };
    assert_eq!(e32, p32 + 1e-6);
    assert_eq!(e64, p64 + 1e-6);
    // SAFETY: the kernels wrote every element.
    let y64: Vec<f64> = axis64.iter().map(|v| unsafe { v.assume_init() }).collect();
    let y32: Vec<f32> = axis32.iter().map(|v| unsafe { v.assume_init() }).collect();
    let mut dx64 = vec![0.0f64; n];
    let mut vjp_scratch64 = vec![0.0f64; strided_nn::softmax_vjp_axis_scratch_len::<f64>(shape, 1)];
    strided_nn::softmax_vjp_axis_f64(
        shape,
        &y64,
        &logits64,
        &mut dx64,
        &mut vjp_scratch64,
        Exec::serial(),
    )
    .unwrap();
    let mut dx32 = vec![0.0f32; n];
    let mut vjp_scratch32 = vec![0.0f32; strided_nn::softmax_vjp_axis_scratch_len::<f32>(shape, 1)];
    strided_nn::softmax_vjp_axis_f32(
        shape,
        &y32,
        &logits32,
        &mut dx32,
        &mut vjp_scratch32,
        Exec::serial(),
    )
    .unwrap();
    let column0: f64 = (0..64).map(|row| y64[row * 64]).sum();
    assert!((column0 - 1.0).abs() < 1e-12);
    // Contiguous-axis VJP rows.
    let rows = strided_nn::AxisShape {
        inner: 1,
        axis_len: 64,
        outer: 64,
    };
    strided_nn::softmax_vjp_axis_f64(rows, &y64, &logits64, &mut dx64, &mut [], Exec::serial())
        .unwrap();
    strided_nn::softmax_vjp_axis_f32(rows, &y32, &logits32, &mut dx32, &mut [], Exec::serial())
        .unwrap();

    // Typed and erased max/min reductions (all, axis0, axis1; issue #361):
    // must inline into pulp's V3 (ymm) and V4 (zmm) dispatchers on baseline builds.
    let mat_dims = [64usize, 64];
    let mat_strides = [1isize, 64];
    let mat_view = StridedView::<f64>::new(&x, &mat_dims, &mat_strides, 0).unwrap();

    // Norm reductions: full contiguous leaves (`FoldSlice` / `FoldSliceFast`)
    // and partial sweep / outputs paths (`SweepRun` / `FoldSliceFast`).
    let full_abs = abs_sum(&mat_view, &[0, 1], Exec::serial()).unwrap();
    assert_eq!(full_abs.data()[0], x.iter().map(|v| v.abs()).sum::<f64>());
    let axis1_abs = abs_sum(&mat_view, &[1], Exec::serial()).unwrap();
    assert_eq!(
        axis1_abs.data()[3],
        (0..64).map(|j| x[3 + j * 64].abs()).sum::<f64>()
    );
    let full_norm = norm(&mat_view, &[0, 1], Exec::serial()).unwrap();
    assert!((full_norm.data()[0] - x.iter().map(|v| v * v).sum::<f64>().sqrt()).abs() < 1e-9);
    let axis0_norm = norm(&mat_view, &[0], Exec::serial()).unwrap();
    assert!(axis0_norm.data()[3] > 0.0 && axis0_norm.data()[3].is_finite());
    // A tiny value triggers the full-reduction per-leaf bucket fallback
    // (`FoldSlice`).
    let tiny: Vec<f64> = (0..n)
        .map(|index| if index == 0 { 1e-200 } else { 1.0 })
        .collect();
    let tiny_view = StridedView::<f64>::new(&tiny, &[n], &[1], 0).unwrap();
    let tiny_norm = norm(&tiny_view, &[0], Exec::serial()).unwrap();
    assert!(tiny_norm.data()[0] > 0.0 && tiny_norm.data()[0].is_finite());

    let typed_all_max = reduce(
        &mat_view,
        |v| v,
        select_max_f64,
        f64::NEG_INFINITY,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(typed_all_max, (63 * 63) as f64);

    let mut typed_axis0 = vec![0.0f64; 64];
    {
        let mut dest = StridedViewMut::new(&mut typed_axis0, &[64], &[1], 0).unwrap();
        reduce_axis_into(
            &mut dest,
            &mat_view,
            0,
            |v| v,
            select_min_f64,
            f64::INFINITY,
            Exec::serial(),
        )
        .unwrap();
    }
    assert_eq!(typed_axis0[0], 0.0);

    let mut typed_axis1 = vec![0.0f64; 64];
    {
        let mut dest = StridedViewMut::new(&mut typed_axis1, &[64], &[1], 0).unwrap();
        reduce_axis_into(
            &mut dest,
            &mat_view,
            1,
            |v| v,
            select_max_f64,
            f64::NEG_INFINITY,
            Exec::serial(),
        )
        .unwrap();
    }
    assert_eq!(typed_axis1[63], (63 * 63) as f64);

    let erased_src = ErasedRawStridedRef::from_slice(&x, &mat_dims, &mat_strides, 0).unwrap();
    for (op, expected_all, expected_axis0, expected_axis1) in [
        (
            ReduceOp::Max,
            (63 * 63) as f64,
            (63 * 63) as f64,
            (63 * 63) as f64,
        ),
        (ReduceOp::Min, 0.0, 0.0, (63 * 63) as f64),
    ] {
        let mut scalar_out = [f64::NAN];
        let plan_all =
            ErasedReducePlan::compile(KernelDType::F64, op, &mat_dims, &mat_strides).unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut scalar_out, &[], &[], 0).unwrap();
        plan_all
            .execute(&mut dst, &erased_src, Exec::serial())
            .unwrap();
        assert_eq!(scalar_out[0], expected_all);

        let mut axis0_out = vec![f64::NAN; 64];
        let plan_axis0 = ErasedReducePlan::compile_axes(
            KernelDType::F64,
            op,
            &mat_dims,
            &mat_strides,
            &[64],
            &[1],
            &[0],
        )
        .unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut axis0_out, &[64], &[1], 0).unwrap();
        plan_axis0
            .execute(&mut dst, &erased_src, Exec::serial())
            .unwrap();
        assert_eq!(axis0_out[0], expected_axis0);

        let mut axis1_out = vec![f64::NAN; 64];
        let plan_axis1 = ErasedReducePlan::compile_axes(
            KernelDType::F64,
            op,
            &mat_dims,
            &mat_strides,
            &[64],
            &[1],
            &[1],
        )
        .unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut axis1_out, &[64], &[1], 0).unwrap();
        plan_axis1
            .execute(&mut dst, &erased_src, Exec::serial())
            .unwrap();
        assert_eq!(axis1_out[63], expected_axis1);
    }

    probe_rows(&logits32);
    probe_rows_f64(&logits64);

    println!("runtime SIMD probe: ok");
}

/// The `f32` softmax row family (`strided_nn::row`): each entry's tasks are one dispatched
/// body. Every row holds equal values (`x = 0`), so softmax is `1 / 64` and the VJP is exact.
fn probe_rows(like: &[f32]) {
    use core::mem::MaybeUninit;
    use strided_nn::row::*;

    let n = like.len();
    let zeros = vec![0.0f32; n];
    let ones = vec![1.0f32; n];
    // Contiguous rows, then tiled rows, plain and log.
    for (inner, outer) in [(1, 64), (64, 1)] {
        let shape = AxisShape {
            inner,
            axis_len: 64,
            outer,
        };
        for log in [false, true] {
            let spec = SoftmaxRow { log };
            let mut y = vec![MaybeUninit::<f32>::uninit(); n];
            let mut scratch = vec![MaybeUninit::uninit(); 4 * n];
            softmax_row_forward(
                spec,
                shape,
                &zeros,
                None,
                &mut y,
                &mut scratch,
                Exec::serial(),
            )
            .unwrap();
            // SAFETY: the forward wrote every element.
            let y: Vec<f32> = y.iter().map(|v| unsafe { v.assume_init() }).collect();
            if !log {
                assert_eq!(y[n - 1], 1.0 / 64.0);
            }
            let mut dx = vec![MaybeUninit::<f32>::uninit(); n];
            softmax_row_vjp(
                spec,
                shape,
                &y,
                None,
                &ones,
                &mut dx,
                &mut scratch,
                Exec::serial(),
            )
            .unwrap();
            // SAFETY: the VJP wrote every element.
            let last_dx = unsafe { dx[n - 1].assume_init() };
            if log {
                assert!(last_dx.abs() < 1e-5);
            } else {
                assert_eq!(last_dx, 0.0);
            }
        }
    }
}

/// The `f64` softmax row family (`strided_nn::row`): exercises plain/log and unmasked/masked
/// forward and VJP on both contiguous and tiled layouts.
fn probe_rows_f64(like: &[f64]) {
    use core::mem::MaybeUninit;
    use strided_nn::row::*;

    let n = like.len();
    let zeros = vec![0.0f64; n];
    let ones = vec![1.0f64; n];
    let mask_bytes = vec![1u8; n];
    // Contiguous rows, then tiled rows.
    for (inner, outer) in [(1, 64), (64, 1)] {
        let shape = AxisShape {
            inner,
            axis_len: 64,
            outer,
        };
        let mask = MaskRef {
            data: &mask_bytes,
            inner: Map::Linear(1),
            axis_stride: inner,
            outer: Map::Linear(inner * shape.axis_len),
        };
        for log in [false, true] {
            let spec = SoftmaxRow { log };
            for m in [None, Some(mask)] {
                let mut y = vec![MaybeUninit::<f64>::uninit(); n];
                let mut scratch = vec![MaybeUninit::uninit(); 4 * n];
                softmax_row_forward(spec, shape, &zeros, m, &mut y, &mut scratch, Exec::serial())
                    .unwrap();
                // SAFETY: the forward wrote every element.
                let y: Vec<f64> = y.iter().map(|v| unsafe { v.assume_init() }).collect();
                if !log {
                    assert_eq!(y[n - 1], 1.0 / 64.0);
                }
                let mut dx = vec![MaybeUninit::<f64>::uninit(); n];
                softmax_row_vjp(
                    spec,
                    shape,
                    &y,
                    m,
                    &ones,
                    &mut dx,
                    &mut scratch,
                    Exec::serial(),
                )
                .unwrap();
                // SAFETY: the VJP wrote every element.
                let last_dx = unsafe { dx[n - 1].assume_init() };
                if log {
                    assert!(last_dx.abs() < 1e-14);
                } else {
                    assert_eq!(last_dx, 0.0);
                }
            }
        }
    }
}
