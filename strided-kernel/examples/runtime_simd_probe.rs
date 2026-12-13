//! Probe for `scripts/check-runtime-simd-dispatch.py` (tensor4all/strided-rs#340).
//!
//! It runs one representative arithmetic body of each runtime-dispatched SIMD
//! path: a `map_into` square root (the path tenferro's `sqrt` takes), a
//! `zip_map2_into` sum, a chunk-replayed fused chain, the four-input fused
//! `sqrt`/`rsqrt` specialization and both softmax dtypes. A
//! baseline release build (no `-C target-cpu`) must hold AVX2 and AVX-512
//! versions of each body; the script checks that in the disassembly. Running the
//! binary checks only the results.

use num_complex::{Complex32, Complex64};
use strided_fused::{fused_elementwise_into, FusedInst, FusedOp, FusedPlan};
use strided_kernel::{map_into, zip_map2_into, Exec, StridedView, StridedViewMut};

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
    println!("runtime SIMD probe: ok");
}
