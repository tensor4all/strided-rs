use super::*;
use num_complex::{Complex32, Complex64};

#[test]
fn uninit_then_receipt_drops_after_panic() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let plan = CopyPlan::compile(&[2], &[1], &[1]).unwrap();
    let source_data = [3i32, 5];
    let source = RawStridedRef::new(&source_data, &[2], &[1], 0).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let mut storage = vec![MaybeUninit::<i32>::uninit(); 3];
        let mut dest = RawStridedMut::new(&mut storage, &[2], &[1], 0).unwrap();
        let _: () = plan
            .execute_uninit_then(&mut dest, &source, Exec::serial(), |_receipt, _exec| {
                panic!("post-copy update failure");
            })
            .unwrap();
    }));
    assert!(result.is_err());
}

/// Reference: the per-call raw kernel (which itself is differential-tested
/// against the view kernels in raw_ops.rs).
fn plan_matches_direct<T>(dims: &[usize], dst_strides: &[isize], src_strides: &[isize], src: &[T])
where
    T: Copy
        + PartialEq
        + core::fmt::Debug
        + Default
        + Mul<T, Output = T>
        + ElementOpApply
        + Send
        + Sync
        + num_traits::One,
{
    let len = src.len();
    let plan = CopyPlan::compile(dims, dst_strides, src_strides).unwrap();

    let mut expected = vec![T::default(); len];
    {
        let mut dest = RawStridedMut::new(&mut expected, dims, dst_strides, 0).unwrap();
        let source = RawStridedRef::new(src, dims, src_strides, 0).unwrap();
        crate::copy_scale_raw(&mut dest, &source, T::one()).unwrap();
    }

    let mut actual = vec![T::default(); len];
    {
        let mut dest = RawStridedMut::new(&mut actual, dims, dst_strides, 0).unwrap();
        let source = RawStridedRef::new(src, dims, src_strides, 0).unwrap();
        plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    }
    assert_eq!(actual, expected);
}

fn fill_f64(len: usize) -> Vec<f64> {
    (0..len).map(|value| value as f64 - 2.5).collect()
}

#[test]
fn plan_copy_matches_direct_rank0() {
    plan_matches_direct::<f64>(&[], &[], &[], &[7.0]);
}

#[test]
fn plan_copy_matches_direct_rank1() {
    plan_matches_direct::<f64>(&[5], &[1], &[1], &fill_f64(5));
}

#[test]
fn plan_copy_matches_direct_rank2_transposed() {
    plan_matches_direct::<f64>(&[3, 4], &[1, 3], &[4, 1], &fill_f64(12));
}

#[test]
fn plan_copy_matches_direct_rank4() {
    plan_matches_direct::<f64>(&[2, 3, 2, 2], &[12, 4, 2, 1], &[1, 2, 6, 12], &fill_f64(24));
}

#[test]
fn plan_copy_matches_direct_rank8() {
    let dims = [2usize; 8];
    let dst: Vec<isize> = (0..8).map(|axis| 1isize << axis).collect();
    let src: Vec<isize> = (0..8).rev().map(|axis| 1isize << axis).collect();
    plan_matches_direct::<f64>(&dims, &dst, &src, &fill_f64(256));
}

#[test]
fn plan_copy_matches_direct_zero_size() {
    plan_matches_direct::<f64>(&[2, 0, 3], &[3, 3, 1], &[1, 6, 2], &fill_f64(6));
}

#[test]
fn plan_copy_matches_direct_f32_and_complex() {
    let dims = [2usize, 3];
    let dst = [1isize, 2];
    let src = [3isize, 1];
    plan_matches_direct::<f32>(&dims, &dst, &src, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let complex: Vec<Complex32> = (0..6)
        .map(|value| Complex32::new(value as f32, -(value as f32)))
        .collect();
    plan_matches_direct::<Complex32>(&dims, &dst, &src, &complex);
    let complex: Vec<Complex64> = (0..6)
        .map(|value| Complex64::new(value as f64, 1.0 - value as f64))
        .collect();
    plan_matches_direct::<Complex64>(&dims, &dst, &src, &complex);
}

#[test]
fn plan_copy_negative_stride_matches_view_kernel() {
    // Negative source stride: src viewed reversed, offset at the end.
    let dims = [4usize];
    let src_strides = [-1isize];
    let dst_strides = [1isize];
    let src = [1.0f64, 2.0, 3.0, 4.0];
    let plan = CopyPlan::compile(&dims, &dst_strides, &src_strides).unwrap();

    let mut actual = [0.0f64; 4];
    let mut dest = RawStridedMut::new(&mut actual, &dims, &dst_strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &src_strides, 3).unwrap();
    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    assert_eq!(actual, [4.0, 3.0, 2.0, 1.0]);
}

#[test]
fn plan_execute_scale_and_conj() {
    let dims = [2usize, 2];
    let strides = [2isize, 1];
    let src = [
        Complex64::new(1.0, 2.0),
        Complex64::new(-3.0, 4.0),
        Complex64::new(0.5, -1.0),
        Complex64::new(2.0, 0.0),
    ];
    let plan = CopyPlan::compile(&dims, &strides, &strides).unwrap();

    let mut scaled = [Complex64::default(); 4];
    let mut dest = RawStridedMut::new(&mut scaled, &dims, &strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
    plan.execute_scale(&mut dest, &source, Complex64::new(2.0, 0.0), Exec::serial())
        .unwrap();
    assert_eq!(scaled[1], Complex64::new(-6.0, 8.0));

    let mut conjugated = [Complex64::default(); 4];
    let mut dest = RawStridedMut::new(&mut conjugated, &dims, &strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
    plan.execute_conj(&mut dest, &source, Exec::serial())
        .unwrap();
    assert_eq!(conjugated[0], Complex64::new(1.0, -2.0));
    assert_eq!(conjugated[3], Complex64::new(2.0, 0.0));
}

#[test]
fn plan_rank_above_inline_limit_uses_spilled_fused_traversal() {
    let dims = [2usize; 9];
    let dst: Vec<isize> = (0..9).map(|axis| 1isize << axis).collect();
    let src: Vec<isize> = (0..9).rev().map(|axis| 1isize << axis).collect();
    let source_data = fill_f64(512);
    let plan = CopyPlan::compile(&dims, &dst, &src).unwrap();
    // Every axis is padded (stride 2*2^k), so fusion cannot reduce the rank:
    // the traversal spills instead of leaving the fused path.
    assert_eq!(plan.fused.rank(), 9);

    let mut expected = vec![0.0f64; 512];
    {
        let mut dest = RawStridedMut::new(&mut expected, &dims, &dst, 0).unwrap();
        let source = RawStridedRef::new(&source_data, &dims, &src, 0).unwrap();
        crate::copy_scale_raw(&mut dest, &source, 1.0).unwrap();
    }
    let mut actual = vec![0.0f64; 512];
    let mut dest = RawStridedMut::new(&mut actual, &dims, &dst, 0).unwrap();
    let source = RawStridedRef::new(&source_data, &dims, &src, 0).unwrap();
    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    assert_eq!(actual, expected);

    // The spilled traversal also serves scale and conj.
    let mut scaled = vec![0.0f64; 512];
    let mut dest = RawStridedMut::new(&mut scaled, &dims, &dst, 0).unwrap();
    plan.execute_scale(&mut dest, &source, 2.0, Exec::serial())
        .unwrap();
    assert_eq!(scaled[0], 2.0 * actual[0]);
    let mut conjugated = vec![0.0f64; 512];
    let mut dest = RawStridedMut::new(&mut conjugated, &dims, &dst, 0).unwrap();
    plan.execute_conj(&mut dest, &source, Exec::serial())
        .unwrap();
    assert_eq!(conjugated, actual);
}

#[test]
fn compile_rejects_length_mismatch() {
    let err = CopyPlan::compile(&[2, 3], &[3, 1], &[1]).unwrap_err();
    assert!(matches!(err, StridedError::StrideLengthMismatch));
    let err = CopyPlan::compile(&[2, 3], &[3], &[1, 2]).unwrap_err();
    assert!(matches!(err, StridedError::StrideLengthMismatch));
}

#[test]
fn compile_rejects_extent_overflow() {
    let err = CopyPlan::compile(&[usize::MAX, 2], &[1, 1], &[1, 1]).unwrap_err();
    assert!(matches!(err, StridedError::OffsetOverflow));
}

#[test]
fn compile_rejects_unrepresentable_positive_and_negative_offset_spans() {
    for strides in [
        [isize::MAX / 2 + 1, isize::MAX],
        [isize::MIN / 2 - 1, isize::MIN],
    ] {
        let err = CopyPlan::compile(&[2, 2], &strides, &strides).unwrap_err();
        assert!(matches!(err, StridedError::NonInjectiveOutputLayout));
    }
}

#[test]
fn compile_accepts_representable_mixed_sign_span_without_fusion_overflow() {
    let positive = isize::MAX / 4;
    let negative = -(isize::MAX - positive);
    let strides = [positive, negative];
    CopyPlan::compile(&[2, 2], &strides, &strides).unwrap();
}

#[test]
fn compile_rejects_non_injective_destination() {
    // Two logical columns land on the same offsets: forbidden overlap in
    // the mutable destination.
    let err = CopyPlan::compile(&[2, 2], &[1, 0], &[2, 1]).unwrap_err();
    assert!(matches!(err, StridedError::NonInjectiveOutputLayout));
    // Broadcast-like (stride 0) source layouts remain allowed.
    CopyPlan::compile(&[2, 2], &[2, 1], &[0, 1]).unwrap();
}

#[test]
fn execute_rejects_layout_drift() {
    let dims = [2usize, 3];
    let strides = [3isize, 1];
    let plan = CopyPlan::compile(&dims, &strides, &strides).unwrap();
    let src = fill_f64(6);
    let mut dst = vec![0.0f64; 6];

    // Different dims than compiled.
    let other_dims = [3usize, 2];
    let other_strides = [2isize, 1];
    let mut dest = RawStridedMut::new(&mut dst, &other_dims, &other_strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &other_dims, &other_strides, 0).unwrap();
    let err = plan
        .execute(&mut dest, &source, Exec::serial())
        .unwrap_err();
    assert!(matches!(err, StridedError::PlanLayoutMismatch));

    // Same dims, different source strides.
    let column_major = [1isize, 2];
    let mut dest = RawStridedMut::new(&mut dst, &dims, &strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &column_major, 0).unwrap();
    let err = plan
        .execute_scale(&mut dest, &source, 1.0, Exec::serial())
        .unwrap_err();
    assert!(matches!(err, StridedError::PlanLayoutMismatch));

    // Same dims, different destination strides.
    let mut dest = RawStridedMut::new(&mut dst, &dims, &column_major, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
    let err = plan
        .execute_conj(&mut dest, &source, Exec::serial())
        .unwrap_err();
    assert!(matches!(err, StridedError::PlanLayoutMismatch));
}

#[test]
fn identity_layout_uses_single_fused_axis() {
    let plan = CopyPlan::compile(&[2, 3, 4], &[12, 4, 1], &[12, 4, 1]).unwrap();
    let fused = plan.fused.inline().expect("rank 3 stays on the fused path");
    assert_eq!(fused.rank, 1);
    assert_eq!(fused.dims[0], 24);
}

#[test]
fn update_plan_computes_alpha_f_plus_beta_self_on_permuted_layout() {
    // 2x3 source, destination transposed, src strides make the source
    // non-contiguous so the update replays through the fused pair traversal.
    let dims = [2usize, 3];
    let dst_strides = [1isize, 2]; // column-major 2x3
    let src_strides = [3isize, 1]; // row-major window
    let plan = UpdatePlan::compile(&dims, &dst_strides, &src_strides).unwrap();

    let src = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let initial = [10.0f64, 20.0, 30.0, 40.0, 50.0, 60.0];
    let mut dst = initial;
    let source = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
    let mut dest = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    // dst = 2 * (src + 1) + 3 * dst
    plan.execute(&mut dest, &source, 2.0, 3.0, |x| x + 1.0, Exec::serial())
        .unwrap();

    // Logical (i, j): src offset i*3 + j, dst offset i + j*2. Every logical
    // destination is written exactly once, so the expected value uses the
    // pre-update destination.
    for i in 0..2 {
        for j in 0..3 {
            let s = src[i * 3 + j];
            let expected = 2.0 * (s + 1.0) + 3.0 * initial[i + j * 2];
            assert_eq!(dst[i + j * 2], expected, "({i},{j})");
        }
    }
}

#[test]
fn update_plan_rejects_non_injective_destination_and_layout_drift() {
    let dims = [2usize, 2];
    let src_strides = [1isize, 2];
    let err = UpdatePlan::compile(&dims, &[1, 0], &src_strides).unwrap_err();
    assert!(matches!(err, StridedError::NonInjectiveOutputLayout));

    let plan = UpdatePlan::compile(&dims, &[1, 2], &src_strides).unwrap();
    let src = [1.0f64, 2.0, 3.0, 4.0];
    let mut dst = [0.0f64; 4];
    let source = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
    let mut dest = RawStridedMut::new(&mut dst, &dims, &[2, 1], 0).unwrap();
    let err = plan
        .execute(&mut dest, &source, 1.0, 1.0, |x| x, Exec::serial())
        .unwrap_err();
    assert!(matches!(err, StridedError::PlanLayoutMismatch));
}

/// Independent reference for the write-only update `dst = alpha * src` over a
/// logical layout, used to check that `beta = 0` never reads the destination.
fn reference_scale<T>(
    dst: &mut [T],
    src: &[T],
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    alpha: T,
) where
    T: Copy + Mul<Output = T>,
{
    let total: usize = dims.iter().product();
    for linear in 0..total {
        let mut rest = linear;
        let mut d = 0isize;
        let mut s = 0isize;
        for axis in 0..dims.len() {
            let coord = (rest % dims[axis]) as isize;
            rest /= dims[axis];
            d += coord * dst_strides[axis];
            s += coord * src_strides[axis];
        }
        dst[d as usize] = alpha * src[s as usize];
    }
}

/// Poison a destination with `poison`, run `dest = alpha * f(src) + beta * dest`
/// and assert the result equals `alpha * f(src)` for a beta that is zero.
fn assert_update_beta_zero_case<T>(
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    src: &[T],
    poison: T,
    alpha: T,
    beta: T,
) where
    T: Copy
        + PartialEq
        + core::fmt::Debug
        + Send
        + Sync
        + Add<Output = T>
        + Mul<Output = T>
        + num_traits::Zero
        + num_traits::One,
{
    let len: usize = dims.iter().product();
    let plan = UpdatePlan::compile(dims, dst_strides, src_strides).unwrap();
    let mut dst = vec![poison; len];
    {
        let source = RawStridedRef::new(src, dims, src_strides, 0).unwrap();
        let mut dest = RawStridedMut::new(&mut dst, dims, dst_strides, 0).unwrap();
        plan.execute(&mut dest, &source, alpha, beta, |x| x, Exec::serial())
            .unwrap();
    }
    let mut expected = vec![poison; len];
    reference_scale(&mut expected, src, dims, dst_strides, src_strides, alpha);
    assert_eq!(dst, expected);
}

/// Poisoned `MaybeUninit` destination: `execute_uninit` must write every
/// reachable slot exactly as the write-only reference does, leaving holes as
/// they were.
fn assert_execute_uninit_case<T>(
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    src: &[T],
    poison: T,
    alpha: T,
) where
    T: Copy
        + PartialEq
        + core::fmt::Debug
        + Send
        + Sync
        + Add<Output = T>
        + Mul<Output = T>
        + num_traits::Zero
        + num_traits::One,
{
    let len: usize = dims.iter().product();
    let plan = UpdatePlan::compile(dims, dst_strides, src_strides).unwrap();
    let mut storage = vec![MaybeUninit::new(poison); len];
    {
        let source = RawStridedRef::new(src, dims, src_strides, 0).unwrap();
        let mut dest = RawStridedMut::new(&mut storage, dims, dst_strides, 0).unwrap();
        plan.execute_uninit(&mut dest, &source, alpha, |x| x, Exec::serial())
            .unwrap();
    }
    let mut expected = vec![poison; len];
    reference_scale(&mut expected, src, dims, dst_strides, src_strides, alpha);
    for (got, want) in storage.iter().zip(&expected) {
        // SAFETY: every slot was initialized with `poison` above, so even a
        // hole stays a valid readable value.
        assert_eq!(unsafe { got.assume_init() }, *want);
    }
}

#[test]
fn update_plan_beta_zero_never_reads_nan_destination() {
    let dims = [2usize, 3];
    let contiguous = [3isize, 1];
    let src_permuted = [3isize, 1];
    let dst_permuted = [1isize, 2];

    let f64_src = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_update_beta_zero_case(
        &dims,
        &contiguous,
        &contiguous,
        &f64_src,
        f64::NAN,
        2.0,
        0.0,
    );
    assert_update_beta_zero_case(
        &dims,
        &dst_permuted,
        &src_permuted,
        &f64_src,
        f64::NAN,
        2.0,
        0.0,
    );
    // alpha == 1 takes the exact write-only copy branch.
    assert_update_beta_zero_case(
        &dims,
        &dst_permuted,
        &src_permuted,
        &f64_src,
        f64::NAN,
        1.0,
        0.0,
    );

    let f32_src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_update_beta_zero_case(
        &dims,
        &contiguous,
        &contiguous,
        &f32_src,
        f32::NAN,
        2.0,
        0.0,
    );
    assert_update_beta_zero_case(
        &dims,
        &dst_permuted,
        &src_permuted,
        &f32_src,
        f32::NAN,
        1.0,
        0.0,
    );

    let c64_src: Vec<Complex64> = (0..6)
        .map(|value| Complex64::new(value as f64, -(value as f64)))
        .collect();
    let c64_nan = Complex64::new(f64::NAN, f64::NAN);
    assert_update_beta_zero_case(
        &dims,
        &contiguous,
        &contiguous,
        &c64_src,
        c64_nan,
        Complex64::new(2.0, 0.0),
        Complex64::new(0.0, 0.0),
    );
    assert_update_beta_zero_case(
        &dims,
        &dst_permuted,
        &src_permuted,
        &c64_src,
        c64_nan,
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    );
}

#[test]
fn update_plan_negative_zero_beta_is_write_only() {
    // `-0.0 == 0.0`, so beta = -0.0 must also skip the destination read.
    let dims = [2usize, 3];
    let src_strides = [3isize, 1];
    let dst_strides = [1isize, 2];
    let src = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_update_beta_zero_case(&dims, &dst_strides, &src_strides, &src, f64::NAN, 3.0, -0.0);
}

#[test]
fn update_plan_beta_nonzero_reads_destination() {
    let dims = [2usize, 2];
    let strides = [1isize, 2];
    let plan = UpdatePlan::compile(&dims, &strides, &strides).unwrap();
    let src = [1.0f64, 2.0, 3.0, 4.0];
    let initial = [10.0f64, 20.0, 30.0, 40.0];
    let mut dst = initial;
    let source = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
    let mut dest = RawStridedMut::new(&mut dst, &dims, &strides, 0).unwrap();
    plan.execute(&mut dest, &source, 2.0, 0.5, |x| x + 1.0, Exec::serial())
        .unwrap();
    for index in 0..4 {
        assert_eq!(dst[index], 2.0 * (src[index] + 1.0) + 0.5 * initial[index]);
    }
}

#[test]
fn update_plan_nan_beta_reads_destination() {
    // NaN is not zero, so the destination read path stays active.
    let dims = [2usize];
    let strides = [1isize];
    let plan = UpdatePlan::compile(&dims, &strides, &strides).unwrap();
    let src = [1.0f64, 2.0];
    let mut dst = [3.0f64, 4.0];
    let source = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
    let mut dest = RawStridedMut::new(&mut dst, &dims, &strides, 0).unwrap();
    plan.execute(&mut dest, &source, 1.0, f64::NAN, |x| x, Exec::serial())
        .unwrap();
    assert!(dst.iter().all(|value| value.is_nan()));
}

#[test]
fn update_plan_execute_uninit_initializes_every_reachable_slot() {
    let dims = [2usize, 3];
    let contiguous = [3isize, 1];
    let src_permuted = [3isize, 1];
    let dst_permuted = [1isize, 2];

    let f64_src = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_execute_uninit_case(&dims, &contiguous, &contiguous, &f64_src, f64::NAN, 2.0);
    assert_execute_uninit_case(&dims, &contiguous, &contiguous, &f64_src, f64::NAN, 1.0);
    assert_execute_uninit_case(&dims, &dst_permuted, &src_permuted, &f64_src, f64::NAN, 2.0);

    let f32_src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert_execute_uninit_case(&dims, &contiguous, &contiguous, &f32_src, f32::NAN, 2.0);
    assert_execute_uninit_case(&dims, &dst_permuted, &src_permuted, &f32_src, f32::NAN, 1.0);

    let c64_src: Vec<Complex64> = (0..6)
        .map(|value| Complex64::new(value as f64, -(value as f64)))
        .collect();
    let c64_nan = Complex64::new(f64::NAN, f64::NAN);
    assert_execute_uninit_case(
        &dims,
        &contiguous,
        &contiguous,
        &c64_src,
        c64_nan,
        Complex64::new(2.0, 0.0),
    );
    assert_execute_uninit_case(
        &dims,
        &dst_permuted,
        &src_permuted,
        &c64_src,
        c64_nan,
        Complex64::new(1.0, 0.0),
    );
}

#[test]
fn update_plan_execute_uninit_leaves_gapped_holes_untouched() {
    // Rank-1 destination with stride 2 reaches offsets 0 and 2; the holes at 1
    // and 3 keep their poison and must not be written.
    let dims = [2usize];
    let dst_strides = [2isize];
    let src_strides = [1isize];
    let src = [7.0f64, 8.0];
    let plan = UpdatePlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    let mut storage = vec![MaybeUninit::new(f64::NAN); 4];
    {
        let source = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
        let mut dest = RawStridedMut::new(&mut storage, &dims, &dst_strides, 0).unwrap();
        plan.execute_uninit(&mut dest, &source, 1.0, |x| x, Exec::serial())
            .unwrap();
    }
    // SAFETY: every slot was initialized with NaN before the call.
    unsafe {
        assert_eq!(storage[0].assume_init(), 7.0);
        assert!(storage[1].assume_init().is_nan());
        assert_eq!(storage[2].assume_init(), 8.0);
        assert!(storage[3].assume_init().is_nan());
    }
}

/// A `CopyPlan` prices itself by the runs of its walk: one cache line per run on
/// top of the `Copy` row, a hit line while the working set fits the class's L2
/// cache and a DRAM line past it, so a one-element-per-line transpose is priced
/// where #364's table measures it. A plan that is one unit-stride run keeps the
/// `Copy` row at every size, so no contiguous caller's width moves
/// (strided-rs#364).
#[test]
fn a_plan_prices_itself_by_its_runs_and_its_footprint() {
    use crate::cost::parallel_width;
    use threadteam::HostClass;
    // The class is named, not detected: the per-run term is a property of the
    // class, and a detected one would turn the assertions below into a different
    // test on every runner (strided-rs#364 review).
    let avx512 = HostClass::X86_64Avx512;
    let row = KernelClass::Copy.ns_per_element_of(avx512);
    let dims = [512usize, 512];
    // 2 MiB of source and 2 MiB of destination, transposed / as one run.
    let strided = CopyPlan::compile(&dims, &[512, 1], &[1, 512]).unwrap();
    let contiguous = CopyPlan::compile(&dims, &[1, 512], &[1, 512]).unwrap();
    let rate = strided.ns_per_element_on::<f64, f64>(avx512);

    // EVO-X2 (strided-rs#599, strided-rs-benchmark-suite#69, job 536) measures
    // 0.817 ns/element for the 4 MiB transposing case; the shared beyond-L2 fit
    // is 0.761 ns/element.
    assert_eq!(rate, 0.761);
    assert!(
        (0.816999 / 1.25..=0.816999 * 1.25).contains(&rate),
        "the plan prices itself at {rate} ns per element, outside 1.25x \
         of the 0.817 measured for this case"
    );
    // A transposing plan inside the class's L2 pays the hit line, not the
    // beyond-L2 one: 256 x 256 f64 is 1 MiB of source and destination together,
    // so it sits at the L2, and 257 x 257 is past it.
    let at_l2 = CopyPlan::compile(&[256usize, 256], &[256, 1], &[1, 256]).unwrap();
    assert_eq!(at_l2.ns_per_element_on::<f64, f64>(avx512), row + 0.445);
    let just_over = CopyPlan::compile(&[257usize, 257], &[257, 1], &[1, 257]).unwrap();
    assert!(
        just_over.ns_per_element_on::<f64, f64>(avx512)
            > at_l2.ns_per_element_on::<f64, f64>(avx512),
        "257 x 257 f64 is 1.01 MiB of source and destination, past the class's L2"
    );
    // A streamed run keeps the row at every footprint, reversed included.
    assert_eq!(contiguous.ns_per_element_on::<f64, f64>(avx512), row);
    let reversed = CopyPlan::compile(&[4096usize], &[-1], &[-1]).unwrap();
    assert_eq!(reversed.ns_per_element_on::<f64, f64>(avx512), row);
    // A plan whose runs are longer than one element pays the line once per run:
    // this walk covers 4-element runs of a strided destination and a dense
    // source, so it pays a quarter of the line a one-element run pays.
    let blocked = CopyPlan::compile(&[4usize, 64], &[1, 1024], &[1, 4]).unwrap();
    let single = CopyPlan::compile(&[16usize, 16], &[16, 1], &[1, 16]).unwrap();
    assert_eq!(walk_runs(&blocked.fused).0, 4);
    assert_eq!(walk_runs(&single.fused).0, 1);
    assert!(
        blocked.ns_per_element_on::<f64, f64>(avx512)
            < single.ns_per_element_on::<f64, f64>(avx512),
        "runs of four elements walk a quarter of the lines of one-element runs"
    );
    // The AVX-2 class retains its provisional per-run terms (0.61 in-L2 extra,
    // 3.0 beyond-L2 total) while ohtaka Rome calibration rows are pending.
    let avx2 = HostClass::X86_64Avx2;
    assert_eq!(
        at_l2.ns_per_element_on::<f64, f64>(avx2),
        KernelClass::Copy.ns_per_element_of(avx2) + 0.61
    );
    assert_eq!(strided.ns_per_element_on::<f64, f64>(avx2), 3.0);
    // A class without a per-run term prices the same plan at its row.
    for class in [
        HostClass::Aarch64Apple,
        HostClass::X86_64Scalar,
        HostClass::Aarch64,
        HostClass::Generic,
    ] {
        assert_eq!(
            strided.ns_per_element_on::<f64, f64>(class),
            KernelClass::Copy.ns_per_element_of(class),
            "{} has no per-run copy term",
            class.name()
        );
    }

    // The contiguous plan asks the gate for the width the class's public rule
    // gives on this host, so the per-run term cannot have moved a contiguous
    // caller.
    let pool = crate::threading::test_pool(4);
    let total = 512 * 512;
    let mut exec = Exec::new(&pool, 4).unwrap();
    let plan_width = crate::cost::for_len_at_rate(
        exec.reborrow(),
        total,
        contiguous.ns_per_element_on::<f64, f64>(HostClass::detect()),
    )
    .budget();
    assert_eq!(
        plan_width.get(),
        parallel_width(&exec, KernelClass::Copy, total).get()
    );
}

#[test]
fn copy_plan_keeps_destination_stride_order_for_negative_strides() {
    let dims = [128usize, 128];
    let strides = [-1isize, -256];
    let plan = CopyPlan::compile(&dims, &strides, &strides).unwrap();
    assert_eq!(walk_runs(&plan.fused), (1, false));
}

/// The working set of a layout pair in bytes, as the plan forms it, for the
/// tests that must sit past the class's L2.
fn plan_footprint(
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
    element: usize,
) -> usize {
    span_elements(dims, dst_strides) * element + span_elements(dims, src_strides) * element
}

/// A plan whose footprint is past its class's L2 forks at its own rate on the
/// replay that is not tiled: 1024 elements of a 4 MiB working set are 175 ns at
/// the `x86_64-avx512` `Copy` row, below the 300 ns this pool asks for a fork,
/// and 779 ns at the plan's beyond-L2 rate (strided-rs#364, #599).
///
/// Executed through `CopyPlan::replay_on` with the class named, so the rate the
/// replay computes is the one under test on every host: a replay that handed the
/// row to `replay_fused` instead of the plan's rate would install no worker and
/// the assertion below fails, whichever class the runner detects. The control
/// replays the same plan priced for a class without a beyond-L2 rate, which must
/// not fork, so the fork is the rate's and not the pool's. Without the
/// `parallel` feature every token is serial, so there is no fork to observe.
#[cfg(feature = "parallel")]
#[test]
fn a_strided_plan_past_l2_forks_untiled_at_its_own_rate() {
    use threadteam::{ledger, HostClass};
    let pool = crate::threading::test_pool(4);
    let dims = [1024usize];
    let strides = [256isize];
    let len = 1 + 1023 * 256;
    // 8 bytes * 2 * 261889 = 4.0 MiB of source and destination.
    assert!(
        plan_footprint(&dims, &strides, &strides, 8) > (1 << 20),
        "the case must sit past the class's L2 for the rate to differ"
    );
    let plan = CopyPlan::compile(&dims, &strides, &strides).unwrap();
    assert!(
        plan.fused.tiles::<f64, f64>().is_none(),
        "the layout must take the replay that is not tiled"
    );
    // The row of every class leaves this pool serial, so only the plan's own rate
    // can fork it.
    let gate = Exec::new(&pool, 4).unwrap();
    for class in [HostClass::X86_64Avx512, HostClass::Generic] {
        assert!(!crate::cost::is_parallel_at_rate(
            dims[0],
            KernelClass::Copy.ns_per_element_of(class),
            &gate
        ));
    }
    let mut installs = Vec::new();
    for class in [HostClass::X86_64Avx512, HostClass::Generic] {
        let src = vec![1.5f64; len];
        let mut dst = vec![0.0f64; len];
        let src_ref = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
        let mut dst_mut = RawStridedMut::new(&mut dst, &dims, &strides, 0).unwrap();
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        plan.replay_on(class, &mut dst_mut, &src_ref, |d: &mut f64, s| *d = s, exec)
            .unwrap();
        assert!(ledger::max_live(root) <= 4);
        assert_eq!(dst[0], 1.5);
        assert_eq!(dst[1023 * 256], 1.5);
        installs.push(ledger::installs(root));
    }
    assert!(
        installs[0] > 0,
        "the plan forked nowhere: the replay priced it at the row, not at {:.3} ns per element",
        plan.ns_per_element_on::<f64, f64>(HostClass::X86_64Avx512)
    );
    assert_eq!(
        installs[1], 0,
        "priced for a class without a beyond-L2 rate the plan must stay serial"
    );
}

/// The same, on the tiled replay of strided-rs#422: a 128 x 32 transposing copy
/// (2.6 MiB) is 700 ns at the `x86_64-avx512` row and 3.12 us at the plan's rate,
/// against a pool whose section costs 3 us for the first fork, so only the plan's
/// rate opens the split at all. The class is named, as above, and the control is
/// the same plan priced for a class without a beyond-L2 rate.
#[cfg(feature = "parallel")]
#[test]
fn a_strided_plan_past_l2_splits_its_tiled_replay_at_its_own_rate() {
    use threadteam::{DispatchCosts, DispatchKind, HostClass, Pool, WidthCosts};
    let micro = core::time::Duration::from_micros(1);
    let flat = WidthCosts::flat(micro);
    let costs = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, flat)
        .with(DispatchKind::InPool, flat)
        .with(DispatchKind::Outside, flat);
    let pool = Pool::builder()
        .threads(4)
        .dispatch_costs(costs)
        .build()
        .unwrap();
    let dims = [128usize, 32];
    let dst_strides = [1isize, 2048];
    let src_strides = [2048isize, 1];
    let len = 128 * 2048;
    assert!(
        plan_footprint(&dims, &dst_strides, &src_strides, 8) > (1 << 20),
        "the case must sit past the class's L2 for the rate to differ"
    );
    let plan = CopyPlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    // The layout must reach the tiled replay, or this test proves nothing.
    assert!(
        plan.fused.tiles::<f64, f64>().is_some(),
        "the layout must have tiles for `replay_tiled` to see the rate"
    );
    let mut observed = Vec::new();
    for class in [HostClass::X86_64Avx512, HostClass::Generic] {
        let src = vec![1.5f64; len];
        let mut dst = vec![0.0f64; len];
        let src_ref = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
        let mut dst_mut = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        crate::threading::take_tiled_leaves();
        plan.replay_on(class, &mut dst_mut, &src_ref, |d: &mut f64, s| *d = s, exec)
            .unwrap();
        let leaves = crate::threading::take_tiled_leaves();
        assert_eq!(dst[0], 1.5);
        assert_eq!(dst[127 + 31 * 2048], 1.5);
        observed.push((leaves.len(), threadteam::ledger::installs(root)));
    }
    let (leaves, installs) = observed[0];
    // More than one leaf: the *splitter* forked at the plan's rate. One leaf is
    // what a splitter gated at the row records, and an empty list is what a gate at
    // the row records before it.
    assert!(
        leaves > 1,
        "the splitter did not fork: {leaves} leaf/leaves and {installs} worker install(s) for a \
         plan priced at {:.3} ns per element",
        plan.ns_per_element_on::<f64, f64>(HostClass::X86_64Avx512)
    );
    assert!(
        installs > 0,
        "no worker was installed: the splitter asked at the row, not at {:.3} ns per element",
        plan.ns_per_element_on::<f64, f64>(HostClass::X86_64Avx512)
    );
    assert_eq!(
        observed[1],
        (0, 0),
        "priced for a class without a beyond-L2 rate the tiled replay must not open the split"
    );
}

/// #364's width criterion on its transposing acceptance rows past L2, applied to
/// both the plan's rate and its tiled replay: the width rule `for_len_at_rate`
/// gives at budget 96 for the plan's estimate is within one step (one
/// participant) of the width `Exec::width_for(measured_serial, 1)` picks for
/// the measured serial time, and the tiled replay of strided-rs#422 narrows its
/// splitter to that width (12 and 23 leaves instead of the 96-slot budget;
/// strided-rs#430, #599).
///
/// The rows are the 4 MiB (`n` = 512, job 536: 0.816999 ns/element) and 16 MiB
/// (`n` = 1024, job 542: 0.825002 ns/element) transposing rows recorded on
/// EVO-X2 (`x86_64-avx512`, serial and warm, `f64`, `strided-rs#599`,
/// `strided-rs-benchmark-suite#69`), quoted as recorded constants because that
/// host is not available here; the pool carries that class's dispatch costs,
/// and the root token dispatches from outside the pool as a caller's thread
/// does. The rows that fit L2 (`n` <= 256) no longer keep the row either: they
/// pay the hit line per element of their walk
/// (`an_in_l2_transposing_plan_is_priced_above_the_flat_row`).
#[cfg(feature = "parallel")]
#[test]
fn a_transposing_plan_rate_past_l2_gives_the_width_of_its_measured_time() {
    use core::time::Duration;
    use threadteam::{DispatchCosts, HostClass, Pool};
    let class = HostClass::X86_64Avx512;
    let pool = Pool::builder()
        .threads(96)
        .dispatch_costs(DispatchCosts::for_class(class))
        .build()
        .unwrap();
    for (n, measured) in [(512usize, [0.816999]), (1024, [0.825002])] {
        let side = n as isize;
        let plan = CopyPlan::compile(&[n, n], &[side, 1], &[1, side]).unwrap();
        let total = n * n;
        let mut exec = Exec::new(&pool, 96).unwrap();
        assert_eq!(exec.budget().get(), 96);
        let rate = plan.ns_per_element_on::<f64, f64>(class);
        let planned = crate::cost::for_len_at_rate(exec.reborrow(), total, rate)
            .budget()
            .get();
        for ns in measured {
            let wanted = exec
                .width_for(Duration::from_secs_f64(total as f64 * ns * 1e-9), 1)
                .get();
            assert!(
                planned.abs_diff(wanted) <= 1,
                "{n} x {n}: the plan asks for width {planned} at {rate} ns per element, \
                 the measured {ns} ns per element wants {wanted}"
            );
        }
        // The row it replaced would have asked for a width far from it.
        let at_row = crate::cost::for_len_at_rate(
            exec.reborrow(),
            total,
            KernelClass::Copy.ns_per_element_of(class),
        )
        .budget()
        .get();
        assert!(
            at_row + 1 < planned,
            "{n} x {n}: the row asks for {at_row}, the plan {planned}"
        );
        // The tiled replay narrows the token to the width its rate asks for
        // (`planned`: 12 and 23 leaves at budget 96, matching the measured width
        // within one participant; strided-rs#430, #599).
        let src = vec![1.5f64; total];
        let mut dst = vec![0.0f64; total];
        let src_dims = [n, n];
        let src_strides = [1isize, side];
        let dst_strides = [side, 1isize];
        let src_ref = RawStridedRef::new(&src, &src_dims, &src_strides, 0).unwrap();
        let replay_exec = Exec::new(&pool, 96).unwrap();
        let mut dst_mut = RawStridedMut::new(&mut dst, &src_dims, &dst_strides, 0).unwrap();
        plan.replay_on(
            class,
            &mut dst_mut,
            &src_ref,
            |d: &mut f64, s| *d = s,
            replay_exec,
        )
        .unwrap();
        let leaves = crate::threading::take_tiled_leaves();
        assert!(
            leaves.len() > 1,
            "{n} x {n}: the tiled replay did not fork ({0} leaves)",
            leaves.len()
        );
        assert_eq!(
            leaves.len(),
            planned,
            "{n} x {n}: the tiled splitter must narrow to the width its rate asks for ({planned}), \
             not walk down to the 96-slot budget"
        );
        assert_eq!(dst[0], 1.5);
        assert_eq!(dst[n * n - 1], 1.5);
        assert_eq!(dst[(n / 2) * n + (n / 2)], 1.5);
    }
}

/// Regression test for strided-rs#617: the tiled replay must make one width
/// decision and run at that width. The dispatch row here is cheaper at width 4
/// than at 2, so `for_len_at_rate` chooses 4 while a fork gate priced at width
/// 2 (`is_parallel_at_rate`) would reject the work and run the whole copy
/// serially. The issue's own layout is an m x 2 column-major block copied from
/// its transpose.
#[cfg(feature = "parallel")]
#[test]
fn tiled_update_replay_runs_at_the_width_the_rate_chooses() {
    use core::time::Duration;
    use threadteam::{DispatchCosts, DispatchKind, HostClass, Pool, WidthCosts};

    let class = HostClass::detect();
    let m = 23_392usize;
    let dims = [m, 2];
    let dst_strides = [1isize, m as isize];
    let src_strides = [2isize, 1];
    let total = 2 * m;
    let plan = UpdatePlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    assert!(
        plan.fused.tiles::<f64, f64>().is_some(),
        "the layout must have tiles for the tiled replay to see the rate"
    );
    let estimate = plan.serial_cost_on::<f64, f64>(class);
    let costs = WidthCosts::from_anchors(&[
        (2, estimate / 2),
        (4, estimate / 10),
        (6, estimate * 10),
        (8, estimate * 10),
    ])
    .unwrap();
    let dispatch = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, costs)
        .with(DispatchKind::InPool, costs)
        .with(DispatchKind::Outside, costs);
    let pool = Pool::builder()
        .threads(8)
        .dispatch_costs(dispatch)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let team = pool.into_team(8).expect("an idle unit-test pool");
    let planned = crate::cost::for_len_at_rate(
        team.exec(8),
        total,
        plan.ns_per_element_on::<f64, f64>(class),
    )
    .budget()
    .get();
    assert_eq!(planned, 4);
    assert!(
        !crate::cost::is_parallel_at_rate(
            total,
            plan.ns_per_element_on::<f64, f64>(class),
            &team
                .exec(8)
                .limit(core::num::NonZeroUsize::new(planned).unwrap())
        ),
        "the width-2 gate must disagree with the width rule for this test to bite"
    );

    let src: Vec<f64> = (0..total).map(|k| k as f64).collect();
    let mut dst = vec![0.0f64; total];
    let src_ref = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
    let mut dst_mut = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    let seen = std::sync::Mutex::new(std::collections::HashSet::new());
    crate::threading::take_tiled_leaves();
    plan.execute(
        &mut dst_mut,
        &src_ref,
        1.0,
        0.0,
        |x| {
            seen.lock().unwrap().insert(std::thread::current().id());
            x
        },
        team.exec(8),
    )
    .unwrap();
    let leaves = crate::threading::take_tiled_leaves();
    assert_eq!(
        leaves.len(),
        planned,
        "tiled UpdatePlan replay ran {} leaves instead of width {planned}",
        leaves.len()
    );
    assert!(
        seen.into_inner().unwrap().len() > 1,
        "tiled UpdatePlan replay ran on one thread despite width {planned}"
    );
    for i in 0..m {
        assert_eq!(dst[i], src[2 * i]);
        assert_eq!(dst[m + i], src[2 * i + 1]);
    }
}

/// Regression test for strided-rs#617 on a layout whose split axis is shorter
/// than the chosen width: the rank-9 `[4; 9]` transpose on an 8-slot token
/// with cheap flat dispatch costs chooses width 8, so the flat split must cut
/// further axes rather than silently capping the run at 4 leaves.
#[cfg(feature = "parallel")]
#[test]
fn tiled_update_replay_reaches_its_width_across_axes() {
    use core::time::Duration;
    use threadteam::{DispatchCosts, DispatchKind, HostClass, Pool, WidthCosts};

    let class = HostClass::detect();
    let dims = [4usize; 9];
    let dst: Vec<isize> = (0..9).map(|axis| 4isize.pow(axis as u32)).collect();
    let src: Vec<isize> = (0..9).rev().map(|axis| 4isize.pow(axis as u32)).collect();
    let total = 4usize.pow(9);
    let plan = UpdatePlan::compile(&dims, &dst, &src).unwrap();
    assert!(matches!(
        plan.fused.tiles::<f64, f64>(),
        Some(crate::raw_ops::Tiles::Spilled(_))
    ));
    let cheap = WidthCosts::flat(Duration::from_nanos(100));
    let dispatch = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, cheap)
        .with(DispatchKind::InPool, cheap)
        .with(DispatchKind::Outside, cheap);
    let pool = Pool::builder()
        .threads(8)
        .dispatch_costs(dispatch)
        .acquire_timeout(Duration::from_secs(10))
        .build()
        .unwrap();
    let team = pool.into_team(8).expect("an idle unit-test pool");
    let planned = crate::cost::for_len_at_rate(
        team.exec(8),
        total,
        plan.ns_per_element_on::<f64, f64>(class),
    )
    .budget()
    .get();
    assert_eq!(planned, 8);

    let src_data: Vec<f64> = (0..total).map(|k| k as f64).collect();
    let src_ref = RawStridedRef::new(&src_data, &dims, &src, 0).unwrap();
    let mut expected = vec![0.0f64; total];
    let mut expected_mut = RawStridedMut::new(&mut expected, &dims, &dst, 0).unwrap();
    plan.execute(&mut expected_mut, &src_ref, 1.0, 0.0, |x| x, Exec::serial())
        .unwrap();
    let mut actual = vec![0.0f64; total];
    let mut actual_mut = RawStridedMut::new(&mut actual, &dims, &dst, 0).unwrap();
    crate::threading::take_tiled_leaves();
    plan.execute(&mut actual_mut, &src_ref, 1.0, 0.0, |x| x, team.exec(8))
        .unwrap();
    let leaves = crate::threading::take_tiled_leaves();
    assert_eq!(
        leaves.len(),
        planned,
        "flat split did not reach width {planned}"
    );
    assert_eq!(actual, expected);
}

/// A reversed unit-stride run streams like a forward one, so it keeps the `Copy`
/// row even when its working set is past the class's L2: 131072 `f64` at stride
/// -1 on both sides is 2 MiB together. Treating it as strided would price it at
/// the beyond-L2 rate (strided-rs#364, #599).
#[test]
fn a_reversed_run_past_l2_keeps_the_copy_row() {
    let dims = [131_072usize];
    let strides = [-1isize];
    assert!(
        plan_footprint(&dims, &strides, &strides, 8) > (1 << 20),
        "the reversed case must sit past the class's L2 for the exemption to matter"
    );
    let plan = CopyPlan::compile(&dims, &strides, &strides).unwrap();
    assert_eq!(
        plan.ns_per_element_on::<f64, f64>(threadteam::HostClass::detect()),
        KernelClass::Copy.ns_per_element(),
        "a reversed single run is a streamed copy, not a strided one"
    );
}

/// The recursive splitter asks its forks at the rate it is given, not at a
/// class's: 1024 elements are 92-175 ns at any class's row (below the 300 ns
/// this test pool asks for a fork) and 3.1 us at 3.0 ns per element (above
/// it), on every host. The tiled plan replay makes its own single width
/// decision and opens one flat section instead (strided-rs#617).
#[cfg(feature = "parallel")]
#[test]
fn the_splitter_asks_its_gate_at_the_rate_it_is_given() {
    use threadteam::ledger;
    let pool = crate::threading::test_pool(4);
    let dims = [32usize, 32];
    let blocks = [8usize, 8];
    let strides = [vec![1isize, 4096], vec![4096isize, 1]];
    let costs = crate::fuse::compute_costs(&[&strides[0][..], &strides[1][..]]);
    let mut installs = Vec::new();
    for rate in [KernelClass::Copy.ns_per_element(), 3.0] {
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        crate::threading::mapreduce_threaded_at_rate(
            &dims,
            &blocks,
            &strides,
            &[0, 0],
            &costs,
            rate,
            exec,
            &|_, _, _, _| Ok(()),
        )
        .unwrap();
        installs.push(ledger::installs(root));
    }
    assert_eq!(
        installs[0], 0,
        "1024 elements at the row must not pay this pool's fork"
    );
    assert!(
        installs[1] > 0,
        "1024 elements at 3.0 ns per element must split, whatever the class"
    );
}

/// The slots a serial replay of `plan` visits, in visit order, as pairs of
/// (destination slot, source slot) counted from the start of each buffer. The
/// source is filled with its own slot numbers, so the value each `apply` call
/// receives names the source slot the replay read.
fn replay_walk(
    plan: &CopyPlan,
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
) -> Vec<(isize, isize)> {
    // Buffer length and base offset that make every reachable slot of a side
    // in-bounds, negative strides included.
    let reach = |strides: &[isize]| {
        let (low, high) =
            dims.iter()
                .zip(strides)
                .fold((0isize, 0isize), |(low, high), (&dim, &stride)| {
                    let extent = (dim as isize - 1) * stride;
                    (low + extent.min(0), high + extent.max(0))
                });
        ((high - low + 1) as usize, -low)
    };
    let (dst_len, dst_base) = reach(dst_strides);
    let (src_len, src_base) = reach(src_strides);
    let src: Vec<f64> = (0..src_len).map(|slot| slot as f64).collect();
    let mut dst = vec![-1.0f64; dst_len];
    let dst_start = dst.as_ptr() as usize;
    let src_ref = RawStridedRef::new(&src, dims, src_strides, src_base).unwrap();
    let mut dst_mut = RawStridedMut::new(&mut dst, dims, dst_strides, dst_base).unwrap();
    let walk = std::sync::Mutex::new(Vec::new());
    plan.replay_on(
        threadteam::HostClass::Generic,
        &mut dst_mut,
        &src_ref,
        |slot: &mut f64, value: f64| {
            let dst_slot = (slot as *mut f64 as usize - dst_start) / size_of::<f64>();
            walk.lock()
                .unwrap()
                .push((dst_slot as isize, value as isize));
            *slot = value;
        },
        Exec::serial(),
    )
    .unwrap();
    walk.into_inner().unwrap()
}

/// Whether a walk is one run of consecutive slots on each side: the same unit
/// step (forward or backward, chosen per side) between every two visits.
fn walk_streams(walk: &[(isize, isize)]) -> bool {
    let step = |pair: &[(isize, isize)]| (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1);
    let Some(first) = walk.windows(2).next().map(step) else {
        return true;
    };
    first.0.abs() == 1 && first.1.abs() == 1 && walk.windows(2).all(|pair| step(pair) == first)
}

/// The exemption from footprint pricing describes the walk the replay takes,
/// not a walk the layout would allow: each layout is replayed, its visits are
/// recorded, and `walk_runs` must answer whether *that* walk was one streamed
/// run, with the run length it walked. A dense reversed buffer of rank above one is the case it once
/// got wrong: fusion sorts by signed destination stride, so `[-1, -512]` over
/// `[512, 512]` is walked with `-512` fastest (one slot per 4 KiB) and the
/// rank-9 `[-1, -4, ..., -65536]` with `-65536` fastest, and both were priced
/// at the contiguous row past the class's L2 (strided-rs#364 review).
#[test]
fn the_contiguous_exemption_is_the_walk_the_replay_takes() {
    use threadteam::HostClass;
    let avx512 = HostClass::X86_64Avx512;
    let row = KernelClass::Copy.ns_per_element_of(avx512);
    let dense = |count: usize, extent: usize, sign: isize| -> Vec<isize> {
        (0..count as u32)
            .map(|axis| sign * (extent as isize).pow(axis))
            .collect()
    };
    // Name, extents, destination strides, source strides.
    type Case = (&'static str, Vec<usize>, Vec<isize>, Vec<isize>);
    let cases: [Case; 7] = [
        (
            "dense forward",
            vec![512, 512],
            dense(2, 512, 1),
            dense(2, 512, 1),
        ),
        ("reversed rank one", vec![131_072], vec![-1], vec![-1]),
        (
            "dense reversed",
            vec![512, 512],
            dense(2, 512, -1),
            dense(2, 512, -1),
        ),
        (
            "dense reversed, spilled",
            vec![4; 9],
            dense(9, 4, -1),
            dense(9, 4, -1),
        ),
        (
            "forward into reversed",
            vec![512, 512],
            dense(2, 512, 1),
            dense(2, 512, -1),
        ),
        ("mixed signs", vec![512, 512], vec![-1, 512], vec![-1, -512]),
        ("transpose", vec![512, 512], vec![512, 1], vec![1, 512]),
    ];
    for (name, dims, dst_strides, src_strides) in &cases {
        // Every case is past the class's L2, so the exemption is what decides.
        assert!(
            plan_footprint(dims, dst_strides, src_strides, 8) > (1 << 20),
            "{name}: the case must sit past the class's L2"
        );
        let plan = CopyPlan::compile(dims, dst_strides, src_strides).unwrap();
        let walk = replay_walk(&plan, dims, dst_strides, src_strides);
        assert_eq!(
            walk.len(),
            dims.iter().product::<usize>(),
            "{name}: visit count"
        );
        // The run length the pricing uses must be the run length the replay
        // walks: the leading run of unit steps on both sides.
        let walked_run = 1 + walk
            .windows(2)
            .take_while(|pair| {
                (pair[1].0 - pair[0].0).abs() == 1 && (pair[1].1 - pair[0].1).abs() == 1
            })
            .count();
        assert_eq!(
            walk_runs(&plan.fused).0,
            walked_run,
            "{name}: the plan counts {walked_run}-element runs, it priced {}",
            walk_runs(&plan.fused).0
        );
        let rate = plan.ns_per_element_on::<f64, f64>(avx512);
        if walk_streams(&walk) {
            assert_eq!(rate, row, "{name}: a streamed walk keeps the row");
        } else {
            let expected = strided_perm::copy_ns_per_element_for_plan(
                avx512,
                plan_footprint(dims, dst_strides, src_strides, 8),
                walked_run,
            );
            assert_eq!(
                rate, expected,
                "{name}: a walk that is not one run pays one line per {walked_run}-element run"
            );
            assert!(rate > row, "{name}: and never below the row");
        }
    }
    // The spilled case really is the spilled replay.
    let dims = [4usize; 9];
    let strides = dense(9, 4, -1);
    assert!(matches!(
        CopyPlan::compile(&dims, &strides, &strides).unwrap().fused,
        PairTraversal::Spilled(_)
    ));
}

/// The spilled tiled replay — a fused rank above the inline limit whose tiles
/// the model applies to the compressed axes — prices its fork gate and its
/// splitter at the plan rate too. #364's review found the rate was dropped on
/// this branch: it gated at the `Copy` row, so a plan priced at the beyond-L2
/// rate stayed serial where the same plan on the inline path forked.
#[cfg(feature = "parallel")]
#[test]
fn a_spilled_tiled_plan_past_l2_prices_its_splitter_at_its_own_rate() {
    use threadteam::{ledger, DispatchCosts, DispatchKind, HostClass, Pool, WidthCosts};
    let flat = WidthCosts::flat(core::time::Duration::from_micros(50));
    let costs = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, flat)
        .with(DispatchKind::InPool, flat)
        .with(DispatchKind::Outside, flat);
    let pool = Pool::builder()
        .threads(4)
        .dispatch_costs(costs)
        .build()
        .unwrap();
    let dims = [4usize; 9];
    let dst_strides = [1isize, 4, 16, 64, 256, 1024, 4096, 16384, 65536];
    let src_strides = [65536isize, 16384, 4096, 1024, 256, 64, 16, 4, 1];
    let plan = CopyPlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    assert!(
        matches!(
            plan.fused.tiles::<f64, f64>(),
            Some(crate::raw_ops::Tiles::Spilled(_))
        ),
        "the case must take the spilled tiled replay"
    );
    let class = HostClass::X86_64Avx512;
    let rate = plan.ns_per_element_on::<f64, f64>(class);
    let row = KernelClass::Copy.ns_per_element_of(class);
    // 262144 elements: 44.8 us at the row, 199.5 us at the plan rate (0.761 ns),
    // against a 50 us fork (PAYS = 3 requires 150 us).
    assert!(rate > row * 4.0);
    let len = 262_144;
    let mut installs = Vec::new();
    for class in [HostClass::X86_64Avx512, HostClass::Generic] {
        let src = vec![1.5f64; len];
        let mut dst = vec![0.0f64; len];
        let src_ref = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
        let mut dst_mut = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        plan.replay_on(class, &mut dst_mut, &src_ref, |d: &mut f64, s| *d = s, exec)
            .unwrap();
        assert_eq!(dst[0], 1.5);
        assert_eq!(dst[len - 1], 1.5);
        installs.push(ledger::installs(root));
    }
    assert!(
        installs[0] > 0,
        "the spilled splitter did not fork: the plan priced 262144 elements at {rate} ns"
    );
    assert_eq!(
        installs[1], 0,
        "priced for a class without a beyond-L2 rate the spilled replay must stay serial"
    );
}

/// The in-L2 regime of strided-rs#364 item 1: a transposing plan whose working
/// set fits the class's L2 cache still pays a cache line per element of its walk,
/// so it is priced above the flat `Copy` row — the row is the per-element rate of a
/// *contiguous* run, and a one-element-per-line transpose is not one. 256 x 256
/// `f64` is 1 MiB of source and destination together, exactly at the model's
/// inclusive L2 cutoff.
#[test]
fn an_in_l2_transposing_plan_is_priced_above_the_flat_row() {
    use threadteam::HostClass;
    let avx512 = HostClass::X86_64Avx512;
    let row = KernelClass::Copy.ns_per_element_of(avx512);
    let plan = CopyPlan::compile(&[256usize, 256], &[256, 1], &[1, 256]).unwrap();
    let rate = plan.ns_per_element_on::<f64, f64>(avx512);
    assert!(
        rate > row,
        "the in-L2 transposing plan is priced at {rate}, the flat contiguous row is {row}"
    );
    // The EVO-X2 fit did not sample exactly 1 MiB. For one-element runs it
    // gives 0.445 ns/run extra in L2 and 0.761 ns/element total beyond L2.
    // At the cutoff the model still uses the in-L2 estimate: 0.171 + 0.445.
    assert_eq!(rate, 0.616);
}

/// `UpdatePlan` replays the same traversal as `CopyPlan`, so it prices itself at
/// the same rate: the line per run of its walk, on the plan's footprint, at every
/// class. A `CopyPlan`-only pricing would leave the update path on the flat row
/// (strided-rs#364 item 5).
#[test]
fn an_update_plan_is_priced_like_a_copy_plan_of_the_same_walk() {
    use threadteam::HostClass;
    // Name, extents, destination strides, source strides.
    type Case = (&'static str, Vec<usize>, Vec<isize>, Vec<isize>);
    let cases: [Case; 4] = [
        (
            "transpose past L2",
            vec![512, 512],
            vec![512, 1],
            vec![1, 512],
        ),
        (
            "transpose in L2",
            vec![128, 128],
            vec![128, 1],
            vec![1, 128],
        ),
        ("one run", vec![512, 512], vec![1, 512], vec![1, 512]),
        ("four-element runs", vec![4, 64], vec![1, 1024], vec![1, 4]),
    ];
    for (name, dims, dst_strides, src_strides) in &cases {
        let copy = CopyPlan::compile(dims, dst_strides, src_strides).unwrap();
        let update = UpdatePlan::compile(dims, dst_strides, src_strides).unwrap();
        for class in [
            HostClass::X86_64Avx512,
            HostClass::Aarch64Apple,
            HostClass::Generic,
        ] {
            assert_eq!(
                update.ns_per_element_on::<f64, f64>(class),
                copy.ns_per_element_on::<f64, f64>(class),
                "{name}: {} prices the update path differently",
                class.name()
            );
        }
    }
}

/// The pooled replay of an `UpdatePlan` asks its forks at the plan's own rate, as
/// the `CopyPlan` replay does: 1024 elements of a 4 MiB working set are 175 ns at
/// the `x86_64-avx512` `Copy` row, below the 300 ns this pool asks for a fork, and
/// 779 ns at the plan's rate (strided-rs#364 item 5, #599). The class is named and the
/// control is the same plan priced for a class without a per-run term, so the fork
/// is the rate's and not the pool's, on every host.
#[cfg(feature = "parallel")]
#[test]
fn an_update_plan_past_l2_forks_at_its_own_rate() {
    use threadteam::{ledger, HostClass};
    let pool = crate::threading::test_pool(4);
    let dims = [1024usize];
    let strides = [256isize];
    let len = 1 + 1023 * 256;
    assert!(
        plan_footprint(&dims, &strides, &strides, 8) > (1 << 20),
        "the case must sit past the class's L2 for the rate to differ"
    );
    let plan = UpdatePlan::compile(&dims, &strides, &strides).unwrap();
    let mut installs = Vec::new();
    for class in [HostClass::X86_64Avx512, HostClass::Generic] {
        let src = vec![1.5f64; len];
        let mut dst = vec![0.0f64; len];
        let src_ref = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
        let mut dst_mut = RawStridedMut::new(&mut dst, &dims, &strides, 0).unwrap();
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        plan.replay_on(class, &mut dst_mut, &src_ref, |d: &mut f64, s| *d = s, exec)
            .unwrap();
        assert_eq!(dst[0], 1.5);
        assert_eq!(dst[1023 * 256], 1.5);
        installs.push(ledger::installs(root));
    }
    assert!(
        installs[0] > 0,
        "the update replay forked nowhere: it priced 1024 elements at the row, not at \
         {:.3} ns per element",
        plan.ns_per_element_on::<f64, f64>(HostClass::X86_64Avx512)
    );
    assert_eq!(
        installs[1], 0,
        "priced for a class without a per-run term the update replay must stay serial"
    );
}

/// A plan's `serial_cost` is its element count times the rate its own gate uses,
/// so a caller composing plans under an outer split can reuse that rate instead
/// of restating the model (strided-rs#363).
#[test]
fn serial_cost_is_elements_times_the_plans_own_rate() {
    use threadteam::HostClass;
    let host = HostClass::X86_64Avx512;
    let plan = CopyPlan::compile(&[512usize, 512], &[512, 1], &[1, 512]).unwrap();
    let expected = core::time::Duration::from_secs_f64(
        512.0 * 512.0 * plan.ns_per_element_on::<f64, f64>(host) * 1e-9,
    );
    assert_eq!(plan.serial_cost_on::<f64, f64>(host), expected);
    // The public method prices against the host the replay detects.
    assert_eq!(
        plan.serial_cost::<f64>(),
        plan.serial_cost_on::<f64, f64>(HostClass::detect())
    );
    // The element size selects the cache level: 257 x 257 f64 is 1.056 MB of
    // source and destination, past the class's 1 MiB L2, while f32 is inside it.
    let edge = CopyPlan::compile(&[257usize, 257], &[257, 1], &[1, 257]).unwrap();
    assert!(
        edge.serial_cost_on::<f64, f64>(host) > edge.serial_cost_on::<f32, f32>(host),
        "f64 crosses the L2 boundary at 257 x 257 where f32 does not"
    );
    // A contiguous plan keeps the `Copy` row at every footprint.
    let contiguous = CopyPlan::compile(&[4096usize], &[1], &[1]).unwrap();
    assert_eq!(
        contiguous.serial_cost_on::<f64, f64>(host),
        core::time::Duration::from_secs_f64(
            4096.0 * KernelClass::Copy.ns_per_element_of(host) * 1e-9
        )
    );
}

/// `UpdatePlan::serial_cost` has `CopyPlan::serial_cost`'s semantics: the two
/// replay the same fused traversal, so for one layout they price one replay
/// alike, on strided, L2-crossing and contiguous walks.
#[test]
fn update_plan_serial_cost_matches_the_copy_plan_of_its_layout() {
    use threadteam::HostClass;
    let host = HostClass::X86_64Avx512;
    let layouts: [(&[usize], &[isize], &[isize]); 3] = [
        (&[512, 512], &[512, 1], &[1, 512]),
        (&[257, 257], &[257, 1], &[1, 257]),
        (&[4096], &[1], &[1]),
    ];
    for (dims, dst, src) in layouts {
        let update = UpdatePlan::compile(dims, dst, src).unwrap();
        let copy = CopyPlan::compile(dims, dst, src).unwrap();
        assert_eq!(
            update.serial_cost_on::<f64, f64>(host),
            copy.serial_cost_on::<f64, f64>(host),
            "{dims:?}"
        );
        assert_eq!(
            update.serial_cost_on::<f32, f32>(host),
            copy.serial_cost_on::<f32, f32>(host),
            "{dims:?}"
        );
        let elements: usize = dims.iter().product();
        assert_eq!(
            update.serial_cost_on::<f64, f64>(host),
            core::time::Duration::from_secs_f64(
                elements as f64 * update.ns_per_element_on::<f64, f64>(host) * 1e-9
            )
        );
    }
    let plan = UpdatePlan::compile(&[64usize, 64], &[64, 1], &[1, 64]).unwrap();
    assert_eq!(
        plan.serial_cost::<f64>(),
        plan.serial_cost_on::<f64, f64>(HostClass::detect())
    );
}

/// Regression test for strided-rs#430: both inline (`replay_tiled`) and spilled
/// (`replay_spilled_tiled`) tiled replays narrow their splitter to the width
/// `for_len_at_rate` asks for instead of forking down to the caller's full token
/// budget. Tiny, deterministic, and independent of the host class.
#[cfg(feature = "parallel")]
#[test]
fn tiled_replay_forks_to_rate_width_not_token_budget() {
    use core::time::Duration;
    use threadteam::{DispatchCosts, DispatchKind, HostClass, Pool, WidthCosts};

    let class = HostClass::X86_64Avx512;
    let width_costs = WidthCosts::new([
        Duration::from_nanos(100),
        Duration::from_nanos(100),
        Duration::from_millis(1),
    ]);
    let costs = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, width_costs)
        .with(DispatchKind::InPool, width_costs)
        .with(DispatchKind::Outside, width_costs);
    let pool = Pool::builder()
        .threads(8)
        .dispatch_costs(costs)
        .build()
        .unwrap();

    // Inline tiled replay: 128 x 128 f64 transpose on an 8-slot token where
    // D(2) = D(4) = 100 ns and D(6) = 1 ms, so the rate asks for width 4 while
    // every width-2 fork still pays down to 8 leaves without narrowing.
    let dims = [128usize, 128];
    let dst_strides = [128isize, 1];
    let src_strides = [1isize, 128];
    let total = 128 * 128;
    let plan = CopyPlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    assert!(plan.fused.tiles::<f64, f64>().is_some());
    let rate = plan.ns_per_element_on::<f64, f64>(class);
    let planned = crate::cost::for_len_at_rate(Exec::new(&pool, 8).unwrap(), total, rate)
        .budget()
        .get();
    assert_eq!(planned, 4);

    let src: Vec<f64> = (0..total).map(|k| k as f64).collect();
    let mut dst = vec![0.0f64; total];
    let src_ref = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();
    let mut dst_mut = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    crate::threading::take_tiled_leaves();
    plan.replay_on(
        class,
        &mut dst_mut,
        &src_ref,
        |d: &mut f64, s| *d = s,
        Exec::new(&pool, 8).unwrap(),
    )
    .unwrap();
    let leaves = crate::threading::take_tiled_leaves();
    assert_eq!(
        leaves.len(),
        planned,
        "inline tiled replay forked to {} leaves instead of rate width {planned}",
        leaves.len()
    );
    assert_eq!(dst[0], src[0]);
    assert_eq!(dst[127 * 128 + 3], src[127 + 3 * 128]);

    // Spilled tiled replay: rank-9 reversed [4, 4, 4, 4, 4, 2, 2, 2, 2]
    // (16,384 elements) on the same 8-slot pool narrows to width 4 as well.
    let sdims = [4usize, 4, 4, 4, 4, 2, 2, 2, 2];
    let mut sdst = [0isize; 9];
    let mut ssrc = [0isize; 9];
    let mut stride = 1isize;
    for axis in 0..9 {
        sdst[axis] = stride;
        stride *= sdims[axis] as isize;
    }
    let mut stride = 1isize;
    for axis in (0..9).rev() {
        ssrc[axis] = stride;
        stride *= sdims[axis] as isize;
    }
    let spilled = CopyPlan::compile(&sdims, &sdst, &ssrc).unwrap();
    assert!(matches!(
        spilled.fused.tiles::<f64, f64>(),
        Some(crate::raw_ops::Tiles::Spilled(_))
    ));
    let srate = spilled.ns_per_element_on::<f64, f64>(class);
    let splanned = crate::cost::for_len_at_rate(Exec::new(&pool, 8).unwrap(), total, srate)
        .budget()
        .get();
    assert_eq!(splanned, 4);

    let mut sdst_buf = vec![0.0f64; total];
    let ssrc_ref = RawStridedRef::new(&src, &sdims, &ssrc, 0).unwrap();
    let mut sdst_mut = RawStridedMut::new(&mut sdst_buf, &sdims, &sdst, 0).unwrap();
    crate::threading::take_tiled_leaves();
    spilled
        .replay_on(
            class,
            &mut sdst_mut,
            &ssrc_ref,
            |d: &mut f64, s| *d = s,
            Exec::new(&pool, 8).unwrap(),
        )
        .unwrap();
    let sleaves = crate::threading::take_tiled_leaves();
    assert_eq!(
        sleaves.len(),
        splanned,
        "spilled tiled replay forked to {} leaves instead of rate width {splanned}",
        sleaves.len()
    );
    assert_eq!(sdst_buf[0], src[0]);
    assert_eq!(sdst_buf[total - 1], src[total - 1]);
}
