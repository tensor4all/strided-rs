use strided_kernel::Pool;

/// Shared four-worker pool for the bounded entries of this test.
fn pool() -> &'static Pool {
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Pool::builder().threads(4).build().unwrap())
}

/// A token with at most the given number of slots of the shared pool.
fn bounded(threads: usize) -> Exec<'static> {
    Exec::new(pool(), threads).unwrap()
}

use core::mem::MaybeUninit;
use num_complex::{Complex32, Complex64};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

use strided_fused::{ErasedFusedPlan, FusedInst, FusedOp, FusedPlan};
use strided_kernel::{
    batched_outer_product_into, batched_outer_product_into_uninit, broadcast_mul_into,
    broadcast_mul_into_uninit, compare_into, compare_into_uninit, mul_into, mul_into_uninit,
    CompareOp, ErasedRawStridedMut, ErasedRawStridedPtr, ErasedRawStridedRef,
    ErasedRawStridedUninitMut, Exec, Identity, KernelDType, StridedError, StridedView,
    StridedViewMut,
};

fn uninit_view<'a, T>(
    data: &'a mut [MaybeUninit<T>],
    dims: &'a [usize],
) -> StridedViewMut<'a, MaybeUninit<T>> {
    StridedViewMut::new(data, dims, &[1], 0).unwrap()
}

fn assume_init<T>(data: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut data = core::mem::ManuallyDrop::new(data);
    // SAFETY: `Vec::from_raw_parts` needs the pointer, length and capacity of a `Vec` allocated
    // for the target type, with the first `len` values initialized. `MaybeUninit<T>` has the size
    // and alignment of `T`, and `ManuallyDrop` hands over `data`'s own allocation exactly once.
    // Initialization is the callers': (lines 74, 108, 130, 155, 190, 220, 239, 250, 262, 279,
    // 522) pass buffers that a successful call filled through a layout that reaches every slot
    // (rank 1 with stride 1 over the whole buffer, `[2, 2]`/`[1, 2]`, or `[2, 3]`/`[1, 2]`).
    // `mul_into_uninit` (strided-basic/src/map_view.rs:2178), `compare_into_uninit`
    // (strided-basic/src/map_view.rs:1737), `broadcast_mul_into_uninit`
    // (strided-basic/src/map_view.rs:2361), `batched_outer_product_into_uninit`
    // (strided-basic/src/outer_product.rs:65) and `ErasedFusedPlan::execute_uninit`
    // (strided-fused/src/erased.rs:221) document that success initializes every logical
    // destination element.
    unsafe { Vec::from_raw_parts(data.as_mut_ptr().cast(), data.len(), data.capacity()) }
}

fn assert_mul_dtype<T>(lhs: &[T], rhs: &[T], expected: &[T])
where
    T: Copy
        + strided_kernel::KernelStorageElement
        + core::fmt::Debug
        + PartialEq
        + core::ops::Mul<Output = T>
        + Send
        + Sync
        + 'static,
{
    let dims = [lhs.len()];
    let lhs_view = StridedView::<_, Identity>::new(lhs, &dims, &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(rhs, &dims, &[1], 0).unwrap();
    let mut output = vec![MaybeUninit::uninit(); lhs.len()];
    mul_into_uninit(
        &mut uninit_view(&mut output, &dims),
        &lhs_view,
        &rhs_view,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(output), expected);
}

fn assert_mul_broadcast_outer_differential<T>(lhs: &[T], rhs: &[T])
where
    T: Copy
        + strided_kernel::KernelStorageElement
        + core::fmt::Debug
        + PartialEq
        + core::ops::Mul<Output = T>
        + Send
        + Sync
        + 'static,
{
    let dims = [lhs.len()];
    let lhs_view = StridedView::<_, Identity>::new(lhs, &dims, &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(rhs, &dims, &[1], 0).unwrap();

    let mut initialized = vec![lhs[0]; lhs.len()];
    mul_into(
        &mut StridedViewMut::new(&mut initialized, &dims, &[1], 0).unwrap(),
        &lhs_view,
        &rhs_view,
        Exec::serial(),
    )
    .unwrap();
    let mut uninitialized = vec![MaybeUninit::uninit(); lhs.len()];
    mul_into_uninit(
        &mut uninit_view(&mut uninitialized, &dims),
        &lhs_view,
        &rhs_view,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(uninitialized), initialized);

    let mut initialized = vec![lhs[0]; lhs.len()];
    broadcast_mul_into(
        &mut StridedViewMut::new(&mut initialized, &dims, &[1], 0).unwrap(),
        &lhs_view,
        &[0],
        &rhs_view,
        &[0],
        Exec::serial(),
    )
    .unwrap();
    let mut uninitialized = vec![MaybeUninit::uninit(); lhs.len()];
    broadcast_mul_into_uninit(
        &mut uninit_view(&mut uninitialized, &dims),
        &lhs_view,
        &[0],
        &rhs_view,
        &[0],
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(uninitialized), initialized);

    let outer_dims = [2usize, 2];
    let lhs_view = StridedView::<_, Identity>::new(&lhs[..2], &[2], &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(&rhs[..2], &[2], &[1], 0).unwrap();
    let mut initialized = vec![lhs[0]; 4];
    batched_outer_product_into(
        &mut StridedViewMut::new(&mut initialized, &outer_dims, &[1, 2], 0).unwrap(),
        &lhs_view,
        &rhs_view,
        1,
        1,
        Exec::serial(),
    )
    .unwrap();
    let mut uninitialized = vec![MaybeUninit::uninit(); 4];
    batched_outer_product_into_uninit(
        &mut StridedViewMut::new(&mut uninitialized, &outer_dims, &[1, 2], 0).unwrap(),
        &lhs_view,
        &rhs_view,
        1,
        1,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(uninitialized), initialized);
}

fn assert_compare_differential<T>(lhs: &[T], rhs: &[T])
where
    T: Copy + core::fmt::Debug + PartialOrd + Send + Sync + strided_kernel::KernelStorageElement,
{
    let dims = [lhs.len()];
    let lhs_view = StridedView::<_, Identity>::new(lhs, &dims, &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(rhs, &dims, &[1], 0).unwrap();
    for op in [
        CompareOp::Eq,
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
    ] {
        let mut initialized = vec![false; lhs.len()];
        compare_into(
            &mut StridedViewMut::new(&mut initialized, &dims, &[1], 0).unwrap(),
            &lhs_view,
            &rhs_view,
            op,
            Exec::serial(),
        )
        .unwrap();
        let mut uninitialized = vec![MaybeUninit::uninit(); lhs.len()];
        compare_into_uninit(
            &mut uninit_view(&mut uninitialized, &dims),
            &lhs_view,
            &rhs_view,
            op,
            Exec::serial(),
        )
        .unwrap();
        assert_eq!(assume_init(uninitialized), initialized);
    }
}

fn assert_fused_differential<T>(dtype: KernelDType, inputs: &[Vec<T>], plan: FusedPlan)
where
    T: Copy + core::fmt::Debug + PartialEq + strided_kernel::KernelStorageElement,
{
    let dims = [inputs[0].len()];
    let strides = [1isize];
    let refs: Vec<_> = inputs
        .iter()
        .map(|input| ErasedRawStridedRef::from_slice(input, &dims, &strides, 0).unwrap())
        .collect();
    let ptrs: Vec<_> = refs.iter().map(ErasedRawStridedPtr::from_ref).collect();
    let plan = ErasedFusedPlan::compile(dtype, plan).unwrap();

    for mut context in [Exec::serial(), bounded(2)] {
        let mut initialized = vec![inputs[0][0]; dims[0]];
        let mut initialized_dest =
            ErasedRawStridedMut::from_slice_mut(&mut initialized, &dims, &strides, 0).unwrap();
        plan.execute(&mut initialized_dest, &refs, context.reborrow())
            .unwrap();

        let mut uninitialized = vec![MaybeUninit::<T>::uninit(); dims[0]];
        let mut uninitialized_dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut uninitialized, &dims, &strides, 0)
                .unwrap();
        plan.execute_uninit(&mut uninitialized_dest, &ptrs, context.reborrow())
            .unwrap();
        assert_eq!(assume_init(uninitialized), initialized);
    }
}

#[test]
fn typed_uninitialized_full_overwrite_siblings_match_initialized_paths() {
    let lhs = [1i32, 2, 3, 4];
    let rhs = [5i32, 6, 7, 8];
    let lhs_view = StridedView::<_, Identity>::new(&lhs, &[4], &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(&rhs, &[4], &[1], 0).unwrap();

    let mut mul_out = vec![MaybeUninit::uninit(); 4];
    mul_into_uninit(
        &mut uninit_view(&mut mul_out, &[4]),
        &lhs_view,
        &rhs_view,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(mul_out), [5, 12, 21, 32]);

    let mut compare_out = vec![MaybeUninit::uninit(); 4];
    compare_into_uninit(
        &mut uninit_view(&mut compare_out, &[4]),
        &lhs_view,
        &rhs_view,
        CompareOp::Lt,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(compare_out), [true; 4]);

    let mut broadcast_out = vec![MaybeUninit::uninit(); 4];
    broadcast_mul_into_uninit(
        &mut uninit_view(&mut broadcast_out, &[4]),
        &lhs_view,
        &[0],
        &rhs_view,
        &[0],
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(broadcast_out), [5, 12, 21, 32]);

    let lhs_outer = [2i32, 3];
    let rhs_outer = [10i32, 20, 30];
    let lhs_outer_view = StridedView::<_, Identity>::new(&lhs_outer, &[2], &[1], 0).unwrap();
    let rhs_outer_view = StridedView::<_, Identity>::new(&rhs_outer, &[3], &[1], 0).unwrap();
    let mut outer_out = vec![MaybeUninit::uninit(); 6];
    let mut outer_view = StridedViewMut::new(&mut outer_out, &[2, 3], &[1, 2], 0).unwrap();
    batched_outer_product_into_uninit(
        &mut outer_view,
        &lhs_outer_view,
        &rhs_outer_view,
        1,
        1,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(assume_init(outer_out), [20, 30, 40, 60, 60, 90]);

    assert_mul_dtype(&[1.0f32, -2.0], &[3.0, 4.0], &[3.0, -8.0]);
    assert_mul_dtype(&[1.0f64, -2.0], &[3.0, 4.0], &[3.0, -8.0]);
    assert_mul_dtype(&[3i64, -4], &[5, 6], &[15, -24]);
    assert_mul_dtype(
        &[Complex32::new(1.0, 2.0), Complex32::new(3.0, -1.0)],
        &[Complex32::new(2.0, -1.0), Complex32::new(0.5, 2.0)],
        &[Complex32::new(4.0, 3.0), Complex32::new(3.5, 5.5)],
    );
    assert_mul_dtype(
        &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)],
        &[Complex64::new(2.0, -1.0), Complex64::new(0.5, 2.0)],
        &[Complex64::new(4.0, 3.0), Complex64::new(3.5, 5.5)],
    );

    assert_mul_broadcast_outer_differential(&[1.0f32, -2.0], &[3.0, 4.0]);
    assert_mul_broadcast_outer_differential(&[1.0f64, -2.0], &[3.0, 4.0]);
    assert_mul_broadcast_outer_differential(&[i32::MAX, -4], &[2, 6]);
    assert_mul_broadcast_outer_differential(&[i64::MAX, -4], &[2, 6]);
    assert_mul_broadcast_outer_differential(
        &[Complex32::new(1.0, 2.0), Complex32::new(3.0, -1.0)],
        &[Complex32::new(2.0, -1.0), Complex32::new(0.5, 2.0)],
    );
    assert_mul_broadcast_outer_differential(
        &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)],
        &[Complex64::new(2.0, -1.0), Complex64::new(0.5, 2.0)],
    );

    assert_compare_differential(&[1.0f32, -2.0], &[3.0, -2.0]);
    assert_compare_differential(&[1.0f64, -2.0], &[3.0, -2.0]);
    assert_compare_differential(&[1i32, -2], &[3, -2]);
    assert_compare_differential(&[1i64, -2], &[3, -2]);
    assert_compare_differential(&[true, false], &[false, false]);
}

#[test]
fn erased_fused_uninitialized_matches_initialized_for_every_dtype_and_specialization_family() {
    let unary = |op| FusedPlan {
        input_count: 1,
        outputs: vec![1].into_iter().collect(),
        ops: vec![FusedInst {
            op,
            inputs: vec![0].into_iter().collect(),
        }]
        .into_iter()
        .collect(),
    };
    let binary = |op| FusedPlan {
        input_count: 2,
        outputs: vec![2].into_iter().collect(),
        ops: vec![FusedInst {
            op,
            inputs: vec![0, 1].into_iter().collect(),
        }]
        .into_iter()
        .collect(),
    };

    if cfg!(feature = "dtype-bool") {
        assert_fused_differential(
            KernelDType::Bool,
            &[vec![true, false]],
            unary(FusedOp::Conj),
        );
    }
    if cfg!(feature = "dtype-f32") {
        assert_fused_differential(
            KernelDType::F32,
            &[vec![1.0f32, 2.0], vec![3.0, 4.0]],
            binary(FusedOp::Add),
        );
    }
    assert_fused_differential(
        KernelDType::F64,
        &[vec![1.0f64, 2.0], vec![3.0, 4.0]],
        binary(FusedOp::Add),
    );
    if cfg!(feature = "dtype-i32") {
        assert_fused_differential(
            KernelDType::I32,
            &[vec![i32::MAX, 2], vec![1, 4]],
            binary(FusedOp::Add),
        );
    }
    if cfg!(feature = "dtype-i64") {
        assert_fused_differential(
            KernelDType::I64,
            &[vec![i64::MAX, 2], vec![1, 4]],
            binary(FusedOp::Add),
        );
    }
    if cfg!(feature = "dtype-c32") {
        assert_fused_differential(
            KernelDType::C32,
            &[
                vec![Complex32::new(1.0, 2.0), Complex32::new(2.0, 1.0)],
                vec![Complex32::new(3.0, 1.0), Complex32::new(4.0, 2.0)],
            ],
            binary(FusedOp::Multiply),
        );
    }
    if cfg!(feature = "dtype-c64") {
        assert_fused_differential(
            KernelDType::C64,
            &[
                vec![Complex64::new(1.0, 2.0), Complex64::new(2.0, 1.0)],
                vec![Complex64::new(3.0, 1.0), Complex64::new(4.0, 2.0)],
            ],
            binary(FusedOp::Multiply),
        );
    }

    assert_fused_differential(
        KernelDType::F64,
        &[vec![1.0, 4.0], vec![0.0, 3.0], vec![2.0, 2.0]],
        FusedPlan {
            input_count: 3,
            outputs: vec![3].into_iter().collect(),
            ops: vec![FusedInst {
                op: FusedOp::Clamp,
                inputs: vec![0, 1, 2].into_iter().collect(),
            }]
            .into_iter()
            .collect(),
        },
    );
    assert_fused_differential(
        KernelDType::F64,
        &[vec![1.0, 2.0], vec![3.0, 4.0]],
        FusedPlan {
            input_count: 2,
            outputs: vec![3].into_iter().collect(),
            ops: vec![
                FusedInst {
                    op: FusedOp::Add,
                    inputs: vec![0, 1].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Multiply,
                    inputs: vec![2, 0].into_iter().collect(),
                },
            ]
            .into_iter()
            .collect(),
        },
    );
    assert_fused_differential(
        KernelDType::F64,
        &[vec![1.0, 2.0], vec![3.0, 4.0]],
        FusedPlan {
            input_count: 2,
            outputs: vec![3].into_iter().collect(),
            ops: vec![
                FusedInst {
                    op: FusedOp::Add,
                    inputs: vec![0, 1].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Multiply,
                    inputs: vec![0, 2].into_iter().collect(),
                },
            ]
            .into_iter()
            .collect(),
        },
    );
    assert_fused_differential(
        KernelDType::F64,
        &[vec![1.0, 2.0], vec![2.0, 3.0], vec![0.5, 1.0]],
        FusedPlan {
            input_count: 3,
            outputs: vec![5].into_iter().collect(),
            ops: vec![
                FusedInst {
                    op: FusedOp::Multiply,
                    inputs: vec![0, 1].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Add,
                    inputs: vec![3, 2].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Exp,
                    inputs: vec![4].into_iter().collect(),
                },
            ]
            .into_iter()
            .collect(),
        },
    );
    assert_fused_differential(
        KernelDType::F64,
        &[
            vec![4.0, 9.0],
            vec![2.0, 3.0],
            vec![1.0, 1.0],
            vec![4.0, 4.0],
        ],
        FusedPlan {
            input_count: 4,
            outputs: vec![8].into_iter().collect(),
            ops: vec![
                FusedInst {
                    op: FusedOp::Divide,
                    inputs: vec![0, 1].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Maximum,
                    inputs: vec![4, 2].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Minimum,
                    inputs: vec![5, 3].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Sqrt,
                    inputs: vec![6].into_iter().collect(),
                },
                FusedInst {
                    op: FusedOp::Rsqrt,
                    inputs: vec![7].into_iter().collect(),
                },
            ]
            .into_iter()
            .collect(),
        },
    );
}

#[test]
#[cfg_attr(not(feature = "dtype-bool"), ignore = "needs dtype-bool")]
fn erased_fused_uninitialized_replay_writes_valid_bool_output() {
    let lhs = [true, false, true, false];
    let dims = [4usize];
    let strides = [1isize];
    let plan = ErasedFusedPlan::compile(
        KernelDType::Bool,
        FusedPlan {
            input_count: 1,
            outputs: vec![1].into_iter().collect(),
            ops: vec![FusedInst {
                op: FusedOp::Conj,
                inputs: vec![0].into_iter().collect(),
            }]
            .into_iter()
            .collect(),
        },
    )
    .unwrap();
    let inputs = [ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap()];
    let mut output = vec![MaybeUninit::<bool>::uninit(); 4];
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut output, &dims, &strides, 0).unwrap();
    let inputs = inputs.map(|input| ErasedRawStridedPtr::from_ref(&input));
    plan.execute_uninit(&mut dest, &inputs, bounded(1)).unwrap();
    assert_eq!(assume_init(output), lhs);
}

#[test]
fn typed_uninitialized_validation_errors_leave_sentinels_untouched() {
    let lhs = [2i32, 3];
    let rhs = [5i32, 7];
    let lhs_view = StridedView::<_, Identity>::new(&lhs, &[2], &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(&rhs, &[2], &[1], 0).unwrap();
    let sentinel = MaybeUninit::new(99i32);
    let mut output = vec![sentinel; 2];
    let err = mul_into_uninit(
        &mut StridedViewMut::new(&mut output, &[2], &[0], 0).unwrap(),
        &lhs_view,
        &rhs_view,
        Exec::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        strided_kernel::StridedError::NonInjectiveOutputLayout
    ));
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the failed call did.
    assert!(output
        .iter()
        .all(|value| unsafe { value.assume_init() == 99 }));
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_fused_validation_errors_precede_writes_and_overlap_precedes_shared_refs() {
    let dims = [4usize];
    let strides = [1isize];
    let plan = ErasedFusedPlan::compile(
        KernelDType::I32,
        FusedPlan {
            input_count: 1,
            outputs: vec![1].into_iter().collect(),
            ops: vec![FusedInst {
                op: FusedOp::Conj,
                inputs: vec![0].into_iter().collect(),
            }]
            .into_iter()
            .collect(),
        },
    )
    .unwrap();

    let mut output = vec![MaybeUninit::new(99i32); 4];
    let ptr = NonNull::new(output.as_mut_ptr().cast::<u8>()).unwrap();
    // SAFETY: `from_raw_parts` (strided-view/src/raw.rs:204) needs a pointer into an allocation
    // aligned for the dtype with `byte_len` initialized bytes that stay alive for the
    // descriptor's use: `ptr` heads the live `output` (`i32`-aligned, every slot created
    // initialized). The descriptor overlaps the destination built from `output` below, which its
    // contract allows (strided-view/src/raw.rs:211); `ErasedFusedPlan::execute_uninit` rejects
    // that overlap before converting or reading it (strided-fused/src/erased.rs:319).
    let overlapping = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::I32,
            ptr,
            core::mem::size_of_val(output.as_slice()),
            &dims,
            &strides,
            0,
        )
        .unwrap()
    };
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut output, &dims, &strides, 0).unwrap();
    assert!(matches!(
        plan.execute_uninit(&mut dest, &[overlapping], Exec::serial()),
        Err(StridedError::OverlappingInputOutput { input: 0 })
    ));
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the failed call did.
    assert!(output
        .iter()
        .all(|value| unsafe { value.assume_init() == 99 }));

    let wrong_dtype = [1.0f32; 4];
    let wrong_dtype_ref =
        ErasedRawStridedRef::from_slice(&wrong_dtype, &dims, &strides, 0).unwrap();
    let mut output = vec![MaybeUninit::new(99i32); 4];
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut output, &dims, &strides, 0).unwrap();
    assert!(matches!(
        plan.execute_uninit(
            &mut dest,
            &[ErasedRawStridedPtr::from_ref(&wrong_dtype_ref)],
            Exec::serial()
        ),
        Err(StridedError::DTypeMismatch { .. })
    ));
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the failed call did.
    assert!(output
        .iter()
        .all(|value| unsafe { value.assume_init() == 99 }));

    let short_dims = [2usize];
    let short_input = [1i32; 2];
    let short_ref =
        ErasedRawStridedRef::from_slice(&short_input, &short_dims, &strides, 0).unwrap();
    let mut output = vec![MaybeUninit::new(99i32); 4];
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut output, &dims, &strides, 0).unwrap();
    assert!(matches!(
        plan.execute_uninit(
            &mut dest,
            &[ErasedRawStridedPtr::from_ref(&short_ref)],
            Exec::serial()
        ),
        Err(StridedError::ShapeMismatch(_, _))
    ));
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the failed call did.
    assert!(output
        .iter()
        .all(|value| unsafe { value.assume_init() == 99 }));

    let input = [1i32; 4];
    let input_ref = ErasedRawStridedRef::from_slice(&input, &dims, &strides, 0).unwrap();
    let input_ptr = ErasedRawStridedPtr::from_ref(&input_ref);
    let mut output = vec![MaybeUninit::new(99i32); 4];
    let mut noninjective =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut output, &dims, &[0], 0).unwrap();
    assert!(matches!(
        plan.execute_uninit(&mut noninjective, &[input_ptr], Exec::serial()),
        Err(StridedError::NonInjectiveOutputLayout)
    ));
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the failed call did.
    assert!(output
        .iter()
        .all(|value| unsafe { value.assume_init() == 99 }));
}

static PANIC_MUL_CALLS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy)]
struct PanicMul(i32);

impl core::ops::Mul for PanicMul {
    type Output = i32;

    fn mul(self, rhs: Self) -> i32 {
        if PANIC_MUL_CALLS.fetch_add(1, Ordering::SeqCst) == 2 {
            panic!("intentional partial-write probe");
        }
        self.0 * rhs.0
    }
}

#[test]
fn partial_write_panic_leaves_maybe_uninit_destination_safe_to_drop() {
    PANIC_MUL_CALLS.store(0, Ordering::SeqCst);
    let lhs = [PanicMul(2); 8];
    let rhs = [PanicMul(3); 8];
    let lhs_view = StridedView::<_, Identity>::new(&lhs, &[8], &[1], 0).unwrap();
    let rhs_view = StridedView::<_, Identity>::new(&rhs, &[8], &[1], 0).unwrap();
    let mut output = vec![MaybeUninit::new(99i32); 8];
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        mul_into_uninit(
            &mut uninit_view(&mut output, &[8]),
            &lhs_view,
            &rhs_view,
            Exec::serial(),
        )
        .unwrap();
    }));
    assert!(result.is_err());
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the panicking call wrote before it unwound.
    assert_eq!(unsafe { output[0].assume_init() }, 6);
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the panicking call wrote before it unwound.
    assert_eq!(unsafe { output[1].assume_init() }, 6);
    // SAFETY: every slot of `output` was created as `MaybeUninit::new(99)`, and the
    // uninitialized-destination paths only ever store initialized values, so each slot is
    // initialized whatever the panicking call wrote before it unwound.
    assert_eq!(unsafe { output[3].assume_init() }, 99);
    drop(output);
}

#[cfg(feature = "parallel")]
#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_fused_uninitialized_parallel_replay_preserves_wrapping_integer_semantics() {
    let len = (32 * 1024) + 65;
    let lhs = vec![i32::MAX; len];
    let rhs = vec![2i32; len];
    let dims = [len];
    let strides = [1isize];
    let plan = ErasedFusedPlan::compile(
        KernelDType::I32,
        FusedPlan {
            input_count: 2,
            outputs: vec![2].into_iter().collect(),
            ops: vec![FusedInst {
                op: FusedOp::Multiply,
                inputs: vec![0, 1].into_iter().collect(),
            }]
            .into_iter()
            .collect(),
        },
    )
    .unwrap();
    let inputs = [
        ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap(),
        ErasedRawStridedRef::from_slice(&rhs, &dims, &strides, 0).unwrap(),
    ];
    let mut output = vec![MaybeUninit::<i32>::uninit(); len];
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut output, &dims, &strides, 0).unwrap();
    let inputs = inputs.map(|input| ErasedRawStridedPtr::from_ref(&input));
    plan.execute_uninit(&mut dest, &inputs, bounded(2)).unwrap();
    // SAFETY: `output` has `len` slots under `[len]`/`[1]`, so the layout reaches every slot, and
    // the successful `ErasedFusedPlan::execute_uninit` above initialized every logical
    // destination element (strided-fused/src/erased.rs:221).
    assert!(output
        .iter()
        .all(|value| unsafe { value.assume_init() == -2 }));
}
