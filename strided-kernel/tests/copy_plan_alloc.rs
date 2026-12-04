// Exercises every dtype; a reduced set (tensor4all/strided-rs#553) is covered
// by `tests/dtype_features.rs`.
#![cfg(all(
    feature = "dtype-f64",
    feature = "dtype-f32",
    feature = "dtype-c64",
    feature = "dtype-c32",
    feature = "dtype-i32",
    feature = "dtype-i64",
    feature = "dtype-bool"
))]
//! Asserts the zero-allocation contract of prepared erased/raw replay for ranks
//! at most `RAW_FUSED_RANK_LIMIT`, and of serial prepared execution above it.
//!
//! This lives in its own integration-test binary because it installs a
//! counting global allocator; keeping it isolated avoids counting noise from
//! unrelated tests. Serial windows count only the calling thread, because the
//! test harness and runtime threads can allocate at any time and a process
//! wide count made the typed baseline window flaky on Linux CI.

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

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};

use num_complex::Complex64;
use strided_fused::{ErasedFusedPlan, FusedInst, FusedOp, FusedPlan};
use strided_kernel::{
    copy_scale_raw, erased_map_into, erased_zip_into, map_into, zip_map2_into, CopyPlan,
    ErasedConcatenatePlan, ErasedCopyPlan, ErasedDynamicSlicePlan, ErasedDynamicUpdateSlicePlan,
    ErasedGatherPlan, ErasedMapOp, ErasedPadPlan, ErasedRawStridedMut, ErasedRawStridedPtr,
    ErasedRawStridedRef, ErasedRawStridedUninitMut, ErasedReducePlan, ErasedReversePlan,
    ErasedScatterPlan, ErasedSlicePlan, ErasedZipOp, Exec, GatherSpec, Identity, KernelDType,
    RawStridedMut, RawStridedRef, ReduceOp, ScatterSpec, StridedView, StridedViewMut,
};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn record_allocation() {
    ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
    // `try_with` fails only during thread teardown, when nothing is counted.
    let _ = THREAD_ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

fn as_bytes<T>(data: &[T]) -> &[u8] {
    // SAFETY: `slice::from_raw_parts` needs `size_of_val(data)` initialized, readable bytes at
    // `data`'s address for the borrow. `data` is a live `&[T]` covering exactly those bytes, and
    // `u8` needs no alignment. The bytes are all initialized only if `T` has no padding: every
    // call in this file (lines 1016, 1020, 1034) passes an `f64` array, none of which has
    // padding. This generic safe helper would expose padding bytes for a padded `T`.
    unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data)) }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_allocation();
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Allocations made by the calling thread while `run` executes.
fn count_allocations(run: impl FnOnce()) -> usize {
    let before = THREAD_ALLOCATIONS.with(Cell::get);
    run();
    THREAD_ALLOCATIONS.with(Cell::get) - before
}

/// Allocations made by every thread while `run` executes, so a parallel
/// context's worker allocations are counted too.
fn count_allocations_all_threads(mut run: impl FnMut()) -> usize {
    // Minimum of three rounds: a pool worker's one-time first touch (thread-local
    // registration allocates on macOS) is not a per-call allocation (#321).
    (0..3)
        .map(|_| {
            let before = ALLOCATIONS.load(Ordering::SeqCst);
            run();
            ALLOCATIONS.load(Ordering::SeqCst) - before
        })
        .min()
        .unwrap_or(0)
}

fn assert_fused_uninit_allocation_parity(mint: &dyn Fn() -> Exec<'static>, fused_plan: FusedPlan) {
    let mut initialized_exec = mint();
    let mut uninitialized_exec = mint();
    let dims = [1usize << 16];
    let strides = [1isize];
    let lhs = vec![1.25f64; dims[0]];
    let rhs = vec![2.0f64; dims[0]];
    let lhs_ref = ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap();
    let rhs_ref = ErasedRawStridedRef::from_slice(&rhs, &dims, &strides, 0).unwrap();
    let inputs = [lhs_ref, rhs_ref];
    let input_ptrs = [
        ErasedRawStridedPtr::from_ref(&lhs_ref),
        ErasedRawStridedPtr::from_ref(&rhs_ref),
    ];
    let plan = ErasedFusedPlan::compile(KernelDType::F64, fused_plan).unwrap();
    let mut initialized = vec![0.0f64; dims[0]];
    let mut initialized_dest =
        ErasedRawStridedMut::from_slice_mut(&mut initialized, &dims, &strides, 0).unwrap();
    plan.execute(&mut initialized_dest, &inputs, initialized_exec.reborrow())
        .unwrap();
    let initialized_allocations = count_allocations_all_threads(|| {
        for _ in 0..8 {
            plan.execute(&mut initialized_dest, &inputs, initialized_exec.reborrow())
                .unwrap();
        }
    });
    let mut uninitialized = vec![MaybeUninit::<f64>::uninit(); dims[0]];
    let mut uninitialized_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninitialized, &dims, &strides, 0)
            .unwrap();
    plan.execute_uninit(
        &mut uninitialized_dest,
        &input_ptrs,
        uninitialized_exec.reborrow(),
    )
    .unwrap();
    let uninitialized_allocations = count_allocations_all_threads(|| {
        for _ in 0..8 {
            plan.execute_uninit(
                &mut uninitialized_dest,
                &input_ptrs,
                uninitialized_exec.reborrow(),
            )
            .unwrap();
        }
    });
    assert!(
        uninitialized_allocations <= initialized_allocations,
        "uninitialized={uninitialized_allocations}, initialized={initialized_allocations}"
    );
}

// One test function: the counter is process-global, so concurrently running
// sibling tests would leak their setup allocations into the counted window.
#[test]
fn execute_is_allocation_free_up_to_rank_limit() {
    #[cfg(feature = "parallel")]
    {
        let compile_allocations = count_allocations(|| {
            let plan = CopyPlan::compile(&[2, 2], &[1, 2], &[1, 2]).unwrap();
            std::hint::black_box(plan);
        });
        assert_eq!(
            compile_allocations, 0,
            "provably disjoint small CopyPlan compile must not allocate"
        );
    }

    // Rank 8 (the RAW_FUSED_RANK_LIMIT boundary), permuted strides so fusion
    // cannot collapse everything into one contiguous run.
    let dims = [2usize; 8];
    let dst_strides: Vec<isize> = (0..8).map(|axis| 1isize << axis).collect();
    let src_strides: Vec<isize> = (0..8).rev().map(|axis| 1isize << axis).collect();
    let src: Vec<f64> = (0..256).map(|value| value as f64).collect();
    let mut dst = vec![0.0f64; 256];

    let plan = CopyPlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    let mut dest = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();

    // Warm up (first call may fault pages but must not allocate either).
    plan.execute(&mut dest, &source, Exec::serial()).unwrap();

    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, Exec::serial()).unwrap();
            plan.execute_scale(&mut dest, &source, 2.0, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(allocations, 0, "execute/execute_scale must not allocate");

    // Above the inline limit the fused traversal spills. The stateless raw call
    // still fuses into one transient rank-sized scratch; its replay, like a
    // prepared plan's serial execution, holds the spilled cursor on the stack.
    let dims = [2usize; 9];
    let dst_strides: Vec<isize> = (0..9).map(|axis| 1isize << axis).collect();
    let src_strides: Vec<isize> = (0..9).rev().map(|axis| 1isize << axis).collect();
    let src: Vec<f64> = (0..512).map(|value| value as f64).collect();
    let mut dst = vec![0.0f64; 512];
    let mut dest = RawStridedMut::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &src_strides, 0).unwrap();

    let allocations = count_allocations(|| {
        for _ in 0..16 {
            copy_scale_raw(&mut dest, &source, 1.0).unwrap();
        }
    });
    assert!(
        allocations <= 16,
        "a spilled rank-9 raw call may allocate only its fusion scratch, got {allocations}"
    );

    let plan = CopyPlan::compile(&dims, &dst_strides, &src_strides).unwrap();
    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, Exec::serial()).unwrap();
            plan.execute_scale(&mut dest, &source, 2.0, Exec::serial())
                .unwrap();
        }
    });
    // A spilled execution asks the shared cache-block model from stack storage
    // and replays with a stack cursor (#469).
    assert_eq!(allocations, 0, "a spilled rank-9 plan execution allocated");

    let dims = [4usize, 4];
    let strides = [1isize, 4];
    let src: Vec<Complex64> = (0..16)
        .map(|value| Complex64::new(value as f64, -(value as f64)))
        .collect();
    let mut dst = vec![Complex64::default(); 16];

    let plan = CopyPlan::compile(&dims, &strides, &strides).unwrap();
    let mut dest = RawStridedMut::new(&mut dst, &dims, &strides, 0).unwrap();
    let source = RawStridedRef::new(&src, &dims, &strides, 0).unwrap();
    plan.execute_conj(&mut dest, &source, Exec::serial())
        .unwrap();

    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute_conj(&mut dest, &source, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(allocations, 0, "execute_conj must not allocate");

    let dims = [2usize; 8];
    let dst_strides: Vec<isize> = (0..8).map(|axis| 1isize << axis).collect();
    let src_strides: Vec<isize> = (0..8).rev().map(|axis| 1isize << axis).collect();
    let src: Vec<f64> = (0..256).map(|value| value as f64).collect();
    let mut dst = vec![0.0f64; 256];

    let plan =
        ErasedCopyPlan::compile(KernelDType::F64, &dims, &dst_strides, &src_strides).unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &dims, &src_strides, 0).unwrap();
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &dst_strides, 0).unwrap();

    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, Exec::serial()).unwrap();
        }
    });
    assert_eq!(allocations, 0, "erased execute must not allocate");

    let dims = [2usize; 8];
    let strides = col_major_strides(&dims);
    let lhs_data = vec![7i64; 256];
    let rhs_data = vec![3i64; 256];
    let mut rhs_zero_data = rhs_data.clone();
    rhs_zero_data[255] = 0;
    let lhs = ErasedRawStridedRef::from_slice(&lhs_data, &dims, &strides, 0).unwrap();
    let rhs = ErasedRawStridedRef::from_slice(&rhs_data, &dims, &strides, 0).unwrap();
    let rhs_zero = ErasedRawStridedRef::from_slice(&rhs_zero_data, &dims, &strides, 0).unwrap();
    let mut success_dst = vec![0i64; 256];
    let mut reject_dst = vec![77i64; 256];
    let mut success_dest =
        ErasedRawStridedMut::from_slice_mut(&mut success_dst, &dims, &strides, 0).unwrap();
    let mut reject_dest =
        ErasedRawStridedMut::from_slice_mut(&mut reject_dst, &dims, &strides, 0).unwrap();
    erased_zip_into(
        KernelDType::I64,
        ErasedZipOp::Divide,
        &mut success_dest,
        &ErasedRawStridedPtr::from_ref(&lhs),
        &ErasedRawStridedPtr::from_ref(&rhs),
        Exec::serial(),
    )
    .unwrap();
    assert!(matches!(
        erased_zip_into(
            KernelDType::I64,
            ErasedZipOp::Divide,
            &mut reject_dest,
            &ErasedRawStridedPtr::from_ref(&lhs),
            &ErasedRawStridedPtr::from_ref(&rhs_zero),
            Exec::serial()
        ),
        Err(strided_kernel::StridedError::IntegerDivisionByZero { op: "divide" })
    ));
    let success_allocations = count_allocations(|| {
        erased_zip_into(
            KernelDType::I64,
            ErasedZipOp::Divide,
            &mut success_dest,
            &ErasedRawStridedPtr::from_ref(&lhs),
            &ErasedRawStridedPtr::from_ref(&rhs),
            Exec::serial(),
        )
        .unwrap();
    });
    let rejecting_allocations = count_allocations(|| {
        assert!(matches!(
            erased_zip_into(
                KernelDType::I64,
                ErasedZipOp::Divide,
                &mut reject_dest,
                &ErasedRawStridedPtr::from_ref(&lhs),
                &ErasedRawStridedPtr::from_ref(&rhs_zero),
                Exec::serial()
            ),
            Err(strided_kernel::StridedError::IntegerDivisionByZero { op: "divide" })
        ));
    });
    assert_eq!(
        success_allocations, 0,
        "rank-8 raw_any success must not allocate"
    );
    assert_eq!(
        rejecting_allocations, 0,
        "rank-8 raw_any rejection must not allocate"
    );

    let dims = [256usize];
    let strides = [1isize];
    let lhs: Vec<f64> = (0..256).map(|value| value as f64).collect();
    let rhs: Vec<f64> = (0..256).map(|value| (value + 1) as f64).collect();
    let lhs_ref = ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap();
    let rhs_ref = ErasedRawStridedRef::from_slice(&rhs, &dims, &strides, 0).unwrap();
    let mut dst = vec![0.0f64; 256];
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &strides, 0).unwrap();

    let mut typed_dst = vec![0.0f64; 256];
    let lhs_view: StridedView<'_, f64, Identity> =
        StridedView::new(&lhs, &dims, &strides, 0).unwrap();
    let rhs_view: StridedView<'_, f64, Identity> =
        StridedView::new(&rhs, &dims, &strides, 0).unwrap();
    let mut typed_dest = StridedViewMut::new(&mut typed_dst, &dims, &strides, 0).unwrap();
    // Warm each exact counted sequence symmetrically so TLS/coverage runtime
    // initialization is outside both allocation windows.
    zip_map2_into(
        &mut typed_dest,
        &lhs_view,
        &rhs_view,
        |lhs, rhs| lhs + rhs,
        Exec::serial(),
    )
    .unwrap();
    map_into(
        &mut typed_dest,
        &lhs_view,
        |value: f64| -value,
        Exec::serial(),
    )
    .unwrap();
    erased_zip_into(
        KernelDType::F64,
        ErasedZipOp::Add,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        &ErasedRawStridedPtr::from_ref(&rhs_ref),
        Exec::serial(),
    )
    .unwrap();
    erased_map_into(
        KernelDType::F64,
        ErasedMapOp::Negate,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        Exec::serial(),
    )
    .unwrap();
    let kernel_allocations = count_allocations(|| {
        for _ in 0..16 {
            zip_map2_into(
                &mut typed_dest,
                &lhs_view,
                &rhs_view,
                |lhs, rhs| lhs + rhs,
                Exec::serial(),
            )
            .unwrap();
            map_into(
                &mut typed_dest,
                &lhs_view,
                |value: f64| -value,
                Exec::serial(),
            )
            .unwrap();
        }
    });
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            erased_zip_into(
                KernelDType::F64,
                ErasedZipOp::Add,
                &mut dest,
                &ErasedRawStridedPtr::from_ref(&lhs_ref),
                &ErasedRawStridedPtr::from_ref(&rhs_ref),
                Exec::serial(),
            )
            .unwrap();
            erased_map_into(
                KernelDType::F64,
                ErasedMapOp::Negate,
                &mut dest,
                &ErasedRawStridedPtr::from_ref(&lhs_ref),
                Exec::serial(),
            )
            .unwrap();
        }
    });
    assert_eq!(
        allocations, kernel_allocations,
        "one-shot erased map/zip must not allocate beyond the typed kernels"
    );

    let add_mul = FusedPlan {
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
    };
    let fallback = FusedPlan {
        input_count: 2,
        outputs: vec![3].into_iter().collect(),
        ops: vec![
            FusedInst {
                op: FusedOp::Add,
                inputs: vec![0, 1].into_iter().collect(),
            },
            FusedInst {
                op: FusedOp::Exp,
                inputs: vec![2].into_iter().collect(),
            },
        ]
        .into_iter()
        .collect(),
    };
    let mints: [&dyn Fn() -> Exec<'static>; 2] = [&|| Exec::serial(), &|| bounded(4)];
    for mint in mints {
        assert_fused_uninit_allocation_parity(mint, add_mul.clone());
        assert_fused_uninit_allocation_parity(mint, fallback.clone());
    }

    let dims = [3usize, 2];
    let input_strides = [1isize, 3];
    let output_strides = [2isize, 3];
    let lhs = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let rhs = [6.0f64, 5.0, 4.0, 3.0, 2.0, 1.0];
    let lhs_ref = ErasedRawStridedRef::from_slice(&lhs, &dims, &input_strides, 0).unwrap();
    let rhs_ref = ErasedRawStridedRef::from_slice(&rhs, &dims, &input_strides, 0).unwrap();
    let mut dst = [0.0f64; 8];
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &dims, &output_strides, 0).unwrap();
    let reference_strides = [2isize, 7];
    let mut reference_dst = [0.0f64; 12];
    let mut reference_dest =
        ErasedRawStridedMut::from_slice_mut(&mut reference_dst, &dims, &reference_strides, 0)
            .unwrap();
    erased_map_into(
        KernelDType::F64,
        ErasedMapOp::Negate,
        &mut reference_dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        Exec::serial(),
    )
    .unwrap();
    erased_zip_into(
        KernelDType::F64,
        ErasedZipOp::Add,
        &mut reference_dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        &ErasedRawStridedPtr::from_ref(&rhs_ref),
        Exec::serial(),
    )
    .unwrap();
    erased_map_into(
        KernelDType::F64,
        ErasedMapOp::Negate,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        Exec::serial(),
    )
    .unwrap();
    erased_zip_into(
        KernelDType::F64,
        ErasedZipOp::Add,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&lhs_ref),
        &ErasedRawStridedPtr::from_ref(&rhs_ref),
        Exec::serial(),
    )
    .unwrap();
    let kernel_allocations = count_allocations(|| {
        erased_map_into(
            KernelDType::F64,
            ErasedMapOp::Negate,
            &mut reference_dest,
            &ErasedRawStridedPtr::from_ref(&lhs_ref),
            Exec::serial(),
        )
        .unwrap();
        erased_zip_into(
            KernelDType::F64,
            ErasedZipOp::Add,
            &mut reference_dest,
            &ErasedRawStridedPtr::from_ref(&lhs_ref),
            &ErasedRawStridedPtr::from_ref(&rhs_ref),
            Exec::serial(),
        )
        .unwrap();
    });
    let allocations = count_allocations(|| {
        erased_map_into(
            KernelDType::F64,
            ErasedMapOp::Negate,
            &mut dest,
            &ErasedRawStridedPtr::from_ref(&lhs_ref),
            Exec::serial(),
        )
        .unwrap();
        erased_zip_into(
            KernelDType::F64,
            ErasedZipOp::Add,
            &mut dest,
            &ErasedRawStridedPtr::from_ref(&lhs_ref),
            &ErasedRawStridedPtr::from_ref(&rhs_ref),
            Exec::serial(),
        )
        .unwrap();
    });
    assert_eq!(
        allocations, kernel_allocations,
        "validated one-shot raw replay must not repeat allocating injectivity checks"
    );

    let src_dims = [2usize; 8];
    let src_strides: Vec<isize> = (0..8).map(|axis| 1isize << axis).collect();
    let dest_dims = [2usize; 4];
    let dest_strides: Vec<isize> = (0..4).map(|axis| 1isize << axis).collect();
    let axes = [1usize, 3, 5, 7];
    let src: Vec<f64> = (0..256).map(|value| value as f64).collect();
    let mut dst = vec![0.0f64; 16];

    let plan = ErasedReducePlan::compile_axes(
        KernelDType::F64,
        ReduceOp::Sum,
        &src_dims,
        &src_strides,
        &dest_dims,
        &dest_strides,
        &axes,
    )
    .unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &src_dims, &src_strides, 0).unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &dest_dims, &dest_strides, 0).unwrap();

    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, Exec::serial()).unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased reduce-axis execute must not allocate"
    );

    let sum_squares_axis_plan = ErasedReducePlan::compile_axes(
        KernelDType::F64,
        ReduceOp::SumSquares,
        &src_dims,
        &src_strides,
        &dest_dims,
        &dest_strides,
        &axes,
    )
    .unwrap();
    sum_squares_axis_plan
        .execute(&mut dest, &source, Exec::serial())
        .unwrap();
    let allocations = count_allocations(|| {
        sum_squares_axis_plan
            .execute(&mut dest, &source, Exec::serial())
            .unwrap();
    });
    assert_eq!(
        allocations, 0,
        "erased sum-squares axis execute must not allocate"
    );

    let sum_squares_dims = [4096usize];
    let sum_squares_strides = [1isize];
    let sum_squares_src = vec![1.25f64; sum_squares_dims[0]];
    let mut sum_squares_dst = [0.0f64];
    let sum_squares_plan = ErasedReducePlan::compile(
        KernelDType::F64,
        ReduceOp::SumSquares,
        &sum_squares_dims,
        &sum_squares_strides,
    )
    .unwrap();
    let sum_squares_source = ErasedRawStridedRef::from_slice(
        &sum_squares_src,
        &sum_squares_dims,
        &sum_squares_strides,
        0,
    )
    .unwrap();
    let mut sum_squares_dest =
        ErasedRawStridedMut::from_slice_mut(&mut sum_squares_dst, &[], &[], 0).unwrap();

    sum_squares_plan
        .execute(&mut sum_squares_dest, &sum_squares_source, Exec::serial())
        .unwrap();
    let allocations = count_allocations(|| {
        sum_squares_plan
            .execute(&mut sum_squares_dest, &sum_squares_source, Exec::serial())
            .unwrap();
    });
    assert_eq!(
        allocations, 0,
        "compact sum-squares replay must not allocate"
    );

    let src_dims = [2usize; 8];
    let src_strides: Vec<isize> = (0..8).map(|axis| 1isize << axis).collect();
    let start_dims = [8usize];
    let start_strides = [1isize];
    let slice_dims = [2usize; 8];
    let slice_strides: Vec<isize> = (0..8).map(|axis| 1isize << axis).collect();
    let starts = [0i64; 8];
    let src: Vec<f64> = (0..256).map(|value| value as f64).collect();
    let mut dst = vec![0.0f64; 256];
    let plan = ErasedDynamicSlicePlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &src_dims,
        &src_strides,
        &start_dims,
        &start_strides,
        &slice_dims,
        &slice_strides,
        &slice_dims,
    )
    .unwrap();
    let source = ErasedRawStridedRef::from_slice(&src, &src_dims, &src_strides, 0).unwrap();
    let starts_ref =
        ErasedRawStridedRef::from_slice(&starts, &start_dims, &start_strides, 0).unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &slice_dims, &slice_strides, 0).unwrap();

    plan.execute(&mut dest, &source, &starts_ref, Exec::serial())
        .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, &starts_ref, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased dynamic-slice execute must not allocate"
    );

    let update_dims = [1usize; 8];
    let update_strides: Vec<isize> = (0..8).map(|_| 0isize).collect();
    let starts = [1i64; 8];
    let update = [7.0f64];
    let mut dst = vec![0.0f64; 256];
    let plan = ErasedDynamicUpdateSlicePlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &src_dims,
        &src_strides,
        &start_dims,
        &start_strides,
        &update_dims,
        &update_strides,
        &src_dims,
        &src_strides,
    )
    .unwrap();
    let starts_ref =
        ErasedRawStridedRef::from_slice(&starts, &start_dims, &start_strides, 0).unwrap();
    let update_ref =
        ErasedRawStridedRef::from_slice(&update, &update_dims, &update_strides, 0).unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &src_dims, &src_strides, 0).unwrap();

    plan.execute(&mut dest, &source, &update_ref, &starts_ref, Exec::serial())
        .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, &update_ref, &starts_ref, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased dynamic-update-slice execute must not allocate"
    );

    let index_dims = [4usize, 8];
    let index_strides = [1isize, 4];
    let indices: Vec<i64> = (0..8)
        .flat_map(|axis| (0..4).map(move |batch| ((axis + batch) & 1) as i64))
        .collect();
    let update_dims = [4usize];
    let update_strides = [1isize];
    let updates = [1.0f64, 2.0, 3.0, 4.0];
    let mut dst = vec![0.0f64; 256];
    let plan = ErasedScatterPlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &src_dims,
        &src_strides,
        &index_dims,
        &index_strides,
        &update_dims,
        &update_strides,
        &src_dims,
        &src_strides,
        ScatterSpec {
            update_window_dims: vec![],
            inserted_window_dims: (0..8).collect(),
            scatter_dims_to_operand_dims: (0..8).collect(),
            index_vector_dim: 1,
        },
    )
    .unwrap();
    let index_ref =
        ErasedRawStridedRef::from_slice(&indices, &index_dims, &index_strides, 0).unwrap();
    let update_ref =
        ErasedRawStridedRef::from_slice(&updates, &update_dims, &update_strides, 0).unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &src_dims, &src_strides, 0).unwrap();

    plan.execute(&mut dest, &source, &index_ref, &update_ref, Exec::serial())
        .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, &index_ref, &update_ref, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(allocations, 0, "erased scatter execute must not allocate");

    let window_index_dims = [2usize, 1];
    let window_index_strides = [1isize, 2];
    let window_indices = [0i64, 1];
    let window_update_dims = [2usize; 8];
    let window_update_strides = src_strides.clone();
    let window_updates = vec![1.0f64; 256];
    let window_plan = ErasedScatterPlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &src_dims,
        &src_strides,
        &window_index_dims,
        &window_index_strides,
        &window_update_dims,
        &window_update_strides,
        &src_dims,
        &src_strides,
        ScatterSpec {
            update_window_dims: (1..8).collect(),
            inserted_window_dims: vec![0],
            scatter_dims_to_operand_dims: vec![0],
            index_vector_dim: 1,
        },
    )
    .unwrap();
    // The compile itself must not allocate within the inline bound: the axis
    // validators used to build a `Vec<bool>` per call (post-review regression).
    let compile_spec = ScatterSpec {
        update_window_dims: (1..8).collect(),
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    // Capture references (which are `Copy`) so only the owned spec moves.
    let src_dims_ref = &src_dims;
    let src_strides_ref = &src_strides;
    let index_dims_ref = &window_index_dims;
    let index_strides_ref = &window_index_strides;
    let update_dims_ref = &window_update_dims;
    let update_strides_ref = &window_update_strides;
    let compile_allocations = count_allocations(move || {
        let plan = ErasedScatterPlan::compile(
            KernelDType::F64,
            KernelDType::I64,
            src_dims_ref,
            src_strides_ref,
            index_dims_ref,
            index_strides_ref,
            update_dims_ref,
            update_strides_ref,
            src_dims_ref,
            src_strides_ref,
            compile_spec,
        )
        .unwrap();
        std::hint::black_box(plan);
    });
    assert_eq!(
        compile_allocations, 0,
        "rank-8 scatter compile must not allocate"
    );
    // `GatherPlan::compile` must move its owned spec rather than clone it.
    let gather_operand_dims = [3usize, 4];
    let gather_operand_strides = [1isize, 3];
    let gather_index_dims = [2usize, 1];
    let gather_index_strides = [1isize, 2];
    let gather_dest_dims = [2usize, 3];
    let gather_dest_strides = [1isize, 2];
    let gather_spec = GatherSpec {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![1],
        start_index_map: vec![1],
        index_vector_dim: 1,
        slice_sizes: vec![3, 1],
    };
    let gather_compile_allocations = count_allocations(move || {
        let plan = ErasedGatherPlan::compile(
            KernelDType::F64,
            KernelDType::I64,
            &gather_operand_dims,
            &gather_operand_strides,
            &gather_index_dims,
            &gather_index_strides,
            &gather_dest_dims,
            &gather_dest_strides,
            gather_spec,
        )
        .unwrap();
        std::hint::black_box(plan);
    });
    assert_eq!(
        gather_compile_allocations, 0,
        "gather compile must not clone its spec"
    );
    let window_index = ErasedRawStridedRef::from_slice(
        &window_indices,
        &window_index_dims,
        &window_index_strides,
        0,
    )
    .unwrap();
    let window_update = ErasedRawStridedRef::from_slice(
        &window_updates,
        &window_update_dims,
        &window_update_strides,
        0,
    )
    .unwrap();
    let mut window_dst = vec![0.0f64; 256];
    let mut window_dest =
        ErasedRawStridedMut::from_slice_mut(&mut window_dst, &src_dims, &src_strides, 0).unwrap();
    window_plan
        .execute(
            &mut window_dest,
            &source,
            &window_index,
            &window_update,
            Exec::serial(),
        )
        .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            window_plan
                .execute(
                    &mut window_dest,
                    &source,
                    &window_index,
                    &window_update,
                    Exec::serial(),
                )
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "rank-8 windowed scatter execute must not allocate"
    );

    let starts_usize = [0usize; 8];
    let limits = [2usize; 8];
    let slice_steps = [1usize; 8];
    let mut dst = vec![0.0f64; 256];
    let plan = ErasedSlicePlan::compile(
        KernelDType::F64,
        &src_dims,
        &src_strides,
        &src_dims,
        &src_strides,
        &starts_usize,
        &limits,
        &slice_steps,
    )
    .unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &src_dims, &src_strides, 0).unwrap();

    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, Exec::serial()).unwrap();
        }
    });
    assert_eq!(allocations, 0, "erased slice execute must not allocate");
    let mut uninit_dst = vec![MaybeUninit::<f64>::uninit(); 256];
    let mut uninit_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninit_dst, &src_dims, &src_strides, 0)
            .unwrap();
    let source_ptr = ErasedRawStridedPtr::from_ref(&source);
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute_uninit(&mut uninit_dest, &source_ptr, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased uninitialized slice execute must not allocate"
    );

    let axes: Vec<usize> = (0..8).collect();
    let mut dst = vec![0.0f64; 256];
    let plan = ErasedReversePlan::compile(
        KernelDType::F64,
        &src_dims,
        &src_strides,
        &src_strides,
        &axes,
    )
    .unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &src_dims, &src_strides, 0).unwrap();

    plan.execute(&mut dest, &source, Exec::serial()).unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, Exec::serial()).unwrap();
        }
    });
    assert_eq!(allocations, 0, "erased reverse execute must not allocate");
    let mut uninit_dst = vec![MaybeUninit::<f64>::uninit(); 256];
    let mut uninit_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninit_dst, &src_dims, &src_strides, 0)
            .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute_uninit(&mut uninit_dest, &source_ptr, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased uninitialized reverse execute must not allocate"
    );

    let edge = [0i64; 8];
    let mut interior = [0i64; 8];
    interior[0] = 1;
    let mut pad_dims = src_dims;
    pad_dims[0] = 3;
    let pad_strides = col_major_strides(&pad_dims);
    let fill = [0.0f64];
    let mut dst = vec![0.0f64; 384];
    let plan = ErasedPadPlan::compile(
        KernelDType::F64,
        &src_dims,
        &src_strides,
        &pad_dims,
        &pad_strides,
        &edge,
        &edge,
        &interior,
    )
    .unwrap();
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &pad_dims, &pad_strides, 0).unwrap();

    plan.execute(&mut dest, &source, as_bytes(&fill), Exec::serial())
        .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &source, as_bytes(&fill), Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(allocations, 0, "erased pad execute must not allocate");
    let mut uninit_dst = vec![MaybeUninit::<f64>::uninit(); 384];
    let mut uninit_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninit_dst, &pad_dims, &pad_strides, 0)
            .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute_uninit(
                &mut uninit_dest,
                &source_ptr,
                as_bytes(&fill),
                Exec::serial(),
            )
            .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased uninitialized generic pad execute must not allocate"
    );

    let mut left_dims = [2usize; 8];
    left_dims[0] = 1;
    let right_dims = left_dims;
    let left_strides = col_major_strides(&left_dims);
    let right_strides = left_strides.clone();
    let left: Vec<f64> = (0..128).map(|value| value as f64).collect();
    let right: Vec<f64> = (128..256).map(|value| value as f64).collect();
    let mut dst = vec![0.0f64; 256];
    let input_dims = [&left_dims[..], &right_dims[..]];
    let input_strides = [&left_strides[..], &right_strides[..]];
    let plan = ErasedConcatenatePlan::compile(
        KernelDType::F64,
        &input_dims,
        &input_strides,
        &src_dims,
        &src_strides,
        0,
    )
    .unwrap();
    let left_ref = ErasedRawStridedRef::from_slice(&left, &left_dims, &left_strides, 0).unwrap();
    let right_ref =
        ErasedRawStridedRef::from_slice(&right, &right_dims, &right_strides, 0).unwrap();
    let inputs = [left_ref, right_ref];
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut dst, &src_dims, &src_strides, 0).unwrap();

    plan.execute(&mut dest, &inputs, Exec::serial()).unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute(&mut dest, &inputs, Exec::serial()).unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased concatenate execute must not allocate"
    );
    let input_ptrs = [
        ErasedRawStridedPtr::from_ref(&inputs[0]),
        ErasedRawStridedPtr::from_ref(&inputs[1]),
    ];
    let mut uninit_dst = vec![MaybeUninit::<f64>::uninit(); 256];
    let mut uninit_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninit_dst, &src_dims, &src_strides, 0)
            .unwrap();
    let allocations = count_allocations(|| {
        for _ in 0..16 {
            plan.execute_uninit(&mut uninit_dest, &input_ptrs, Exec::serial())
                .unwrap();
        }
    });
    assert_eq!(
        allocations, 0,
        "erased uninitialized concatenate execute must not allocate"
    );

    let dims = [32usize];
    let strides = [1isize];
    let lhs = [1.0f64; 32];
    let rhs = [2.0f64; 32];
    let inputs = [
        ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap(),
        ErasedRawStridedRef::from_slice(&rhs, &dims, &strides, 0).unwrap(),
    ];
    let input_ptrs = inputs.each_ref().map(ErasedRawStridedPtr::from_ref);
    let plan = ErasedFusedPlan::compile(
        KernelDType::F64,
        FusedPlan {
            input_count: 2,
            outputs: vec![2].into_iter().collect(),
            ops: vec![FusedInst {
                op: FusedOp::Add,
                inputs: vec![0, 1].into_iter().collect(),
            }]
            .into_iter()
            .collect(),
        },
    )
    .unwrap();

    let mut initialized = vec![0.0f64; 32];
    let mut initialized_dest =
        ErasedRawStridedMut::from_slice_mut(&mut initialized, &dims, &strides, 0).unwrap();
    plan.execute(&mut initialized_dest, &inputs, Exec::serial())
        .unwrap();
    let initialized_allocations = count_allocations_all_threads(|| {
        for _ in 0..8 {
            plan.execute(&mut initialized_dest, &inputs, Exec::serial())
                .unwrap();
        }
    });

    let mut uninitialized = vec![MaybeUninit::<f64>::uninit(); 32];
    let mut uninitialized_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninitialized, &dims, &strides, 0)
            .unwrap();
    plan.execute_uninit(&mut uninitialized_dest, &input_ptrs, Exec::serial())
        .unwrap();
    let uninitialized_allocations = count_allocations_all_threads(|| {
        for _ in 0..8 {
            plan.execute_uninit(&mut uninitialized_dest, &input_ptrs, Exec::serial())
                .unwrap();
        }
    });

    assert!(
        uninitialized_allocations <= initialized_allocations,
        "uninitialized replay allocated beyond initialized path: initialized={initialized_allocations}, uninitialized={uninitialized_allocations}"
    );
}

fn col_major_strides(dims: &[usize]) -> Vec<isize> {
    let mut stride = 1isize;
    dims.iter()
        .map(|&dim| {
            let current = stride;
            stride *= dim as isize;
            current
        })
        .collect()
}
