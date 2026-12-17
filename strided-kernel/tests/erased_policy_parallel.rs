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
#![cfg(feature = "parallel")]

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
use strided_kernel::execution::{tree_width, KernelClass};
use strided_kernel::{
    erased_zip_into, ErasedConcatenatePlan, ErasedCopyPlan, ErasedDynamicSlicePlan,
    ErasedDynamicUpdateSlicePlan, ErasedGatherPlan, ErasedPadPlan, ErasedRawStridedMut,
    ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut, ErasedReducePlan,
    ErasedScatterPlan, ErasedZipOp, Exec, GatherSpec, KernelDType, ReduceOp, ScatterSpec,
    StridedError,
};

const LARGE_LEN: usize = (1 << 15) + 65;

fn as_bytes<T>(data: &[T]) -> &[u8] {
    // SAFETY: `slice::from_raw_parts` needs `size_of_val(data)` initialized, readable bytes at
    // `data`'s address for the borrow. `data` is a live `&[T]` covering exactly those bytes, and
    // `u8` needs no alignment. The bytes are all initialized only if `T` has no padding: every
    // call in this file (lines 474, 508) passes an `i32` array, none of which has padding. This
    // generic safe helper would expose padding bytes for a padded `T`.
    unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data)) }
}

fn bounded_context() -> Exec<'static> {
    bounded(2)
}

#[test]
fn large_one_shot_zip_matches_serial() {
    let dims = [LARGE_LEN];
    let strides = [1isize];
    let lhs: Vec<f64> = (0..LARGE_LEN).map(|index| index as f64).collect();
    let rhs: Vec<f64> = (0..LARGE_LEN)
        .map(|index| (LARGE_LEN - index) as f64)
        .collect();

    let run = |ctx: Exec| {
        let lhs = ErasedRawStridedRef::from_slice(&lhs, &dims, &strides, 0).unwrap();
        let rhs = ErasedRawStridedRef::from_slice(&rhs, &dims, &strides, 0).unwrap();
        let mut output = vec![0.0f64; LARGE_LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dims, &strides, 0).unwrap();
        erased_zip_into(
            KernelDType::F64,
            ErasedZipOp::Add,
            &mut dest,
            &ErasedRawStridedPtr::from_ref(&lhs),
            &ErasedRawStridedPtr::from_ref(&rhs),
            ctx,
        )
        .unwrap();
        output
    };

    assert_eq!(run(bounded_context()), run(Exec::serial()));
}

#[test]
fn bounded_one_shot_rejects_noninjective_destination_before_raw_replay() {
    let dims = [LARGE_LEN];
    let source_strides = [1isize];
    let dest_strides = [0isize];
    let lhs = vec![1.0f64; LARGE_LEN];
    let rhs = vec![2.0f64; LARGE_LEN];
    let lhs = ErasedRawStridedRef::from_slice(&lhs, &dims, &source_strides, 0).unwrap();
    let rhs = ErasedRawStridedRef::from_slice(&rhs, &dims, &source_strides, 0).unwrap();
    let mut actual = [7.0f64];
    let mut dest =
        ErasedRawStridedMut::from_slice_mut(&mut actual, &dims, &dest_strides, 0).unwrap();

    let error = erased_zip_into(
        KernelDType::F64,
        ErasedZipOp::Add,
        &mut dest,
        &ErasedRawStridedPtr::from_ref(&lhs),
        &ErasedRawStridedPtr::from_ref(&rhs),
        bounded_context(),
    )
    .unwrap_err();

    assert!(matches!(error, StridedError::NonInjectiveOutputLayout));
    assert_eq!(actual, [7.0]);
}

#[test]
fn large_erased_copy_matches_serial() {
    const ROWS: usize = 257;
    const COLS: usize = 129;
    const LEN: usize = ROWS * COLS;
    let dims = [ROWS, COLS];
    let src_strides = [COLS as isize, 1isize];
    let dest_strides = [1isize, ROWS as isize];
    let source: Vec<i64> = (0..LEN).map(|index| index as i64 - 17).collect();
    let plan =
        ErasedCopyPlan::compile(KernelDType::I64, &dims, &dest_strides, &src_strides).unwrap();

    let run = |ctx: Exec| {
        let source_ref = ErasedRawStridedRef::from_slice(&source, &dims, &src_strides, 0).unwrap();
        let mut output = vec![0i64; LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dims, &dest_strides, 0).unwrap();
        plan.execute(&mut dest, &source_ref, ctx).unwrap();
        output
    };

    assert_eq!(run(bounded_context()), run(Exec::serial()));
}

#[test]
fn large_erased_axis_reduce_matches_serial() {
    let src_dims = [LARGE_LEN, 2usize];
    let src_strides = [1isize, LARGE_LEN as isize];
    let dest_dims = [LARGE_LEN];
    let dest_strides = [1isize];
    let source: Vec<i32> = (0..LARGE_LEN * 2)
        .map(|index| (index % 251) as i32 - 113)
        .collect();
    let plan = ErasedReducePlan::compile_axes(
        KernelDType::I32,
        ReduceOp::Sum,
        &src_dims,
        &src_strides,
        &dest_dims,
        &dest_strides,
        &[1],
    )
    .unwrap();

    let run = |ctx: Exec| {
        let source_ref =
            ErasedRawStridedRef::from_slice(&source, &src_dims, &src_strides, 0).unwrap();
        let mut output = vec![0i32; LARGE_LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dest_dims, &dest_strides, 0).unwrap();
        plan.execute(&mut dest, &source_ref, ctx).unwrap();
        output
    };

    assert_eq!(run(bounded_context()), run(Exec::serial()));

    let rank8_dims = [2, 2, 2, 2, 2, 2, 2, LARGE_LEN];
    let rank8_strides = [1, 2, 4, 8, 16, 32, 64, 128];
    let rank8_source: Vec<i32> = (0..128 * LARGE_LEN)
        .map(|index| (index % 251) as i32 - 113)
        .collect();
    let rank8_plan = ErasedReducePlan::compile_axes(
        KernelDType::I32,
        ReduceOp::Sum,
        &rank8_dims,
        &rank8_strides,
        &dest_dims,
        &dest_strides,
        &[6, 0, 3, 1, 5, 2, 4],
    )
    .unwrap();
    let run_rank8 = |ctx: Exec| {
        let source_ref =
            ErasedRawStridedRef::from_slice(&rank8_source, &rank8_dims, &rank8_strides, 0).unwrap();
        let mut output = vec![0i32; LARGE_LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dest_dims, &dest_strides, 0).unwrap();
        rank8_plan.execute(&mut dest, &source_ref, ctx).unwrap();
        output
    };
    assert_eq!(run_rank8(bounded_context()), run_rank8(Exec::serial()));
}

#[test]
fn large_erased_gather_matches_serial() {
    let dims = [LARGE_LEN];
    let strides = [1isize];
    let operand: Vec<f64> = (0..LARGE_LEN).map(|index| index as f64 * 0.5).collect();
    let indices: Vec<i64> = (0..LARGE_LEN)
        .map(|index| (LARGE_LEN - 1 - index) as i64)
        .collect();
    let spec = GatherSpec {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };
    let plan = ErasedGatherPlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &dims,
        &strides,
        &dims,
        &strides,
        &dims,
        &strides,
        spec,
    )
    .unwrap();

    let run = |ctx: Exec| {
        let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
        let index_ref = ErasedRawStridedRef::from_slice(&indices, &dims, &strides, 0).unwrap();
        let mut output = vec![0.0f64; LARGE_LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dims, &strides, 0).unwrap();
        plan.execute(&mut dest, &operand_ref, &index_ref, ctx)
            .unwrap();
        output
    };

    assert_eq!(run(bounded_context()), run(Exec::serial()));
}

#[test]
fn generic_gather_matches_across_threshold_for_initialized_and_uninit_outputs() {
    use core::time::Duration;
    use threadteam::{DispatchCosts, WidthCosts};

    const UNEVEN_LEN: usize = 131_074;
    // Make the largest fixture reach the parallel branch across host cost tables.
    let cheap = WidthCosts::flat(Duration::from_micros(1));
    let parallel_pool = Pool::builder()
        .threads(4)
        .dispatch_costs(DispatchCosts::new(cheap, cheap, cheap))
        .build()
        .unwrap();
    for &len in &[4_096usize, 1 << 15, (1 << 15) + 2, UNEVEN_LEN] {
        let batch = len / 2;
        let mut exec = if len == UNEVEN_LEN {
            let exec = Exec::new(&parallel_pool, 4).unwrap();
            assert_ne!(batch % 4, 0);
            assert_eq!(tree_width(&exec, KernelClass::Copy, len).get(), 4);
            exec
        } else {
            bounded(4)
        };
        let operand_dims = [2usize, batch];
        let operand_strides = [1isize, 2];
        let operand: Vec<f64> = (0..len).map(|index| index as f64 * 0.25).collect();
        let index_dims = [batch, 1];
        let index_strides = [1isize, batch as isize];
        let indices: Vec<i64> = (0..batch)
            .map(|index| ((index * 5 + 1) % batch) as i64)
            .collect();
        let dest_dims = operand_dims;
        let dest_strides = operand_strides;
        let plan = ErasedGatherPlan::compile(
            KernelDType::F64,
            KernelDType::I64,
            &operand_dims,
            &operand_strides,
            &index_dims,
            &index_strides,
            &dest_dims,
            &dest_strides,
            GatherSpec {
                offset_dims: vec![0],
                collapsed_slice_dims: vec![1],
                start_index_map: vec![1],
                index_vector_dim: 1,
                slice_sizes: vec![2, 1],
            },
        )
        .unwrap();
        let source =
            ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
        let index =
            ErasedRawStridedRef::from_slice(&indices, &index_dims, &index_strides, 0).unwrap();
        let expected: Vec<_> = indices
            .iter()
            .flat_map(|&index| {
                let start = index as usize * operand_dims[0];
                operand[start..start + operand_dims[0]].iter().copied()
            })
            .collect();
        let mut serial = vec![0.0f64; len];
        let mut serial_dest =
            ErasedRawStridedMut::from_slice_mut(&mut serial, &dest_dims, &dest_strides, 0).unwrap();
        plan.execute(&mut serial_dest, &source, &index, Exec::serial())
            .unwrap();
        assert_eq!(serial, expected);

        let mut initialized = vec![0.0f64; len];
        let mut initialized_dest =
            ErasedRawStridedMut::from_slice_mut(&mut initialized, &dest_dims, &dest_strides, 0)
                .unwrap();
        plan.execute(&mut initialized_dest, &source, &index, exec.reborrow())
            .unwrap();
        assert_eq!(initialized, expected);

        let mut raw = vec![MaybeUninit::<f64>::uninit(); len];
        let mut uninit_dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut raw, &dest_dims, &dest_strides, 0)
                .unwrap();
        plan.execute_uninit(
            &mut uninit_dest,
            &ErasedRawStridedPtr::from_ref(&source),
            &ErasedRawStridedPtr::from_ref(&index),
            exec,
        )
        .unwrap();
        for (actual, expected) in raw.iter().zip(&expected) {
            // SAFETY: `raw` has `len` slots under `dest_dims` `[2, len / 2]` with strides `[1,
            // 2]`; every `len` here is even, so the layout reaches every slot, and the successful
            // `ErasedGatherPlan::execute_uninit` above overwrote every reachable slot
            // (strided-kernel/src/erased.rs:814).
            assert_eq!(unsafe { actual.assume_init_ref() }, expected);
        }
    }
}

#[test]
fn large_erased_dynamic_slice_and_update_match_serial() {
    let operand_dims = [LARGE_LEN + 128];
    let operand_strides = [1isize];
    let starts_dims = [1usize];
    let starts_strides = [1isize];
    let window_dims = [LARGE_LEN];
    let window_strides = [1isize];
    let operand: Vec<i32> = (0..LARGE_LEN + 128)
        .map(|index| (index % 997) as i32 - 411)
        .collect();
    let update: Vec<i32> = (0..LARGE_LEN)
        .map(|index| 1000 + (index % 31) as i32)
        .collect();
    let starts = [64i64];

    let slice = ErasedDynamicSlicePlan::compile(
        KernelDType::I32,
        KernelDType::I64,
        &operand_dims,
        &operand_strides,
        &starts_dims,
        &starts_strides,
        &window_dims,
        &window_strides,
        &window_dims,
    )
    .unwrap();
    let update_slice = ErasedDynamicUpdateSlicePlan::compile(
        KernelDType::I32,
        KernelDType::I64,
        &operand_dims,
        &operand_strides,
        &starts_dims,
        &starts_strides,
        &window_dims,
        &window_strides,
        &operand_dims,
        &operand_strides,
    )
    .unwrap();

    let run_slice = |mut ctx: Exec| {
        let operand_ref =
            ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
        let starts_ref =
            ErasedRawStridedRef::from_slice(&starts, &starts_dims, &starts_strides, 0).unwrap();
        let mut output = vec![0i32; LARGE_LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &window_dims, &window_strides, 0)
                .unwrap();
        slice
            .execute(&mut dest, &operand_ref, &starts_ref, ctx.reborrow())
            .unwrap();
        output
    };
    let run_update = |ctx: Exec| {
        let operand_ref =
            ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
        let update_ref =
            ErasedRawStridedRef::from_slice(&update, &window_dims, &window_strides, 0).unwrap();
        let starts_ref =
            ErasedRawStridedRef::from_slice(&starts, &starts_dims, &starts_strides, 0).unwrap();
        let mut output = vec![0i32; LARGE_LEN + 128];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &operand_dims, &operand_strides, 0)
                .unwrap();
        update_slice
            .execute(&mut dest, &operand_ref, &update_ref, &starts_ref, ctx)
            .unwrap();
        output
    };

    assert_eq!(run_slice(bounded_context()), run_slice(Exec::serial()));
    assert_eq!(run_update(bounded_context()), run_update(Exec::serial()));
}

#[test]
fn dynamic_slice_and_update_match_serial_at_threshold_boundaries() {
    const THRESHOLD: usize = 1 << 15;
    for len in [THRESHOLD - 2, THRESHOLD, THRESHOLD + 2] {
        let cols = len / 2;
        let operand_dims = [3usize, cols];
        let window_dims = [2usize, cols];
        let operand_strides = [1isize, 3];
        let window_strides = [1isize, 2];
        let starts_dims = [2usize];
        let starts_strides = [1isize];
        let operand: Vec<i32> = (0..3 * cols).map(|index| index as i32 - 17).collect();
        let update: Vec<i32> = (0..len).map(|index| 1000 + index as i32).collect();
        let starts = [1i64, 0];
        let source =
            ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
        let update_ref =
            ErasedRawStridedRef::from_slice(&update, &window_dims, &window_strides, 0).unwrap();
        let starts_ref =
            ErasedRawStridedRef::from_slice(&starts, &starts_dims, &starts_strides, 0).unwrap();
        let slice = ErasedDynamicSlicePlan::compile(
            KernelDType::I32,
            KernelDType::I64,
            &operand_dims,
            &operand_strides,
            &starts_dims,
            &starts_strides,
            &window_dims,
            &window_strides,
            &window_dims,
        )
        .unwrap();
        let update_slice = ErasedDynamicUpdateSlicePlan::compile(
            KernelDType::I32,
            KernelDType::I64,
            &operand_dims,
            &operand_strides,
            &starts_dims,
            &starts_strides,
            &window_dims,
            &window_strides,
            &operand_dims,
            &operand_strides,
        )
        .unwrap();

        let run_slice = |ctx: Exec| {
            let mut output = vec![0i32; len];
            let mut dest =
                ErasedRawStridedMut::from_slice_mut(&mut output, &window_dims, &window_strides, 0)
                    .unwrap();
            slice.execute(&mut dest, &source, &starts_ref, ctx).unwrap();
            output
        };
        let run_update = |ctx: Exec| {
            let mut output = vec![0i32; 3 * cols];
            let mut dest = ErasedRawStridedMut::from_slice_mut(
                &mut output,
                &operand_dims,
                &operand_strides,
                0,
            )
            .unwrap();
            update_slice
                .execute(&mut dest, &source, &update_ref, &starts_ref, ctx)
                .unwrap();
            output
        };

        assert_eq!(run_slice(bounded_context()), run_slice(Exec::serial()));
        assert_eq!(run_update(bounded_context()), run_update(Exec::serial()));
    }
}

#[test]
fn large_erased_pad_matches_serial() {
    let operand_dims = [LARGE_LEN];
    let operand_strides = [1isize];
    let dest_dims = [LARGE_LEN + 128];
    let dest_strides = [1isize];
    let edge_low = [64i64];
    let edge_high = [64i64];
    let interior = [0i64];
    let fill = [-7i32];
    let operand: Vec<i32> = (0..LARGE_LEN).map(|index| index as i32).collect();
    let plan = ErasedPadPlan::compile(
        KernelDType::I32,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();

    let run = |ctx: Exec| {
        let operand_ref =
            ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
        let mut output = vec![0i32; LARGE_LEN + 128];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dest_dims, &dest_strides, 0).unwrap();
        plan.execute(&mut dest, &operand_ref, as_bytes(&fill), ctx)
            .unwrap();
        output
    };

    assert_eq!(run(bounded_context()), run(Exec::serial()));
}

#[test]
fn generic_pad_matches_serial_at_threshold_boundaries() {
    for len in [(1usize << 15) - 1, 1usize << 15, (1usize << 15) + 1] {
        let dims = [1usize, len];
        let strides = [1isize, 1];
        let edge = [0i64, 0];
        let interior = [1i64, 0];
        let fill = [-7i32];
        let operand = (0..len).map(|index| index as i32).collect::<Vec<_>>();
        let plan = ErasedPadPlan::compile(
            KernelDType::I32,
            &dims,
            &strides,
            &dims,
            &strides,
            &edge,
            &edge,
            &interior,
        )
        .unwrap();
        let run = |ctx: Exec| {
            let operand_ref =
                ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
            let mut output = vec![0i32; len];
            let mut dest =
                ErasedRawStridedMut::from_slice_mut(&mut output, &dims, &strides, 0).unwrap();
            plan.execute(&mut dest, &operand_ref, as_bytes(&fill), ctx)
                .unwrap();
            output
        };
        assert_eq!(run(bounded_context()), run(Exec::serial()), "len={len}");
    }
}

#[test]
fn large_erased_scatter_matches_serial_with_overlaps() {
    let dims = [LARGE_LEN];
    let strides = [1isize];
    let index_dims = [LARGE_LEN, 1usize];
    let index_strides = [1isize, LARGE_LEN as isize];
    let operand: Vec<f64> = (0..LARGE_LEN).map(|index| index as f64).collect();
    let updates: Vec<f64> = (0..LARGE_LEN)
        .map(|index| (index % 17) as f64 - 3.0)
        .collect();
    let indices: Vec<i64> = (0..LARGE_LEN).map(|index| (index % 1024) as i64).collect();
    let spec = ScatterSpec {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let plan = ErasedScatterPlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &dims,
        &strides,
        &index_dims,
        &index_strides,
        &dims,
        &strides,
        &dims,
        &strides,
        spec,
    )
    .unwrap();

    let run = |ctx: Exec| {
        let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
        let index_ref =
            ErasedRawStridedRef::from_slice(&indices, &index_dims, &index_strides, 0).unwrap();
        let update_ref = ErasedRawStridedRef::from_slice(&updates, &dims, &strides, 0).unwrap();
        let mut output = vec![0.0f64; LARGE_LEN];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dims, &strides, 0).unwrap();
        plan.execute(&mut dest, &operand_ref, &index_ref, &update_ref, ctx)
            .unwrap();
        output
    };

    assert_eq!(run(bounded_context()), run(Exec::serial()));
}

#[test]
fn large_erased_concatenate_matches_serial_for_initialized_and_uninit_outputs() {
    // Several segments, one reversed, odd total above the threshold.
    let lens = [LARGE_LEN / 3, 17usize, LARGE_LEN / 2 + 3, 0, 1001];
    let strides_of = |position: usize| [if position == 2 { -1isize } else { 1 }];
    let data: Vec<Vec<i64>> = lens
        .iter()
        .enumerate()
        .map(|(position, &len)| {
            (0..len)
                .map(|index| 1_000_000 * position as i64 + index as i64)
                .collect()
        })
        .collect();
    let dims: Vec<[usize; 1]> = lens.iter().map(|&len| [len]).collect();
    let strides: Vec<[isize; 1]> = (0..lens.len()).map(strides_of).collect();
    let total: usize = lens.iter().sum();
    let dest_dims = [total];
    let dest_strides = [1isize];
    let input_dims: Vec<&[usize]> = dims.iter().map(|d| &d[..]).collect();
    let input_strides: Vec<&[isize]> = strides.iter().map(|s| &s[..]).collect();
    let plan = ErasedConcatenatePlan::compile(
        KernelDType::I64,
        &input_dims,
        &input_strides,
        &dest_dims,
        &dest_strides,
        0,
    )
    .unwrap();
    let inputs: Vec<ErasedRawStridedRef<'_>> = data
        .iter()
        .enumerate()
        .map(|(position, values)| {
            let offset = if position == 2 {
                lens[2] as isize - 1
            } else {
                0
            };
            ErasedRawStridedRef::from_slice(values, &dims[position], &strides[position], offset)
                .unwrap()
        })
        .collect();
    let mut expected = Vec::with_capacity(total);
    for (position, values) in data.iter().enumerate() {
        if position == 2 {
            expected.extend(values.iter().rev());
        } else {
            expected.extend(values.iter());
        }
    }

    let run = |ctx: Exec| {
        let mut output = vec![-1i64; total];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &dest_dims, &dest_strides, 0).unwrap();
        plan.execute(&mut dest, &inputs, ctx).unwrap();
        output
    };
    let run_uninit = |ctx: Exec| {
        let ptrs: Vec<ErasedRawStridedPtr<'_>> =
            inputs.iter().map(ErasedRawStridedPtr::from_ref).collect();
        let mut storage = vec![MaybeUninit::<i64>::uninit(); total];
        let mut dest = ErasedRawStridedUninitMut::from_uninit_slice(
            &mut storage,
            &dest_dims,
            &dest_strides,
            0,
        )
        .unwrap();
        plan.execute_uninit(&mut dest, &ptrs, ctx).unwrap();
        // SAFETY: `storage` has `total` slots under `dest_dims` `[total]` with stride `[1]`, so
        // the layout reaches every slot, and the successful
        // `ErasedConcatenatePlan::execute_uninit` above overwrote every reachable slot
        // (strided-basic/src/erased.rs:230).
        storage
            .iter()
            .map(|value| unsafe { value.assume_init() })
            .collect::<Vec<_>>()
    };
    let makers: [fn() -> Exec<'static>; 2] = [Exec::serial, bounded_context];
    for make in makers {
        assert_eq!(run(make()), expected);
        assert_eq!(run_uninit(make()), expected);
    }
}

#[test]
fn large_erased_rank_two_dynamic_slice_and_update_match_serial() {
    // Window replay through the fused layout: reversed operand axis,
    // transposed destination and a start that needs clamping.
    let operand_dims = [307usize, 211];
    let operand_strides = [-1isize, 307];
    let operand_offset = 306isize;
    let starts_dims = [2usize];
    let starts_strides = [1isize];
    let window_dims = [257usize, 131];
    let window_strides = [131isize, 1];
    let operand: Vec<f64> = (0..307 * 211).map(|index| index as f64 * 0.5).collect();
    let update: Vec<f64> = (0..257 * 131).map(|index| -(index as f64) - 1.0).collect();
    let starts = [13i64, 500];
    let (s0, s1) = (13usize, 211 - 131);
    let operand_at = |i: usize, j: usize| operand[306 - i + 307 * j];

    let slice = ErasedDynamicSlicePlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &operand_dims,
        &operand_strides,
        &starts_dims,
        &starts_strides,
        &window_dims,
        &window_strides,
        &window_dims,
    )
    .unwrap();
    let dest_strides = [1isize, 307];
    let update_slice = ErasedDynamicUpdateSlicePlan::compile(
        KernelDType::F64,
        KernelDType::I64,
        &operand_dims,
        &operand_strides,
        &starts_dims,
        &starts_strides,
        &window_dims,
        &window_strides,
        &operand_dims,
        &dest_strides,
    )
    .unwrap();

    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, operand_offset)
            .unwrap();
    let starts_ref =
        ErasedRawStridedRef::from_slice(&starts, &starts_dims, &starts_strides, 0).unwrap();
    let update_ref =
        ErasedRawStridedRef::from_slice(&update, &window_dims, &window_strides, 0).unwrap();

    let mut expected_slice = vec![0.0f64; 257 * 131];
    for j in 0..131 {
        for i in 0..257 {
            expected_slice[131 * i + j] = operand_at(s0 + i, s1 + j);
        }
    }
    let mut expected_update = vec![0.0f64; 307 * 211];
    for j in 0..211 {
        for i in 0..307 {
            expected_update[i + 307 * j] = operand_at(i, j);
        }
    }
    for j in 0..131 {
        for i in 0..257 {
            expected_update[(s0 + i) + 307 * (s1 + j)] = update[131 * i + j];
        }
    }

    for mut ctx in [Exec::serial(), bounded_context()] {
        let mut output = vec![f64::NAN; 257 * 131];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &window_dims, &window_strides, 0)
                .unwrap();
        slice
            .execute(&mut dest, &operand_ref, &starts_ref, ctx.reborrow())
            .unwrap();
        assert_eq!(output, expected_slice);

        let mut output = vec![f64::NAN; 307 * 211];
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut output, &operand_dims, &dest_strides, 0)
                .unwrap();
        update_slice
            .execute(
                &mut dest,
                &operand_ref,
                &update_ref,
                &starts_ref,
                ctx.reborrow(),
            )
            .unwrap();
        assert_eq!(output, expected_update);
    }
}
