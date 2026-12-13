use super::*;

#[test]
fn zero_extent_has_no_reachable_byte_range() {
    let start = 0x1000usize;
    assert_eq!(
        reachable_byte_range(start + 32, 8, &[0], &[1]).unwrap(),
        None
    );
    assert_eq!(
        reachable_byte_range(start + 32, 8, &[1], &[1]).unwrap(),
        Some((start + 32, start + 40))
    );
}

fn compact_strides_for_axis_order<const N: usize>(
    dims: [usize; N],
    axis_order: [usize; N],
) -> [isize; N] {
    let mut strides = [0isize; N];
    let mut stride = 1isize;
    for &axis in &axis_order {
        strides[axis] = stride;
        stride *= dims[axis] as isize;
    }
    strides
}

#[test]
fn test_contiguous_mul_range_plan_pure_outer() {
    let dims = [7usize, 11];
    let dst = [1isize, 7];
    let lhs = [1isize, 0];
    let rhs = [0isize, 1];

    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();

    assert_eq!(plan.inner_len, 7);
    assert_eq!(plan.row_len, 11);
    assert_eq!(plan.fast_axis, 0);
    assert_eq!(plan.a_fast_stride, 1);
    assert_eq!(plan.b_fast_stride, 0);
    assert_eq!(plan.a_row_stride, 0);
    assert_eq!(plan.b_row_stride, 1);
}

#[test]
fn test_compact_axis_order_accepts_all_rank4_axis_permutations() {
    fn visit(dims: [usize; 4], axes: &mut [usize; 4], pos: usize, count: &mut usize) {
        if pos == axes.len() {
            let dst = compact_strides_for_axis_order(dims, *axes);
            let axis_order = compact_axis_order(&dims, &dst).unwrap();
            assert_eq!(&axis_order[..], &axes[..]);
            *count += 1;
            return;
        }

        for i in pos..axes.len() {
            axes.swap(pos, i);
            visit(dims, axes, pos + 1, count);
            axes.swap(pos, i);
        }
    }

    let dims = [2usize, 3, 5, 7];
    let mut axes = [0usize, 1, 2, 3];
    let mut count = 0usize;
    visit(dims, &mut axes, 0, &mut count);

    assert_eq!(count, 24);
}

#[test]
fn test_compact_axis_order_rejects_strided_layout_with_holes() {
    let dims = [2usize, 3, 5];
    let strides = [1isize, 4, 2];

    assert_eq!(compact_axis_order(&dims, &strides), None);
}

#[test]
fn test_contiguous_mul_range_plan_uses_permuted_compact_output_for_unrelated_shape() {
    let dims = [2usize, 3, 5, 7, 11];
    let dst = compact_strides_for_axis_order(dims, [2usize, 0, 4, 1, 3]);
    let lhs = [5isize, 0, 1, 0, 10];
    let rhs = [0isize, 1, 0, 3, 0];

    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();

    assert_eq!(&plan.axis_order[..], &[2, 0, 4, 1, 3]);
    assert_eq!(plan.inner_len, 110);
    assert_eq!(plan.row_len, 3);
    assert_eq!(plan.fast_axis, 2);
    assert_eq!(plan.a_fast_stride, 1);
    assert_eq!(plan.b_fast_stride, 0);
    assert_eq!(plan.a_row_stride, 0);
    assert_eq!(plan.b_row_stride, 1);
    assert_eq!(transposed_scalar_tile_kind(&plan), None);
}

#[test]
fn test_contiguous_mul_range_plan_compact_batched_outer() {
    let dims = [3usize, 5, 7, 11];
    let dst = [1isize, 3, 15, 105];
    let lhs = [1isize, 3, 0, 15];
    let rhs = [0isize, 0, 1, 7];

    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();

    assert_eq!(plan.inner_len, 15);
    assert_eq!(plan.row_len, 7);
    assert_eq!(plan.fast_axis, 0);
    assert_eq!(plan.a_fast_stride, 1);
    assert_eq!(plan.b_fast_stride, 0);
    assert_eq!(plan.a_row_stride, 0);
    assert_eq!(plan.b_row_stride, 1);
}

#[test]
fn test_contiguous_mul_range_plan_noncompact_batched_outer() {
    let dims = [5usize, 5, 7, 11];
    let dst = [1isize, 5, 25, 175];
    let lhs = [5isize, 1, 0, 25];
    let rhs = [0isize, 0, 1, 7];

    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();

    assert_eq!(plan.inner_len, 5);
    assert_eq!(plan.row_len, 5);
    assert_eq!(plan.fast_axis, 0);
    assert_eq!(plan.a_fast_stride, 5);
    assert_eq!(plan.b_fast_stride, 0);
    assert_eq!(plan.a_row_stride, 1);
    assert_eq!(plan.b_row_stride, 0);
}

#[test]
fn test_contiguous_mul_range_plan_noncompact_row_major_output() {
    let dims = [5usize, 5, 7, 11];
    let dst = [5isize, 1, 25, 175];
    let lhs = [5isize, 1, 0, 25];
    let rhs = [0isize, 0, 1, 7];

    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();

    assert_eq!(plan.inner_len, 25);
    assert_eq!(plan.row_len, 7);
    assert_eq!(plan.fast_axis, 1);
    assert_eq!(plan.a_fast_stride, 1);
    assert_eq!(plan.b_fast_stride, 0);
    assert_eq!(plan.a_row_stride, 0);
    assert_eq!(plan.b_row_stride, 1);
    assert_eq!(transposed_scalar_tile_kind(&plan), None);
}

#[test]
fn test_broadcast_strides_for_axes_batched_outer() {
    let target_dims = [3usize, 5, 7, 11];
    let lhs_dims = [3usize, 5, 11];
    let lhs_strides = [3isize, 1, 15];
    let rhs_dims = [7usize, 11];
    let rhs_strides = [1isize, 7];

    let lhs =
        broadcast_strides_for_axes(&lhs_dims, &lhs_strides, &target_dims, &[0, 1, 3]).unwrap();
    let rhs = broadcast_strides_for_axes(&rhs_dims, &rhs_strides, &target_dims, &[2, 3]).unwrap();

    assert_eq!(&lhs[..], &[3, 1, 0, 15]);
    assert_eq!(&rhs[..], &[0, 0, 1, 7]);
}

#[test]
fn test_broadcast_strides_for_axes_uses_zero_stride_for_size_one_source_dim() {
    let target_dims = [8usize, 4];
    let source_dims = [1usize, 4];
    let source_strides = [1isize, 1];

    let strides =
        broadcast_strides_for_axes(&source_dims, &source_strides, &target_dims, &[0, 1]).unwrap();

    assert_eq!(&strides[..], &[0, 1]);
}

#[test]
fn test_transposed_scalar_tile_kind_detects_noncompact_rhs_scalar() {
    let dims = [5usize, 5, 7, 11];
    let dst = [1isize, 5, 25, 175];
    let lhs = [5isize, 1, 0, 25];
    let rhs = [0isize, 0, 1, 7];

    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();

    assert_eq!(
        transposed_scalar_tile_kind(&plan),
        Some(TransposedScalarTileKind::RhsScalar)
    );
}

#[test]
fn test_contiguous_mul_outer_cursor_matches_linear_offsets() {
    let dims = [16usize, 16, 64, 64];
    let dst = [1isize, 16, 256, 16_384];
    let lhs = [16isize, 1, 0, 256];
    let rhs = [0isize, 0, 1, 64];
    let plan = contiguous_mul_range_plan(&dims, &dst, &lhs, &rhs).unwrap();
    let mut cursor = ContiguousMulOuterCursor::new(&dims, &lhs, &rhs, &plan, 13);
    let block_len = plan.inner_len * plan.row_len;

    for group in 13..80 {
        let index = group * block_len;
        assert_eq!(
            cursor.a_offset,
            strided_offset_for_contiguous_linear_index(&dims, &lhs, &plan.axis_order, index)
        );
        assert_eq!(
            cursor.b_offset,
            strided_offset_for_contiguous_linear_index(&dims, &rhs, &plan.axis_order, index)
        );
        cursor.advance();
    }
}

/// Regression (R-performance-09): a stride-0 broadcast operand must not stop
/// the threaded mapreduce splitter from opening.
///
/// The whole-tensor cache block used to leave `ThreadedMapReduce::run` on its
/// `dims[i] <= blocks[i].min(1024)` guard, so a broadcast `zip_map2_into` over
/// `[1023, 67]` ran in a single partition at four threads. The shared block
/// normalization in `threading` now opens it. The odd extents keep the region
/// above the threading threshold and off the power-of-two fast paths: 1023 is
/// below the splitter's 1024 guard, so the whole-tensor block suppressed the
/// split.
#[test]
fn broadcast_zip_splits_and_covers_each_destination_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::thread::ThreadId;

    #[derive(Clone, Copy)]
    struct Tracked {
        value: f64,
    }

    struct Observation {
        calls: AtomicUsize,
        ids: Mutex<Vec<ThreadId>>,
    }

    let rows = 1023usize;
    let cols = 67usize;
    let dims = [rows, cols];
    let out_strides = [1isize, rows as isize];
    let broadcast_strides = [0isize, 1isize];
    let peer_strides = [1isize, rows as isize];

    let a: Vec<f64> = (0..cols).map(|c| c as f64 * 0.25 - 1.0).collect();
    let b: Vec<Tracked> = (0..rows * cols)
        .map(|index| Tracked {
            value: (index % 17) as f64 - 8.0,
        })
        .collect();
    let observation = Observation {
        calls: AtomicUsize::new(0),
        ids: Mutex::new(Vec::new()),
    };
    let mut out = vec![0.0f64; rows * cols];

    let pool = crate::threading::test_pool(4);
    let exec = Exec::new(&pool, 4).unwrap();
    let budget = exec.budget().get();
    {
        let a_view = StridedView::<f64>::new(&a, &dims, &broadcast_strides, 0).unwrap();
        let b_view = StridedView::<Tracked>::new(&b, &dims, &peer_strides, 0).unwrap();
        let mut dest = StridedViewMut::<f64>::new(&mut out, &dims, &out_strides, 0).unwrap();
        zip_map2_into(
            &mut dest,
            &a_view,
            &b_view,
            |x: f64, y: Tracked| {
                observation.calls.fetch_add(1, Ordering::SeqCst);
                let id = std::thread::current().id();
                {
                    let mut ids = observation.ids.lock().unwrap();
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
                x + y.value
            },
            exec,
        )
        .unwrap();
    }

    assert_eq!(
        observation.calls.load(Ordering::SeqCst),
        rows * cols,
        "every destination element must be computed exactly once"
    );
    let workers = observation.ids.lock().unwrap().len();
    assert!(
        budget == 1 || workers > 1,
        "broadcast zip over {rows}x{cols} must split across more than one worker, saw {workers}"
    );
    for (col, &a_col) in a.iter().enumerate() {
        for row in 0..rows {
            let index = row + rows * col;
            assert_eq!(out[index], a_col + b[index].value, "element ({row}, {col})");
        }
    }
}

#[test]
fn a_mixed_size_map_writes_every_element_of_the_transposed_layout() {
    // The f64 <- u8 plan tiles this layout as [57, 56], where a single shared
    // element size tiled it [64, 32] (#426). This pins that the per-operand
    // wiring still walks the whole non-fusing, transposed-source layout and
    // pairs the right source element with each destination element.
    let dims = [128usize, 128];
    let dst_strides = [1isize, 128];
    let src_strides = [128, 1];
    let src: Vec<u8> = (0..128 * 128).map(|i| (i % 253) as u8).collect();
    let mut dst = vec![0.0f64; 128 * 128];

    let source = crate::StridedView::<u8>::new(&src, &dims, &src_strides, 0).unwrap();
    let mut dest = crate::StridedViewMut::<f64>::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    map_into(&mut dest, &source, |x: u8| f64::from(x), Exec::serial()).unwrap();

    for col in 0..128 {
        for row in 0..128 {
            // dst is column-major, the source is row-major.
            assert_eq!(
                dst[row + 128 * col],
                f64::from(src[col + 128 * row]),
                "({row}, {col})"
            );
        }
    }
}

/// tensor4all/strided-rs#431 review: the value assertions above cannot tell the
/// per-operand tiling from the uniform one, so pin the traversal itself. With
/// the caller sizing each operand by its own element size the same fixture is
/// walked in the [57, 56] tiling and index 57 of the visit order holds `1`;
/// rewriting only the caller's size literal to `[8, 8]` restores the [64, 32]
/// tiling, where the same index holds `212` (both read from this fixture).
#[test]
fn a_mixed_size_map_walks_the_per_operand_tiling() {
    let dims = [128usize, 128];
    let dst_strides = [1isize, 128];
    let src_strides = [128, 1];
    let src: Vec<u8> = (0..128 * 128).map(|i| (i % 253) as u8).collect();
    let mut dst = vec![0.0f64; 128 * 128];
    let visit = std::sync::Mutex::new(Vec::<u64>::new());

    let source = crate::StridedView::<u8>::new(&src, &dims, &src_strides, 0).unwrap();
    let mut dest = crate::StridedViewMut::<f64>::new(&mut dst, &dims, &dst_strides, 0).unwrap();
    map_into(
        &mut dest,
        &source,
        |x: u8| {
            visit.lock().unwrap().push(u64::from(x));
            f64::from(x)
        },
        Exec::serial(),
    )
    .unwrap();

    let visit = visit.into_inner().unwrap();
    assert_eq!(visit.len(), 128 * 128, "every element is visited once");
    assert_eq!(visit[57], 1, "the [57, 56] tiling, not the [64, 32] one");
}
