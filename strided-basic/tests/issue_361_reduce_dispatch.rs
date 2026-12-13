//! Fixed-input correctness tests for runtime-SIMD-dispatched reductions
//! (`reduce`, `reduce_axis_into`, `ErasedReducePlan` max/min; issue #361).
//!
//! Covers NaN propagation, signed zero (`-0.0` / `+0.0`), tail lengths across
//! the lane (`16`) and SIMD-dispatch (`64`) boundaries, and both `axis0`
//! (contiguous-run fold) and `axis1` (output-block sweep).
#![cfg(feature = "dtype-f64")]

mod common;
use common::Budget;
use strided_basic::{
    reduce, reduce_axis_into, ErasedRawStridedMut, ErasedRawStridedRef, ErasedReducePlan,
    KernelDType, ReduceOp, StridedView, StridedViewMut,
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

/// Exact 16-lane reference matching `ErasedReducePlan`'s `lanes_contiguous`
/// (each lane starts from `init`, folds `i, i + 16, ...`, then folds lanes
/// left to right after `init`).
fn erased_lane_fold(src: &[f64], init: f64, f: fn(f64, f64) -> f64) -> f64 {
    let mut lanes = [init; 16];
    let (chunks, remainder) = src.as_chunks::<16>();
    for chunk in chunks {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane = f(*lane, v);
        }
    }
    for (lane, &v) in lanes.iter_mut().zip(remainder) {
        *lane = f(*lane, v);
    }
    lanes.into_iter().fold(init, f)
}

/// Exact 16-lane reference matching typed `fold_contiguous`.
fn typed_lane_fold(src: &[f64], init: f64, f: fn(f64, f64) -> f64) -> f64 {
    if src.len() < 32 {
        return src.iter().copied().fold(init, f);
    }
    let (head, rest) = src.split_at(16);
    let mut lanes = [0.0f64; 16];
    lanes.copy_from_slice(head);
    let (chunks, remainder) = rest.as_chunks::<16>();
    for chunk in chunks {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane = f(*lane, v);
        }
    }
    for (lane, &v) in lanes.iter_mut().zip(remainder) {
        *lane = f(*lane, v);
    }
    lanes.into_iter().fold(init, f)
}

fn fixed_values(len: usize, seed: usize) -> Vec<f64> {
    (0..len)
        .map(|i| {
            let k = (i * 37 + seed * 13 + 7) % 101;
            (k as f64 - 50.0) * 0.25
        })
        .collect()
}

#[test]
fn contiguous_tail_lengths_and_nan_propagation_typed_and_erased() {
    let lengths = [
        0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 81, 95, 96, 97, 129, 257,
    ];
    for &len in &lengths {
        let base = fixed_values(len, 3);
        let mut nan_positions = vec![None];
        for pos in [0usize, 15, 16, 31, 32, 63, 64, len.saturating_sub(1)] {
            if pos < len && !nan_positions.contains(&Some(pos)) {
                nan_positions.push(Some(pos));
            }
        }

        for nan_pos in nan_positions {
            let mut data = base.clone();
            if let Some(pos) = nan_pos {
                data[pos] = f64::NAN;
            }
            let dims_1d = [len];
            let strides_1d = [1isize];
            let view = StridedView::<f64>::new(&data, &dims_1d, &strides_1d, 0).unwrap();
            let src_erased =
                ErasedRawStridedRef::from_slice(&data, &dims_1d, &strides_1d, 0).unwrap();

            for (op, select_fn, init) in [
                (
                    ReduceOp::Max,
                    select_max_f64 as fn(f64, f64) -> f64,
                    f64::NEG_INFINITY,
                ),
                (
                    ReduceOp::Min,
                    select_min_f64 as fn(f64, f64) -> f64,
                    f64::INFINITY,
                ),
            ] {
                let want_typed = typed_lane_fold(&data, init, select_fn);
                let want_erased = erased_lane_fold(&data, init, select_fn);

                for budget in [Budget::Serial, Budget::Pooled(4)] {
                    let got_typed = reduce(&view, |x| x, select_fn, init, budget.exec()).unwrap();
                    if nan_pos.is_some() {
                        assert!(
                            got_typed.is_nan(),
                            "typed all {op:?} len={len} nan_pos={nan_pos:?} {budget:?}: got {got_typed}"
                        );
                    } else {
                        assert_eq!(
                            got_typed.to_bits(),
                            want_typed.to_bits(),
                            "typed all {op:?} len={len} {budget:?}"
                        );
                    }

                    let plan =
                        ErasedReducePlan::compile(KernelDType::F64, op, &[len], &[1]).unwrap();
                    let mut out = [0.0f64];
                    let mut dst =
                        ErasedRawStridedMut::from_slice_mut(&mut out, &[], &[], 0).unwrap();
                    plan.execute(&mut dst, &src_erased, budget.exec()).unwrap();
                    if nan_pos.is_some() {
                        assert!(
                            out[0].is_nan(),
                            "erased all {op:?} len={len} nan_pos={nan_pos:?} {budget:?}: got {}",
                            out[0]
                        );
                    } else {
                        assert_eq!(
                            out[0].to_bits(),
                            want_erased.to_bits(),
                            "erased all {op:?} len={len} {budget:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn signed_zero_bits_all_axis0_and_axis1() {
    // Alternating +0.0 and -0.0 across lengths that cross the lane (16) and
    // SIMD-dispatch (64) thresholds. Every element equals 0.0, so the exact
    // sign bit verifies the documented tie-breaking order.
    for &rows in &[16usize, 17, 63, 64, 65, 97] {
        let cols = 7usize;
        let data: Vec<f64> = (0..rows * cols)
            .map(|i| if i % 5 == 0 || i % 17 == 3 { -0.0 } else { 0.0 })
            .collect();
        let dims = [rows, cols];
        let strides = [1isize, rows as isize];
        let view = StridedView::<f64>::new(&data, &dims, &strides, 0).unwrap();
        let src_erased = ErasedRawStridedRef::from_slice(&data, &dims, &strides, 0).unwrap();

        for (op, select_fn, init) in [
            (
                ReduceOp::Max,
                select_max_f64 as fn(f64, f64) -> f64,
                f64::NEG_INFINITY,
            ),
            (
                ReduceOp::Min,
                select_min_f64 as fn(f64, f64) -> f64,
                f64::INFINITY,
            ),
        ] {
            // Full reduction
            let got_all = reduce(&view, |x| x, select_fn, init, Budget::Serial.exec()).unwrap();
            assert_eq!(
                got_all.to_bits(),
                typed_lane_fold(&data, init, select_fn).to_bits(),
                "typed all signed zero {op:?} rows={rows}"
            );
            let plan_all =
                ErasedReducePlan::compile(KernelDType::F64, op, &dims, &strides).unwrap();
            let mut out_all = [f64::NAN];
            let mut dst_all =
                ErasedRawStridedMut::from_slice_mut(&mut out_all, &[], &[], 0).unwrap();
            plan_all
                .execute(&mut dst_all, &src_erased, Budget::Serial.exec())
                .unwrap();
            assert_eq!(
                out_all[0].to_bits(),
                erased_lane_fold(&data, init, select_fn).to_bits(),
                "erased all signed zero {op:?} rows={rows}"
            );

            // axis 0 (each column is a contiguous run of `rows` elements)
            let mut typed_a0 = vec![f64::NAN; cols];
            {
                let mut dest = StridedViewMut::new(&mut typed_a0, &[cols], &[1], 0).unwrap();
                reduce_axis_into(
                    &mut dest,
                    &view,
                    0,
                    |x| x,
                    select_fn,
                    init,
                    Budget::Serial.exec(),
                )
                .unwrap();
            }
            let mut erased_a0 = vec![f64::NAN; cols];
            let cols_dims = [cols];
            let unit_strides = [1isize];
            let plan_a0 = ErasedReducePlan::compile_axes(
                KernelDType::F64,
                op,
                &dims,
                &strides,
                &cols_dims,
                &unit_strides,
                &[0],
            )
            .unwrap();
            {
                let mut dst = ErasedRawStridedMut::from_slice_mut(
                    &mut erased_a0,
                    &cols_dims,
                    &unit_strides,
                    0,
                )
                .unwrap();
                plan_a0
                    .execute(&mut dst, &src_erased, Budget::Serial.exec())
                    .unwrap();
            }
            for c in 0..cols {
                let col = &data[c * rows..(c + 1) * rows];
                assert_eq!(
                    typed_a0[c].to_bits(),
                    typed_lane_fold(col, init, select_fn).to_bits(),
                    "typed axis0 signed zero {op:?} rows={rows} col={c}"
                );
                assert_eq!(
                    erased_a0[c].to_bits(),
                    erased_lane_fold(col, init, select_fn).to_bits(),
                    "erased axis0 signed zero {op:?} rows={rows} col={c}"
                );
            }

            // axis 1 (column sweep preserves strict left-to-right order per row)
            let mut typed_a1 = vec![f64::NAN; rows];
            {
                let mut dest = StridedViewMut::new(&mut typed_a1, &[rows], &[1], 0).unwrap();
                reduce_axis_into(
                    &mut dest,
                    &view,
                    1,
                    |x| x,
                    select_fn,
                    init,
                    Budget::Serial.exec(),
                )
                .unwrap();
            }
            let mut erased_a1 = vec![f64::NAN; rows];
            let rows_dims = [rows];
            let plan_a1 = ErasedReducePlan::compile_axes(
                KernelDType::F64,
                op,
                &dims,
                &strides,
                &rows_dims,
                &unit_strides,
                &[1],
            )
            .unwrap();
            {
                let mut dst = ErasedRawStridedMut::from_slice_mut(
                    &mut erased_a1,
                    &rows_dims,
                    &unit_strides,
                    0,
                )
                .unwrap();
                plan_a1
                    .execute(&mut dst, &src_erased, Budget::Serial.exec())
                    .unwrap();
            }
            for r in 0..rows {
                let want = (0..cols).fold(init, |acc, c| select_fn(acc, data[r + c * rows]));
                assert_eq!(
                    typed_a1[r].to_bits(),
                    want.to_bits(),
                    "typed axis1 signed zero {op:?} rows={rows} row={r}"
                );
                assert_eq!(
                    erased_a1[r].to_bits(),
                    want.to_bits(),
                    "erased axis1 signed zero {op:?} rows={rows} row={r}"
                );
            }
        }
    }
}

#[test]
fn axis0_and_axis1_fixed_inputs_with_nans_and_strided_dest() {
    for &(rows, cols) in &[(17usize, 65usize), (64, 64), (73, 19), (129, 9)] {
        let mut data = fixed_values(rows * cols, 11);
        // Inject NaNs in specific rows/columns, including boundary and tail indices.
        let nan_coords = [(0, 0), (rows - 1, cols - 1), (rows / 2, cols / 2)];
        for &(r, c) in &nan_coords {
            data[r + c * rows] = f64::NAN;
        }
        let dims = [rows, cols];
        let strides = [1isize, rows as isize];
        let view = StridedView::<f64>::new(&data, &dims, &strides, 0).unwrap();
        let src_erased = ErasedRawStridedRef::from_slice(&data, &dims, &strides, 0).unwrap();

        for (op, select_fn, init) in [
            (
                ReduceOp::Max,
                select_max_f64 as fn(f64, f64) -> f64,
                f64::NEG_INFINITY,
            ),
            (
                ReduceOp::Min,
                select_min_f64 as fn(f64, f64) -> f64,
                f64::INFINITY,
            ),
        ] {
            for budget in [Budget::Serial, Budget::Pooled(4)] {
                // axis 0: both contiguous and strided (stride 2) destination
                let mut typed_a0 = vec![0.0f64; cols * 2];
                {
                    let mut dest = StridedViewMut::new(&mut typed_a0, &[cols], &[2], 0).unwrap();
                    reduce_axis_into(&mut dest, &view, 0, |x| x, select_fn, init, budget.exec())
                        .unwrap();
                }
                let cols_dims = [cols];
                let stride2 = [2isize];
                let mut erased_a0 = vec![0.0f64; cols * 2];
                let plan_a0 = ErasedReducePlan::compile_axes(
                    KernelDType::F64,
                    op,
                    &dims,
                    &strides,
                    &cols_dims,
                    &stride2,
                    &[0],
                )
                .unwrap();
                {
                    let mut dst = ErasedRawStridedMut::from_slice_mut(
                        &mut erased_a0,
                        &cols_dims,
                        &stride2,
                        0,
                    )
                    .unwrap();
                    plan_a0
                        .execute(&mut dst, &src_erased, budget.exec())
                        .unwrap();
                }
                for c in 0..cols {
                    let want = (0..rows).fold(init, |acc, r| select_fn(acc, data[r + c * rows]));
                    let gt = typed_a0[c * 2];
                    let ge = erased_a0[c * 2];
                    if want.is_nan() {
                        assert!(gt.is_nan() && ge.is_nan(), "axis0 NaN {op:?} col={c}");
                    } else {
                        assert_eq!(gt, want, "typed axis0 {op:?} col={c}");
                        assert_eq!(ge, want, "erased axis0 {op:?} col={c}");
                    }
                }

                // axis 1: contiguous destination (exercises `SweepBlock` and `ScalarCombineBlock`)
                let mut typed_a1 = vec![0.0f64; rows];
                {
                    let mut dest = StridedViewMut::new(&mut typed_a1, &[rows], &[1], 0).unwrap();
                    reduce_axis_into(&mut dest, &view, 1, |x| x, select_fn, init, budget.exec())
                        .unwrap();
                }
                let rows_dims = [rows];
                let unit_strides = [1isize];
                let mut erased_a1 = vec![0.0f64; rows];
                let plan_a1 = ErasedReducePlan::compile_axes(
                    KernelDType::F64,
                    op,
                    &dims,
                    &strides,
                    &rows_dims,
                    &unit_strides,
                    &[1],
                )
                .unwrap();
                {
                    let mut dst = ErasedRawStridedMut::from_slice_mut(
                        &mut erased_a1,
                        &rows_dims,
                        &unit_strides,
                        0,
                    )
                    .unwrap();
                    plan_a1
                        .execute(&mut dst, &src_erased, budget.exec())
                        .unwrap();
                }
                for r in 0..rows {
                    let want = (0..cols).fold(init, |acc, c| select_fn(acc, data[r + c * rows]));
                    let gt = typed_a1[r];
                    let ge = erased_a1[r];
                    if want.is_nan() {
                        assert!(gt.is_nan() && ge.is_nan(), "axis1 NaN {op:?} row={r}");
                    } else {
                        assert_eq!(gt, want, "typed axis1 {op:?} row={r}");
                        assert_eq!(ge, want, "erased axis1 {op:?} row={r}");
                    }
                }
            }
        }
    }
}
