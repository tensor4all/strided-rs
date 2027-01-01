//! Norm, squared norm and absolute-sum reductions over strided views.

mod common;

use std::sync::OnceLock;

use common::Budget;
use num_complex::{Complex32, Complex64, ComplexFloat};
use num_traits::{Float, Zero};
use strided_basic::{
    abs_sum, abs_sum_into, norm, norm_into, squared_norm_into, ElementOp, Exec, Pool, StridedArray,
    StridedError, StridedView,
};

fn for_each_index(dims: &[usize], mut f: impl FnMut(&[usize])) {
    if dims.contains(&0) {
        return;
    }
    let mut coords = vec![0usize; dims.len()];
    loop {
        f(&coords);
        let mut axis = 0;
        while axis < dims.len() {
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
                break;
            }
            coords[axis] = 0;
            axis += 1;
        }
        if axis == dims.len() {
            return;
        }
    }
}

fn kept_dims(dims: &[usize], axes: &[usize]) -> Vec<usize> {
    dims.iter()
        .enumerate()
        .filter(|(axis, _)| !axes.contains(axis))
        .map(|(_, &dim)| dim)
        .collect()
}

fn naive_reduce<T, R, Op>(
    view: &StridedView<'_, T, Op>,
    axes: &[usize],
    init: R,
    map: impl Fn(T) -> R + Copy,
    add: impl Fn(R, R) -> R + Copy,
) -> Vec<R>
where
    T: Copy,
    R: Copy,
    Op: ElementOp<T>,
{
    let dims = view.dims();
    let out_dims = kept_dims(dims, axes);
    let mut out = Vec::new();
    for_each_index(&out_dims, |kept| {
        let mut acc = init;
        let mut reduced_coords = vec![0usize; axes.len()];
        loop {
            let mut coords = vec![0usize; dims.len()];
            let mut kept_pos = 0;
            for (axis, coord) in coords.iter_mut().enumerate() {
                if axes.contains(&axis) {
                    let rpos = axes.iter().position(|&a| a == axis).unwrap();
                    *coord = reduced_coords[rpos];
                } else {
                    *coord = kept[kept_pos];
                    kept_pos += 1;
                }
            }
            acc = add(acc, map(view.get(&coords)));
            if axes.is_empty() {
                break;
            }
            let mut axis = 0;
            while axis < axes.len() {
                reduced_coords[axis] += 1;
                if reduced_coords[axis] < dims[axes[axis]] {
                    break;
                }
                reduced_coords[axis] = 0;
                axis += 1;
            }
            if axis == axes.len() {
                break;
            }
        }
        out.push(acc);
    });
    out
}

fn squared_norm_values<T, Op>(
    view: &StridedView<'_, T, Op>,
    axes: &[usize],
    exec: Exec<'_>,
) -> strided_basic::Result<StridedArray<T::Real>>
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    Op: ElementOp<T>,
{
    let dims = kept_dims(view.dims(), axes);
    let mut out = StridedArray::<T::Real>::col_major(&dims);
    squared_norm_into(&mut out.view_mut(), view, axes, exec)?;
    Ok(out)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a == b {
        return true;
    }
    (a - b).abs() <= tol * b.abs().max(1.0)
}

fn check_layout_f64(dims: &[usize], strides: &[isize], offset: isize, data: &[f64]) {
    let view = StridedView::<f64>::new(data, dims, strides, offset).unwrap();
    for axes in [vec![], vec![0], (0..dims.len()).collect::<Vec<_>>()] {
        let want_abs = naive_reduce(&view, &axes, 0.0, |x| x.abs(), |a, b| a + b);
        let want_sq = naive_reduce(&view, &axes, 0.0, |x| x * x, |a, b| a + b);
        let want_norm = want_sq.iter().map(|x| x.sqrt()).collect::<Vec<_>>();

        let got_abs = abs_sum(&view, &axes, Exec::serial()).unwrap();
        let got_sq = squared_norm_values(&view, &axes, Exec::serial()).unwrap();
        let got_norm = norm(&view, &axes, Exec::serial()).unwrap();
        assert_eq!(got_abs.dims(), kept_dims(dims, &axes));
        assert_eq!(got_sq.dims(), kept_dims(dims, &axes));
        assert_eq!(got_norm.dims(), kept_dims(dims, &axes));
        for (i, &want) in want_abs.iter().enumerate() {
            assert!(close(got_abs.data()[i], want, 1e-13), "abs {i}");
        }
        for (i, &want) in want_sq.iter().enumerate() {
            assert!(close(got_sq.data()[i], want, 1e-13), "sq {i}");
        }
        for (i, &want) in want_norm.iter().enumerate() {
            assert!(close(got_norm.data()[i], want, 1e-13), "norm {i}");
        }
    }
}

fn check_layout_complex(dims: &[usize], strides: &[isize], offset: isize, data: &[Complex64]) {
    let view = StridedView::<Complex64>::new(data, dims, strides, offset).unwrap();
    for axes in [vec![], vec![0], (0..dims.len()).collect::<Vec<_>>()] {
        let want_abs = naive_reduce(&view, &axes, 0.0, |z| z.re.hypot(z.im), |a, b| a + b);
        let want_sq = naive_reduce(
            &view,
            &axes,
            0.0,
            |z| z.re * z.re + z.im * z.im,
            |a, b| a + b,
        );
        let want_norm = want_sq.iter().map(|x| x.sqrt()).collect::<Vec<_>>();

        let got_abs = abs_sum(&view, &axes, Exec::serial()).unwrap();
        let got_sq = squared_norm_values(&view, &axes, Exec::serial()).unwrap();
        let got_norm = norm(&view, &axes, Exec::serial()).unwrap();
        for (i, &want) in want_abs.iter().enumerate() {
            assert!(close(got_abs.data()[i], want, 1e-13), "c abs {i}");
        }
        for (i, &want) in want_sq.iter().enumerate() {
            assert!(close(got_sq.data()[i], want, 1e-13), "c sq {i}");
        }
        for (i, &want) in want_norm.iter().enumerate() {
            assert!(close(got_norm.data()[i], want, 1e-13), "c norm {i}");
        }
    }
}

#[test]
fn norm_reductions_match_naive_on_layouts_and_axes() {
    let dims = [3usize, 4, 2];
    let strides = [1isize, 3, 12];
    let data: Vec<f64> = (0..24).map(|i| (i as f64 - 11.0) * 0.25).collect();
    check_layout_f64(&dims, &strides, 0, &data);

    // Padded, offset view.
    let padded_strides = [1isize, 5];
    let padded_data: Vec<f64> = (0..30).map(|i| (i as f64 * 0.37).sin()).collect();
    check_layout_f64(&[3, 5], &padded_strides, 2, &padded_data);

    // Negative strides on both axes.
    let neg_strides = [-1isize, -3];
    let neg_offset = 2 + 3 * 3;
    check_layout_f64(&[3, 4], &neg_strides, neg_offset, &padded_data);

    // Broadcast axis.
    check_layout_f64(&[3, 5], &[1, 0], 0, &padded_data[..3]);

    let complex_data: Vec<Complex64> = (0..30)
        .map(|i| Complex64::new((i as f64 * 0.21).sin(), (i as f64 * 0.33).cos()))
        .collect();
    check_layout_complex(&dims, &strides, 0, &complex_data[..24]);
    check_layout_complex(&[3, 5], &[1, 5], 2, &complex_data);
    check_layout_complex(&[3, 4], &[-1, -3], 11, &complex_data[..12]);
}

fn cheap_dispatch_costs() -> threadteam::DispatchCosts {
    use threadteam::{DispatchKind, WidthCosts};
    let cheap = WidthCosts::flat(std::time::Duration::from_nanos(100));
    threadteam::DispatchCosts::for_class(threadteam::HostClass::Generic)
        .with(DispatchKind::Team, cheap)
        .with(DispatchKind::InPool, cheap)
        .with(DispatchKind::Outside, cheap)
}

fn pool16() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        Pool::builder()
            .dispatch_costs(cheap_dispatch_costs())
            .threads(16)
            .build()
            .unwrap()
    })
}

fn bits<R: Float>(data: &[R]) -> Vec<u64> {
    data.iter()
        .map(|&x| x.to_f64().unwrap().to_bits())
        .collect()
}

fn check_thread_counts<T>(view: &StridedView<'_, T>, axes: &[usize], label: &str)
where
    T: ComplexFloat + Send + Sync + 'static,
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let serial_norm = bits(norm(view, axes, Exec::serial()).unwrap().data());
    let serial_sq = bits(
        squared_norm_values(view, axes, Exec::serial())
            .unwrap()
            .data(),
    );
    let serial_abs = bits(abs_sum(view, axes, Exec::serial()).unwrap().data());
    for threads in [1usize, 2, 4, 8, 16] {
        let exec = || Exec::new(pool16(), threads).unwrap();
        assert_eq!(
            bits(norm(view, axes, exec()).unwrap().data()),
            serial_norm,
            "{label} norm threads={threads}"
        );
        assert_eq!(
            bits(squared_norm_values(view, axes, exec()).unwrap().data()),
            serial_sq,
            "{label} squared threads={threads}"
        );
        assert_eq!(
            bits(abs_sum(view, axes, exec()).unwrap().data()),
            serial_abs,
            "{label} abs threads={threads}"
        );
    }
}

#[test]
fn norm_reductions_are_bit_identical_for_1_2_4_8_16_threads() {
    let dims = [512usize, 512];
    let data_f64: Vec<f64> = (0..dims[0] * dims[1])
        .map(|i| 1.0 / (1.0 + (i % 977) as f64) + 0.25)
        .collect();
    let data_f32: Vec<f32> = data_f64.iter().map(|&x| x as f32).collect();
    let data_c64: Vec<Complex64> = (0..dims[0] * dims[1])
        .map(|i| Complex64::new(data_f64[i], data_f64[(i * 7 + 3) % data_f64.len()]))
        .collect();
    let data_c32: Vec<Complex32> = data_c64
        .iter()
        .map(|&z| Complex32::new(z.re as f32, z.im as f32))
        .collect();

    let padded_len = 1 + (512 - 1) + (512 - 1) * 520;
    let mut padded_f64 = vec![0.0_f64; padded_len];
    for j in 0..512 {
        for i in 0..512 {
            padded_f64[i + j * 520] = data_f64[i + j * 512];
        }
    }
    let mut padded_f32 = vec![0.0_f32; padded_len];
    for j in 0..512 {
        for i in 0..512 {
            padded_f32[i + j * 520] = data_f32[i + j * 512];
        }
    }
    let mut padded_c64 = vec![Complex64::new(0.0, 0.0); padded_len];
    for j in 0..512 {
        for i in 0..512 {
            padded_c64[i + j * 520] = data_c64[i + j * 512];
        }
    }
    let mut padded_c32 = vec![Complex32::new(0.0, 0.0); padded_len];
    for j in 0..512 {
        for i in 0..512 {
            padded_c32[i + j * 520] = data_c32[i + j * 512];
        }
    }

    for axes in [vec![0, 1], vec![0], vec![1], vec![]] {
        let view = StridedView::<f64>::new(&data_f64, &dims, &[1, 512], 0).unwrap();
        check_thread_counts(&view, &axes, "f64 contiguous");
        let view = StridedView::<f64>::new(&padded_f64, &dims, &[1, 520], 0).unwrap();
        check_thread_counts(&view, &axes, "f64 padded");

        let view = StridedView::<f32>::new(&data_f32, &dims, &[1, 512], 0).unwrap();
        check_thread_counts(&view, &axes, "f32 contiguous");
        let view = StridedView::<f32>::new(&padded_f32, &dims, &[1, 520], 0).unwrap();
        check_thread_counts(&view, &axes, "f32 padded");

        let view = StridedView::<Complex64>::new(&data_c64, &dims, &[1, 512], 0).unwrap();
        check_thread_counts(&view, &axes, "c64 contiguous");
        let view = StridedView::<Complex64>::new(&padded_c64, &dims, &[1, 520], 0).unwrap();
        check_thread_counts(&view, &axes, "c64 padded");

        let view = StridedView::<Complex32>::new(&data_c32, &dims, &[1, 512], 0).unwrap();
        check_thread_counts(&view, &axes, "c32 contiguous");
        let view = StridedView::<Complex32>::new(&padded_c32, &dims, &[1, 520], 0).unwrap();
        check_thread_counts(&view, &axes, "c32 padded");
    }

    // More outputs than SWEEP_BLOCK (2048): the sweep path crosses block
    // boundaries and the per-thread output ranges differ from 512x512.
    let wide_dims = [5000usize, 64];
    let wide_data: Vec<f64> = (0..wide_dims[0] * wide_dims[1])
        .map(|i| 1.0 / (1.0 + (i % 977) as f64) + 0.25)
        .collect();
    let wide = StridedView::<f64>::new(&wide_data, &wide_dims, &[1, 5000], 0).unwrap();
    check_thread_counts(&wide, &[1], "f64 wide sweep");

    // Short contiguous reduced runs across more than SWEEP_BLOCK outputs.
    let short_dims = [16usize, 5000];
    let short_data: Vec<f64> = (0..short_dims[0] * short_dims[1])
        .map(|i| 1.0 / (1.0 + (i % 977) as f64) + 0.25)
        .collect();
    let short = StridedView::<f64>::new(&short_data, &short_dims, &[1, 16], 0).unwrap();
    check_thread_counts(&short, &[0], "f64 wide short block");

    // Mixed-magnitude sweep outputs exercise the BlueAcc sweep fallback across
    // block boundaries.
    let sweep_dims = [5000usize, 64];
    let sweep_f64: Vec<f64> = (0..sweep_dims[0] * sweep_dims[1])
        .map(|i| {
            let row = i / sweep_dims[1];
            let moderate = 1.0 / (1.0 + (i % 977) as f64) + 0.25;
            match row % 4 {
                0 => 1e-200,
                1 => 1e200,
                2 => moderate,
                _ => 1.0,
            }
        })
        .collect();
    let sweep_f64_view = StridedView::<f64>::new(&sweep_f64, &sweep_dims, &[1, 5000], 0).unwrap();
    check_thread_counts(&sweep_f64_view, &[1], "f64 wide sweep mixed magnitude");

    let sweep_c64: Vec<Complex64> = (0..sweep_dims[0] * sweep_dims[1])
        .map(|i| {
            let row = i / sweep_dims[1];
            let moderate = 1.0 + (i % 5) as f64 * 0.1;
            let magnitude = match row % 5 {
                0 => 1e-200,
                1 => 1e200,
                2 => moderate,
                3 => {
                    if i % sweep_dims[1] == 0 {
                        1e200
                    } else {
                        moderate
                    }
                }
                _ => 1.0,
            };
            Complex64::new(magnitude, -0.5 * magnitude)
        })
        .collect();
    let sweep_c64_view =
        StridedView::<Complex64>::new(&sweep_c64, &sweep_dims, &[1, 5000], 0).unwrap();
    check_thread_counts(&sweep_c64_view, &[1], "c64 wide sweep mixed magnitude");

    // Complex64 mixed-magnitude short runs exercise the BlueAcc block fallback
    // across block boundaries.
    let short_c64: Vec<Complex64> = (0..short_dims[0] * short_dims[1])
        .map(|i| {
            // Even outputs stay in the moderate range so the BlueAcc block
            // fast path is exercised; odd outputs mix extreme magnitudes.
            let col = i / short_dims[0];
            let magnitude = if col.is_multiple_of(2) {
                1.0 + (i % 5) as f64 * 0.1
            } else {
                match i % 4 {
                    0 => 1e-200,
                    1 => 1e200,
                    2 => 1.0,
                    _ => 3.0,
                }
            };
            Complex64::new(
                magnitude * (1.0 + (i % 5) as f64 * 0.1),
                -magnitude * (0.5 + (i % 3) as f64 * 0.2),
            )
        })
        .collect();
    let short_c64_view =
        StridedView::<Complex64>::new(&short_c64, &short_dims, &[1, 16], 0).unwrap();
    check_thread_counts(
        &short_c64_view,
        &[0],
        "c64 wide short block mixed magnitude",
    );

    // Mixed-magnitude full reductions exercise the per-leaf BlueAcc fallback
    // across the fixed split tree.
    let full_f64: Vec<f64> = (0..dims[0] * dims[1])
        .map(|i| match (i / 4096) % 4 {
            0 => 1e-200,
            1 => 1e200,
            2 => 1.0 + (i % 7) as f64 * 0.25,
            _ => 1.0,
        })
        .collect();
    let full_f64_view = StridedView::<f64>::new(&full_f64, &dims, &[1, 512], 0).unwrap();
    check_thread_counts(&full_f64_view, &[0, 1], "f64 full mixed magnitude");
    let full_c64: Vec<Complex64> = full_f64
        .iter()
        .map(|&x| Complex64::new(x, -0.5 * x))
        .collect();
    let full_c64_view = StridedView::<Complex64>::new(&full_c64, &dims, &[1, 512], 0).unwrap();
    check_thread_counts(&full_c64_view, &[0, 1], "c64 full mixed magnitude");

    // Mixed-magnitude outputs-path reductions (column-major 64x64 axis 0)
    // exercise the per-output BlueAcc fallback across thread ranges.
    let out_dims = [64usize, 64];
    let out_f64: Vec<f64> = (0..out_dims[0] * out_dims[1])
        .map(|i| match (i / 64) % 4 {
            0 => 1e-200,
            1 => 1e200,
            2 => 1.0 + (i % 5) as f64 * 0.25,
            _ => 1.0,
        })
        .collect();
    let out_f64_view = StridedView::<f64>::new(&out_f64, &out_dims, &[1, 64], 0).unwrap();
    check_thread_counts(&out_f64_view, &[0], "f64 outputs mixed magnitude");
    let out_c64: Vec<Complex64> = out_f64
        .iter()
        .map(|&x| Complex64::new(x, 0.25 * x))
        .collect();
    let out_c64_view = StridedView::<Complex64>::new(&out_c64, &out_dims, &[1, 64], 0).unwrap();
    check_thread_counts(&out_c64_view, &[0], "c64 outputs mixed magnitude");
}

fn norm_f64(data: &[f64]) -> f64 {
    let view = StridedView::<f64>::new(data, &[data.len()], &[1], 0).unwrap();
    norm(&view, &[0], Exec::serial()).unwrap().data()[0]
}

fn norm_f32(data: &[f32]) -> f32 {
    let view = StridedView::<f32>::new(data, &[data.len()], &[1], 0).unwrap();
    norm(&view, &[0], Exec::serial()).unwrap().data()[0]
}

fn norm_c64(data: &[Complex64]) -> f64 {
    let view = StridedView::<Complex64>::new(data, &[data.len()], &[1], 0).unwrap();
    norm(&view, &[0], Exec::serial()).unwrap().data()[0]
}

fn norm_c32(data: &[Complex32]) -> f32 {
    let view = StridedView::<Complex32>::new(data, &[data.len()], &[1], 0).unwrap();
    norm(&view, &[0], Exec::serial()).unwrap().data()[0]
}

#[test]
fn norm_scaled_avoids_overflow_and_underflow_across_dtypes() {
    let assert_f64 = |data: Vec<f64>, expected: f64| {
        let got = norm_f64(&data);
        assert!(
            got.is_finite() && (got - expected).abs() <= 1e-14 * expected,
            "f64: got {got:e}, expected {expected:e}"
        );
    };
    assert_f64(vec![1e200], 1e200);
    assert_f64(vec![1e200, 1e200], std::f64::consts::SQRT_2 * 1e200);
    assert_f64(vec![1e-200], 1e-200);
    assert_f64(vec![1e-200, 1e-200], std::f64::consts::SQRT_2 * 1e-200);
    assert_f64(vec![1e308, 1e308], std::f64::consts::SQRT_2 * 1e308);
    assert_f64(vec![5e-324, 5e-324], std::f64::consts::SQRT_2 * 5e-324);
    assert_f64(vec![3e146, 4e146], 5e146);
    assert_f64(vec![1e140, 1e-200], 1e140);
    assert_f64(vec![3e-155, 4e-155], 5e-155);
    assert_f64(vec![3e-154, 4e-154], 5e-154);

    let storage = [0.0_f64, 3e200, 0.0, 4e200];
    let view = StridedView::<f64>::new(&storage, &[2], &[2], 1).unwrap();
    let got = norm(&view, &[0], Exec::serial()).unwrap().data()[0];
    assert!((got - 5e200).abs() <= 1e-14 * 5e200);

    for (data, expected) in [
        (vec![1e30_f32], 1e30_f32),
        (
            vec![1e30_f32, 1e30_f32],
            std::f32::consts::SQRT_2 * 1e30_f32,
        ),
        (vec![1e-30_f32], 1e-30_f32),
        (
            vec![1e-30_f32, 1e-30_f32],
            std::f32::consts::SQRT_2 * 1e-30_f32,
        ),
        (vec![1.4e-45_f32], 1.4e-45_f32),
    ] {
        let got = norm_f32(&data);
        assert!(
            got.is_finite() && (got - expected).abs() <= 1e-6 * expected,
            "f32: got {got:e}, expected {expected:e}"
        );
    }

    let c64_big = [Complex64::new(1e200, 1e200)];
    let got = norm_c64(&c64_big);
    assert!((got - std::f64::consts::SQRT_2 * 1e200).abs() <= 1e-14 * 1e200);

    let c64_small = [Complex64::new(3e-200, 0.0), Complex64::new(0.0, 4e-200)];
    let got = norm_c64(&c64_small);
    assert!((got - 5e-200).abs() <= 1e-14 * 5e-200);

    let c64_storage = [
        Complex64::new(0.0, 0.0),
        Complex64::new(3e-200, 4e-200),
        Complex64::new(0.0, 0.0),
    ];
    let view = StridedView::<Complex64>::new(&c64_storage, &[1], &[1], 1).unwrap();
    let got = norm(&view, &[0], Exec::serial()).unwrap().data()[0];
    assert!((got - 5e-200).abs() <= 1e-14 * 5e-200);

    let c32_big = [Complex32::new(1e30, 1e30)];
    let got = norm_c32(&c32_big);
    assert!((got - std::f32::consts::SQRT_2 * 1e30).abs() <= 1e-6 * 1e30);

    let c32_storage = [
        Complex32::new(0.0, 0.0),
        Complex32::new(3e-30, 4e-30),
        Complex32::new(0.0, 0.0),
    ];
    let view = StridedView::<Complex32>::new(&c32_storage, &[1], &[1], 1).unwrap();
    let got = norm(&view, &[0], Exec::serial()).unwrap().data()[0];
    assert!((got - 5e-30_f32).abs() <= 1e-6 * 5e-30_f32);
}

#[test]
fn norm_handles_rank0_empty_and_special_values() {
    let scalar = StridedView::<f64>::new(&[-3.5], &[], &[], 0).unwrap();
    assert_eq!(norm(&scalar, &[], Exec::serial()).unwrap().data(), &[3.5]);

    let empty_f32: [f32; 0] = [];
    let view = StridedView::<f32>::new(&empty_f32, &[0], &[1], 0).unwrap();
    assert_eq!(norm(&view, &[0], Exec::serial()).unwrap().data(), &[0.0]);
    let empty_c64: [Complex64; 0] = [];
    let view = StridedView::<Complex64>::new(&empty_c64, &[0, 2], &[2, 1], 0).unwrap();
    assert_eq!(norm(&view, &[0, 1], Exec::serial()).unwrap().data(), &[0.0]);

    let got = norm_f64(&[1.5e308, 1.5e308]);
    assert!(got.is_infinite() && got.is_sign_positive());

    for data in [
        vec![1.0_f64, f64::INFINITY],
        vec![1e200_f64, f64::INFINITY],
        vec![f64::NEG_INFINITY, 3.0],
    ] {
        let got = norm_f64(&data);
        assert!(got.is_infinite() && got.is_sign_positive());
    }
    let c64_inf = [Complex64::new(f64::NEG_INFINITY, 1.0)];
    let got = norm_c64(&c64_inf);
    assert!(got.is_infinite() && got.is_sign_positive());

    for data in [vec![1e200_f64, f64::NAN], vec![f64::INFINITY, f64::NAN]] {
        assert!(norm_f64(&data).is_nan());
    }
    let c64_nan = [Complex64::new(1e200, f64::NAN)];
    assert!(norm_c64(&c64_nan).is_nan());
    assert!(norm_f32(&[f32::INFINITY, f32::NAN]).is_nan());

    // Squared norm and absolute sum follow the same non-finite propagation.
    let view = StridedView::<f64>::new(&[f64::INFINITY, f64::NAN], &[2], &[1], 0).unwrap();
    assert!(squared_norm_values(&view, &[0], Exec::serial())
        .unwrap()
        .data()[0]
        .is_nan());
    assert!(abs_sum(&view, &[0], Exec::serial()).unwrap().data()[0].is_nan());
    let view = StridedView::<f64>::new(&[f64::INFINITY, 1.0], &[2], &[1], 0).unwrap();
    assert!(squared_norm_values(&view, &[0], Exec::serial())
        .unwrap()
        .data()[0]
        .is_infinite());
    assert!(abs_sum(&view, &[0], Exec::serial()).unwrap().data()[0].is_infinite());

    // Complex magnitude: Complex64 uses hypot, so (inf, NaN) gives +inf for
    // abs_sum; Complex32 uses sqrt(re^2 + im^2), so it gives NaN there, as do
    // norm and squared_norm_into for both.
    let c64_inf_nan = [Complex64::new(f64::INFINITY, f64::NAN)];
    let view = StridedView::<Complex64>::new(&c64_inf_nan, &[1], &[1], 0).unwrap();
    assert!(norm(&view, &[0], Exec::serial()).unwrap().data()[0].is_nan());
    assert!(squared_norm_values(&view, &[0], Exec::serial())
        .unwrap()
        .data()[0]
        .is_nan());
    assert!(abs_sum(&view, &[0], Exec::serial()).unwrap().data()[0].is_infinite());
    let c32_inf_nan = [Complex32::new(f32::INFINITY, f32::NAN)];
    let view = StridedView::<Complex32>::new(&c32_inf_nan, &[1], &[1], 0).unwrap();
    assert!(norm(&view, &[0], Exec::serial()).unwrap().data()[0].is_nan());
    assert!(squared_norm_values(&view, &[0], Exec::serial())
        .unwrap()
        .data()[0]
        .is_nan());
    assert!(abs_sum(&view, &[0], Exec::serial()).unwrap().data()[0].is_nan());
}

#[test]
fn short_block_norm_handles_extreme_and_zero_values() {
    let rows = 16usize;
    let cols = 8usize;
    let mut data = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        data[i] = 0.0;
        data[rows + i] = 1.0;
        data[2 * rows + i] = 1e200;
        data[3 * rows + i] = 1e-200;
        data[4 * rows + i] = if i == 3 { f64::NAN } else { 2.0 };
    }
    let view = StridedView::<f64>::new(&data, &[rows, cols], &[1, rows as isize], 0).unwrap();
    let got_norm = norm(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_norm.data()[0], 0.0);
    assert_eq!(got_norm.data()[1], 4.0);
    assert!((got_norm.data()[2] - 4e200).abs() <= 1e-14 * 4e200);
    assert!((got_norm.data()[3] - 4e-200).abs() <= 1e-14 * 4e-200);
    assert!(got_norm.data()[4].is_nan());

    let got_sq = squared_norm_values(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_sq.data()[0], 0.0);
    assert_eq!(got_sq.data()[1], 16.0);
    assert!(got_sq.data()[2].is_infinite());
    assert_eq!(got_sq.data()[3], 0.0);
    assert!(got_sq.data()[4].is_nan());

    let got_abs = abs_sum(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_abs.data()[0], 0.0);
    assert_eq!(got_abs.data()[1], 16.0);
    assert!((got_abs.data()[2] - 16e200).abs() <= 1e-14 * 16e200);
    assert!((got_abs.data()[3] - 16e-200).abs() <= 1e-14 * 16e-200);
    assert!(got_abs.data()[4].is_nan());
    // The three extra zero columns fill the second group of four in the
    // 8-wide block path.
    for index in 5..cols {
        assert_eq!(got_norm.data()[index], 0.0);
        assert_eq!(got_sq.data()[index], 0.0);
        assert_eq!(got_abs.data()[index], 0.0);
    }
}

#[test]
fn sweep_norm_handles_extreme_and_zero_values() {
    let rows = 16usize;
    let cols = 8usize;
    let mut data = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        let row = i * cols;
        data[row] = 0.0;
        data[row + 1] = 1.0;
        data[row + 2] = 1e200;
        data[row + 3] = if i == 0 { 1e200 } else { 1.0 };
        data[row + 4] = 1e-200;
        data[row + 5] = if i == 0 { 1e-200 } else { 1.0 };
        data[row + 6] = if i == 3 { f64::NAN } else { 1.0 };
        data[row + 7] = 3.0;
    }
    let view = StridedView::<f64>::new(&data, &[rows, cols], &[cols as isize, 1], 0).unwrap();
    let got_norm = norm(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_norm.data()[0], 0.0);
    assert_eq!(got_norm.data()[1], 4.0);
    assert!((got_norm.data()[2] - 4e200).abs() <= 1e-14 * 4e200);
    assert!((got_norm.data()[3] - 1e200).abs() <= 1e-14 * 1e200);
    assert!((got_norm.data()[4] - 4e-200).abs() <= 1e-14 * 4e-200);
    assert!((got_norm.data()[5] - 15.0_f64.sqrt()).abs() <= 1e-14 * 15.0_f64.sqrt());
    assert!(got_norm.data()[6].is_nan());
    assert_eq!(got_norm.data()[7], 12.0);

    let got_sq = squared_norm_values(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_sq.data()[0], 0.0);
    assert_eq!(got_sq.data()[1], 16.0);
    assert!(got_sq.data()[2].is_infinite());
    assert!(got_sq.data()[3].is_infinite());
    assert_eq!(got_sq.data()[4], 0.0);
    assert_eq!(got_sq.data()[5], 15.0);
    assert!(got_sq.data()[6].is_nan());
    assert_eq!(got_sq.data()[7], 144.0);

    let got_abs = abs_sum(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_abs.data()[0], 0.0);
    assert_eq!(got_abs.data()[1], 16.0);
    assert!((got_abs.data()[2] - 16e200).abs() <= 1e-14 * 16e200);
    assert!((got_abs.data()[3] - 1e200).abs() <= 1e-14 * 1e200);
    assert!((got_abs.data()[4] - 16e-200).abs() <= 1e-14 * 16e-200);
    assert!((got_abs.data()[5] - 15.0).abs() <= 1e-14 * 15.0);
    assert!(got_abs.data()[6].is_nan());
    assert_eq!(got_abs.data()[7], 48.0);

    let mut complex = vec![Complex64::new(0.0, 0.0); rows * cols];
    for i in 0..rows {
        let row = i * cols;
        complex[row] = Complex64::new(0.0, 0.0);
        complex[row + 1] = Complex64::new(1.0, 1.0);
        complex[row + 2] = Complex64::new(1e200, 0.0);
        complex[row + 3] = if i == 0 {
            Complex64::new(1e200, 0.0)
        } else {
            Complex64::new(1.0, 1.0)
        };
        complex[row + 4] = Complex64::new(1e-200, 0.0);
        complex[row + 5] = if i == 0 {
            Complex64::new(0.0, 1e-200)
        } else {
            Complex64::new(1.0, 1.0)
        };
        complex[row + 6] = if i == 3 {
            Complex64::new(1.0, f64::NAN)
        } else {
            Complex64::new(1.0, 1.0)
        };
        complex[row + 7] = Complex64::new(3.0, -1.0);
    }
    let view =
        StridedView::<Complex64>::new(&complex, &[rows, cols], &[cols as isize, 1], 0).unwrap();
    let got_norm = norm(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_norm.data()[0], 0.0);
    assert!((got_norm.data()[1] - 32.0_f64.sqrt()).abs() <= 1e-14 * 32.0_f64.sqrt());
    assert!((got_norm.data()[2] - 4e200).abs() <= 1e-14 * 4e200);
    assert!((got_norm.data()[3] - 1e200).abs() <= 1e-14 * 1e200);
    assert!((got_norm.data()[4] - 4e-200).abs() <= 1e-14 * 4e-200);
    assert!((got_norm.data()[5] - 30.0_f64.sqrt()).abs() <= 1e-14 * 30.0_f64.sqrt());
    assert!(got_norm.data()[6].is_nan());
    assert!((got_norm.data()[7] - 160.0_f64.sqrt()).abs() <= 1e-14 * 160.0_f64.sqrt());

    let got_sq = squared_norm_values(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_sq.data()[0], 0.0);
    assert_eq!(got_sq.data()[1], 32.0);
    assert!(got_sq.data()[2].is_infinite());
    assert!(got_sq.data()[3].is_infinite());
    assert_eq!(got_sq.data()[4], 0.0);
    assert_eq!(got_sq.data()[5], 30.0);
    assert!(got_sq.data()[6].is_nan());
    assert_eq!(got_sq.data()[7], 160.0);

    let got_abs = abs_sum(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_abs.data()[0], 0.0);
    assert!((got_abs.data()[1] - 16.0 * 2.0_f64.sqrt()).abs() <= 1e-13 * 16.0);
    assert!((got_abs.data()[2] - 16e200).abs() <= 1e-14 * 16e200);
    assert!((got_abs.data()[3] - 1e200).abs() <= 1e-14 * 1e200);
    assert!((got_abs.data()[4] - 16e-200).abs() <= 1e-14 * 16e-200);
    assert!((got_abs.data()[5] - 15.0 * 2.0_f64.sqrt()).abs() <= 1e-13 * 15.0);
    assert!(got_abs.data()[6].is_nan());
    assert!((got_abs.data()[7] - 16.0 * 10.0_f64.sqrt()).abs() <= 1e-13 * 16.0);

    // Views holding only one kind of extreme: the fallback must be triggered
    // by that single range flag (tiny or huge, real or imaginary), not hidden
    // by the other extreme in the same sweep block.
    for &value in &[1e-200_f64, 1e200_f64] {
        let data = vec![value; rows * cols];
        let view = StridedView::<f64>::new(&data, &[rows, cols], &[cols as isize, 1], 0).unwrap();
        let expected = (rows as f64).sqrt() * value;
        for &got in norm(&view, &[0], Exec::serial()).unwrap().data() {
            assert!(
                (got - expected).abs() <= 1e-14 * expected,
                "f64 all {value:e}: got {got:e}, expected {expected:e}"
            );
        }
    }
    for &value in &[1e-200_f64, 1e200_f64] {
        let data = vec![Complex64::new(0.0, value); rows * cols];
        let view =
            StridedView::<Complex64>::new(&data, &[rows, cols], &[cols as isize, 1], 0).unwrap();
        let expected = (rows as f64).sqrt() * value;
        for &got in norm(&view, &[0], Exec::serial()).unwrap().data() {
            assert!(
                (got - expected).abs() <= 1e-14 * expected,
                "c64 (0, {value:e}): got {got:e}, expected {expected:e}"
            );
        }
    }
}

#[test]
fn full_reduce_and_outputs_norm_handle_extreme_values() {
    // Full reduction across several FULL_REDUCE_LEAF leaves: the tiny and huge
    // leaves must fall back to the scaled buckets while moderate leaves keep
    // the fast path.
    let n = 262_144usize;
    let tiny = vec![1e-200_f64; n];
    let got = norm_f64(&tiny);
    let expected = (n as f64).sqrt() * 1e-200;
    assert!((got - expected).abs() <= 1e-12 * expected, "tiny {got:e}");
    let huge = vec![1e200_f64; n];
    let got = norm_f64(&huge);
    let expected = (n as f64).sqrt() * 1e200;
    assert!((got - expected).abs() <= 1e-12 * expected, "huge {got:e}");
    let mut mixed = vec![1.0_f64; n];
    mixed[70_000] = 1e200;
    let got = norm_f64(&mixed);
    let expected = 1e200;
    assert!(
        (got - expected).abs() <= 1e-14 * expected,
        "outlier {got:e}"
    );

    // Outputs path (single reduced axis of unit stride, leading kept stride not
    // one) with length >= 2 * LANES so the lane fast path and per-output
    // fallback both run.
    let rows = 64usize;
    let cols = 8usize;
    let mut data = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        data[i] = 0.0;
        data[rows + i] = 1.0;
        data[2 * rows + i] = 1e200;
        data[3 * rows + i] = 1e-200;
        data[4 * rows + i] = if i == 3 { 1e200 } else { 1.0 };
        data[5 * rows + i] = if i == 3 { f64::NAN } else { 1.0 };
        data[6 * rows + i] = 3.0;
        data[7 * rows + i] = 4.0;
    }
    let view = StridedView::<f64>::new(&data, &[rows, cols], &[1, rows as isize], 0).unwrap();
    let got_norm = norm(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_norm.data()[0], 0.0);
    assert_eq!(got_norm.data()[1], (rows as f64).sqrt());
    assert!(
        (got_norm.data()[2] - (rows as f64).sqrt() * 1e200).abs()
            <= 1e-14 * (rows as f64).sqrt() * 1e200
    );
    assert!(
        (got_norm.data()[3] - (rows as f64).sqrt() * 1e-200).abs()
            <= 1e-12 * (rows as f64).sqrt() * 1e-200
    );
    assert!((got_norm.data()[4] - 1e200).abs() <= 1e-14 * 1e200);
    assert!(got_norm.data()[5].is_nan());
    assert_eq!(got_norm.data()[6], 3.0 * (rows as f64).sqrt());
    assert_eq!(got_norm.data()[7], 4.0 * (rows as f64).sqrt());

    let mut complex = vec![Complex64::new(0.0, 0.0); rows * cols];
    for i in 0..rows {
        complex[i] = Complex64::new(0.0, 0.0);
        complex[rows + i] = Complex64::new(1.0, 1.0);
        complex[2 * rows + i] = Complex64::new(0.0, 1e-200);
        complex[3 * rows + i] = Complex64::new(0.0, 1e200);
        complex[4 * rows + i] = if i == 3 {
            Complex64::new(1.0, 1e200)
        } else {
            Complex64::new(1.0, 1.0)
        };
        complex[5 * rows + i] = if i == 3 {
            Complex64::new(1.0, f64::NAN)
        } else {
            Complex64::new(1.0, 1.0)
        };
        complex[6 * rows + i] = Complex64::new(3.0, -4.0);
        complex[7 * rows + i] = Complex64::new(0.0, 2.0);
    }
    let view =
        StridedView::<Complex64>::new(&complex, &[rows, cols], &[1, rows as isize], 0).unwrap();
    let got_norm = norm(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got_norm.data()[0], 0.0);
    assert!((got_norm.data()[1] - ((2 * rows) as f64).sqrt()).abs() <= 1e-13);
    assert!(
        (got_norm.data()[2] - (rows as f64).sqrt() * 1e-200).abs()
            <= 1e-12 * (rows as f64).sqrt() * 1e-200
    );
    assert!(
        (got_norm.data()[3] - (rows as f64).sqrt() * 1e200).abs()
            <= 1e-12 * (rows as f64).sqrt() * 1e200
    );
    assert!((got_norm.data()[4] - 1e200).abs() <= 1e-14 * 1e200);
    assert!(got_norm.data()[5].is_nan());
    assert!((got_norm.data()[6] - 5.0 * (rows as f64).sqrt()).abs() <= 1e-13);
    assert!((got_norm.data()[7] - 2.0 * (rows as f64).sqrt()).abs() <= 1e-13);

    // Strided reduced axis on the outputs path stays on the scaled-bucket
    // path and still handles the extreme columns.
    let strided_dims = [33usize, 4];
    let strided_strides = [8isize, 2];
    let mut strided = vec![0.0_f64; 33 * 8];
    for i in 0..33 {
        for j in 0..4 {
            strided[i * 8 + j * 2] = if i == 0 {
                1e-200
            } else if i == 1 {
                1e200
            } else {
                1.0
            };
        }
    }
    let view = StridedView::<f64>::new(&strided, &strided_dims, &strided_strides, 0).unwrap();
    let got = norm(&view, &[1], Exec::serial()).unwrap();
    assert!((got.data()[0] - 2.0 * 1e-200).abs() <= 1e-14 * 2e-200);
    assert!((got.data()[1] - 2.0 * 1e200).abs() <= 1e-14 * 2e200);
    assert_eq!(got.data()[2], 2.0);
    assert_eq!(got.data()[32], 2.0);
}

#[test]
fn single_output_partial_reduction_reduces_only_selected_axes() {
    // [2, 1] over axis 0: the kept axis has extent one, so the output has one
    // element, but the reduction must still cover the whole reduced axis (both
    // stored elements lie on axis 0).
    let src = StridedArray::<f64>::from_parts(vec![3.0, 4.0], &[2, 1], &[1, 2], 0).unwrap();
    let view = src.view();
    let got = norm(&view, &[0], Exec::serial()).unwrap();
    assert_eq!(got.dims(), &[1]);
    assert_eq!(got.data(), &[5.0]);
    assert_eq!(
        squared_norm_values(&view, &[0], Exec::serial())
            .unwrap()
            .data(),
        &[25.0]
    );
    assert_eq!(abs_sum(&view, &[0], Exec::serial()).unwrap().data(), &[7.0]);
    let mut dest = StridedArray::<f64>::col_major(&[1]);
    norm_into(&mut dest.view_mut(), &view, &[0], Exec::serial()).unwrap();
    assert_eq!(dest.data(), &[5.0]);

    // [1, 2] over axis 1: the same case with the kept unit axis leading.
    let src = StridedArray::<f64>::from_parts(vec![3.0, 4.0], &[1, 2], &[2, 1], 0).unwrap();
    let view = src.view();
    let got = norm(&view, &[1], Exec::serial()).unwrap();
    assert_eq!(got.dims(), &[1]);
    assert_eq!(got.data(), &[5.0]);
    assert_eq!(
        squared_norm_values(&view, &[1], Exec::serial())
            .unwrap()
            .data(),
        &[25.0]
    );
    assert_eq!(abs_sum(&view, &[1], Exec::serial()).unwrap().data(), &[7.0]);
}

#[cfg(feature = "parallel")]
#[test]
fn single_output_partial_reduction_fans_out_and_matches_full_reduction() {
    let n = 512 * 512;
    let data: Vec<f64> = (0..n)
        .map(|i| 1.0 / (1.0 + (i % 977) as f64) + 0.25)
        .collect();
    let full = StridedView::<f64>::new(&data, &[n], &[1], 0).unwrap();
    let partial = StridedView::<f64>::new(&data, &[n, 1], &[1, n as isize], 0).unwrap();
    let want_norm = bits(norm(&full, &[0], Exec::serial()).unwrap().data());
    let want_sq = bits(
        squared_norm_values(&full, &[0], Exec::serial())
            .unwrap()
            .data(),
    );
    let want_abs = bits(abs_sum(&full, &[0], Exec::serial()).unwrap().data());
    assert_eq!(
        bits(norm(&partial, &[0], Exec::serial()).unwrap().data()),
        want_norm
    );
    assert_eq!(
        bits(
            squared_norm_values(&partial, &[0], Exec::serial())
                .unwrap()
                .data()
        ),
        want_sq
    );
    assert_eq!(
        bits(abs_sum(&partial, &[0], Exec::serial()).unwrap().data()),
        want_abs
    );

    let exec = Exec::new(pool16(), 8).unwrap();
    let root = exec.ledger_root().unwrap();
    assert_eq!(bits(norm(&partial, &[0], exec).unwrap().data()), want_norm);
    assert!(
        threadteam::ledger::installs(root) > 0,
        "norm [N,1] did not fan out"
    );

    let exec = Exec::new(pool16(), 8).unwrap();
    let root = exec.ledger_root().unwrap();
    assert_eq!(
        bits(squared_norm_values(&partial, &[0], exec).unwrap().data()),
        want_sq
    );
    assert!(
        threadteam::ledger::installs(root) > 0,
        "squared_norm_into [N,1] did not fan out"
    );

    let exec = Exec::new(pool16(), 8).unwrap();
    let root = exec.ledger_root().unwrap();
    assert_eq!(
        bits(abs_sum(&partial, &[0], exec).unwrap().data()),
        want_abs
    );
    assert!(
        threadteam::ledger::installs(root) > 0,
        "abs_sum [N,1] did not fan out"
    );
}

#[test]
fn c32_abs_sum_uses_nonzero_imaginary_part() {
    let data = [Complex32::new(3.0, -4.0)];
    let view = StridedView::<Complex32>::new(&data, &[1], &[1], 0).unwrap();
    assert_eq!(abs_sum(&view, &[0], Exec::serial()).unwrap().data(), &[5.0]);
}

#[test]
fn f32_and_c32_norm_reductions_accumulate_in_f64() {
    let f32_view = StridedView::<f32>::new(&[4096.0, 1.0, 1.0, 1.0, 1.0], &[5], &[1], 0).unwrap();
    assert_eq!(
        squared_norm_values(&f32_view, &[0], Exec::serial())
            .unwrap()
            .data(),
        &[16_777_220.0_f32]
    );

    let c32_data = [
        Complex32::new(4096.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
    ];
    let c32_view = StridedView::<Complex32>::new(&c32_data, &[5], &[1], 0).unwrap();
    assert_eq!(
        squared_norm_values(&c32_view, &[0], Exec::serial())
            .unwrap()
            .data(),
        &[16_777_220.0_f32]
    );

    let f32_view =
        StridedView::<f32>::new(&[16_777_216.0, 1.0, 1.0, 1.0, 1.0], &[5], &[1], 0).unwrap();
    assert_eq!(
        abs_sum(&f32_view, &[0], Exec::serial()).unwrap().data(),
        &[16_777_220.0_f32]
    );
    let c32_data = [
        Complex32::new(16_777_216.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(1.0, 0.0),
    ];
    let c32_view = StridedView::<Complex32>::new(&c32_data, &[5], &[1], 0).unwrap();
    assert_eq!(
        abs_sum(&c32_view, &[0], Exec::serial()).unwrap().data(),
        &[16_777_220.0_f32]
    );

    let f32_view = StridedView::<f32>::new(&[1e20, 1e20], &[2], &[1], 0).unwrap();
    let got = norm(&f32_view, &[0], Exec::serial()).unwrap().data()[0];
    let expected = std::f32::consts::SQRT_2 * 1e20;
    assert!((got - expected).abs() <= 1e-6 * expected, "{got:e}");
}

#[test]
fn norm_into_validates_shapes_axes_and_empty_axes() {
    let src =
        StridedArray::<f64>::from_parts(vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3], &[1, 2], 0)
            .unwrap();
    let mut dest = StridedArray::<f64>::col_major(&[2]);
    abs_sum_into(&mut dest.view_mut(), &src.view(), &[1], Exec::serial()).unwrap();
    assert_eq!(dest.data(), &[9.0, 12.0]);

    let mut full = StridedArray::<f64>::col_major(&[]);
    norm_into(&mut full.view_mut(), &src.view(), &[0, 1], Exec::serial()).unwrap();
    assert_eq!(
        full.data()[0],
        (1.0f64 + 4.0 + 9.0 + 16.0 + 25.0 + 36.0).sqrt()
    );

    let mut elementwise = StridedArray::<f64>::col_major(&[2, 3]);
    squared_norm_into(
        &mut elementwise.view_mut(),
        &src.view(),
        &[],
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(elementwise.data(), &[1.0, 4.0, 9.0, 16.0, 25.0, 36.0]);

    // A zero-length reduced axis is the empty sum, zero everywhere.
    let empty = StridedArray::<f64>::from_parts(vec![], &[0, 2], &[2, 1], 0).unwrap();
    let mut zeros = StridedArray::<f64>::col_major(&[2]);
    norm_into(&mut zeros.view_mut(), &empty.view(), &[0], Exec::serial()).unwrap();
    assert_eq!(zeros.data(), &[0.0, 0.0]);

    // Wrong destination shape.
    let mut wrong = StridedArray::<f64>::col_major(&[3]);
    assert!(matches!(
        abs_sum_into(&mut wrong.view_mut(), &src.view(), &[1], Exec::serial()),
        Err(StridedError::ShapeMismatch(..))
    ));

    // Duplicate and out-of-range axes.
    assert!(matches!(
        abs_sum(&src.view(), &[0, 0], Exec::serial()),
        Err(StridedError::InvalidAxis { .. })
    ));
    assert!(matches!(
        abs_sum(&src.view(), &[2], Exec::serial()),
        Err(StridedError::InvalidAxis { .. })
    ));

    // Non-injective destination.
    let mut overlapping = StridedArray::<f64>::from_parts(vec![0.0; 3], &[3], &[0], 0).unwrap();
    assert!(matches!(
        abs_sum_into(
            &mut overlapping.view_mut(),
            &src.view(),
            &[0],
            Exec::serial()
        ),
        Err(StridedError::NonInjectiveOutputLayout)
    ));

    // A rank-0 source with no reduced axes accepts any one-element destination.
    let scalar = StridedView::<f64>::new(&[-3.5], &[], &[], 0).unwrap();
    let mut one = StridedArray::<f64>::col_major(&[1]);
    norm_into(&mut one.view_mut(), &scalar, &[], Exec::serial()).unwrap();
    assert_eq!(one.data(), &[3.5]);
    let mut matrix_one = StridedArray::<f64>::col_major(&[1, 1]);
    squared_norm_into(&mut matrix_one.view_mut(), &scalar, &[], Exec::serial()).unwrap();
    assert_eq!(matrix_one.data(), &[12.25]);
}

#[test]
fn norm_reductions_use_configured_budget_and_stay_serial_for_small_work() {
    let dims = [32usize, 32];
    let data: Vec<f64> = (0..dims[0] * dims[1]).map(|i| i as f64 + 1.0).collect();
    let view = StridedView::<f64>::new(&data, &dims, &[1, 32], 0).unwrap();
    for budget in [Budget::Serial, Budget::Pooled(2), Budget::Pooled(4)] {
        let got = squared_norm_values(&view, &[0], budget.exec()).unwrap();
        let serial = squared_norm_values(&view, &[0], Exec::serial()).unwrap();
        assert_eq!(got.data(), serial.data());
    }
}

#[cfg(feature = "parallel")]
#[test]
fn large_norm_reductions_install_on_the_target_pool() {
    let dims = [512usize, 512];
    let data: Vec<f64> = (0..dims[0] * dims[1])
        .map(|i| 1.0 / (1.0 + (i % 977) as f64) + 0.25)
        .collect();
    let view = StridedView::<f64>::new(&data, &dims, &[1, 512], 0).unwrap();

    for (label, axes) in [
        ("full norm", vec![0, 1]),
        ("partial squared", vec![0]),
        ("partial abs", vec![1]),
    ] {
        let exec = Exec::new(pool16(), 16).unwrap();
        let root = exec.ledger_root().unwrap();
        match label {
            "full norm" => {
                norm(&view, &axes, exec).unwrap();
            }
            "partial squared" => {
                squared_norm_values(&view, &axes, exec).unwrap();
            }
            _ => {
                abs_sum(&view, &axes, exec).unwrap();
            }
        }
        assert!(
            threadteam::ledger::installs(root) > 0,
            "{label} did not fan out onto the target pool"
        );
    }
}
