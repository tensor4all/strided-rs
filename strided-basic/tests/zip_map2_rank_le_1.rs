//! Serial rank-0 and rank-1 `zip_map2_into` take a direct strided loop instead of the
//! pointwise plan (tensor4all/strided-rs#554, #569). These cases pin the per-operand
//! strides that loop must honour: a stride-0 (broadcast) operand on either side, a
//! non-unit and a negative stride, and a rank-0 (scalar) destination.

use strided_basic::{mul_into, zip_map2_into, Exec, Identity, StridedView, StridedViewMut};

fn view<'a>(
    data: &'a [f64],
    dims: &'a [usize],
    strides: &'a [isize],
    off: isize,
) -> StridedView<'a, f64, Identity> {
    StridedView::new(data, dims, strides, off).unwrap()
}

#[test]
fn rank1_zip_with_stride0_rhs_broadcasts_the_scalar() {
    for n in [1usize, 4, 5, 33] {
        let a: Vec<f64> = (0..n).map(|i| i as f64 + 1.0).collect();
        let s = [3.0f64];
        let mut out = vec![f64::NAN; n];
        let (dims, unit, zero) = ([n], [1isize], [0isize]);
        let mut dst = StridedViewMut::new(&mut out, &dims, &unit, 0).unwrap();
        zip_map2_into(
            &mut dst,
            &view(&a, &dims, &unit, 0),
            &view(&s, &dims, &zero, 0),
            |x, y| x * y,
            Exec::serial(),
        )
        .unwrap();
        let want: Vec<f64> = a.iter().map(|x| x * 3.0).collect();
        assert_eq!(out, want, "n = {n}");
    }
}

#[test]
fn rank1_zip_with_stride0_lhs_broadcasts_the_scalar() {
    let n = 7;
    let s = [10.0f64];
    let b: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut out = vec![f64::NAN; n];
    let (dims, unit, zero) = ([n], [1isize], [0isize]);
    let mut dst = StridedViewMut::new(&mut out, &dims, &unit, 0).unwrap();
    zip_map2_into(
        &mut dst,
        &view(&s, &dims, &zero, 0),
        &view(&b, &dims, &unit, 0),
        |x, y| x - y,
        Exec::serial(),
    )
    .unwrap();
    let want: Vec<f64> = b.iter().map(|y| 10.0 - y).collect();
    assert_eq!(out, want);
}

#[test]
fn rank1_zip_with_gapped_and_negative_strides() {
    let n = 5;
    let a: Vec<f64> = (0..2 * n).map(|i| i as f64).collect();
    let b: Vec<f64> = (0..n).map(|i| 100.0 * i as f64).collect();
    let mut out = vec![f64::NAN; 2 * n];
    let dims = [n];
    // dst gapped by 2, a gapped by 2, b walked backwards from its last element.
    let mut dst = StridedViewMut::new(&mut out, &dims, &[2isize], 0).unwrap();
    zip_map2_into(
        &mut dst,
        &view(&a, &dims, &[2isize], 0),
        &view(&b, &dims, &[-1isize], (n - 1) as isize),
        |x, y| x + y,
        Exec::serial(),
    )
    .unwrap();
    for i in 0..n {
        assert_eq!(out[2 * i], a[2 * i] + b[n - 1 - i]);
        assert!(out[2 * i + 1].is_nan(), "gap element {i} was written");
    }
}

#[test]
fn rank0_zip_reads_stride_free_scalars() {
    let (a, b) = ([6.0f64], [7.0f64]);
    let mut out = [f64::NAN];
    let (dims, strides): ([usize; 0], [isize; 0]) = ([], []);
    let mut dst = StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap();
    zip_map2_into(
        &mut dst,
        &view(&a, &dims, &strides, 0),
        &view(&b, &dims, &strides, 0),
        |x, y| x * y,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(out, [42.0]);
}

#[test]
fn rank1_empty_zip_is_a_no_op() {
    let a = [1.0f64];
    let mut out = [f64::NAN];
    let (dims, unit) = ([0usize], [1isize]);
    let mut dst = StridedViewMut::new(&mut out, &dims, &unit, 0).unwrap();
    zip_map2_into(
        &mut dst,
        &view(&a, &dims, &unit, 0),
        &view(&a, &dims, &unit, 0),
        |x, y| x + y,
        Exec::serial(),
    )
    .unwrap();
    assert!(out[0].is_nan());
}

/// The identity `mul_into` has its own contiguous-range route (`try_contiguous_range_mul`)
/// ahead of any zip; a rank-1 stride-0 product must still come out right through it.
#[test]
fn rank1_mul_into_with_stride0_rhs() {
    let n = 9;
    let a: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let s = [0.5f64];
    let mut out = vec![f64::NAN; n];
    let (dims, unit, zero) = ([n], [1isize], [0isize]);
    let mut dst = StridedViewMut::new(&mut out, &dims, &unit, 0).unwrap();
    mul_into(
        &mut dst,
        &view(&a, &dims, &unit, 0),
        &view(&s, &dims, &zero, 0),
        Exec::serial(),
    )
    .unwrap();
    let want: Vec<f64> = a.iter().map(|x| x * 0.5).collect();
    assert_eq!(out, want);
}
