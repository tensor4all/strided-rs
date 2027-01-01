use super::*;

const PLAIN: SoftmaxRow = SoftmaxRow { log: false };
const LOG: SoftmaxRow = SoftmaxRow { log: true };

fn fwd<T: F>(
    spec: SoftmaxRow,
    s: AxisShape,
    x: &[T],
    mask: Option<MaskRef<'_>>,
    exec: Exec<'_>,
    budget: usize,
) -> Vec<T> {
    let mut y = uninit::<T>(x.len());
    let mut scratch = uninit::<T>(softmax_row_scratch_len::<T>(
        spec,
        s,
        SoftmaxEntry::Forward,
        budget,
    ));
    softmax_row_forward(spec, s, x, mask, &mut y, &mut scratch, exec).unwrap();
    // SAFETY: the forward writes every element.
    unsafe { assume(&y) }
}

#[allow(clippy::too_many_arguments)]
fn vjp<T: F>(
    spec: SoftmaxRow,
    s: AxisShape,
    y: &[T],
    mask: Option<MaskRef<'_>>,
    dy: &[T],
    exec: Exec<'_>,
    budget: usize,
) -> Vec<T> {
    let mut dx = uninit::<T>(y.len());
    let mut scratch = uninit::<T>(softmax_row_scratch_len::<T>(
        spec,
        s,
        SoftmaxEntry::Vjp,
        budget,
    ));
    softmax_row_vjp(spec, s, y, mask, dy, &mut dx, &mut scratch, exec).unwrap();
    // SAFETY: the VJP writes every element.
    unsafe { assume(&dx) }
}

fn fwd1(spec: SoftmaxRow, s: AxisShape, x: &[f64], mask: Option<MaskRef<'_>>) -> Vec<f64> {
    fwd(spec, s, x, mask, Exec::serial(), 1)
}

fn ln(v: f64) -> f64 {
    let mut o = [MaybeUninit::uninit()];
    elem_simd_math::f64::log(&[v], &mut o).unwrap();
    // SAFETY: `log` wrote the slot.
    unsafe { o[0].assume_init() }
}

/// Naive reference along the axis, in `f64`, with the module's numerics.
fn reference(
    spec: SoftmaxRow,
    s: AxisShape,
    x: &[f64],
    keep: impl Fn(usize, usize, usize) -> bool,
) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for o in 0..s.outer {
        for i in 0..s.inner {
            let xm = |j: usize| {
                if keep(i, j, o) {
                    x[idx(s, i, j, o)]
                } else {
                    f64::NEG_INFINITY
                }
            };
            let mut m = f64::NEG_INFINITY;
            for j in 0..s.axis_len {
                let v = xm(j);
                m = if m > v || m.is_nan() { m } else { v };
            }
            let m = if m.is_nan() { m } else { m.max(f64::MIN) };
            let sum: f64 = (0..s.axis_len).map(|j| (xm(j) - m).exp()).sum();
            let sum = if sum.is_nan() {
                sum
            } else {
                sum.max(f64::MIN_POSITIVE)
            };
            for j in 0..s.axis_len {
                let sj = xm(j) - m;
                y[idx(s, i, j, o)] = if spec.log {
                    sj - sum.ln()
                } else {
                    sj.exp() / sum
                };
            }
        }
    }
    y
}

fn reference_vjp(
    spec: SoftmaxRow,
    s: AxisShape,
    y: &[f64],
    dy: &[f64],
    keep: impl Fn(usize, usize, usize) -> bool,
) -> Vec<f64> {
    let mut dx = vec![0.0; y.len()];
    for o in 0..s.outer {
        for i in 0..s.inner {
            let at = |j| idx(s, i, j, o);
            let acc: f64 = (0..s.axis_len)
                .filter(|&j| keep(i, j, o))
                .map(|j| {
                    if spec.log {
                        dy[at(j)]
                    } else {
                        y[at(j)] * dy[at(j)]
                    }
                })
                .sum();
            for j in 0..s.axis_len {
                dx[at(j)] = match (keep(i, j, o), spec.log) {
                    (false, _) => 0.0,
                    (true, true) => dy[at(j)] - y[at(j)].exp() * acc,
                    (true, false) => y[at(j)] * (dy[at(j)] - acc),
                };
            }
        }
    }
    dx
}

// ------------------------------------------------------------------- exact values

/// Rows whose kept entries are all equal: every shifted value is `0`, `exp(0) = 1`, the sum is
/// the kept count `k`, so `y = 1 / k` and `log y = -log(k)` exactly; `-inf` entries give `0` /
/// `-inf` exactly.
#[test]
fn exact_equal_rows_contiguous() {
    let s = shape(1, 4, 3);
    let x = [
        2.0,
        2.0,
        2.0,
        2.0,
        -7.5,
        f64::NEG_INFINITY,
        -7.5,
        -7.5,
        1e300,
        1e300,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let y = fwd1(PLAIN, s, &x, None);
    let t = 1.0 / 3.0;
    assert_eq!(
        y,
        [0.25, 0.25, 0.25, 0.25, t, 0.0, t, t, 0.5, 0.5, 0.0, 0.0]
    );
    let y = fwd1(LOG, s, &x, None);
    let (l4, l3, l2) = (-ln(4.0), -ln(3.0), -ln(2.0));
    let ni = f64::NEG_INFINITY;
    assert_eq!(y, [l4, l4, l4, l4, l3, ni, l3, l3, l2, l2, ni, ni]);
}

/// The same tensor `[2, 3, 2]` reduced over each of its three axes; `x` depends only on the
/// indices that are not reduced, so every row is constant and `y = 1 / axis_len` exactly.
#[test]
fn exact_any_axis() {
    let dims = [2usize, 3, 2];
    for axis in 0..3 {
        let inner: usize = dims[..axis].iter().product();
        let outer: usize = dims[axis + 1..].iter().product();
        let s = shape(inner, dims[axis], outer);
        let mut x = vec![0.0; 12];
        for o in 0..outer {
            for i in 0..inner {
                for j in 0..dims[axis] {
                    x[idx(s, i, j, o)] = (i + 10 * o) as f64 - 4.0;
                }
            }
        }
        let want = 1.0 / dims[axis] as f64;
        assert!(
            fwd1(PLAIN, s, &x, None).iter().all(|&v| v == want),
            "axis {axis}"
        );
        let want = -ln(dims[axis] as f64);
        assert!(
            fwd1(LOG, s, &x, None).iter().all(|&v| v == want),
            "axis {axis}"
        );
    }
}

/// Masked entries are `0` / `-inf` whatever `x` holds there (`NaN`, `+inf`), a fully masked row
/// is `0` / `-inf`, and the kept entries follow `1 / k`. Checked on a contiguous and a tiled
/// layout of the same rows.
#[test]
fn exact_masked_contiguous_and_tiled() {
    let ni = f64::NEG_INFINITY;
    // Three rows of four: row 0 keeps two, row 1 keeps none, row 2 keeps three.
    let rows = [
        [1.0, f64::NAN, 1.0, f64::INFINITY],
        [f64::NAN, 3.0, 4.0, 5.0],
        [0.5, 0.5, 9.0, 0.5],
    ];
    let keep = [[1u8, 0, 1, 0], [0, 0, 0, 0], [1, 1, 0, 1]];
    let t = 1.0 / 3.0;
    let want = [[0.5, 0.0, 0.5, 0.0], [0.0; 4], [t, t, 0.0, t]];
    let (l2, l3) = (-ln(2.0), -ln(3.0));
    let want_log = [[l2, ni, l2, ni], [ni; 4], [l3, l3, ni, l3]];
    // Contiguous: rows along `j` with `o` the row.
    let s = shape(1, 4, 3);
    let x: Vec<f64> = rows.iter().flatten().copied().collect();
    let data: Vec<u8> = keep.iter().flatten().copied().collect();
    let m = MaskRef {
        data: &data,
        inner: Map::Linear(0),
        axis_stride: 1,
        outer: Map::Linear(4),
    };
    assert_eq!(
        fwd1(PLAIN, s, &x, Some(m)),
        want.iter().flatten().copied().collect::<Vec<_>>()
    );
    assert_eq!(
        fwd1(LOG, s, &x, Some(m)),
        want_log.iter().flatten().copied().collect::<Vec<_>>()
    );
    // Tiled: the same rows as columns `i` of `[3, 4, 1]`, the mask stored row-major (a
    // transposed, non-contiguous mask layout).
    let s = shape(3, 4, 1);
    let mut xt = vec![0.0; 12];
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            xt[idx(s, i, j, 0)] = v;
        }
    }
    let m = MaskRef {
        data: &data,
        inner: Map::Linear(4),
        axis_stride: 1,
        outer: Map::Linear(0),
    };
    let pick = |w: &[[f64; 4]; 3]| {
        let mut v = vec![0.0; 12];
        for (i, row) in w.iter().enumerate() {
            for (j, &e) in row.iter().enumerate() {
                v[idx(s, i, j, 0)] = e;
            }
        }
        v
    };
    assert_eq!(fwd1(PLAIN, s, &xt, Some(m)), pick(&want));
    assert_eq!(fwd1(LOG, s, &xt, Some(m)), pick(&want_log));
}

/// Broadcast masks: a per-row flag (`axis_stride = 0`) and an outer group given by a table.
#[test]
fn exact_broadcast_masks() {
    // [inner 2, axis 3, outer 2]; the flag is indexed by (i, o) only.
    let s = shape(2, 3, 2);
    let x = vec![1.0; 12];
    let flags = [1u8, 0, 0, 1]; // (i, o) at i + 2 * o
    let m = MaskRef {
        data: &flags,
        inner: Map::Linear(1),
        axis_stride: 0,
        outer: Map::Linear(2),
    };
    let y = fwd1(PLAIN, s, &x, Some(m));
    let t = 1.0 / 3.0;
    for o in 0..2 {
        for i in 0..2 {
            let want = if flags[i + 2 * o] != 0 { t } else { 0.0 };
            for j in 0..3 {
                assert_eq!(y[idx(s, i, j, o)], want);
            }
        }
    }
    // A mask of shape [axis 3] shared by every row, reached through a table for `o`.
    let row = [1u8, 0, 1];
    let table = [0usize, 0];
    let m = MaskRef {
        data: &row,
        inner: Map::Linear(0),
        axis_stride: 1,
        outer: Map::Table(&table),
    };
    let y = fwd1(PLAIN, s, &x, Some(m));
    for o in 0..2 {
        for i in 0..2 {
            let got: Vec<f64> = (0..3).map(|j| y[idx(s, i, j, o)]).collect();
            assert_eq!(got, [0.5, 0.0, 0.5]);
        }
    }
    // The same through the contiguous schedule, with a table for `o`.
    let s = shape(1, 3, 2);
    let y = fwd1(LOG, s, &x[..6], Some(m));
    let l2 = -ln(2.0);
    assert_eq!(y, [l2, f64::NEG_INFINITY, l2, l2, f64::NEG_INFINITY, l2]);
}

/// Every mask layout case (contiguous run, broadcast, strided, table; on the contiguous, tiled
/// and long-row schedules, including a row of exactly two chunks) gives bit for bit the result of the same flags written as a dense
/// mask in `x`'s layout, forward and VJP, plain and log. Masked entries of `x` and `dy` hold
/// `NaN`, which must not reach a kept entry.
#[test]
fn mask_layouts_match_dense_mask() {
    let long = chunk_elems::<f64>() + 5;
    // A long row whose length is an exact multiple of the chunk (no partial last chunk).
    let exact = 2 * chunk_elems::<f64>();
    for s in [
        shape(3, 5, 2),
        shape(1, 5, 4),
        shape(1, long, 2),
        shape(1, exact, 1),
        shape(4, 6, 1),
    ] {
        let (ni, na, no) = (s.inner, s.axis_len, s.outer);
        let n = ni * na * no;
        let rev: Vec<usize> = (0..ni).rev().collect();
        let by_axis: Vec<usize> = (0..no).map(|o| o * na).collect();
        let layouts: [(Map<'_>, usize, Map<'_>, usize); 5] = [
            // [axis, inner, outer]: strided along the columns of a tiled block.
            (Map::Linear(na), 1, Map::Linear(ni * na), n),
            // [inner, outer, axis]: strided along a contiguous row.
            (Map::Linear(1), ni * no, Map::Linear(ni), n),
            // Columns permuted through a table.
            (Map::Table(&rev), ni, Map::Linear(ni * na), n),
            // One flag per row (broadcast along the axis).
            (Map::Linear(1), 0, Map::Linear(ni), ni * no),
            // One flag per (j, o), broadcast over the columns, outer through a table.
            (Map::Linear(0), 1, Map::Table(&by_axis), na * no),
        ];
        for (inner, axis_stride, outer, size) in layouts {
            let data: Vec<u8> = (0..size).map(|k| u8::from(k % 3 != 1)).collect();
            let m = MaskRef {
                data: &data,
                inner,
                axis_stride,
                outer,
            };
            let mut dense = vec![0u8; n];
            for o in 0..no {
                for j in 0..na {
                    for i in 0..ni {
                        dense[idx(s, i, j, o)] = data[m.base(i, o) + j * axis_stride];
                    }
                }
            }
            let d = MaskRef {
                data: &dense,
                inner: Map::Linear(1),
                axis_stride: ni,
                outer: Map::Linear(ni * na),
            };
            let poison = |v: Vec<f64>| -> Vec<f64> {
                v.iter()
                    .zip(&dense)
                    .map(|(&v, &k)| if k == 0 { f64::NAN } else { v })
                    .collect()
            };
            let x = poison(rand(n, 21, 6.0));
            let dy = poison(rand(n, 22, 1.0));
            for spec in [PLAIN, LOG] {
                let want = fwd1(spec, s, &x, Some(d));
                let got = fwd1(spec, s, &x, Some(m));
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.to_bits(), w.to_bits(), "{s:?} {spec:?} {inner:?}");
                }
                assert!(want.iter().all(|v| !v.is_nan()), "{s:?} {spec:?}");
                let y = poison(want);
                let want = vjp(spec, s, &y, Some(d), &dy, Exec::serial(), 1);
                let got = vjp(spec, s, &y, Some(m), &dy, Exec::serial(), 1);
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(g.to_bits(), w.to_bits(), "{s:?} {spec:?} {inner:?} vjp");
                }
                assert!(want.iter().all(|v| !v.is_nan()), "{s:?} {spec:?} vjp");
            }
        }
    }
}

/// A participating `NaN` or `+inf` makes the row `NaN`; an unmasked all-`-inf` row is `0` /
/// `-inf`.
#[test]
fn special_values() {
    let ni = f64::NEG_INFINITY;
    for s in [shape(1, 3, 3), shape(3, 3, 1)] {
        let rows = [
            [1.0, f64::NAN, 2.0],
            [1.0, f64::INFINITY, 2.0],
            [ni, ni, ni],
        ];
        let mut x = vec![0.0; 9];
        for (r, row) in rows.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                let (i, o) = if s.inner == 1 { (0, r) } else { (r, 0) };
                x[idx(s, i, j, o)] = v;
            }
        }
        for spec in [PLAIN, LOG] {
            let y = fwd1(spec, s, &x, None);
            for r in 0..3 {
                for j in 0..3 {
                    let (i, o) = if s.inner == 1 { (0, r) } else { (r, 0) };
                    let v = y[idx(s, i, j, o)];
                    match r {
                        0 | 1 => assert!(v.is_nan(), "{s:?} {spec:?} row {r}"),
                        _ => assert_eq!(v, if spec.log { ni } else { 0.0 }),
                    }
                }
            }
        }
    }
}

/// The maximum runs over 32 lanes and a tail: a row of 70 whose only finite entries are two
/// equal maxima, one in a full chunk and one in the tail, gives `1 / 2` each; a `NaN` in a full
/// chunk makes the row `NaN`.
#[test]
fn exact_wide_row_maximum() {
    let s = shape(1, 70, 1);
    let mut x = vec![f64::NEG_INFINITY; 70];
    (x[40], x[69]) = (5.0, 5.0);
    let mut want = vec![0.0; 70];
    (want[40], want[69]) = (0.5, 0.5);
    assert_eq!(fwd1(PLAIN, s, &x, None), want);
    x[33] = f64::NAN;
    assert!(fwd1(PLAIN, s, &x, None).iter().all(|v| v.is_nan()));
}

/// Dense byte-masked `row_max` across full 32-element chunks and the tail: masked-out `NaN`s
/// are ignored, kept maxima give exact `1 / 2`, and a kept `NaN` in either a full chunk or the
/// tail propagates `NaN`.
#[test]
fn exact_wide_row_maximum_masked_bytes() {
    let s = shape(1, 70, 1);
    let mut x = vec![f64::NEG_INFINITY; 70];
    (x[17], x[40], x[65], x[69]) = (f64::NAN, 5.0, f64::NAN, 5.0);
    let mut mask_data = vec![1u8; 70];
    (mask_data[17], mask_data[65]) = (0, 0);
    let m = MaskRef {
        data: &mask_data,
        inner: Map::Linear(0),
        axis_stride: 1,
        outer: Map::Linear(70),
    };
    let mut want = vec![0.0; 70];
    (want[40], want[69]) = (0.5, 0.5);
    assert_eq!(fwd1(PLAIN, s, &x, Some(m)), want);

    let mut x_chunk_nan = x.clone();
    x_chunk_nan[33] = f64::NAN;
    assert!(fwd1(PLAIN, s, &x_chunk_nan, Some(m))
        .iter()
        .all(|v| v.is_nan()));

    let mut x_tail_nan = x;
    x_tail_nan[67] = f64::NAN;
    assert!(fwd1(PLAIN, s, &x_tail_nan, Some(m))
        .iter()
        .all(|v| v.is_nan()));
}

// ----------------------------------------------------------- general values (tolerance)

/// Random rows against the `f64` reference: contiguous short rows, long rows (above
/// `ROW_CHUNK_BYTES`, so chunked), tiled rows, with and without a random mask. Tolerance:
/// `exp`/`log` are 1-ULP kernels and the summation order differs from the reference.
fn random_case<T: F>(tol: f64) {
    let long = chunk_elems::<T>() + 37;
    for s in [
        shape(1, 7, 5),
        shape(1, 64, 3),
        shape(1, long, 2),
        shape(5, 9, 3),
        shape(37, 4, 2),
        shape(3, long, 1),
    ] {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, n as u64, 8.0));
        let xr: Vec<f64> = x.iter().map(|v| v.to()).collect();
        let bits: Vec<u8> = rand(n, 7, 1.0)
            .iter()
            .map(|&v| u8::from(v > -0.4))
            .collect();
        let full = MaskRef {
            data: &bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        for spec in [PLAIN, LOG] {
            for mask in [None, Some(full)] {
                let keep = |i, j, o| mask.is_none() || bits[idx(s, i, j, o)] != 0;
                let want = reference(spec, s, &xr, keep);
                let got: Vec<f64> = fwd(spec, s, &x, mask, Exec::serial(), 1)
                    .iter()
                    .map(|v| v.to())
                    .collect();
                close(&got, &want, tol);
                // VJP from the kernel's own output.
                let y = conv::<T>(&got);
                let yr: Vec<f64> = y.iter().map(|v| v.to()).collect();
                let dy = conv::<T>(&rand(n, 3, 1.0));
                let dyr: Vec<f64> = dy.iter().map(|v| v.to()).collect();
                let want = reference_vjp(spec, s, &yr, &dyr, keep);
                let got: Vec<f64> = vjp(spec, s, &y, mask, &dy, Exec::serial(), 1)
                    .iter()
                    .map(|v| v.to())
                    .collect();
                // The VJP sums up to `axis_len` terms of magnitude about one.
                close(&got, &want, tol * (s.axis_len as f64).sqrt().max(1.0) * 4.0);
            }
        }
    }
}

#[test]
fn random_against_reference_f64() {
    random_case::<f64>(1e-13);
}

#[test]
fn random_against_reference_f32() {
    random_case::<f32>(2e-5);
}

/// The family agrees with the existing `softmax_axis` entries to within a rounding or two.
#[test]
fn agrees_with_softmax_axis() {
    for s in [shape(1, 33, 4), shape(6, 17, 3)] {
        let n = s.inner * s.axis_len * s.outer;
        let x = rand(n, 11, 5.0);
        let mut old = uninit::<f64>(n);
        let mut scratch = vec![0.0; crate::softmax_axis_scratch_len::<f64>(s, 1)];
        crate::softmax_axis_f64(s, &x, &mut old, &mut scratch, Exec::serial()).unwrap();
        // SAFETY: the forward writes every element.
        let old = unsafe { assume(&old) };
        let new = fwd1(PLAIN, s, &x, None);
        // The family multiplies by the reciprocal of the sum where `softmax_axis` divides
        // (one more rounding), and its contiguous rows sum in lanes.
        close(&new, &old, 1e-15);
    }
}

// ------------------------------------------------------------------------------ VJP

/// `y = [0.5, 0.5]`, `dy = [1, 3]`: `dot = 2`, `dx = [-0.5, 0.5]`. Log: `y = [0, -inf]`,
/// `dy = [1, 2]`: `sum = 3`, `dx = [1 - 3, 2 - 0] = [-2, 2]`. All steps exact.
#[test]
fn exact_vjp() {
    for s in [shape(1, 2, 1), shape(2, 2, 1)] {
        let lay = |a: [f64; 2]| -> Vec<f64> {
            if s.inner == 1 {
                a.to_vec()
            } else {
                // Two identical columns of the tiled layout.
                vec![a[0], a[0], a[1], a[1]]
            }
        };
        let got = vjp(
            PLAIN,
            s,
            &lay([0.5, 0.5]),
            None,
            &lay([1.0, 3.0]),
            Exec::serial(),
            1,
        );
        assert_eq!(got, lay([-0.5, 0.5]));
        let got = vjp(
            LOG,
            s,
            &lay([0.0, f64::NEG_INFINITY]),
            None,
            &lay([1.0, 2.0]),
            Exec::serial(),
            1,
        );
        assert_eq!(got, lay([-2.0, 2.0]));
    }
}

/// Masked VJP (D2e option (a)): sums over kept entries only, an exact `0` at masked entries
/// even when `dy` (or `y`) holds `NaN` / `Inf` there; a fully masked row gives zeros.
#[test]
fn exact_masked_vjp() {
    for tiled in [false, true] {
        let s = if tiled {
            shape(2, 3, 1)
        } else {
            shape(1, 3, 2)
        };
        // Row a: y = [0.5, 0.5, *], kept [1, 1, 0]; row b: fully masked.
        let mut y = vec![0.0; 6];
        let mut ylog = vec![0.0; 6];
        let mut dy = vec![0.0; 6];
        let mut data = vec![0u8; 6];
        let at = |r: usize, j: usize| {
            if tiled {
                idx(s, r, j, 0)
            } else {
                idx(s, 0, j, r)
            }
        };
        for (j, (&v, (&vl, (&g, &k)))) in [0.5, 0.5, f64::NAN]
            .iter()
            .zip(
                [0.0, f64::NEG_INFINITY, f64::NAN]
                    .iter()
                    .zip([1.0, 3.0, f64::INFINITY].iter().zip([1u8, 1, 0].iter())),
            )
            .enumerate()
        {
            y[at(0, j)] = v;
            ylog[at(0, j)] = vl;
            dy[at(0, j)] = g;
            data[at(0, j)] = k;
            y[at(1, j)] = f64::NAN;
            ylog[at(1, j)] = f64::NAN;
            dy[at(1, j)] = f64::NAN;
        }
        let m = MaskRef {
            data: &data,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(3),
        };
        let dx = vjp(PLAIN, s, &y, Some(m), &dy, Exec::serial(), 1);
        let dxl = vjp(LOG, s, &ylog, Some(m), &dy, Exec::serial(), 1);
        let row = |d: &[f64], r: usize| (0..3).map(|j| d[at(r, j)]).collect::<Vec<_>>();
        assert_eq!(row(&dx, 0), [-0.5, 0.5, 0.0]);
        assert_eq!(row(&dxl, 0), [-3.0, 3.0, 0.0]);
        assert_eq!(row(&dx, 1), [0.0; 3]);
        assert_eq!(row(&dxl, 1), [0.0; 3]);
    }
}

/// An unmasked all-`-inf` softmax row: `y = 0`, so `dx = 0` exactly for any finite `dy` (the
/// D2c case).
#[test]
fn all_neg_inf_row_vjp_is_zero() {
    let s = shape(1, 3, 1);
    let y = fwd1(PLAIN, s, &[f64::NEG_INFINITY; 3], None);
    assert_eq!(y, [0.0; 3]);
    let dx = vjp(PLAIN, s, &y, None, &[1e300, -5.0, 7.0], Exec::serial(), 1);
    assert_eq!(dx, [0.0; 3]);
}

/// The `f32` VJP accumulates its row sums in `f64`. In `dy = [2^24, 1, -2^24, 0]` an `f32`
/// running sum loses the `1`; widened it survives, so with `y = 1/4` the sum is `dot = 1/4`
/// (`log`: `sum(dy) = 1`) and every entry of `dx` is exact. Contiguous short rows and tiled
/// columns, with and without a mask.
#[test]
fn f32_vjp_widens_cancelling_sums() {
    let big = 16_777_216.0f32;
    let dy_row = [big, 1.0, -big, 0.0];
    // `2^24 - 1/4` rounds back to `2^24` in `f32`.
    let want_row = [big / 4.0, 0.1875, -big / 4.0, -0.0625];
    let want_log_row = [big, 0.75, -big, -0.25];
    for s in [shape(1, 4, 2), shape(2, 4, 1)] {
        let lay = |row: [f32; 4]| {
            let mut v = vec![0.0f32; 8];
            for r in 0..2 {
                for (j, &e) in row.iter().enumerate() {
                    let (i, o) = if s.inner == 1 { (0, r) } else { (r, 0) };
                    v[idx(s, i, j, o)] = e;
                }
            }
            v
        };
        let dy = lay(dy_row);
        let data = [1u8; 8];
        let m = MaskRef {
            data: &data,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(4),
        };
        let y_log = fwd(LOG, s, &[0.0f32; 8], None, Exec::serial(), 1);
        for mask in [None, Some(m)] {
            let dx = vjp(PLAIN, s, &[0.25f32; 8], mask, &dy, Exec::serial(), 1);
            assert_eq!(dx, lay(want_row), "{s:?}");
            let dx = vjp(LOG, s, &y_log, mask, &dy, Exec::serial(), 1);
            assert_eq!(dx, lay(want_log_row), "{s:?} log");
        }
    }
}

/// The same cancellation across two chunks of a long row: the chunk partials are added in
/// `f64` too.
#[test]
fn f32_vjp_widens_long_row_partials() {
    let big = 16_777_216.0f32;
    let c = chunk_elems::<f32>();
    let n = c + 3;
    let s = shape(1, n, 1);
    let mut dy = vec![0.0f32; n];
    (dy[0], dy[1], dy[c]) = (big, 1.0, -big);
    let dx = vjp(PLAIN, s, &vec![0.25f32; n], None, &dy, Exec::serial(), 1);
    let mut want = vec![-0.0625f32; n];
    (want[0], want[1], want[c]) = (big / 4.0, 0.1875, -big / 4.0);
    assert_eq!(dx, want);
    // Log: every `exp(y)` is the same value `e`, and `sum(dy) = 1`.
    let y = fwd(LOG, shape(1, 4, 1), &[0.0f32; 4], None, Exec::serial(), 1)[0];
    let dx = vjp(LOG, s, &vec![y; n], None, &dy, Exec::serial(), 1);
    let mut want = vec![-0.25f32; n];
    (want[0], want[1], want[c]) = (big, 0.75, -big);
    assert_eq!(dx, want);
}

#[test]
fn f32_log_softmax_forward_and_vjp_with_negative_infinity() {
    let s = shape(1, 3, 1);
    let x = [0.0_f32, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let y = fwd(LOG, s, &x, None, Exec::serial(), 1);
    assert_eq!(y, x);

    // A finite f64 sum that would overflow f32. At exp(-inf) = 0 the
    // correction must be zero, so each of those gradients equals its cotangent.
    let big = f32::MAX;
    let dx = vjp(LOG, s, &y, None, &[big, big, 0.0], Exec::serial(), 1);
    assert_eq!(dx, [-big, big, 0.0]);
}

#[test]
fn log_vjp_keeps_wide_sum_with_negative_infinity() {
    fn check<T: F<Wide = f64>>() {
        let big = T::narrow(f64::from(f32::MAX));
        for (inner, n) in [(1, 2), (1, chunk_elems::<T>() + 1), (2, 2)] {
            let mut y = vec![T::NEG_INFINITY; inner * n];
            y[..inner].fill(T::ZERO);
            let mut dy = vec![T::ZERO; inner * n];
            dy[..2 * inner].fill(big);
            let mut expected = dy.clone();
            expected[..inner].fill(T::ZERO - big);
            assert_eq!(
                vjp(LOG, shape(inner, n, 1), &y, None, &dy, Exec::serial(), 1),
                expected,
            );
        }
    }
    check::<f32>();
    check::<f64>();
}

/// Cancelling `f32` cotangents (`2^24 + 1 - 2^24`) lose the `1` when summed in `f32`,
/// producing `0.0` at the trailing zero entry instead of `-0.0625` (plain) or `-0.25` (log).
/// Widening inputs to `f64` during the reduction preserves the cancellation on contiguous
/// short rows, contiguous long rows (both within-chunk and across-chunk), and tiled rows
/// (including odd-offset 4-byte-only scratch alignment).
#[test]
fn f32_vjp_widens_cancelling_sums_contiguous_short() {
    let s = shape(1, 4, 2);
    let row_dy = [16_777_216.0_f32, 1.0, -16_777_216.0, 0.0];
    let dy: Vec<f32> = row_dy.iter().copied().chain(row_dy).collect();
    let mask_all = [1u8; 8];
    let m_all = MaskRef {
        data: &mask_all,
        inner: Map::Linear(1),
        axis_stride: 1,
        outer: Map::Linear(4),
    };
    // Also exercise cancellation within a single lane of the 8-lane accumulator (`j = 0, 8, 16`).
    let s_lane = shape(1, 20, 2);
    let mut dy_lane = vec![0.0_f32; 40];
    for row in 0..2 {
        dy_lane[row * 20] = 16_777_216.0_f32;
        dy_lane[row * 20 + 8] = 1.0_f32;
        dy_lane[row * 20 + 16] = -16_777_216.0_f32;
    }
    let mask_lane = [1u8; 40];
    let m_lane = MaskRef {
        data: &mask_lane,
        inner: Map::Linear(1),
        axis_stride: 1,
        outer: Map::Linear(20),
    };
    for spec in [PLAIN, LOG] {
        let y_val = if spec.log { 0.25_f32.ln() } else { 0.25_f32 };
        let y = vec![y_val; 8];
        let y_lane = vec![y_val; 40];
        let expected_last = if spec.log { -0.25_f32 } else { -0.0625_f32 };
        for mask in [None, Some(m_all)] {
            both_execs(|exec, budget| {
                let dx = vjp(spec, s, &y, mask, &dy, exec, budget);
                assert_eq!(dx[3], expected_last, "{spec:?} masked={}", mask.is_some());
                assert_eq!(dx[7], expected_last, "{spec:?} masked={}", mask.is_some());
            });
        }
        for mask in [None, Some(m_lane)] {
            both_execs(|exec, budget| {
                let dx = vjp(spec, s_lane, &y_lane, mask, &dy_lane, exec, budget);
                assert_eq!(
                    dx[19],
                    expected_last,
                    "same-lane {spec:?} masked={}",
                    mask.is_some()
                );
                assert_eq!(
                    dx[39],
                    expected_last,
                    "same-lane {spec:?} masked={}",
                    mask.is_some()
                );
            });
        }
    }
}

#[test]
fn f32_vjp_widens_cancelling_sums_contiguous_long() {
    let c = chunk_elems::<f32>();
    let n = 2 * c + 4;
    let s = shape(1, n, 2);
    // Row 0: cancellation within chunk 0 (`j = 0, 1, 2`).
    // Row 1: cancellation across chunks (`j = 0` in chunk 0, `j = c` in chunk 1, `j = 2*c` in chunk 2).
    let mut dy = vec![0.0_f32; 2 * n];
    dy[0] = 16_777_216.0_f32;
    dy[1] = 1.0_f32;
    dy[2] = -16_777_216.0_f32;
    dy[n] = 16_777_216.0_f32;
    dy[n + c] = 1.0_f32;
    dy[n + 2 * c] = -16_777_216.0_f32;
    let mask_all = vec![1u8; 2 * n];
    let m_all = MaskRef {
        data: &mask_all,
        inner: Map::Linear(1),
        axis_stride: 1,
        outer: Map::Linear(n),
    };
    for spec in [PLAIN, LOG] {
        let y_val = if spec.log { 0.25_f32.ln() } else { 0.25_f32 };
        let y = vec![y_val; 2 * n];
        let expected_last = if spec.log { -0.25_f32 } else { -0.0625_f32 };
        for mask in [None, Some(m_all)] {
            both_execs(|exec, budget| {
                let dx = vjp(spec, s, &y, mask, &dy, exec, budget);
                assert_eq!(
                    dx[n - 1],
                    expected_last,
                    "within-chunk {spec:?} masked={}",
                    mask.is_some()
                );
                assert_eq!(
                    dx[2 * n - 1],
                    expected_last,
                    "across-chunk {spec:?} masked={}",
                    mask.is_some()
                );
            });
        }
    }
}

#[test]
fn f32_vjp_widens_cancelling_sums_tiled() {
    let row_dy = [16_777_216.0_f32, 1.0, -16_777_216.0, 0.0];
    for s in [shape(2, 4, 2), shape(3, 4, 2)] {
        let total = s.inner * s.axis_len * s.outer;
        let mut dy = vec![0.0_f32; total];
        for o in 0..s.outer {
            for (j, &g) in row_dy.iter().enumerate() {
                for i in 0..s.inner {
                    dy[idx(s, i, j, o)] = g;
                }
            }
        }
        let mask_all = vec![1u8; total];
        let m_all = MaskRef {
            data: &mask_all,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        for spec in [PLAIN, LOG] {
            let y_val = if spec.log { 0.25_f32.ln() } else { 0.25_f32 };
            let y = vec![y_val; total];
            let expected_last = if spec.log { -0.25_f32 } else { -0.0625_f32 };
            for mask in [None, Some(m_all)] {
                both_execs(|exec, budget| {
                    let dx = vjp(spec, s, &y, mask, &dy, exec, budget);
                    for o in 0..s.outer {
                        for i in 0..s.inner {
                            assert_eq!(
                                dx[idx(s, i, 3, o)],
                                expected_last,
                                "{s:?} {spec:?} masked={} ({i}, {o})",
                                mask.is_some()
                            );
                        }
                    }
                });
            }
            // Exercise a scratch pointer aligned to 4 bytes but not 8.
            let need = softmax_row_scratch_len::<f32>(spec, s, SoftmaxEntry::Vjp, 1);
            let mut scratch = uninit::<f32>(need + 1);
            let offset = usize::from(scratch.as_ptr().addr().is_multiple_of(8));
            let mut dx = uninit::<f32>(total);
            softmax_row_vjp(
                spec,
                s,
                &y,
                None,
                &dy,
                &mut dx,
                &mut scratch[offset..offset + need],
                Exec::serial(),
            )
            .unwrap();
            // SAFETY: the VJP writes every element.
            let dx = unsafe { assume(&dx) };
            for o in 0..s.outer {
                for i in 0..s.inner {
                    assert_eq!(
                        dx[idx(s, i, 3, o)],
                        expected_last,
                        "unaligned {s:?} {spec:?}"
                    );
                }
            }
            // One slot short of the f64-accumulator requirement is rejected before writing `dx`.
            let err = softmax_row_vjp(
                spec,
                s,
                &y,
                None,
                &dy,
                &mut uninit::<f32>(total),
                &mut scratch[..need - 1],
                Exec::serial(),
            );
            assert_eq!(
                err,
                Err(SoftmaxError::ScratchTooSmall {
                    need,
                    got: need - 1,
                })
            );
        }
    }
}

/// The `f32` forward sums are accumulated in `f64`: a row with one `0` and the rest `-17`
/// keeps the small terms. A short contiguous row (8192 entries is one chunk for `f32`) and
/// tiled columns (`inner = 2`) of 16384 and 100001 entries; plain and log, unmasked and masked.
#[test]
fn softmax_row_short_f32_preserves_small_terms() {
    let n = 8192;
    let mut x = vec![-17.0f32; n];
    x[0] = 0.0;
    let s = shape(1, n, 1);
    let all = vec![1u8; n];
    let mask = MaskRef {
        data: &all,
        inner: Map::Linear(1),
        axis_stride: 1,
        outer: Map::Linear(0),
    };
    let sum = 1.0f64 + (n - 1) as f64 * (-17.0f64).exp();
    let want_log = -sum.ln();
    let want_plain = 1.0 / sum;
    for mask in [None, Some(mask)] {
        let y = fwd(PLAIN, s, &x, mask, Exec::serial(), 1);
        assert!(
            (f64::from(y[0]) - want_plain).abs() <= 5e-7,
            "plain {} vs {want_plain}",
            y[0]
        );
        let y = fwd(LOG, s, &x, mask, Exec::serial(), 1);
        assert!(
            (f64::from(y[0]) - want_log).abs() <= 5e-7,
            "log {} vs {want_log}",
            y[0]
        );
    }
}

/// The contiguous long-row `f32` forward sums are accumulated in `f64` across chunks, so the
/// same small terms survive on `inner = 1` at 16384 entries (two chunks).
#[test]
fn softmax_row_long_contiguous_f32_preserves_small_terms() {
    let n = 16_384;
    let mut x = vec![-17.0f32; n];
    x[0] = 0.0;
    let s = shape(1, n, 1);
    let all = vec![1u8; n];
    let mask = MaskRef {
        data: &all,
        inner: Map::Linear(1),
        axis_stride: 1,
        outer: Map::Linear(0),
    };
    let sum = 1.0f64 + (n - 1) as f64 * (-17.0f64).exp();
    let want_log = -sum.ln();
    let want_plain = 1.0 / sum;
    for mask in [None, Some(mask)] {
        let y = fwd(PLAIN, s, &x, mask, Exec::serial(), 1);
        assert!(
            (f64::from(y[0]) - want_plain).abs() <= 5e-7,
            "plain {} vs {want_plain}",
            y[0]
        );
        let y = fwd(LOG, s, &x, mask, Exec::serial(), 1);
        assert!(
            (f64::from(y[0]) - want_log).abs() <= 5e-7,
            "log {} vs {want_log}",
            y[0]
        );
    }
}

/// The tiled `f32` forward sums are accumulated in `f64` per column, so the same small terms
/// survive on `inner = 2` at 16384 and 100001 entries (the old `f32` sums rounded the first to
/// `0` in log and the second to `1.0000000` in plain).
#[test]
fn softmax_row_long_tiled_f32_preserves_small_terms() {
    for n in [16_384usize, 100_001] {
        let s = shape(2, n, 1);
        let mut x = vec![-17.0f32; 2 * n];
        for i in 0..2 {
            x[idx(s, i, 0, 0)] = 0.0;
        }
        let sum = 1.0f64 + (n - 1) as f64 * (-17.0f64).exp();
        let want_log = -sum.ln();
        let want_plain = 1.0 / sum;
        let all = vec![1u8; 2 * n];
        let mask = MaskRef {
            data: &all,
            inner: Map::Linear(1),
            axis_stride: 2,
            outer: Map::Linear(0),
        };
        for mask in [None, Some(mask)] {
            let y = fwd(PLAIN, s, &x, mask, Exec::serial(), 1);
            let yl = fwd(LOG, s, &x, mask, Exec::serial(), 1);
            for i in 0..2 {
                let at = idx(s, i, 0, 0);
                assert!(
                    (f64::from(y[at]) - want_plain).abs() <= 5e-7,
                    "n={n} plain {} vs {want_plain}",
                    y[at]
                );
                assert!(
                    (f64::from(yl[at]) - want_log).abs() <= 5e-7,
                    "n={n} log {} vs {want_log}",
                    yl[at]
                );
            }
        }
    }
}

// ----------------------------------------------------------------------- threading

/// Results are bitwise identical at one and four threads, on every schedule, and the scratch
/// regions are reused across the units of a task.
fn thread_invariance<T: F>() {
    let long = chunk_elems::<T>() * 2 + 3;
    for s in [
        shape(1, 5, 4000),
        shape(1, long, 6),
        shape(40, 300, 3),
        shape(1000, 3, 7),
    ] {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, 5, 6.0));
        let dy = conv::<T>(&rand(n, 9, 1.0));
        let bits: Vec<u8> = (0..n).map(|k| u8::from(k % 7 != 3)).collect();
        let m = MaskRef {
            data: &bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        for spec in [PLAIN, LOG] {
            for mask in [None, Some(m)] {
                let mut outs = vec![];
                both_execs(|exec, budget| outs.push(fwd(spec, s, &x, mask, exec, budget)));
                assert_eq!(outs[0], outs[1], "{s:?} {spec:?}");
                let mut grads = vec![];
                both_execs(|exec, budget| {
                    grads.push(vjp(spec, s, &outs[0], mask, &dy, exec, budget))
                });
                assert_eq!(grads[0], grads[1], "{s:?} {spec:?}");
            }
        }
    }
}

#[test]
fn thread_invariance_f32() {
    thread_invariance::<f32>();
}

#[test]
fn thread_invariance_f64() {
    thread_invariance::<f64>();
}

/// Scratch for one task only: a four-thread token runs one task over every unit, reusing the
/// region, with the same result.
#[test]
fn one_region_caps_the_fan_out() {
    let s = shape(64, 50, 8);
    let n = s.inner * s.axis_len * s.outer;
    let x = rand(n, 1, 3.0);
    let want = fwd1(LOG, s, &x, None);
    let pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let exec = Exec::new(&pool, 4).unwrap();
    let full = softmax_row_scratch_len::<f64>(LOG, s, SoftmaxEntry::Forward, 4);
    let units = Schedule::tiled::<f64>(s, 4).units;
    let one = full / units.min(4);
    let mut scratch = uninit::<f64>(one);
    let mut y = uninit::<f64>(n);
    softmax_row_forward(LOG, s, &x, None, &mut y, &mut scratch, exec).unwrap();
    // SAFETY: the forward writes every element.
    assert_eq!(unsafe { assume(&y) }, want);
}

// -------------------------------------------------------------------------- errors

#[test]
fn errors_and_empty_calls() {
    let s = shape(2, 3, 1);
    let x = [0.0; 6];
    let mut y = uninit::<f64>(6);
    let mut scratch = uninit::<f64>(64);
    let ex = Exec::serial;
    assert_eq!(
        softmax_row_forward(PLAIN, s, &x[..5], None, &mut y, &mut scratch, ex()),
        Err(SoftmaxError::ShapeMismatch {
            expected: 6,
            got: 5
        })
    );
    assert_eq!(
        softmax_row_forward(PLAIN, s, &x, None, &mut y[..4], &mut scratch, ex()),
        Err(SoftmaxError::LengthMismatch {
            input: 6,
            output: 4
        })
    );
    assert_eq!(
        softmax_row_forward(PLAIN, s, &x, None, &mut y, &mut scratch[..2], ex()),
        Err(SoftmaxError::ScratchTooSmall { need: 6, got: 2 })
    );
    let short = [1u8; 5];
    let m = MaskRef {
        data: &short,
        inner: Map::Linear(1),
        axis_stride: 2,
        outer: Map::Linear(0),
    };
    assert_eq!(
        softmax_row_forward(PLAIN, s, &x, Some(m), &mut y, &mut scratch, ex()),
        Err(SoftmaxError::ShapeMismatch {
            expected: 6,
            got: 5
        })
    );
    let table = [0usize; 3];
    let m = MaskRef {
        data: &short,
        inner: Map::Table(&table),
        axis_stride: 0,
        outer: Map::Linear(0),
    };
    assert_eq!(
        softmax_row_forward(PLAIN, s, &x, Some(m), &mut y, &mut scratch, ex()),
        Err(SoftmaxError::ShapeMismatch {
            expected: 2,
            got: 3
        })
    );
    assert_eq!(
        softmax_row_vjp(PLAIN, s, &x, None, &x[..1], &mut y, &mut scratch, ex()),
        Err(SoftmaxError::ShapeMismatch {
            expected: 6,
            got: 1
        })
    );
    let huge = shape(usize::MAX, 2, 1);
    assert!(matches!(
        softmax_row_forward(PLAIN, huge, &x, None, &mut y, &mut scratch, ex()),
        Err(SoftmaxError::SizeOverflow { .. })
    ));
    assert_eq!(
        softmax_row_scratch_len::<f64>(PLAIN, huge, SoftmaxEntry::Forward, 1),
        0
    );
    // Zero-element calls are `Ok` no-ops, a mask is not inspected then.
    for z in [shape(2, 0, 3), shape(0, 3, 1), shape(1, 4, 0)] {
        let m = MaskRef {
            data: &[],
            inner: Map::Linear(1),
            axis_stride: 1,
            outer: Map::Linear(1),
        };
        assert_eq!(
            softmax_row_scratch_len::<f64>(LOG, z, SoftmaxEntry::Forward, 4),
            0
        );
        let e: [f64; 0] = [];
        assert_eq!(
            softmax_row_forward(LOG, z, &e, Some(m), &mut [], &mut [], ex()),
            Ok(())
        );
        assert_eq!(
            softmax_row_vjp(LOG, z, &e, Some(m), &e, &mut [], &mut [], ex()),
            Ok(())
        );
    }
}

// ------------------------------------------------------- short rows, `NaN`, batched logs

/// The mask layouts of a contiguous row, over rows of `n` with one spare flag per row.
fn row_masks(bytes: &[u8], strided: &[u8], n: usize) -> [(&'static str, Option<[usize; 2]>); 3] {
    assert!(strided.is_empty() || strided.len() == 2 * bytes.len());
    [
        ("none", None),
        ("bytes", Some([1, n])),
        ("strided", Some([2, 2 * n])),
    ]
}

/// Every row length around the 32-lane, 8-lane and scalar parts of the maximum, every position:
/// the only finite kept entry has `y = 1` (`log y = 0`) and the others `0` (`-inf`), exactly. With
/// a mask a larger value sits at a masked-out entry and must not be taken.
#[test]
fn maximum_is_found_at_every_position_of_short_rows() {
    let ni = f64::NEG_INFINITY;
    for n in 1..=75 {
        let s = shape(1, n, 1);
        for p in 0..n {
            let mut x = vec![ni; n];
            x[p] = -3.5;
            let mut bytes = vec![1u8; n];
            if n > 1 {
                bytes[(p + 1) % n] = 0;
            }
            let strided: Vec<u8> = bytes.iter().flat_map(|&b| [b, 1 - b]).collect();
            for (name, layout) in row_masks(&bytes, &strided, n) {
                let mut x = x.clone();
                if layout.is_some() && n > 1 {
                    x[(p + 1) % n] = 100.0;
                }
                let mask = layout.map(|[axis_stride, outer]| MaskRef {
                    data: if axis_stride == 1 { &bytes } else { &strided },
                    inner: Map::Linear(0),
                    axis_stride,
                    outer: Map::Linear(outer),
                });
                let mut want = vec![0.0; n];
                want[p] = 1.0;
                assert_eq!(fwd1(PLAIN, s, &x, mask), want, "{name} n={n} p={p}");
                let mut want = vec![ni; n];
                want[p] = 0.0;
                assert_eq!(fwd1(LOG, s, &x, mask), want, "{name} n={n} p={p} log");
            }
        }
    }
}

/// The maximum skips a `NaN`, the outputs must not: a kept `NaN` at any position of a row, next to
/// finite values, `+inf` or only `-inf`, makes every output of that row `NaN` and leaves the rows
/// around it bit for bit unchanged. A masked-out `NaN` changes nothing.
fn nan_reaches_the_whole_row<T: F>() {
    let bits = |v: &[T]| v.iter().map(|e| e.to().to_bits()).collect::<Vec<_>>();
    let long = chunk_elems::<T>() + 9;
    let short = (1..=41).map(|n| (n, (0..n).collect::<Vec<_>>()));
    let long = [(long, vec![0, 31, 40, long - 10, long - 9, long - 1])];
    for (n, positions) in short.chain(long) {
        let s = shape(1, n, 3);
        for (fill, other) in [
            ("finite", None),
            ("+inf", Some(f64::INFINITY)),
            ("-inf", Some(f64::NEG_INFINITY)),
        ] {
            let mut clean = conv::<T>(&rand(3 * n, 31, 4.0));
            if let Some(v) = other {
                clean[n..2 * n].fill(T::f(v));
            }
            for &p in &positions {
                let mut x = clean.clone();
                x[n + p] = T::NAN;
                let keep = vec![1u8; 3 * n];
                let mut drop = keep.clone();
                drop[n + p] = 0;
                let twice = |b: &[u8]| b.iter().flat_map(|&b| [b, 1 - b]).collect::<Vec<u8>>();
                let (keep2, drop2) = (twice(&keep), twice(&drop));
                for spec in [PLAIN, LOG] {
                    let run = |x: &[T], m| fwd(spec, s, x, m, Exec::serial(), 1);
                    let want = run(&clean, None);
                    for (name, layout) in row_masks(&keep, &keep2, n) {
                        let mask = |one, two| {
                            layout.map(|[axis_stride, outer]| MaskRef {
                                data: if axis_stride == 1 { one } else { two },
                                inner: Map::Linear(0),
                                axis_stride,
                                outer: Map::Linear(outer),
                            })
                        };
                        let at = format!("{name} {fill} n={n} p={p} {spec:?}");
                        let got = run(&x, mask(&keep[..], &keep2[..]));
                        assert!(got[n..2 * n].iter().all(|v| v.is_nan()), "{at}");
                        assert_eq!(bits(&got[..n]), bits(&want[..n]), "{at}");
                        assert_eq!(bits(&got[2 * n..]), bits(&want[2 * n..]), "{at}");
                        if layout.is_some() {
                            let m = mask(&drop[..], &drop2[..]);
                            let mut zeroed = x.clone();
                            zeroed[n + p] = T::ZERO;
                            let (got, want) = (run(&x, m), run(&zeroed, m));
                            assert_eq!(bits(&got), bits(&want), "{at} masked out");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn nan_reaches_the_whole_row_f32() {
    nan_reaches_the_whole_row::<f32>();
}

#[test]
fn nan_reaches_the_whole_row_f64() {
    nan_reaches_the_whole_row::<f64>();
}

/// The rows of a group share `log` calls; each row still gets bit for bit the result it has when
/// it is computed alone, for row counts below, at and above the batch and with special rows in it.
fn batched_logs_match_single_rows<T: F>() {
    for n in [1, 3, 8, 16, 21] {
        for rows in [1, 2, 7, 8, 9, 63, 64, 65, 130] {
            let mut x = conv::<T>(&rand(n * rows, (n + rows) as u64, 5.0));
            if rows > 8 {
                x[2 * n] = T::NAN;
                x[5 * n..6 * n].fill(T::NEG_INFINITY);
                x[7 * n] = T::f(f64::INFINITY);
            }
            let got = fwd(LOG, shape(1, n, rows), &x, None, Exec::serial(), 1);
            for (r, (g, xr)) in got.chunks(n).zip(x.chunks(n)).enumerate() {
                let want = fwd(LOG, shape(1, n, 1), xr, None, Exec::serial(), 1);
                for (g, w) in g.iter().zip(&want) {
                    assert!(
                        g.to().to_bits() == w.to().to_bits() || (g.is_nan() && w.is_nan()),
                        "n={n} rows={rows} row {r}: {g:?} vs {w:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn batched_logs_match_single_rows_f32() {
    batched_logs_match_single_rows::<f32>();
}

#[test]
fn batched_logs_match_single_rows_f64() {
    batched_logs_match_single_rows::<f64>();
}

// --------------------------------------------------- long-row chunk split bitwise invariance

/// Bitwise (exact `to_bits()`) thread-count invariance across 1, 2, 4 and 8 threads on fixed
/// inputs for single long contiguous rows, few long contiguous rows (`outer < threads`), and
/// narrow / wide tiled long rows, covering plain, log, masked-dense and masked-strided forms,
/// forward and VJP.
fn long_row_bitwise_thread_invariance<T: F>() {
    let split = split_min_elems::<T>();
    let pool = zero_cost_pool(8);
    let shapes = [
        // Single long contiguous row above the split threshold (non-multiple of chunk size).
        shape(1, split + 13, 1),
        // Fewer long contiguous rows than threads (mirrors 262144x4 at 8 threads).
        shape(1, split + 7, 3),
        // Narrow-inner tiled long row (mirrors 4x262144 axis 1 at 8 threads).
        shape(4, split + 11, 1),
    ];
    for s in shapes {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, (n as u64) ^ 0x51a7, 6.0));
        let dy = conv::<T>(&rand(n, (n as u64) ^ 0x9b3d, 1.5));
        let dense_bits: Vec<u8> = (0..n).map(|k| u8::from(k % 7 != 3)).collect();
        let dense_mask = MaskRef {
            data: &dense_bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        let strided_bits: Vec<u8> = dense_bits.iter().flat_map(|&b| [b, 1 - b]).collect();
        let strided_mask = MaskRef {
            data: &strided_bits,
            inner: Map::Linear(2),
            axis_stride: 2 * s.inner,
            outer: Map::Linear(2 * s.inner * s.axis_len),
        };
        let masks: [(&str, Option<MaskRef<'_>>); 3] = [
            ("none", None),
            ("dense", Some(dense_mask)),
            ("strided", Some(strided_mask)),
        ];
        for spec in [PLAIN, LOG] {
            for (mname, mask) in masks {
                let y1 = fwd(spec, s, &x, mask, Exec::serial(), 1);
                let dx1 = vjp(spec, s, &y1, mask, &dy, Exec::serial(), 1);
                for nt in [2usize, 4, 8] {
                    let mut exec = Exec::new(&pool, nt).unwrap();
                    let root = exec.ledger_root().unwrap();
                    let yn = fwd(spec, s, &x, mask, exec.reborrow(), nt);
                    let after_fwd = threadteam::ledger::installs(root);
                    assert!(
                        after_fwd > 0,
                        "fwd {s:?} {spec:?} mask={mname} nt={nt} must fan out"
                    );
                    assert_bits_eq(
                        &yn,
                        &y1,
                        &format!("fwd {s:?} {spec:?} mask={mname} nt={nt}"),
                    );
                    let dxn = vjp(spec, s, &y1, mask, &dy, exec, nt);
                    assert!(
                        threadteam::ledger::installs(root) > after_fwd,
                        "vjp {s:?} {spec:?} mask={mname} nt={nt} must fan out"
                    );
                    assert_bits_eq(
                        &dxn,
                        &dx1,
                        &format!("vjp {s:?} {spec:?} mask={mname} nt={nt}"),
                    );
                }
            }
        }
    }
    // Wider tiled long row (`inner > narrow_floor`, `sched.units < 8`) exercises the non-batched
    // split-tiled path for both `f32` (`inner = 129`) and `f64` (`inner = 65`).
    let wide_inner = (512 / core::mem::size_of::<T>()).max(16) + 1;
    let s = shape(wide_inner, split + 5, 1);
    let n = s.inner * s.axis_len * s.outer;
    let x = conv::<T>(&rand(n, 0x3333, 5.0));
    let dy = conv::<T>(&rand(n, 0x4444, 1.0));
    let bits: Vec<u8> = (0..n).map(|k| u8::from(k % 5 != 2)).collect();
    let mask = MaskRef {
        data: &bits,
        inner: Map::Linear(1),
        axis_stride: s.inner,
        outer: Map::Linear(s.inner * s.axis_len),
    };
    for spec in [PLAIN, LOG] {
        for m in [None, Some(mask)] {
            let y1 = fwd(spec, s, &x, m, Exec::serial(), 1);
            let dx1 = vjp(spec, s, &y1, m, &dy, Exec::serial(), 1);
            let mut exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let y4 = fwd(spec, s, &x, m, exec.reborrow(), 4);
            let after_fwd = threadteam::ledger::installs(root);
            assert!(after_fwd > 0, "wide tiled fwd {s:?} {spec:?} must fan out");
            assert_bits_eq(&y4, &y1, &format!("wide tiled fwd {s:?} {spec:?}"));
            let dx4 = vjp(spec, s, &y1, m, &dy, exec, 4);
            assert!(
                threadteam::ledger::installs(root) > after_fwd,
                "wide tiled vjp {s:?} {spec:?} must fan out"
            );
            assert_bits_eq(&dx4, &dx1, &format!("wide tiled vjp {s:?} {spec:?}"));
        }
    }
}

#[test]
fn long_row_bitwise_thread_invariance_f32() {
    long_row_bitwise_thread_invariance::<f32>();
}

#[test]
fn long_row_bitwise_thread_invariance_f64() {
    long_row_bitwise_thread_invariance::<f64>();
}

/// Confirm that a single long contiguous row and a narrow-inner tiled long row actually fan out
/// across threads on a multi-thread `Exec` (observed via `threadteam::ledger::installs`), while
/// producing bit-identical results to 1 thread.
#[test]
fn single_long_row_fans_out_and_matches_serial_bits() {
    let pool = zero_cost_pool(4);
    for s in [shape(1, 262_144, 1), shape(4, 65_536, 1)] {
        let n = s.inner * s.axis_len * s.outer;
        let x = rand(n, 42, 5.0);
        let dy = rand(n, 43, 1.0);
        for spec in [PLAIN, LOG] {
            let y1 = fwd(spec, s, &x, None, Exec::serial(), 1);
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let y4 = fwd(spec, s, &x, None, exec, 4);
            assert!(
                threadteam::ledger::installs(root) > 0,
                "fwd {s:?} {spec:?} must fan out"
            );
            assert_bits_eq(&y4, &y1, &format!("fanout fwd {s:?} {spec:?}"));

            let dx1 = vjp(spec, s, &y1, None, &dy, Exec::serial(), 1);
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let dx4 = vjp(spec, s, &y1, None, &dy, exec, 4);
            assert!(
                threadteam::ledger::installs(root) > 0,
                "vjp {s:?} {spec:?} must fan out"
            );
            assert_bits_eq(&dx4, &dx1, &format!("fanout vjp {s:?} {spec:?}"));
        }
    }
}

/// Special values (`-0.0` vs `+0.0`, `NaN`, `-inf`, masked-out `NaN`/`+inf`) across chunk
/// boundaries produce identical bits at 1 and 4 threads on contiguous and tiled long rows.
#[test]
fn long_row_special_values_bitwise_thread_invariance() {
    let c = chunk_elems::<f64>();
    let n = split_min_elems::<f64>() + 5;
    let pool = zero_cost_pool(4);
    for s in [shape(1, n, 1), shape(3, n, 1)] {
        let total = s.inner * s.axis_len * s.outer;
        // Case 1: signed zero max (`-0.0` in chunk 0, `+0.0` in chunk 1), rest `-inf`.
        let mut x_zero = vec![f64::NEG_INFINITY; total];
        for i in 0..s.inner {
            x_zero[idx(s, i, 0, 0)] = -0.0;
            x_zero[idx(s, i, c, 0)] = 0.0;
        }
        // Case 2: kept `NaN` in chunk 1.
        let mut x_nan = rand(total, 77, 3.0);
        x_nan[idx(s, 0, c + 1, 0)] = f64::NAN;
        // Case 3: all `-inf`.
        let x_ninf = vec![f64::NEG_INFINITY; total];
        // Case 4: masked-out `NaN` and `+inf` across chunks.
        let mut x_masked = rand(total, 88, 3.0);
        let mut bits = vec![1u8; total];
        for i in 0..s.inner {
            let p0 = idx(s, i, 3, 0);
            let p1 = idx(s, i, c + 2, 0);
            x_masked[p0] = f64::NAN;
            x_masked[p1] = f64::INFINITY;
            bits[p0] = 0;
            bits[p1] = 0;
        }
        let m = MaskRef {
            data: &bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        let dy = rand(total, 99, 1.0);
        for (name, x, mask) in [
            ("signed_zero", &x_zero, None),
            ("nan", &x_nan, None),
            ("all_ninf", &x_ninf, None),
            ("masked_nan_inf", &x_masked, Some(m)),
        ] {
            for spec in [PLAIN, LOG] {
                let y1 = fwd(spec, s, x, mask, Exec::serial(), 1);
                let mut exec = Exec::new(&pool, 4).unwrap();
                let y4 = fwd(spec, s, x, mask, exec.reborrow(), 4);
                assert_bits_eq(&y4, &y1, &format!("{name} fwd {s:?} {spec:?}"));
                let dx1 = vjp(spec, s, &y1, mask, &dy, Exec::serial(), 1);
                let dx4 = vjp(spec, s, &y1, mask, &dy, exec, 4);
                assert_bits_eq(&dx4, &dx1, &format!("{name} vjp {s:?} {spec:?}"));
            }
        }
    }
}

/// Scratch length is monotonic in `budget`, a `budget = 8` buffer serves `Exec::serial()`, and a
/// `budget = 1` buffer caps an 8-thread `Exec` cleanly to whole-unit mode with identical bits.
#[test]
fn long_row_scratch_budget_monotonicity_and_fallback() {
    let c = chunk_elems::<f64>();
    let split = split_min_elems::<f64>();
    let pool = threadteam::Pool::builder().threads(8).build().unwrap();
    for s in [
        shape(1, split + 3, 1),
        shape(1, split + 3, 3),
        shape(4, split + 3, 1),
        shape(256, c + 3, 1),
    ] {
        let total = s.inner * s.axis_len * s.outer;
        let x = rand(total, 101, 4.0);
        let dy = rand(total, 102, 1.0);
        for spec in [PLAIN, LOG] {
            for entry in [SoftmaxEntry::Forward, SoftmaxEntry::Vjp] {
                let mut prev = 0;
                for b in [1usize, 2, 4, 8] {
                    let need = softmax_row_scratch_len::<f64>(spec, s, entry, b);
                    assert!(
                        need >= prev,
                        "non-monotonic scratch for {s:?} {spec:?} {entry:?}: b={b} got {need} < {prev}"
                    );
                    prev = need;
                }
            }
            // `budget = 8` scratch works with serial `Exec`.
            let mut y_ser = uninit::<f64>(total);
            let mut sc8 = uninit::<f64>(softmax_row_scratch_len::<f64>(
                spec,
                s,
                SoftmaxEntry::Forward,
                8,
            ));
            softmax_row_forward(spec, s, &x, None, &mut y_ser, &mut sc8, Exec::serial()).unwrap();
            let y_ser = unsafe { assume(&y_ser) };

            // `budget = 1` scratch works with 8-thread `Exec` (fallback) and matches bits.
            let mut y_fb = uninit::<f64>(total);
            let mut sc1 = uninit::<f64>(softmax_row_scratch_len::<f64>(
                spec,
                s,
                SoftmaxEntry::Forward,
                1,
            ));
            let mut exec = Exec::new(&pool, 8).unwrap();
            softmax_row_forward(spec, s, &x, None, &mut y_fb, &mut sc1, exec.reborrow()).unwrap();
            let y_fb = unsafe { assume(&y_fb) };
            assert_bits_eq(&y_fb, &y_ser, &format!("fwd fallback {s:?} {spec:?}"));

            let mut dx_ser = uninit::<f64>(total);
            let mut sv8 = uninit::<f64>(softmax_row_scratch_len::<f64>(
                spec,
                s,
                SoftmaxEntry::Vjp,
                8,
            ));
            softmax_row_vjp(
                spec,
                s,
                &y_ser,
                None,
                &dy,
                &mut dx_ser,
                &mut sv8,
                Exec::serial(),
            )
            .unwrap();
            let dx_ser = unsafe { assume(&dx_ser) };

            let mut dx_fb = uninit::<f64>(total);
            let mut sv1 = uninit::<f64>(softmax_row_scratch_len::<f64>(
                spec,
                s,
                SoftmaxEntry::Vjp,
                1,
            ));
            softmax_row_vjp(spec, s, &y_ser, None, &dy, &mut dx_fb, &mut sv1, exec).unwrap();
            let dx_fb = unsafe { assume(&dx_fb) };
            assert_bits_eq(&dx_fb, &dx_ser, &format!("vjp fallback {s:?} {spec:?}"));
        }
    }
}

/// A 1-thread pool (`width == 1`) stays on the whole-unit long-row softmax path (zero pool
/// installs) and matches `Exec::serial()` bit-for-bit, and `f32` forward `f64` summation (#649)
/// preserves small terms identically under 4-thread chunk splitting on contiguous and tiled long
/// rows.
#[test]
fn long_row_softmax_width1_and_f32_wide_sum_split() {
    let pool1 = zero_cost_pool(1);
    let pool4 = zero_cost_pool(4);
    let n = split_min_elems::<f32>() + 1;
    for s in [shape(1, n, 1), shape(2, n, 1)] {
        let total = s.inner * s.axis_len * s.outer;
        let mut x = vec![-17.0f32; total];
        for i in 0..s.inner {
            x[idx(s, i, 0, 0)] = 0.0;
        }
        let dy = conv::<f32>(&rand(total, 0x9911, 1.0));
        let sum = 1.0f64 + (s.axis_len - 1) as f64 * (-17.0f64).exp();
        let want_plain = 1.0 / sum;
        let want_log = -sum.ln();
        for spec in [PLAIN, LOG] {
            let y_ser = fwd(spec, s, &x, None, Exec::serial(), 1);
            let dx_ser = vjp(spec, s, &y_ser, None, &dy, Exec::serial(), 1);

            let mut e1 = Exec::new(&pool1, 1).unwrap();
            let root1 = e1.ledger_root().unwrap();
            let y1 = fwd(spec, s, &x, None, e1.reborrow(), 4);
            let dx1 = vjp(spec, s, &y_ser, None, &dy, e1, 4);
            assert_eq!(
                threadteam::ledger::installs(root1),
                0,
                "width==1 softmax must not fan out for {s:?} {spec:?}"
            );
            assert_bits_eq(&y1, &y_ser, &format!("w1 sm fwd {s:?} {spec:?}"));
            assert_bits_eq(&dx1, &dx_ser, &format!("w1 sm vjp {s:?} {spec:?}"));

            let mut e4 = Exec::new(&pool4, 4).unwrap();
            let root4 = e4.ledger_root().unwrap();
            let y4 = fwd(spec, s, &x, None, e4.reborrow(), 4);
            assert!(
                threadteam::ledger::installs(root4) > 0,
                "4-thread split must fan out for {s:?} {spec:?}"
            );
            assert_bits_eq(&y4, &y_ser, &format!("w4 sm fwd {s:?} {spec:?}"));
            let want = if spec.log { want_log } else { want_plain };
            for i in 0..s.inner {
                let at = idx(s, i, 0, 0);
                assert!(
                    (f64::from(y4[at]) - want).abs() <= 5e-7,
                    "{s:?} {spec:?} split f32 wide sum lost small terms: {} vs {want}",
                    y4[at]
                );
            }
            let dx4 = vjp(spec, s, &y_ser, None, &dy, e4, 4);
            assert_bits_eq(&dx4, &dx_ser, &format!("w4 sm vjp {s:?} {spec:?}"));
        }
    }
}

/// The long-row thread split starts only above `ROW_SPLIT_MIN_BYTES`: at the
/// threshold the call stays on the whole-unit path (zero pool installs), one
/// element above it fans out, and both match `Exec::serial()` bit for bit.
fn long_row_split_threshold_boundary<T: F>() {
    let split = split_min_elems::<T>();
    let pool = zero_cost_pool(4);
    for (n, splits) in [(split, false), (split + 1, true)] {
        let s = shape(1, n, 1);
        let x = conv::<T>(&rand(n, 0x661, 4.0));
        let dy = conv::<T>(&rand(n, 0x662, 1.0));
        for spec in [PLAIN, LOG] {
            let y_ser = fwd(spec, s, &x, None, Exec::serial(), 1);
            let dx_ser = vjp(spec, s, &y_ser, None, &dy, Exec::serial(), 1);
            let mut exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let y4 = fwd(spec, s, &x, None, exec.reborrow(), 4);
            let after_fwd = threadteam::ledger::installs(root);
            if splits {
                assert!(
                    after_fwd > 0,
                    "fwd {n} {spec:?} must split above the threshold"
                );
            } else {
                assert_eq!(
                    after_fwd, 0,
                    "fwd {n} {spec:?} must stay whole-unit at the threshold"
                );
            }
            assert_bits_eq(&y4, &y_ser, &format!("threshold fwd n={n} {spec:?}"));
            let dx4 = vjp(spec, s, &y_ser, None, &dy, exec, 4);
            let after_vjp = threadteam::ledger::installs(root);
            if splits {
                assert!(
                    after_vjp > after_fwd,
                    "vjp {n} {spec:?} must split above the threshold"
                );
            } else {
                assert_eq!(
                    after_vjp, after_fwd,
                    "vjp {n} {spec:?} must stay whole-unit at the threshold"
                );
            }
            assert_bits_eq(&dx4, &dx_ser, &format!("threshold vjp n={n} {spec:?}"));
        }
    }
}

#[test]
fn long_row_split_threshold_boundary_f32() {
    long_row_split_threshold_boundary::<f32>();
}

#[test]
fn long_row_split_threshold_boundary_f64() {
    long_row_split_threshold_boundary::<f64>();
}

// -------------------------------------- log VJP strip boundaries & dispatch-on/off identity

/// Log-softmax VJP strip-mining (`LOG_VJP_EXP_BYTES`) and short-row batching
/// (`LOG_VJP_BATCH_BYTES`) keep exact bitwise thread-count invariance across 1, 2, 4, and 8
/// threads, monotonic scratch lengths, clean 1-region fallback, and special-value handling
/// across strip boundaries (including `1024 x 1024` axis 0 and axis 1).
fn log_vjp_strip_boundaries_and_thread_invariance<T: F>() {
    let exp_cap = super::super::softmax::log_vjp_exp_elems::<T>();
    let batch_cap = super::super::softmax::log_vjp_batch_elems::<T>();
    let pool = zero_cost_pool(8);

    let shapes = [
        // Contiguous shapes straddling `exp_cap`, `batch_cap`, and 1024-wide rows.
        shape(1, 16, 16),
        shape(1, exp_cap - 1, 5),
        shape(1, exp_cap, 5),
        shape(1, exp_cap + 1, 5),
        shape(1, batch_cap + 3, 4),
        shape(1, 1024, 16),
        // Tiled shapes straddling `exp_cap` and 1024-wide column blocks.
        shape(16, 16, 2),
        shape(exp_cap - 1, 8, 2),
        shape(exp_cap, 8, 2),
        shape(exp_cap + 1, 8, 2),
        shape(1024, 16, 1),
    ];

    for s in shapes {
        let total = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(total, (total as u64) ^ 0x6631, 6.0));
        let dy = conv::<T>(&rand(total, (total as u64) ^ 0x6632, 1.5));
        let dense_bits: Vec<u8> = (0..total).map(|k| u8::from(k % 7 != 3)).collect();
        let dense_mask = MaskRef {
            data: &dense_bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        let strided_bits: Vec<u8> = dense_bits.iter().flat_map(|&b| [b, 1 - b]).collect();
        let strided_mask = MaskRef {
            data: &strided_bits,
            inner: Map::Linear(2),
            axis_stride: 2 * s.inner,
            outer: Map::Linear(2 * s.inner * s.axis_len),
        };

        // Scratch length monotonicity in budget.
        let mut prev = 0;
        for b in [1usize, 2, 4, 8] {
            let need = softmax_row_scratch_len::<T>(LOG, s, SoftmaxEntry::Vjp, b);
            assert!(
                need >= prev,
                "non-monotonic VJP scratch for {s:?}: b={b} got {need} < {prev}"
            );
            prev = need;
        }

        for (mname, mask) in [
            ("none", None),
            ("dense", Some(dense_mask)),
            ("strided", Some(strided_mask)),
        ] {
            let y = fwd(LOG, s, &x, mask, Exec::serial(), 1);
            let dx1 = vjp(LOG, s, &y, mask, &dy, Exec::serial(), 1);
            for nt in [2usize, 4, 8] {
                let exec = Exec::new(&pool, nt).unwrap();
                let dxn = vjp(LOG, s, &y, mask, &dy, exec, nt);
                assert_bits_eq(&dxn, &dx1, &format!("strip {s:?} mask={mname} nt={nt}"));
            }
            // Budget-1 scratch cleanly caps an 8-thread Exec with identical bits.
            let mut dx_fb = uninit::<T>(total);
            let mut sv1 = uninit::<T>(softmax_row_scratch_len::<T>(LOG, s, SoftmaxEntry::Vjp, 1));
            let exec8 = Exec::new(&pool, 8).unwrap();
            softmax_row_vjp(LOG, s, &y, mask, &dy, &mut dx_fb, &mut sv1, exec8).unwrap();
            // SAFETY: `softmax_row_vjp` wrote every element of `dx_fb`.
            let dx_fb = unsafe { assume(&dx_fb) };
            assert_bits_eq(&dx_fb, &dx1, &format!("fallback {s:?} mask={mname}"));
        }
    }

    // Special values straddling the `exp_cap` strip boundary on contiguous and tiled rows.
    for s in [shape(1, exp_cap + 7, 2), shape(exp_cap + 7, 4, 1)] {
        let total = s.inner * s.axis_len * s.outer;
        let mut y = conv::<T>(&rand(total, 0x6639, 3.0));
        let mut dy = conv::<T>(&rand(total, 0x663a, 1.0));
        let mut bits = vec![1u8; total];
        y[exp_cap - 1] = T::NEG_INFINITY;
        y[exp_cap] = T::f(-0.0);
        y[exp_cap + 1] = T::NAN;
        dy[exp_cap + 1] = T::f(f64::INFINITY);
        bits[exp_cap + 1] = 0;
        let m = MaskRef {
            data: &bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        let dx1 = vjp(LOG, s, &y, Some(m), &dy, Exec::serial(), 1);
        let dx4 = vjp(LOG, s, &y, Some(m), &dy, Exec::new(&pool, 4).unwrap(), 4);
        assert_bits_eq(&dx4, &dx1, &format!("special boundary {s:?}"));
        assert_eq!(dx1[exp_cap + 1].bits(), T::ZERO.bits());
    }
}

#[test]
fn log_vjp_strip_boundaries_and_thread_invariance_f32() {
    log_vjp_strip_boundaries_and_thread_invariance::<f32>();
}

#[test]
fn log_vjp_strip_boundaries_and_thread_invariance_f64() {
    log_vjp_strip_boundaries_and_thread_invariance::<f64>();
}

/// Runtime SIMD dispatch (`dispatch = true`) and undispatched scalar execution
/// (`dispatch = false`) produce bit-identical `softmax_row_vjp` outputs across contiguous and
/// tiled, short and long/split, plain and log, unmasked and masked inputs at 1 and 4 threads.
fn vjp_dispatch_on_matches_dispatch_off_bits<T: F>() {
    let exp_cap = super::super::softmax::log_vjp_exp_elems::<T>();
    let split = split_min_elems::<T>();
    let pool = zero_cost_pool(4);

    let shapes = [
        shape(1, 16, 16),
        shape(1, exp_cap + 5, 4),
        shape(1, 1024, 16),
        shape(1, split + 7, 1),
        shape(exp_cap + 5, 6, 2),
        shape(1024, 16, 1),
        shape(4, split + 5, 1),
    ];

    for s in shapes {
        let total = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(total, (total as u64) ^ 0x7711, 5.0));
        let dy = conv::<T>(&rand(total, (total as u64) ^ 0x7712, 1.5));
        let dense_bits: Vec<u8> = (0..total).map(|k| u8::from(k % 5 != 2)).collect();
        let dense_mask = MaskRef {
            data: &dense_bits,
            inner: Map::Linear(1),
            axis_stride: s.inner,
            outer: Map::Linear(s.inner * s.axis_len),
        };
        let strided_bits: Vec<u8> = dense_bits.iter().flat_map(|&b| [b, 1 - b]).collect();
        let strided_mask = MaskRef {
            data: &strided_bits,
            inner: Map::Linear(2),
            axis_stride: 2 * s.inner,
            outer: Map::Linear(2 * s.inner * s.axis_len),
        };

        for spec in [PLAIN, LOG] {
            for (mname, mask) in [
                ("none", None),
                ("dense", Some(dense_mask)),
                ("strided", Some(strided_mask)),
            ] {
                let y = fwd(spec, s, &x, mask, Exec::serial(), 1);
                for (nt, exec_on, exec_off) in [
                    (1usize, Exec::serial(), Exec::serial()),
                    (
                        4usize,
                        Exec::new(&pool, 4).unwrap(),
                        Exec::new(&pool, 4).unwrap(),
                    ),
                ] {
                    let need = softmax_row_scratch_len::<T>(spec, s, SoftmaxEntry::Vjp, nt);
                    let mut dx_on = uninit::<T>(total);
                    let mut sc_on = uninit::<T>(need);
                    softmax_row_vjp(spec, s, &y, mask, &dy, &mut dx_on, &mut sc_on, exec_on)
                        .unwrap();
                    let mut dx_off = uninit::<T>(total);
                    let mut sc_off = uninit::<T>(need);
                    super::super::softmax::softmax_row_vjp_undispatched(
                        spec,
                        s,
                        &y,
                        mask,
                        &dy,
                        &mut dx_off,
                        &mut sc_off,
                        exec_off,
                    )
                    .unwrap();
                    // SAFETY: both VJP calls wrote every element of `dx`.
                    let (on, off) = unsafe { (assume(&dx_on), assume(&dx_off)) };
                    assert_bits_eq(
                        &on,
                        &off,
                        &format!("dispatch on/off {s:?} {spec:?} mask={mname} nt={nt}"),
                    );
                }
            }
        }
    }
}

#[test]
fn vjp_dispatch_on_matches_dispatch_off_bits_f32() {
    vjp_dispatch_on_matches_dispatch_off_bits::<f32>();
}

#[test]
fn vjp_dispatch_on_matches_dispatch_off_bits_f64() {
    vjp_dispatch_on_matches_dispatch_off_bits::<f64>();
}

/// Split-row tiled forward with a column block wider than `LOG_VJP_EXP_BYTES` (`1 KiB`) and
/// fewer tiled units than threads (`1281 x (split + 5)` `f64` at 10 threads: `block = 144`
/// `f64` = `1152 B > 1 KiB`, `units = 9 < 10`) must size its staging buffer with
/// `tiled_stage_len` (never `tiled_vjp_stage_len`) and match 1-thread results bit for bit for
/// both plain and log softmax.
#[test]
fn split_tiled_forward_wide_block_matches_serial_bits_f64() {
    let split = split_min_elems::<f64>();
    let s = shape(1281, split + 5, 1);
    let sched = Schedule::of::<f64>(s, 10);
    assert!(
        sched.block > super::super::softmax::log_vjp_exp_elems::<f64>(),
        "test must exercise block > 1 KiB (got {})",
        sched.block
    );
    assert!(
        sched.units < 10,
        "test must trigger split-tiled forward (units {} < 10)",
        sched.units
    );
    let total = s.inner * s.axis_len * s.outer;
    let x = rand(total, 0x6641, 6.0);
    let pool = zero_cost_pool(10);
    for spec in [PLAIN, LOG] {
        let y1 = fwd(spec, s, &x, None, Exec::serial(), 1);
        let exec = Exec::new(&pool, 10).unwrap();
        let root = exec.ledger_root().unwrap();
        let y10 = fwd(spec, s, &x, None, exec, 10);
        assert!(
            threadteam::ledger::installs(root) > 0,
            "split tiled fwd {s:?} {spec:?} must fan out"
        );
        assert_bits_eq(&y10, &y1, &format!("split tiled wide block {s:?} {spec:?}"));
    }
}
