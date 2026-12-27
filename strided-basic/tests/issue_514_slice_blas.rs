use num_complex::{Complex32, Complex64};
use strided_basic::{axpby, conj_dot, squared_norm, StridedError};

#[test]
fn public_slice_kernels_exact_values_for_all_dtypes() {
    let x = [1.0f64, -2.0, 3.0];
    let y = [4.0f64, 5.0, -6.0];
    assert_eq!(conj_dot(&x, &y).unwrap(), 4.0 - 10.0 - 18.0);
    assert_eq!(squared_norm(&x), 1.0 + 4.0 + 9.0);

    let x32 = [1.0f32, -2.0, 3.0];
    let y32 = [4.0f32, 5.0, -6.0];
    assert_eq!(conj_dot(&x32, &y32).unwrap(), 4.0 - 10.0 - 18.0);
    assert_eq!(squared_norm(&x32), 1.0 + 4.0 + 9.0);

    let xc = [Complex64::new(1.0, 2.0), Complex64::new(-3.0, 4.0)];
    let yc = [Complex64::new(5.0, -6.0), Complex64::new(7.0, 8.0)];
    assert_eq!(
        conj_dot(&xc, &yc).unwrap(),
        xc[0].conj() * yc[0] + xc[1].conj() * yc[1]
    );
    assert_eq!(squared_norm(&xc), 30.0);

    let xc32 = [Complex32::new(1.0, 2.0), Complex32::new(-3.0, 4.0)];
    let yc32 = [Complex32::new(5.0, -6.0), Complex32::new(7.0, 8.0)];
    assert_eq!(
        conj_dot(&xc32, &yc32).unwrap(),
        xc32[0].conj() * yc32[0] + xc32[1].conj() * yc32[1]
    );
    assert_eq!(squared_norm(&xc32), 30.0);
}

#[test]
fn public_axpby_beta_cases_and_errors() {
    let x = [1.0f64, -2.0, 3.5];
    let mut y = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    axpby(2.0, &x, 0.0, &mut y).unwrap();
    assert_eq!(y, [2.0, -4.0, 7.0]);

    let mut y = [10.0f64, 20.0, 30.0];
    axpby(2.0, &x, 1.0, &mut y).unwrap();
    assert_eq!(y, [12.0, 16.0, 37.0]);

    let mut y = [10.0f64, 20.0, 30.0];
    axpby(2.0, &x, -3.0, &mut y).unwrap();
    assert_eq!(y, [-28.0, -64.0, -83.0]);

    let xc = [Complex64::new(1.0, 2.0), Complex64::new(-2.0, 0.5)];
    let alpha = Complex64::new(0.5, -1.0);
    let mut yc = [Complex64::new(3.0, 4.0), Complex64::new(-1.0, 2.0)];
    let want: Vec<_> = xc.iter().map(|&v| alpha * v).collect();
    axpby(alpha, &xc, Complex64::new(0.0, 0.0), &mut yc).unwrap();
    assert_eq!(yc.to_vec(), want);

    let mut y = [7.0f64, 8.0];
    let err = axpby(1.0, &[1.0], 1.0, &mut y).unwrap_err();
    assert!(matches!(err, StridedError::ShapeMismatch(_, _)));
    assert_eq!(y, [7.0, 8.0]);

    let err = conj_dot(&[1.0f64, 2.0], &[1.0]).unwrap_err();
    assert!(matches!(err, StridedError::ShapeMismatch(_, _)));
}
