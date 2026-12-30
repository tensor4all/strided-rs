use super::*;
use num_complex::{Complex32, Complex64};

fn assert_close_f64(got: Complex64, want: Complex64, rel: f64, abs: f64, label: &str) {
    let re_err = (got.re - want.re).abs();
    let im_err = (got.im - want.im).abs();
    let re_ok = re_err <= rel * want.re.abs() + abs;
    let im_ok = im_err <= rel * want.im.abs() + abs;
    assert!(
        re_ok && im_ok,
        "{label}: got {got:?}, want {want:?} (errors {re_err:e}, {im_err:e})"
    );
}

fn assert_close_f32(got: Complex32, want: Complex32, rel: f32, abs: f32, label: &str) {
    let re_err = (got.re - want.re).abs();
    let im_err = (got.im - want.im).abs();
    let re_ok = re_err <= rel * want.re.abs() + abs;
    let im_ok = im_err <= rel * want.im.abs() + abs;
    assert!(
        re_ok && im_ok,
        "{label}: got {got:?}, want {want:?} (errors {re_err:e}, {im_err:e})"
    );
}

fn assert_signed_f64(got: Complex64, re: f64, im: f64, label: &str) {
    assert_eq!(got.re.to_bits(), re.to_bits(), "{label}: real part {got:?}");
    assert_eq!(got.im.to_bits(), im.to_bits(), "{label}: imag part {got:?}");
}

fn assert_signed_f32(got: Complex32, re: f32, im: f32, label: &str) {
    assert_eq!(got.re.to_bits(), re.to_bits(), "{label}: real part {got:?}");
    assert_eq!(got.im.to_bits(), im.to_bits(), "{label}: imag part {got:?}");
}

#[test]
fn expm1_f64_matches_high_precision_references() {
    // References from bc -l at 60 decimal digits (c * expm1(x), s * expm1).
    let cases = [
        // Tiny real part: exp(z) - 1 would round to zero.
        (
            Complex64::new(1.0e-20, 0.0),
            Complex64::new(1.0e-20, 0.0),
            "tiny real",
        ),
        // Tiny imaginary part: real part is -sin²(y/2) * 2.
        (
            Complex64::new(0.0, 1.0e-20),
            Complex64::new(-5.0e-41, 1.0e-20),
            "tiny imag",
        ),
        (
            Complex64::new(1.0e-20, 1.0e-20),
            Complex64::new(1.0e-20, 1.0e-20),
            "tiny both",
        ),
        (
            Complex64::new(-7.450580596923828e-9, 7.450580596923828e-9),
            Complex64::new(-7.450580596923828e-9, 7.450580541412677e-9),
            "tiny mixed signs",
        ),
        (
            Complex64::new(1.5, 2.5),
            Complex64::new(-4.590476585567813, 2.682166067132489),
            "moderate",
        ),
        (
            Complex64::new(100.0, 0.75),
            Complex64::new(1.9668653908957765e43, 1.8323248353450197e43),
            "large",
        ),
        (
            Complex64::new(-5.0, 1.25),
            Complex64::new(-0.9978753746345543, 0.006394208068165236),
            "negative real",
        ),
    ];
    for (z, want, label) in cases {
        assert_close_f64(complex_expm1_f64(z), want, 5.0e-15, 0.0, label);
    }
}

#[test]
fn log1p_f64_matches_high_precision_references() {
    // References from bc -l at 60 decimal digits, except the 10^-300 case,
    // which uses ln(10^-300) = -300 ln(10).
    let near_one = 2.0_f64.powi(-20);
    let cases = [
        (
            Complex64::new(1.0e-20, 0.0),
            Complex64::new(1.0e-20, 0.0),
            "tiny real",
        ),
        (
            Complex64::new(0.0, 1.0e-20),
            Complex64::new(5.0e-41, 1.0e-20),
            "tiny imag",
        ),
        (
            Complex64::new(1.0e-20, 1.0e-20),
            Complex64::new(1.0e-20, 1.0e-20),
            "tiny both",
        ),
        (
            Complex64::new(-7.450580596923828e-9, 7.450580596923828e-9),
            Complex64::new(-7.450580596923828e-9, 7.45058065243498e-9),
            "tiny mixed signs",
        ),
        (
            Complex64::new(1.5, 2.5),
            Complex64::new(1.2628643221541277, core::f64::consts::FRAC_PI_4),
            "moderate",
        ),
        (
            Complex64::new(-1.0, 1.0e-8),
            Complex64::new(-18.420680743952367, core::f64::consts::FRAC_PI_2),
            "near -1 with tiny imag",
        ),
        (
            Complex64::new(-1.0 + near_one, near_one),
            Complex64::new(-13.516370020918934, core::f64::consts::FRAC_PI_4),
            "near -1 both parts",
        ),
        (
            Complex64::new(-1.0 + near_one, 1.0e-300),
            Complex64::new(-13.862943611198906, 1.0e-300 * 2.0_f64.powi(20)),
            "near -1 tiny imag",
        ),
        (
            Complex64::new(-1.0, 1.0e-300),
            Complex64::new(-690.7755278982137, core::f64::consts::FRAC_PI_2),
            "on -1 with subnormal-scale imag",
        ),
        (
            Complex64::new(-1.5, 0.25),
            Complex64::new(-0.5815754049028404, 2.677945044588987),
            "negative real past -1",
        ),
    ];
    for (z, want, label) in cases {
        assert_close_f64(complex_log1p_f64(z), want, 5.0e-15, 0.0, label);
    }

    let scale = 2.0_f64.powi(500);
    let huge = complex_log1p_f64(Complex64::new(scale, scale));
    let want = Complex64::new(
        500.5 * core::f64::consts::LN_2,
        core::f64::consts::FRAC_PI_4,
    );
    assert_close_f64(huge, want, 5.0e-15, 0.0, "huge");
}

#[test]
fn expm1_f32_matches_references() {
    let cases = [
        (
            Complex32::new(1.0e-10, 0.0),
            Complex32::new(1.0e-10, 0.0),
            "tiny real",
        ),
        (
            Complex32::new(0.0, 1.0e-10),
            Complex32::new(-5.0e-21, 1.0e-10),
            "tiny imag",
        ),
        (
            Complex32::new(1.5, 2.5),
            Complex32::new(-4.5904765, 2.682166),
            "moderate",
        ),
        (
            Complex32::new(-5.0, 1.25),
            Complex32::new(-0.9978754, 0.006394208),
            "negative real",
        ),
    ];
    for (z, want, label) in cases {
        assert_close_f32(complex_expm1_f32(z), want, 2.0e-6, 0.0, label);
    }
}

#[test]
fn log1p_f32_matches_references() {
    let near_one = 2.0_f32.powi(-10);
    let cases = [
        (
            Complex32::new(1.0e-10, 0.0),
            Complex32::new(1.0e-10, 0.0),
            "tiny real",
        ),
        (
            Complex32::new(0.0, 1.0e-10),
            Complex32::new(5.0e-21, 1.0e-10),
            "tiny imag",
        ),
        (
            Complex32::new(1.5, 2.5),
            Complex32::new(1.2628643, core::f32::consts::FRAC_PI_4),
            "moderate",
        ),
        (
            Complex32::new(-1.0 + near_one, near_one),
            Complex32::new(-6.584898, core::f32::consts::FRAC_PI_4),
            "near -1",
        ),
        (
            Complex32::new(-1.0, 1.0e-30),
            Complex32::new(-69.07755, core::f32::consts::FRAC_PI_2),
            "near -1 tiny imag",
        ),
    ];
    for (z, want, label) in cases {
        assert_close_f32(complex_log1p_f32(z), want, 2.0e-6, 0.0, label);
    }
}

#[test]
fn signed_zeros_are_preserved() {
    let pz = 0.0_f64;
    let nz = -0.0_f64;
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(pz, pz)),
        pz,
        pz,
        "expm1(+0,+0)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(pz, nz)),
        pz,
        nz,
        "expm1(+0,-0)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(nz, pz)),
        nz,
        pz,
        "expm1(-0,+0)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(nz, nz)),
        nz,
        nz,
        "expm1(-0,-0)",
    );

    assert_signed_f64(
        complex_log1p_f64(Complex64::new(pz, pz)),
        pz,
        pz,
        "log1p(+0,+0)",
    );
    assert_signed_f64(
        complex_log1p_f64(Complex64::new(pz, nz)),
        pz,
        nz,
        "log1p(+0,-0)",
    );
    assert_signed_f64(
        complex_log1p_f64(Complex64::new(nz, pz)),
        pz,
        pz,
        "log1p(-0,+0)",
    );
    assert_signed_f64(
        complex_log1p_f64(Complex64::new(nz, nz)),
        pz,
        nz,
        "log1p(-0,-0)",
    );

    let nf = f64::NEG_INFINITY;
    assert_signed_f64(
        complex_log1p_f64(Complex64::new(-1.0, pz)),
        nf,
        pz,
        "log1p(-1,+0)",
    );
    assert_signed_f64(
        complex_log1p_f64(Complex64::new(-1.0, nz)),
        nf,
        nz,
        "log1p(-1,-0)",
    );

    let pzf = 0.0_f32;
    let nzf = -0.0_f32;
    assert_signed_f32(
        complex_expm1_f32(Complex32::new(nzf, nzf)),
        nzf,
        nzf,
        "f32 expm1(-0,-0)",
    );
    assert_signed_f32(
        complex_log1p_f32(Complex32::new(pzf, nzf)),
        pzf,
        nzf,
        "f32 log1p(+0,-0)",
    );
    assert_signed_f32(
        complex_log1p_f32(Complex32::new(-1.0, nzf)),
        f32::NEG_INFINITY,
        nzf,
        "f32 log1p(-1,-0)",
    );
}

#[test]
fn nan_and_infinity_follow_the_analytic_limits() {
    let inf = f64::INFINITY;
    let ninf = f64::NEG_INFINITY;
    let nan = f64::NAN;

    let e = complex_expm1_f64(Complex64::new(nan, 0.0));
    assert!(e.re.is_nan());
    assert_eq!(e.im.to_bits(), 0.0_f64.to_bits());
    let e = complex_expm1_f64(Complex64::new(1.0, nan));
    assert!(e.re.is_nan() && e.im.is_nan());
    let e = complex_expm1_f64(Complex64::new(nan, 1.0));
    assert!(e.re.is_nan() && e.im.is_nan());

    assert_signed_f64(
        complex_expm1_f64(Complex64::new(inf, 0.0)),
        inf,
        0.0,
        "expm1(+inf,+0)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(inf, -0.0)),
        inf,
        -0.0,
        "expm1(+inf,-0)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(ninf, 0.0)),
        -1.0,
        0.0,
        "expm1(-inf,+0)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(ninf, 1.0)),
        -1.0,
        0.0,
        "expm1(-inf,1)",
    );
    assert_signed_f64(
        complex_expm1_f64(Complex64::new(ninf, -1.0)),
        -1.0,
        -0.0,
        "expm1(-inf,-1)",
    );
    let e = complex_expm1_f64(Complex64::new(inf, 1.0));
    assert_eq!(e, Complex64::new(inf, inf));
    let e = complex_expm1_f64(Complex64::new(inf, 2.0));
    assert_eq!(e.re, ninf);
    assert_eq!(e.im, inf);
    let e = complex_expm1_f64(Complex64::new(inf, inf));
    assert_eq!(e.re, inf);
    assert!(e.im.is_nan());
    let e = complex_expm1_f64(Complex64::new(0.0, inf));
    assert!(e.re.is_nan() && e.im.is_nan());

    let l = complex_log1p_f64(Complex64::new(inf, 0.0));
    assert_signed_f64(l, inf, 0.0, "log1p(+inf,+0)");
    let l = complex_log1p_f64(Complex64::new(inf, -0.0));
    assert_signed_f64(l, inf, -0.0, "log1p(+inf,-0)");
    let l = complex_log1p_f64(Complex64::new(ninf, 0.0));
    assert_eq!(l.re, inf);
    assert_eq!(l.im, core::f64::consts::PI);
    let l = complex_log1p_f64(Complex64::new(ninf, -0.0));
    assert_eq!(l.re, inf);
    assert_eq!(l.im, -core::f64::consts::PI);
    let l = complex_log1p_f64(Complex64::new(0.0, inf));
    assert_eq!(l.re, inf);
    assert_eq!(l.im, core::f64::consts::FRAC_PI_2);
    let l = complex_log1p_f64(Complex64::new(0.0, ninf));
    assert_eq!(l.re, inf);
    assert_eq!(l.im, -core::f64::consts::FRAC_PI_2);
    let l = complex_log1p_f64(Complex64::new(ninf, inf));
    assert_eq!(l.re, inf);
    assert_eq!(l.im, 3.0 * core::f64::consts::FRAC_PI_4);
    let l = complex_log1p_f64(Complex64::new(1.0, nan));
    assert!(l.re.is_nan() && l.im.is_nan());

    let e32 = complex_expm1_f32(Complex32::new(f32::INFINITY, 0.0));
    assert_signed_f32(e32, f32::INFINITY, 0.0, "f32 expm1(+inf,+0)");
    let e32 = complex_expm1_f32(Complex32::new(f32::NEG_INFINITY, 1.0));
    assert_signed_f32(e32, -1.0, 0.0, "f32 expm1(-inf,1)");
    let e32 = complex_expm1_f32(Complex32::new(1.0, f32::NAN));
    assert!(e32.re.is_nan() && e32.im.is_nan());
    let l32 = complex_log1p_f32(Complex32::new(f32::NEG_INFINITY, 0.0));
    assert_eq!(l32.re, f32::INFINITY);
    assert_eq!(l32.im, core::f32::consts::PI);
}
