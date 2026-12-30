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

fn assert_within_ulps_f32(got: f32, want: f32, max_ulps: u32, label: &str) {
    let distance = got.to_bits().abs_diff(want.to_bits());
    assert!(
        distance <= max_ulps,
        "{label}: got {got:?} ({:#010x}), want {want:?} ({:#010x}), {distance} ulps apart",
        got.to_bits(),
        want.to_bits(),
    );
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
        assert_close_f64(complex_expm1_f64(z), want, 1.0e-15, 0.0, label);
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
        (
            Complex64::new(-0.2, 0.6),
            Complex64::new(-2.2204460492503132e-17, 0.6435011087932844),
            "unit circle near 1",
        ),
        (
            Complex64::new(-0.4, 0.8),
            Complex64::new(2.2204460492503132e-17, 0.9272952180016123),
            "unit circle near 1 positive re",
        ),
        (
            Complex64::new(-0.1, 0.4358898943540674),
            Complex64::new(8.629967468067369e-18, 0.4510268117962625),
            "unit circle near 1 third",
        ),
        (
            Complex64::new(-0.15520454166719758, -0.5350893697133862),
            Complex64::new(-7.085091446087237e-16, -0.5646135321722237),
            "unit circle near 1 negative im",
        ),
    ];
    for (z, want, label) in cases {
        assert_close_f64(complex_log1p_f64(z), want, 1.0e-15, 0.0, label);
    }

    let scale = 2.0_f64.powi(500);
    let huge = complex_log1p_f64(Complex64::new(scale, scale));
    let want = Complex64::new(
        500.5 * core::f64::consts::LN_2,
        core::f64::consts::FRAC_PI_4,
    );
    assert_close_f64(huge, want, 1.0e-15, 0.0, "huge");

    let near_max = complex_log1p_f64(Complex64::new(1.7e308, 1.7e308));
    let want = Complex64::new(710.0734104835083, core::f64::consts::FRAC_PI_4);
    assert_close_f64(near_max, want, 1.0e-15, 0.0, "near max");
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
        assert_close_f32(complex_expm1_f32(z), want, 5.0e-7, 0.0, label);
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
        (
            Complex32::new(-0.2, 0.6),
            Complex32::new(1.192_092_9e-8, 0.643_501_1),
            "unit circle near 1",
        ),
        (
            Complex32::new(-0.7358301, -0.9644762),
            Complex32::new(5.754_267e-8, -1.303_453_2),
            "unit circle near 1 negative im",
        ),
        (
            Complex32::new(3.0e38, 3.0e38),
            Complex32::new(88.943_42, core::f32::consts::FRAC_PI_4),
            "near max",
        ),
    ];
    for (z, want, label) in cases {
        assert_close_f32(complex_log1p_f32(z), want, 5.0e-7, 0.0, label);
    }
}

#[test]
fn expm1_large_arguments_do_not_overflow_early() {
    let got = complex_expm1_f64(Complex64::new(710.0, 1.0e-5));
    assert_eq!(got.re, f64::INFINITY);
    assert_close_f64(
        Complex64::new(0.0, got.im),
        Complex64::new(0.0, 2.233994766124478e303),
        1.0e-15,
        0.0,
        "f64 expm1 (710, 1e-5) imag",
    );

    let got = complex_expm1_f64(Complex64::new(710.0, core::f64::consts::FRAC_PI_2));
    assert_eq!(got.im, f64::INFINITY);
    assert_close_f64(
        Complex64::new(got.re, 0.0),
        Complex64::new(1.3679272698459396e292, 0.0),
        1.0e-15,
        0.0,
        "f64 expm1 (710, pi/2) real",
    );

    let got = complex_expm1_f32(Complex32::new(89.0, 1.0e-3));
    assert_eq!(got.re, f32::INFINITY);
    assert_close_f32(
        Complex32::new(0.0, got.im),
        Complex32::new(0.0, 4.489_612_4e35),
        5.0e-7,
        0.0,
        "f32 expm1 (89, 1e-3) imag",
    );

    let got = complex_expm1_f32(Complex32::new(88.72284, 1.0e-3));
    assert_close_f32(
        got,
        Complex32::new(3.402_822_9e38, 3.402_824_2e35),
        5.0e-7,
        0.0,
        "f32 expm1 near overflow limit",
    );
}

#[test]
fn signed_zeros_are_preserved() {
    // `log1p(-0 + 0i)` returns `+0` for the real part: `1 + (-0)` is `+1` and
    // the `ln_1p` middle branch of a `+0` difference returns `+0`, while the
    // imaginary part keeps the input sign of zero. `expm1(-0)` keeps `-0`
    // through `exp_m1(-0)`.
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
    // The imaginary part is the limit atan2(y, 1 + x) = atan2(+0, -inf).
    // glibc returns the correctly rounded π (0x40490fdb); Apple arm64 libm
    // returns 0x40490fda, one ulp below, so allow one ulp of platform libm.
    assert_within_ulps_f32(l32.im, core::f32::consts::PI, 1, "f32 log1p(-inf,+0) imag");
}
