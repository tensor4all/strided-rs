use super::*;

use strided_basic::Exec;

fn rand(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn smooth(n: usize, seed: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let x = i as f64 * 0.137 + seed;
            (x.sin() + 0.5 * (0.31 * x).cos()) / 1.5
        })
        .collect()
}

fn both_execs(mut f: impl FnMut(Exec<'_>, usize)) {
    f(Exec::serial(), 1);
    let pool = threadteam::Pool::builder().threads(4).build().unwrap();
    f(Exec::new(&pool, 4).unwrap(), 4);
}

fn zero_cost_pool(threads: usize) -> threadteam::Pool {
    use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};
    let zero = WidthCosts::flat(core::time::Duration::ZERO);
    let costs = DispatchCosts::for_class(HostClass::Generic)
        .with(DispatchKind::Team, zero)
        .with(DispatchKind::InPool, zero)
        .with(DispatchKind::Outside, zero);
    threadteam::Pool::builder()
        .threads(threads)
        .dispatch_costs(costs)
        .build()
        .unwrap()
}

fn assert_bits_eq<T: BitEq + Copy + core::fmt::Debug>(got: &[T], want: &[T], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.bit_eq(w), "{ctx}: elem {i}: {g:?} vs {w:?}");
    }
}

trait BitEq {
    fn bit_eq(self, other: Self) -> bool;
}

impl BitEq for f64 {
    fn bit_eq(self, other: Self) -> bool {
        (self.is_nan() && other.is_nan()) || self.to_bits() == other.to_bits()
    }
}

impl BitEq for f32 {
    fn bit_eq(self, other: Self) -> bool {
        (self.is_nan() && other.is_nan()) || self.to_bits() == other.to_bits()
    }
}

fn sigmoid64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn silu64(x: f64) -> f64 {
    x * sigmoid64(x)
}

fn silu_prime64(x: f64) -> f64 {
    let s = sigmoid64(x);
    s * (1.0 + x * (1.0 - s))
}

fn f32_bound(reference: f64) -> f64 {
    1e-5 + 1e-4 * reference.abs()
}

// ------------------------------------------------------------------- G1 tests

const G1_LENGTHS: [usize; 9] = [0, 1, 3, 63, 64, 65, 1023, 1024, 1025];

fn g1_inputs(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let u: Vec<f64> = (0..n)
        .map(|i| {
            let base = ((i * 37 + seed as usize) % 97) as f64 / 24.0 - 2.0;
            if i % 31 == 0 {
                base * 40.0
            } else {
                base
            }
        })
        .collect();
    let du = rand(n, seed ^ 0x55aa, 1.5);
    (u, du)
}

fn g1_bits_case<T: CandidateFloat + CastF64 + BitEq, F, FB>(n: usize, scale: T, f: F, fb: FB)
where
    F: Fn(&[T], &[T], T, &mut [T], &mut [T], &mut [T], Exec<'_>) -> Result<(), ActivationError>,
    FB: Fn(
        &[T],
        &[T],
        T,
        &mut [T],
        &mut [T],
        &mut [T],
        &mut [T],
        Exec<'_>,
    ) -> Result<(), ActivationError>,
{
    let (u64s, du64s) = g1_inputs(n, 11);
    let u: Vec<T> = u64s.iter().map(|&v| T::cast_f64(v)).collect();
    let du: Vec<T> = du64s.iter().map(|&v| T::cast_f64(v)).collect();
    both_execs(|mut exec, budget| {
        let mut y0 = vec![T::ZERO; n];
        let mut dy0 = vec![T::ZERO; n];
        let mut deriv = vec![T::ZERO; n];
        let mut sc0 = vec![T::ZERO; activation::scratch_len(n, budget)];
        let mut y1 = vec![T::ZERO; n];
        let mut dy1 = vec![T::ZERO; n];
        let mut sc1 = vec![T::ZERO; activation::scratch_len(n, budget)];
        fb(
            &u,
            &du,
            scale,
            &mut y0,
            &mut dy0,
            &mut deriv,
            &mut sc0,
            exec.reborrow(),
        )
        .unwrap();
        f(&u, &du, scale, &mut y1, &mut dy1, &mut sc1, exec).unwrap();
        let ctx = format!("n={n} budget={budget}");
        assert_bits_eq(&y1, &y0, &format!("y {ctx}"));
        assert_bits_eq(&dy1, &dy0, &format!("dy {ctx}"));
    });
}

trait CastF64 {
    fn cast_f64(v: f64) -> Self;
}
impl CastF64 for f32 {
    fn cast_f64(v: f64) -> Self {
        v as f32
    }
}
impl CastF64 for f64 {
    fn cast_f64(v: f64) -> Self {
        v
    }
}

fn g1_bits<T: CandidateFloat + CastF64 + BitEq, F, FB>(scale: T, f: F, fb: FB)
where
    F: Fn(&[T], &[T], T, &mut [T], &mut [T], &mut [T], Exec<'_>) -> Result<(), ActivationError>,
    FB: Fn(
        &[T],
        &[T],
        T,
        &mut [T],
        &mut [T],
        &mut [T],
        &mut [T],
        Exec<'_>,
    ) -> Result<(), ActivationError>,
{
    for n in G1_LENGTHS {
        g1_bits_case(n, scale, &f, &fb);
    }
}

#[test]
fn silu_tangent_matches_baseline_bits_f32() {
    g1_bits(1.25f32, silu_tangent_f32, silu_tangent_baseline_f32);
    g1_bits(0.0f32, silu_tangent_f32, silu_tangent_baseline_f32);
    g1_bits(-0.5f32, silu_tangent_f32, silu_tangent_baseline_f32);
}

#[test]
fn silu_tangent_matches_baseline_bits_f64() {
    g1_bits(1.25f64, silu_tangent_f64, silu_tangent_baseline_f64);
    g1_bits(0.0f64, silu_tangent_f64, silu_tangent_baseline_f64);
    g1_bits(-0.5f64, silu_tangent_f64, silu_tangent_baseline_f64);
}

#[test]
fn silu_tangent_f64_directional_finite_difference() {
    let n = 67;
    let u = smooth(n, 0.4);
    let du: Vec<f64> = (0..n)
        .map(|i| 0.3 + 0.7 * ((i as f64 * 0.21).cos()))
        .collect();
    let scale = 1.25;
    let mut y = vec![0.0; n];
    let mut dy = vec![0.0; n];
    let mut scratch = vec![0.0; activation::scratch_len(n, 1)];
    silu_tangent_f64(
        &u,
        &du,
        scale,
        &mut y,
        &mut dy,
        &mut scratch,
        Exec::serial(),
    )
    .unwrap();
    // Scalar directional loss L(u) = sum_i c_i * y_i(u), direction du; analytic derivative
    // sum_i c_i * dy_i. Use fixed weights so every element contributes.
    let c: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * ((i % 5) as f64)).collect();
    let analytic: f64 = c.iter().zip(&dy).map(|(a, b)| a * b).sum();
    let loss = |u: &[f64]| -> f64 {
        u.iter()
            .zip(&c)
            .map(|(&ui, &ci)| ci * scale * silu64(ui))
            .sum()
    };
    let steps: Vec<(f64, f64)> = [1e-4, 1e-5, 1e-6]
        .into_iter()
        .map(|h| {
            let up: Vec<f64> = u.iter().zip(&du).map(|(&v, &d)| v + h * d).collect();
            let um: Vec<f64> = u.iter().zip(&du).map(|(&v, &d)| v - h * d).collect();
            let fd = (loss(&up) - loss(&um)) / (2.0 * h);
            (h, (fd - analytic).abs())
        })
        .collect();
    let tol = 1e-7 * (1.0 + analytic.abs());
    let passed: Vec<bool> = steps.iter().map(|&(_, err)| err <= tol).collect();
    assert!(
        passed.windows(2).any(|w| w[0] && w[1]),
        "steps={steps:?} analytic={analytic} tol={tol}"
    );
}

#[test]
fn silu_tangent_f32_matches_f64_fixture_bounds() {
    let n = 257;
    let u64 = smooth(n, 0.7);
    let du64 = smooth(n, 2.1);
    let scale64 = 1.25;
    let u: Vec<f32> = u64.iter().map(|&v| v as f32).collect();
    let du: Vec<f32> = du64.iter().map(|&v| v as f32).collect();
    let scale = scale64 as f32;
    let mut y = vec![0.0f32; n];
    let mut dy = vec![0.0f32; n];
    let mut scratch = vec![0.0f32; activation::scratch_len(n, 1)];
    silu_tangent_f32(
        &u,
        &du,
        scale,
        &mut y,
        &mut dy,
        &mut scratch,
        Exec::serial(),
    )
    .unwrap();
    for i in 0..n {
        let uf = f64::from(u[i]);
        let duf = f64::from(du[i]);
        let want_y = f64::from(scale) * silu64(uf);
        let want_dy = f64::from(scale) * silu_prime64(uf) * duf;
        assert!(
            (f64::from(y[i]) - want_y).abs() <= f32_bound(want_y),
            "y[{i}]: {} vs {want_y}",
            y[i]
        );
        assert!(
            (f64::from(dy[i]) - want_dy).abs() <= f32_bound(want_dy),
            "dy[{i}]: {} vs {want_dy}",
            dy[i]
        );
    }
}

#[test]
fn silu_tangent_special_values_and_signed_zero() {
    let u = [
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        0.0,
        -0.0,
        1.0,
        -1.0,
        1000.0,
        -1000.0,
        -720.0,
        -740.0,
    ];
    let du = [
        0.0,
        -0.0,
        1.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    for &scale in &[0.0, 1.0, 1.25, -0.5, f64::INFINITY, f64::NAN] {
        let n = u.len();
        let mut y0 = vec![0.0; n];
        let mut dy0 = vec![0.0; n];
        let mut d = vec![0.0; n];
        let mut sc0 = vec![0.0; activation::scratch_len(n, 1)];
        silu_tangent_baseline_f64(
            &u,
            &du,
            scale,
            &mut y0,
            &mut dy0,
            &mut d,
            &mut sc0,
            Exec::serial(),
        )
        .unwrap();
        let mut y1 = vec![0.0; n];
        let mut dy1 = vec![0.0; n];
        let mut sc1 = vec![0.0; activation::scratch_len(n, 1)];
        silu_tangent_f64(&u, &du, scale, &mut y1, &mut dy1, &mut sc1, Exec::serial()).unwrap();
        assert_bits_eq(&y1, &y0, &format!("y scale={scale}"));
        assert_bits_eq(&dy1, &dy0, &format!("dy scale={scale}"));
    }
    // Explicit zero-times-infinite checks: a zero tangent never turns an infinite/NaN
    // derivative into a finite zero.
    let mut y = [0.0; 3];
    let mut dy = [0.0; 3];
    let mut scratch = vec![0.0; activation::scratch_len(3, 1)];
    silu_tangent_f64(
        &[f64::INFINITY, f64::NEG_INFINITY, 0.0],
        &[0.0, 0.0, -0.0],
        1.25,
        &mut y,
        &mut dy,
        &mut scratch,
        Exec::serial(),
    )
    .unwrap();
    assert!(y[0].is_infinite() && y[0] > 0.0);
    assert!(dy[0].is_nan(), "0 * inf derivative must stay NaN");
    assert!(y[1].is_nan() && dy[1].is_nan());
    assert_eq!(y[2].to_bits(), 0.0f64.to_bits());
    assert_eq!(dy[2].to_bits(), (-0.0f64).to_bits());
}

#[test]
fn silu_tangent_special_values_and_tails_f32() {
    let u = [
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        0.0,
        -0.0,
        1.0,
        -1.0,
        1000.0,
        -1000.0,
        -88.0,
        -103.0,
    ];
    let du = [
        0.0f32,
        -0.0,
        1.0,
        -2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    for &scale in &[0.0f32, 1.0, 1.25, -0.5, f32::INFINITY, f32::NAN] {
        let n = u.len();
        let mut y0 = vec![0.0; n];
        let mut dy0 = vec![0.0; n];
        let mut d = vec![0.0; n];
        let mut sc0 = vec![0.0; activation::scratch_len(n, 1)];
        silu_tangent_baseline_f32(
            &u,
            &du,
            scale,
            &mut y0,
            &mut dy0,
            &mut d,
            &mut sc0,
            Exec::serial(),
        )
        .unwrap();
        let mut y1 = vec![0.0; n];
        let mut dy1 = vec![0.0; n];
        let mut sc1 = vec![0.0; activation::scratch_len(n, 1)];
        silu_tangent_f32(&u, &du, scale, &mut y1, &mut dy1, &mut sc1, Exec::serial()).unwrap();
        assert_bits_eq(&y1, &y0, &format!("f32 y scale={scale}"));
        assert_bits_eq(&dy1, &dy0, &format!("f32 dy scale={scale}"));
    }
}

#[test]
fn silu_tangent_validation_scratch_and_value_only() {
    let u = [1.0f64, -2.0, 0.5, 3.0];
    let du = [0.5f64, 0.0, -1.0, 2.0];
    let mut y = [9.0f64; 4];
    let mut dy = [9.0f64; 4];
    let mut scratch = vec![0.0; activation::scratch_len(4, 1)];
    let e = Exec::serial;
    assert!(matches!(
        silu_tangent_f64(&u, &du, 1.0, &mut y[..3], &mut dy, &mut scratch, e()),
        Err(ActivationError::LengthMismatch { name: "y", .. })
    ));
    assert!(matches!(
        silu_tangent_f64(&u, &du, 1.0, &mut y, &mut dy[..3], &mut scratch, e()),
        Err(ActivationError::LengthMismatch { name: "dy", .. })
    ));
    assert!(matches!(
        silu_tangent_f64(&u, &du[..3], 1.0, &mut y, &mut dy, &mut scratch, e()),
        Err(ActivationError::LengthMismatch { name: "du", .. })
    ));
    assert_eq!(y, [9.0; 4]);
    assert_eq!(dy, [9.0; 4]);
    assert_eq!(
        silu_tangent_f64(&u, &du, 1.0, &mut y, &mut dy, &mut [], e()),
        Err(ActivationError::ScratchTooSmall { need: 4, got: 0 })
    );
    assert_eq!(y, [9.0; 4]);
    assert_eq!(dy, [9.0; 4]);
    assert_eq!(
        silu_tangent_f64(&[], &[], 1.0, &mut [], &mut [], &mut [], e()),
        Ok(())
    );
    // Value-only route: no tangent work, scratch untouched, same y bits.
    let mut y0 = [0.0f64; 4];
    let mut scratch0 = vec![7.0f64; activation::scratch_len(4, 1)];
    activation::silu_forward_f64(&u, &mut y0, None, &mut scratch0, e()).unwrap();
    assert_eq!(scratch0, vec![7.0; activation::scratch_len(4, 1)]);
    let mut y1 = [0.0f64; 4];
    let mut dy1 = [0.0f64; 4];
    let mut scratch1 = vec![0.0f64; activation::scratch_len(4, 1)];
    silu_tangent_f64(&u, &du, 1.0, &mut y1, &mut dy1, &mut scratch1, e()).unwrap();
    assert_bits_eq(&y1, &y0, "value-only y");
}

#[test]
fn silu_tangent_thread_count_does_not_change_bits() {
    let n = 3001;
    let (u64, du64) = g1_inputs(n, 23);
    let u: Vec<f64> = u64;
    let du: Vec<f64> = du64;
    let run = |exec: Exec<'_>, budget: usize| {
        let mut y = vec![0.0; n];
        let mut dy = vec![0.0; n];
        let mut sc = vec![0.0; activation::scratch_len(n, budget)];
        silu_tangent_f64(&u, &du, 1.25, &mut y, &mut dy, &mut sc, exec).unwrap();
        (y, dy)
    };
    let base = run(Exec::serial(), 1);
    let pool = zero_cost_pool(4);
    let e = Exec::new(&pool, 4).unwrap();
    let root = e.ledger_root().unwrap();
    let four = run(e, 4);
    assert!(threadteam::ledger::installs(root) > 0);
    assert_bits_eq(&four.0, &base.0, "y threads");
    assert_bits_eq(&four.1, &base.1, "dy threads");
}

// ------------------------------------------------------------------- G2 tests

const G2_WIDTHS: [usize; 17] = [
    1, 3, 10, 11, 64, 65, 128, 129, 512, 513, 1023, 1024, 1025, 1280, 1281, 2048, 2049,
];

fn g2_case<T: CandidateFloat + CastF64 + BitEq, F, FB>(width: usize, rows: usize, f: F, fb: FB)
where
    F: Fn(usize, &[T], &[T], &[T], &mut [T], &mut [T], Exec<'_>) -> Result<(), NormError>,
    FB: Fn(usize, &[T], &[T], &[T], &mut [T], &mut [T], Exec<'_>) -> Result<(), NormError>,
{
    let n = rows * width;
    let z64 = rand(n, 31 + width as u64, 2.0);
    let bz64 = rand(n, 37 + width as u64, 1.5);
    let inv64: Vec<f64> = (0..rows)
        .map(|r| {
            if r % 3 == 0 {
                0.5
            } else {
                1.0 + r as f64 * 0.25
            }
        })
        .collect();
    let z: Vec<T> = z64.iter().map(|&v| T::cast_f64(v)).collect();
    let bz: Vec<T> = bz64.iter().map(|&v| T::cast_f64(v)).collect();
    let inv: Vec<T> = inv64.iter().map(|&v| T::cast_f64(v)).collect();
    both_execs(|mut exec, budget| {
        let mut bm0 = vec![T::ZERO; n];
        let mut rho0 = vec![T::ZERO; rows];
        let mut bm1 = vec![T::ZERO; n];
        let mut rho1 = vec![T::ZERO; rows];
        fb(width, &z, &bz, &inv, &mut bm0, &mut rho0, exec.reborrow()).unwrap();
        f(width, &z, &bz, &inv, &mut bm1, &mut rho1, exec).unwrap();
        let ctx = format!("w={width} rows={rows} budget={budget}");
        assert_bits_eq(&bm1, &bm0, &format!("bar_m {ctx}"));
        assert_bits_eq(&rho1, &rho0, &format!("bar_rho {ctx}"));
    });
}

#[test]
fn row_scale_reduce_matches_baseline_bits_f32() {
    for width in G2_WIDTHS {
        for rows in [0usize, 1, 2, 3, 5] {
            g2_case::<f32, _, _>(
                width,
                rows,
                row_scale_reduce_f32,
                row_scale_reduce_baseline_f32,
            );
        }
    }
}

#[test]
fn row_scale_reduce_matches_baseline_bits_f64() {
    for width in G2_WIDTHS {
        for rows in [0usize, 1, 2, 3, 5] {
            g2_case::<f64, _, _>(
                width,
                rows,
                row_scale_reduce_f64,
                row_scale_reduce_baseline_f64,
            );
        }
    }
}

fn g2_fixture(rows: usize, width: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut m = vec![0.0; rows * width];
    let mut rho = vec![0.0; rows];
    for r in 0..rows {
        let raw: Vec<f64> = (0..width)
            .map(|c| ((c as f64 * 0.17 + r as f64 * 0.31).sin()) + 0.4 * ((c as f64 * 0.09).cos()))
            .collect();
        let mean = raw.iter().sum::<f64>() / width as f64;
        let centered: Vec<f64> = raw.iter().map(|v| v - mean).collect();
        let rms = (centered.iter().map(|v| v * v).sum::<f64>() / width as f64).sqrt();
        for c in 0..width {
            m[r * width + c] = centered[c] / rms;
        }
        rho[r] = 0.75 + 0.5 * (r as f64 * 0.4).sin();
    }
    let inv: Vec<f64> = rho.iter().map(|&v| 1.0 / (1.0 + v)).collect();
    let z: Vec<f64> = m
        .iter()
        .enumerate()
        .map(|(i, &v)| v * inv[i / width])
        .collect();
    let bar_z: Vec<f64> = (0..rows * width)
        .map(|i| ((i as f64 * 0.23).cos()) * 0.8)
        .collect();
    (m, rho, z, bar_z)
}

#[test]
fn row_scale_reduce_f64_directional_finite_difference() {
    let (rows, width) = (3, 37);
    let (m, rho, z, bar_z) = g2_fixture(rows, width);
    let inv: Vec<f64> = rho.iter().map(|&v| 1.0 / (1.0 + v)).collect();
    let mut bar_m = vec![0.0; rows * width];
    let mut bar_rho = vec![0.0; rows];
    row_scale_reduce_f64(
        width,
        &z,
        &bar_z,
        &inv,
        &mut bar_m,
        &mut bar_rho,
        Exec::serial(),
    )
    .unwrap();
    let dm: Vec<f64> = (0..rows * width)
        .map(|i| 0.2 + 0.5 * ((i as f64 * 0.19).sin()))
        .collect();
    let drho: Vec<f64> = (0..rows)
        .map(|r| 0.15 + 0.1 * (r as f64 * 0.5).cos())
        .collect();
    // Scalar directional loss L(m, rho) = dot(bar_z, m / (1 + rho)) with row-wise rho.
    let analytic: f64 = bar_m.iter().zip(&dm).map(|(a, b)| a * b).sum::<f64>()
        + bar_rho.iter().zip(&drho).map(|(a, b)| a * b).sum::<f64>();
    let loss = |m: &[f64], rho: &[f64]| -> f64 {
        let mut sum = 0.0;
        for (r, &rho_r) in rho.iter().enumerate().take(rows) {
            let inv = 1.0 / (1.0 + rho_r);
            for c in 0..width {
                let i = r * width + c;
                sum += bar_z[i] * (m[i] * inv);
            }
        }
        sum
    };
    let steps: Vec<(f64, f64)> = [1e-4, 1e-5, 1e-6]
        .into_iter()
        .map(|h| {
            let mp: Vec<f64> = m.iter().zip(&dm).map(|(&v, &d)| v + h * d).collect();
            let mm: Vec<f64> = m.iter().zip(&dm).map(|(&v, &d)| v - h * d).collect();
            let rp: Vec<f64> = rho.iter().zip(&drho).map(|(&v, &d)| v + h * d).collect();
            let rm: Vec<f64> = rho.iter().zip(&drho).map(|(&v, &d)| v - h * d).collect();
            let fd = (loss(&mp, &rp) - loss(&mm, &rm)) / (2.0 * h);
            (h, (fd - analytic).abs())
        })
        .collect();
    let tol = 1e-7 * (1.0 + analytic.abs());
    let passed: Vec<bool> = steps.iter().map(|&(_, err)| err <= tol).collect();
    assert!(
        passed.windows(2).any(|w| w[0] && w[1]),
        "steps={steps:?} analytic={analytic} tol={tol}"
    );
}

#[test]
fn row_scale_reduce_f32_matches_f64_fixture_bounds() {
    for width in [
        10usize, 11, 64, 65, 128, 129, 512, 513, 1280, 1281, 2048, 2049,
    ] {
        for rows in [1usize, 3] {
            let n = rows * width;
            let z64 = rand(n, 41 + width as u64, 2.0);
            let bz64 = rand(n, 43 + width as u64, 1.5);
            let inv64: Vec<f64> = (0..rows).map(|r| 0.5 + 0.75 * r as f64).collect();
            let z: Vec<f32> = z64.iter().map(|&v| v as f32).collect();
            let bz: Vec<f32> = bz64.iter().map(|&v| v as f32).collect();
            let inv: Vec<f32> = inv64.iter().map(|&v| v as f32).collect();
            let mut bm = vec![0.0f32; n];
            let mut rho = vec![0.0f32; rows];
            row_scale_reduce_f32(width, &z, &bz, &inv, &mut bm, &mut rho, Exec::serial()).unwrap();
            for r in 0..rows {
                let invf = f64::from(inv[r]);
                let mut dot = 0.0f64;
                for c in 0..width {
                    let i = r * width + c;
                    let zf = f64::from(z[i]);
                    let bzf = f64::from(bz[i]);
                    let want_m = bzf * invf;
                    assert!(
                        (f64::from(bm[i]) - want_m).abs() <= f32_bound(want_m),
                        "bar_m w={width} r={r} c={c}: {} vs {want_m}",
                        bm[i]
                    );
                    dot += want_m * zf;
                }
                let want_rho = -dot;
                assert!(
                    (f64::from(rho[r]) - want_rho).abs() <= f32_bound(want_rho),
                    "bar_rho w={width} r={r}: {} vs {want_rho}",
                    rho[r]
                );
            }
        }
    }
}

#[test]
fn row_scale_reduce_validation_nonfinite_and_threads() {
    let width = 4;
    let z = [1.0f64, 2.0, 3.0, 4.0, -1.0, 0.5, 1.5, -2.0];
    let bz = [0.5f64, -1.0, 2.0, 0.25, 1.0, 1.0, -1.0, 0.5];
    let inv = [0.5f64, 2.0];
    let mut bm = [9.0f64; 8];
    let mut rho = [9.0f64; 2];
    let e = Exec::serial;
    assert_eq!(
        row_scale_reduce_f64(0, &z, &bz, &inv, &mut bm, &mut rho, e()),
        Err(NormError::EmptyWidth)
    );
    assert!(matches!(
        row_scale_reduce_f64(3, &z, &bz, &inv, &mut bm, &mut rho, e()),
        Err(NormError::UnevenRows { len: 8, width: 3 })
    ));
    assert!(matches!(
        row_scale_reduce_f64(width, &z, &bz[..7], &inv, &mut bm, &mut rho, e()),
        Err(NormError::LengthMismatch { name: "bar_z", .. })
    ));
    assert!(matches!(
        row_scale_reduce_f64(width, &z, &bz, &inv, &mut bm[..7], &mut rho, e()),
        Err(NormError::LengthMismatch { name: "bar_m", .. })
    ));
    assert!(matches!(
        row_scale_reduce_f64(width, &z, &bz, &inv[..1], &mut bm, &mut rho, e()),
        Err(NormError::LengthMismatch { name: "inv", .. })
    ));
    assert!(matches!(
        row_scale_reduce_f64(width, &z, &bz, &inv, &mut bm, &mut rho[..1], e()),
        Err(NormError::LengthMismatch {
            name: "bar_rho",
            ..
        })
    ));
    assert_eq!(bm, [9.0; 8]);
    assert_eq!(rho, [9.0; 2]);
    assert_eq!(
        row_scale_reduce_f64(width, &[], &[], &[], &mut [], &mut [], e()),
        Ok(())
    );
    // Nonfinite values propagate exactly as in the composition; no caller policy is added.
    let z = [1.0, f64::INFINITY, 0.0, f64::NAN];
    let bz = [0.0, 1.0, f64::INFINITY, 1.0];
    let inv = [f64::INFINITY];
    let mut bm0 = [0.0; 4];
    let mut rho0 = [0.0; 1];
    let mut bm1 = [0.0; 4];
    let mut rho1 = [0.0; 1];
    row_scale_reduce_baseline_f64(width, &z, &bz, &inv, &mut bm0, &mut rho0, e()).unwrap();
    row_scale_reduce_f64(width, &z, &bz, &inv, &mut bm1, &mut rho1, e()).unwrap();
    assert_bits_eq(&bm1, &bm0, "nonfinite bar_m");
    assert_bits_eq(&rho1, &rho0, "nonfinite bar_rho");
    // Thread-count invariance over rows and widths, with a zero-cost pool so rows fan out.
    let pool = zero_cost_pool(4);
    for width in [3usize, 10, 65, 512] {
        for rows in [1usize, 2, 5, 17] {
            let n = rows * width;
            let z64 = rand(n, 51 + width as u64 + rows as u64, 1.5);
            let bz64 = rand(n, 53 + width as u64 + rows as u64, 1.5);
            let inv64: Vec<f64> = (0..rows).map(|r| 0.5 + r as f64 * 0.125).collect();
            let z: Vec<f64> = z64;
            let bz: Vec<f64> = bz64;
            let inv: Vec<f64> = inv64;
            let run = |exec: Exec<'_>| {
                let mut bm = vec![0.0; n];
                let mut rho = vec![0.0; rows];
                row_scale_reduce_f64(width, &z, &bz, &inv, &mut bm, &mut rho, exec).unwrap();
                (bm, rho)
            };
            let base = run(Exec::serial());
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let four = run(exec);
            if rows > 1 && n >= 1024 {
                assert!(
                    threadteam::ledger::installs(root) > 0,
                    "rows={rows} width={width} should fan out"
                );
            }
            assert_bits_eq(&four.0, &base.0, &format!("bar_m w={width} r={rows}"));
            assert_bits_eq(&four.1, &base.1, &format!("bar_rho w={width} r={rows}"));
        }
    }
}
