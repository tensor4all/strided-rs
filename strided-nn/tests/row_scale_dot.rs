//! strided-rs#669 G2: reverse of a row divided by an external `1 + rho`. The compositions of
//! existing calls and the private benchmark candidate agree with an independent `f64` loop, with
//! directional finite differences, and with each other bit for bit.

use strided_basic::Exec;
use strided_nn::NormError;

#[path = "../benches/support/row_scale_dot.rs"]
mod row_scale_dot;
use row_scale_dot::{compose, compose_by_row, fused};

const WIDTHS: [usize; 8] = [1, 3, 63, 64, 65, 1023, 1024, 1025];
const ROWS: [usize; 5] = [0, 1, 3, 7, 130];

macro_rules! dtype_tests {
    ($m:ident, $t:ident, $abs:expr, $rel:expr) => {
        mod $m {
            use super::*;
            type T = $t;
            type Route = fn(
                usize,
                &[T],
                &[T],
                &[T],
                &mut [T],
                &mut [T],
                Exec<'_>,
            ) -> Result<(), NormError>;
            const ROUTES: [(&str, Route); 4] = [
                ("compose", compose::<T>),
                ("compose_by_row", compose_by_row::<T>),
                ("fused", fused::<T, false>),
                ("fused_dispatch", fused::<T, true>),
            ];

            fn run(
                route: Route,
                width: usize,
                z: &[T],
                bar_z: &[T],
                inv: &[T],
                exec: Exec<'_>,
            ) -> (Vec<T>, Vec<T>) {
                let (mut bar_m, mut bar_rho) = (vec![7.0; z.len()], vec![7.0; inv.len()]);
                route(width, z, bar_z, inv, &mut bar_m, &mut bar_rho, exec).unwrap();
                (bar_m, bar_rho)
            }

            /// Bits, with every `NaN` equal: a payload is not part of any contract here.
            fn bits(v: &[T]) -> Vec<Option<u64>> {
                v.iter()
                    .map(|x| (!x.is_nan()).then(|| x.to_bits().into()))
                    .collect()
            }

            #[test]
            fn routes_match_an_independent_loop_at_both_budgets() {
                let pool = threadteam::Pool::builder().threads(4).build().unwrap();
                for width in WIDTHS {
                    for rows in ROWS {
                        let n = width * rows;
                        let z: Vec<T> = (0..n)
                            .map(|i| ((i * 37 % 201) as f64 / 100.0 - 1.0) as T)
                            .collect();
                        let bar_z: Vec<T> = (0..n)
                            .map(|i| (((i * 29 % 103) as f64 / 51.0 - 1.0) / width as f64) as T)
                            .collect();
                        // Unit (rho = 0), zero and generic row factors.
                        let inv: Vec<T> = (0..rows)
                            .map(|r| [1.0, 0.0, 0.5, 0.3][r % 4] as T)
                            .collect();
                        let want = run(compose, width, &z, &bar_z, &inv, Exec::serial());
                        for r in 0..rows {
                            let mut rho = 0.0f64;
                            for i in r * width..(r + 1) * width {
                                let m = bar_z[i] as f64 * inv[r] as f64;
                                rho -= m * z[i] as f64;
                                let err = (want.0[i] as f64 - m).abs();
                                assert!(err <= $abs + $rel * m.abs(), "w={width} i={i}");
                            }
                            let err = (want.1[r] as f64 - rho).abs();
                            assert!(err <= $abs + $rel * rho.abs(), "w={width} r={r}: {err}");
                        }
                        for (name, route) in ROUTES {
                            let parallel = Exec::new(&pool, 4).unwrap();
                            for exec in [Exec::serial(), parallel] {
                                let got = run(route, width, &z, &bar_z, &inv, exec);
                                assert_eq!(bits(&got.0), bits(&want.0), "{name} {width}x{rows}");
                                assert_eq!(bits(&got.1), bits(&want.1), "{name} {width}x{rows}");
                            }
                        }
                    }
                }
            }

            #[test]
            fn nonfinite_rows_stay_in_their_row() {
                let (inf, nan) = (T::INFINITY, T::NAN);
                let width = 65;
                let mut z = vec![1.0 as T; 4 * width];
                let mut bar_z = z.clone();
                bar_z[0] = inf; // inv = 0: NaN, never a finite zero
                bar_z[width] = inf; // inv = 0.5: inf
                z[2 * width + 64] = nan; // reaches the scalar only
                let inv = [0.0, 0.5, 0.5, 0.5];
                for (name, route) in ROUTES {
                    let (m, rho) = run(route, width, &z, &bar_z, &inv, Exec::serial());
                    assert!(m[0].is_nan() && rho[0].is_nan(), "{name}");
                    assert_eq!((m[width], rho[1]), (inf, -inf), "{name}");
                    assert!(m[2 * width..].iter().all(|&v| v == 0.5), "{name}");
                    assert!(rho[2].is_nan(), "{name}");
                    assert_eq!(rho[3], -32.5, "{name}");
                }
            }

            #[test]
            fn errors_come_before_any_write_and_inputs_may_alias() {
                let z = [1.0 as T; 6];
                for (name, route) in ROUTES {
                    let call = |width: usize, z_len: usize, lens: [usize; 4]| {
                        let (mut m, mut rho) = (vec![7.0 as T; lens[2]], vec![7.0 as T; lens[3]]);
                        // `z` and `bar_z` are shared borrows of the same storage.
                        let r = route(
                            width,
                            &z[..z_len],
                            &z[..lens[0]],
                            &z[..lens[1]],
                            &mut m,
                            &mut rho,
                            Exec::serial(),
                        );
                        let clean = m.iter().chain(&rho).all(|&v| v == 7.0);
                        assert!(r.is_ok() || clean, "{name}: wrote before the error");
                        r
                    };
                    let mismatch = |name, expected, got| {
                        Err(NormError::LengthMismatch {
                            name,
                            expected,
                            got,
                        })
                    };
                    assert_eq!(call(0, 6, [6, 2, 6, 2]), Err(NormError::EmptyWidth));
                    assert_eq!(
                        call(4, 6, [6, 2, 6, 2]),
                        Err(NormError::UnevenRows { len: 6, width: 4 })
                    );
                    assert_eq!(call(3, 6, [5, 2, 6, 2]), mismatch("bar_z", 6, 5));
                    assert_eq!(call(3, 6, [6, 1, 6, 2]), mismatch("inv", 2, 1));
                    assert_eq!(call(3, 6, [6, 2, 5, 2]), mismatch("bar_m", 6, 5));
                    assert_eq!(call(3, 6, [6, 2, 6, 3]), mismatch("bar_rho", 2, 3));
                    assert_eq!(call(3, 6, [6, 2, 6, 2]), Ok(()));
                    assert_eq!(call(3, 0, [0, 0, 0, 0]), Ok(()));
                }
            }
        }
    };
}

// The fixture bounds of tensor4all/strided-rs-benchmark-suite#90, A2.
dtype_tests!(f32_routes, f32, 1e-5, 1e-4);
dtype_tests!(f64_routes, f64, 1e-11, 1e-10);

/// `L(m, rho) = sum w * m / (1 + rho)`, perturbing the rows and the densities together.
#[test]
fn directional_finite_difference_over_row_and_density() {
    let (width, rows) = (65, 3);
    let n = width * rows;
    let wave = |n: usize, f: f64| -> Vec<f64> { (0..n).map(|i| (i as f64 * f).sin()).collect() };
    let (m, dm) = (wave(n, 0.7), wave(n, 1.3));
    let bar_z: Vec<f64> = wave(n, 0.4).iter().map(|w| w / n as f64).collect();
    let (rho, drho) = ([0.0, 0.8, 2.5], [0.6, -0.4, 1.1]);
    let loss = |h: f64| -> f64 {
        (0..n)
            .map(|i| {
                let r = i / width;
                bar_z[i] * (m[i] + h * dm[i]) / (1.0 + rho[r] + h * drho[r])
            })
            .sum()
    };
    let inv = rho.map(|r| 1.0 / (1.0 + r));
    let z: Vec<f64> = (0..n).map(|i| m[i] * inv[i / width]).collect();
    for route in [compose::<f64>, compose_by_row, fused::<_, false>, fused::<_, true>] {
        let (mut bar_m, mut bar_rho) = (vec![0.0; n], [0.0; 3]);
        route(width, &z, &bar_z, &inv, &mut bar_m, &mut bar_rho, Exec::serial()).unwrap();
        let rows_part: f64 = bar_m.iter().zip(&dm).map(|(g, d)| g * d).sum();
        let density_part: f64 = bar_rho.iter().zip(&drho).map(|(g, d)| g * d).sum();
        assert!(rows_part.abs() > 1e-4 && density_part.abs() > 1e-4);
        let analytic = rows_part + density_part;
        let ok = [1e-4, 1e-5, 1e-6].map(|h| {
            let fd = (loss(h) - loss(-h)) / (2.0 * h);
            (fd - analytic).abs() <= 1e-7 * (1.0 + analytic.abs())
        });
        assert!(ok.windows(2).any(|p| p[0] && p[1]), "{ok:?}");
    }
}
