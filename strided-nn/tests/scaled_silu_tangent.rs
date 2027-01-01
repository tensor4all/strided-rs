//! strided-rs#669 G1: scaled SiLU with an incoming tangent. The compositions of existing calls
//! and the private benchmark candidate agree with an independent `f64` loop, with directional
//! finite differences, and with each other bit for bit.

use strided_basic::Exec;
use strided_nn::activation::scratch_len;
use strided_nn::ActivationError;

#[path = "../benches/support/scaled_silu.rs"]
mod scaled_silu;
use scaled_silu::{compose, compose_chunked, fused, value_only};

/// The issue's lengths, plus one long enough to fan out at a budget of four.
const LENGTHS: [usize; 10] = [0, 1, 3, 63, 64, 65, 1023, 1024, 1025, 70_001];

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// `silu'` by the quotient rule, not the form the kernels evaluate.
fn silu_slope(x: f64) -> f64 {
    let e = (-x).exp();
    1.0 / (1.0 + e) + x * e / ((1.0 + e) * (1.0 + e))
}

macro_rules! dtype_tests {
    ($m:ident, $t:ident, $abs:expr, $rel:expr) => {
        mod $m {
            use super::*;
            type T = $t;
            type Route = fn(
                T,
                &[T],
                &[T],
                &mut [T],
                &mut [T],
                &mut [T],
                Exec<'_>,
            ) -> Result<(), ActivationError>;
            const ROUTES: [(&str, Route); 4] = [
                ("compose", compose::<T>),
                ("compose_chunked", compose_chunked::<T>),
                ("fused", fused::<T, false>),
                ("fused_dispatch", fused::<T, true>),
            ];

            fn inputs(n: usize) -> (Vec<T>, Vec<T>) {
                // Saturates on both sides; the tangent has zeros and both signs.
                let u = (0..n).map(|i| ((i * 37 % 241) as f64 / 4.0 - 30.0) as T);
                let du = (0..n).map(|i| ((i * 29 % 17) as f64 / 8.0 - 1.0) as T);
                (u.collect(), du.collect())
            }

            fn run(
                route: Route,
                scale: T,
                u: &[T],
                du: &[T],
                budget: usize,
                exec: Exec<'_>,
            ) -> (Vec<T>, Vec<T>) {
                let (mut y, mut dy) = (vec![7.0; u.len()], vec![7.0; u.len()]);
                let mut scratch = vec![0.0; scratch_len(u.len(), budget)];
                route(scale, u, du, &mut y, &mut dy, &mut scratch, exec).unwrap();
                (y, dy)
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
                for n in LENGTHS {
                    let (u, du) = inputs(n);
                    for scale in [0.0 as T, 1.0, 1.25, -0.75] {
                        let (y, dy) = run(compose, scale, &u, &du, 1, Exec::serial());
                        for i in 0..n {
                            let (x, t, c) = (u[i] as f64, du[i] as f64, scale as f64);
                            for (got, want) in
                                [(y[i], c * silu(x)), (dy[i], c * silu_slope(x) * t)]
                            {
                                let err = (got as f64 - want).abs();
                                assert!(
                                    err <= $abs + $rel * want.abs(),
                                    "n={n} i={i} scale={scale}: {got} vs {want}"
                                );
                            }
                        }
                        for (name, route) in ROUTES {
                            for budget in [1, 4] {
                                let exec = if budget == 1 {
                                    Exec::serial()
                                } else {
                                    Exec::new(&pool, budget).unwrap()
                                };
                                let got = run(route, scale, &u, &du, budget, exec);
                                assert_eq!(bits(&got.0), bits(&y), "{name} n={n} b={budget}");
                                assert_eq!(bits(&got.1), bits(&dy), "{name} n={n} b={budget}");
                            }
                        }
                    }
                }
            }

            #[test]
            fn nonfinite_and_signed_zero_follow_the_activation() {
                let (inf, nan) = (T::INFINITY, T::NAN);
                let u = [-inf, inf, nan, 0.0, -0.0, 2.0, 2.0, 2.0];
                let du = [0.0, 0.0, 1.0, -1.0, 1.0, inf, nan, -0.0];
                for (name, route) in ROUTES {
                    for scale in [0.0 as T, 1.5] {
                        let (y, dy) = run(route, scale, &u, &du, 1, Exec::serial());
                        // silu(-inf) and silu'(+-inf) are NaN; a zero tangent or scale keeps it.
                        assert!(y[0].is_nan() && y[2].is_nan(), "{name}");
                        assert!(dy[..3].iter().all(|d| d.is_nan()), "{name}");
                        // +inf * 0 is NaN, never a finite zero.
                        assert_eq!(y[1].is_nan(), scale == 0.0, "{name}");
                        assert_eq!(dy[5].is_nan(), scale == 0.0, "{name}");
                        assert!(dy[6].is_nan(), "{name}");
                        assert_eq!(y[3].to_bits(), (0.0 as T).to_bits(), "{name}");
                        assert_eq!(y[4].to_bits(), (-0.0 as T).to_bits(), "{name}");
                        assert_eq!(dy[7].to_bits(), (-0.0 as T).to_bits(), "{name}");
                    }
                }
            }

            #[test]
            fn errors_come_before_any_write_and_inputs_may_alias() {
                let u = [1.0 as T; 5];
                for (name, route) in ROUTES {
                    let call = |du: usize, y: usize, dy: usize, scratch: usize| {
                        let (mut a, mut b) = (vec![7.0 as T; y], vec![7.0 as T; dy]);
                        let mut s = vec![7.0 as T; scratch];
                        let r = route(
                            2.0,
                            &u,
                            &u[..du],
                            &mut a,
                            &mut b,
                            &mut s,
                            Exec::serial(),
                        );
                        let clean = [a, b, s].concat().iter().all(|&v| v == 7.0);
                        assert!(r.is_ok() || clean, "{name}: wrote before the error");
                        r
                    };
                    let mismatch = |name, got| {
                        Err(ActivationError::LengthMismatch {
                            name,
                            expected: 5,
                            got,
                        })
                    };
                    assert_eq!(call(4, 5, 5, 5), mismatch("du", 4));
                    assert_eq!(call(5, 4, 5, 5), mismatch("y", 4));
                    assert_eq!(call(5, 5, 4, 5), mismatch("dy", 4));
                    assert_eq!(
                        call(5, 5, 5, 4),
                        Err(ActivationError::ScratchTooSmall { need: 5, got: 4 })
                    );
                    // `u` and `du` are shared borrows, so they may be the same slice.
                    assert_eq!(call(5, 5, 5, 5), Ok(()));
                }
            }

            /// The derivative stage writes the scratch; the value-only route leaves it alone.
            #[test]
            fn value_only_does_no_tangent_work() {
                let (u, du) = inputs(1025);
                let (want, _) = run(compose, 1.25, &u, &du, 1, Exec::serial());
                let mut y = vec![0.0 as T; u.len()];
                let mut dy = y.clone();
                let mut scratch = vec![7.0 as T; scratch_len(u.len(), 1)];
                value_only(1.25, &u, &mut y, &mut scratch, Exec::serial()).unwrap();
                assert_eq!(bits(&y), bits(&want));
                assert!(scratch.iter().all(|&s| s == 7.0));
                compose(1.25, &u, &du, &mut y, &mut dy, &mut scratch, Exec::serial()).unwrap();
                assert!(scratch.iter().any(|&s| s != 7.0));
            }
        }
    };
}

// The fixture bounds of tensor4all/strided-rs-benchmark-suite#90, A2.
dtype_tests!(f32_routes, f32, 1e-5, 1e-4);
dtype_tests!(f64_routes, f64, 1e-11, 1e-10);

/// `L(u) = sum_i w_i * scale * silu(u_i)` along `du`: two adjacent steps must agree.
#[test]
fn directional_finite_difference() {
    let n = 65;
    let scale = 1.25;
    let u: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin() * 3.0).collect();
    let du: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).cos()).collect();
    let w: Vec<f64> = (0..n).map(|i| (i as f64 * 0.4).sin() / n as f64).collect();
    let loss = |h: f64| -> f64 {
        (0..n)
            .map(|i| w[i] * scale * silu(u[i] + h * du[i]))
            .sum()
    };
    for route in [compose::<f64>, compose_chunked, fused::<_, false>, fused::<_, true>] {
        let (mut y, mut dy, mut s) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        route(scale, &u, &du, &mut y, &mut dy, &mut s, Exec::serial()).unwrap();
        let analytic: f64 = w.iter().zip(&dy).map(|(w, d)| w * d).sum();
        let ok = [1e-4, 1e-5, 1e-6].map(|h| {
            let fd = (loss(h) - loss(-h)) / (2.0 * h);
            (fd - analytic).abs() <= 1e-7 * (1.0 + analytic.abs())
        });
        assert!(ok.windows(2).any(|p| p[0] && p[1]), "{ok:?}");
        assert!(analytic.abs() > 1e-3, "the direction must be informative");
    }
}
