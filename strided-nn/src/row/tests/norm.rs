use super::*;
use crate::real::Real;

const LN: NormRow = NormRow { center: true };
const RMS: NormRow = NormRow { center: false };

struct Fwd<T> {
    y: Vec<T>,
    mean: Vec<T>,
    inv: Vec<T>,
}

#[allow(clippy::too_many_arguments)]
fn fwd<T: F>(
    spec: NormRow,
    s: AxisShape,
    eps: T,
    x: &[T],
    w: Option<&[T]>,
    b: Option<&[T]>,
    exec: Exec<'_>,
    budget: usize,
) -> Fwd<T> {
    let rows = s.inner * s.outer;
    let mut y = uninit::<T>(x.len());
    let (mut mean, mut inv) = (vec![T::f(-1.0); rows], vec![T::f(-1.0); rows]);
    let mut scratch = uninit::<T>(norm_row_scratch_len::<T>(
        spec,
        s,
        NormEntry::Forward,
        budget,
    ));
    let stats = NormStats {
        mean: Some(&mut mean),
        inv: &mut inv,
    };
    norm_row_forward(
        spec,
        s,
        eps,
        x,
        w,
        b,
        &mut y,
        Some(stats),
        &mut scratch,
        exec,
    )
    .unwrap();
    // SAFETY: the forward writes every element.
    Fwd {
        y: unsafe { assume(&y) },
        mean,
        inv,
    }
}

#[allow(clippy::too_many_arguments)]
fn vjp_in<T: F>(
    spec: NormRow,
    s: AxisShape,
    x: &[T],
    f: &Fwd<T>,
    w: Option<&[T]>,
    dy: &[T],
    exec: Exec<'_>,
    budget: usize,
) -> Vec<T> {
    let mut dx = uninit::<T>(x.len());
    let mut scratch = uninit::<T>(norm_row_scratch_len::<T>(
        spec,
        s,
        NormEntry::VjpInput,
        budget,
    ));
    let stats = NormStatsRef {
        mean: Some(&f.mean),
        inv: &f.inv,
    };
    norm_row_vjp_input(spec, s, x, stats, w, dy, &mut dx, &mut scratch, exec).unwrap();
    // SAFETY: the VJP writes every element.
    unsafe { assume(&dx) }
}

fn vjp_par<T: F>(
    spec: NormRow,
    s: AxisShape,
    x: &[T],
    f: &Fwd<T>,
    dy: &[T],
    exec: Exec<'_>,
) -> (Vec<T>, Vec<T>) {
    let budget = exec.budget().get();
    let (mut dw, mut db) = (vec![T::f(9.0); s.axis_len], vec![T::f(9.0); s.axis_len]);
    let mut scratch = uninit::<T>(norm_row_scratch_len::<T>(
        spec,
        s,
        NormEntry::VjpParams,
        budget,
    ));
    let stats = NormStatsRef {
        mean: Some(&f.mean),
        inv: &f.inv,
    };
    norm_row_vjp_params(
        spec,
        s,
        x,
        stats,
        dy,
        Some(&mut dw),
        Some(&mut db),
        &mut scratch,
        exec,
    )
    .unwrap();
    (dw, db)
}

/// Naive `f64` reference: `(y, mean, inv, dx, dw, db)`.
#[allow(clippy::type_complexity)]
fn reference(
    spec: NormRow,
    s: AxisShape,
    eps: f64,
    x: &[f64],
    w: Option<&[f64]>,
    b: Option<&[f64]>,
    dy: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = s.axis_len;
    let mut y = vec![0.0; x.len()];
    let mut dx = vec![0.0; x.len()];
    let (mut means, mut invs) = (vec![], vec![]);
    let (mut dw, mut db) = (vec![0.0; n], vec![0.0; n]);
    for o in 0..s.outer {
        for i in 0..s.inner {
            let at = |j| idx(s, i, j, o);
            let xs: Vec<f64> = (0..n).map(|j| x[at(j)]).collect();
            let mean = if spec.center {
                xs.iter().sum::<f64>() / n as f64
            } else {
                0.0
            };
            let var = xs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
            let inv = 1.0 / (var + eps).sqrt();
            means.push(mean);
            invs.push(inv);
            let g: Vec<f64> = (0..n)
                .map(|j| dy[at(j)] * w.map_or(1.0, |w| w[j]))
                .collect();
            let xh: Vec<f64> = xs.iter().map(|v| (v - mean) * inv).collect();
            let mgx = g.iter().zip(&xh).map(|(a, b)| a * b).sum::<f64>() / n as f64;
            let gc: Vec<f64> = g.iter().zip(&xh).map(|(a, b)| a - b * mgx).collect();
            let mgc = if spec.center {
                gc.iter().sum::<f64>() / n as f64
            } else {
                0.0
            };
            for j in 0..n {
                y[at(j)] = xh[j] * w.map_or(1.0, |w| w[j]) + b.map_or(0.0, |b| b[j]);
                dx[at(j)] = inv * (gc[j] - mgc);
                dw[j] += dy[at(j)] * xh[j];
                db[j] += dy[at(j)];
            }
        }
    }
    // Statistics are stored at `r = i + inner * o`, the loop order above.
    (y, means, invs, dx, dw, db)
}

fn to64<T: F>(v: &[T]) -> Vec<f64> {
    v.iter().map(|x| x.to()).collect()
}

// ------------------------------------------------------------------- exact values

/// `x = [1, 3, 1, 3]` has mean `2` and variance `1`; with `eps = 0`, `inv = 1` and `y = x - 2`;
/// RMSNorm of `[2, 2, 2, 2]` has `inv = 1/2`. Affine with dyadic weights is exact too. Laid
/// out contiguously and along a strided axis.
#[test]
fn exact_small_rows_any_axis() {
    let w = [1.0, 2.0, 0.5, -1.0];
    let b = [0.25, 0.0, -0.5, 1.0];
    for tiled in [false, true] {
        let s = if tiled {
            shape(2, 4, 1)
        } else {
            shape(1, 4, 2)
        };
        let rows = [[1.0, 3.0, 1.0, 3.0], [2.0, 2.0, 2.0, 2.0]];
        let mut x = vec![0.0; 8];
        let at = |r: usize, j: usize| {
            if tiled {
                idx(s, r, j, 0)
            } else {
                idx(s, 0, j, r)
            }
        };
        for (r, row) in rows.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                x[at(r, j)] = v;
            }
        }
        let row = |v: &[f64], r: usize| (0..4).map(|j| v[at(r, j)]).collect::<Vec<_>>();
        let f = fwd(LN, s, 0.0, &x, Some(&w), Some(&b), Exec::serial(), 1);
        assert_eq!(row(&f.y, 0), [-0.75, 2.0, -1.0, 0.0]);
        assert_eq!(f.mean, [2.0, 2.0]);
        assert_eq!(f.inv[0], 1.0);
        assert_eq!(f.inv[1], f64::INFINITY); // a constant row with eps = 0
        let f = fwd(RMS, s, 0.0, &x, None, Some(&b), Exec::serial(), 1);
        assert_eq!(row(&f.y, 1), [1.25, 1.0, 0.5, 2.0]); // x / 2 + b: RMSNorm with a bias
        assert_eq!(f.inv[1], 0.5);
    }
}

/// A long contiguous row (above `ROW_CHUNK_BYTES`, so reduced in chunks): alternating `1, 3`
/// keeps every chunk partial and their sum exact, so the statistics and `y` equal the scalar
/// expressions exactly. The tiled schedule of the same rows agrees bit for bit here.
fn exact_long_row<T: F>() {
    let n = chunk_elems::<T>() * 2 + 6;
    let eps = T::f(0.25);
    let x: Vec<T> = (0..n)
        .map(|j| T::f(if j % 2 == 0 { 1.0 } else { 3.0 }))
        .collect();
    let f = fwd(LN, shape(1, n, 1), eps, &x, None, None, Exec::serial(), 1);
    // The kernel's own expression: the variance is exactly one.
    let inv = T::ONE / (T::ONE + eps).sqrt();
    assert_eq!(f.mean, [T::f(2.0)]);
    assert_eq!(f.inv, [inv]);
    for (j, &v) in f.y.iter().enumerate() {
        assert_eq!(v, T::f(if j % 2 == 0 { -1.0 } else { 1.0 }) * inv);
    }
    // Two identical rows as columns of a tiled layout.
    let s = shape(2, n, 1);
    let xt: Vec<T> = x.iter().flat_map(|&v| [v, v]).collect();
    let ft = fwd(LN, s, eps, &xt, None, None, Exec::serial(), 1);
    assert_eq!(ft.mean, [T::f(2.0); 2]);
    assert_eq!(ft.inv, [inv; 2]);
    let yt: Vec<T> = f.y.iter().flat_map(|&v| [v, v]).collect();
    assert_eq!(ft.y, yt);
}

#[test]
fn exact_long_row_f32() {
    exact_long_row::<f32>();
}

#[test]
fn exact_long_row_f64() {
    exact_long_row::<f64>();
}

/// Input and parameter VJPs on exact data: `x = [1, 3, 1, 3]` (`xhat = [-1, 1, -1, 1]`,
/// `inv = 1`), `dy = [1, 1, 3, 3]`: `mean(g) = 2`, `mean(g * xhat) = 0`, `dx = [-1, -1, 1, 1]`;
/// over two identical rows `dweight = 2 * dy * xhat`, `dbias = 2 * dy`.
#[test]
fn exact_vjps() {
    for s in [shape(1, 4, 2), shape(2, 4, 1)] {
        let base = [1.0, 3.0, 1.0, 3.0];
        let g = [1.0, 1.0, 3.0, 3.0];
        let mut x = vec![0.0; 8];
        let mut dy = vec![0.0; 8];
        for r in 0..2 {
            for j in 0..4 {
                let k = if s.inner == 1 {
                    idx(s, 0, j, r)
                } else {
                    idx(s, r, j, 0)
                };
                x[k] = base[j];
                dy[k] = g[j];
            }
        }
        let f = fwd(LN, s, 0.0, &x, None, None, Exec::serial(), 1);
        let dx = vjp_in(LN, s, &x, &f, None, &dy, Exec::serial(), 1);
        let want: Vec<f64> = (0..8)
            .map(|k| if dy[k] == 1.0 { -1.0 } else { 1.0 })
            .collect();
        assert_eq!(dx, want);
        let (dw, db) = vjp_par(LN, s, &x, &f, &dy, Exec::serial());
        assert_eq!(dw, [-2.0, 2.0, -6.0, 6.0]);
        assert_eq!(db, [2.0, 2.0, 6.0, 6.0]);
    }
}

/// Fixed-input check of the one-pass LayerNorm input-VJP sums: `x = [1, 3, 1, 3]` has
/// `mean = 2`, `inv = 1`, `xhat = [-1, 1, -1, 1]` (`sum(xhat) = 0`). For `dy = [1, 2, 4, 8]`,
/// `mean(g * xhat) = 5/4`, `mean(g) = mean(g_c) = 15/4`, and `dx = [-3/2, -3, 3/2, 3]`; for
/// `dy = [2, 1, 8, 4]`, `mean(g * xhat) = -5/4` and `dx = [-3, -3/2, 3, 3/2]`. With weight
/// `[1, 2, 0.5, 1]`, the second row has `g = [2, 2, 4, 4]`, `mean(g * xhat) = 0`, and
/// `dx = [-1, -1, 1, 1]`. Contiguous rows and tiled columns both compute these sums in one pass.
#[test]
fn one_pass_sums_fixed_input() {
    let base = [1.0, 3.0, 1.0, 3.0];
    let w = [1.0, 2.0, 0.5, 1.0];
    let dy = [[1.0, 2.0, 4.0, 8.0], [2.0, 1.0, 8.0, 4.0]];
    let want = [[-1.5, -3.0, 1.5, 3.0], [-3.0, -1.5, 3.0, 1.5]];
    let want_w = [[-0.5, -2.0, 0.5, 2.0], [-1.0, -1.0, 1.0, 1.0]];
    for s in [shape(1, 4, 2), shape(2, 4, 1)] {
        let at = |r: usize, j: usize| {
            if s.inner == 1 {
                idx(s, 0, j, r)
            } else {
                idx(s, r, j, 0)
            }
        };
        let mut x = vec![0.0; 8];
        let mut g = vec![0.0; 8];
        for r in 0..2 {
            for j in 0..4 {
                x[at(r, j)] = base[j];
                g[at(r, j)] = dy[r][j];
            }
        }
        let f = fwd(LN, s, 0.0, &x, None, None, Exec::serial(), 1);
        let dx = vjp_in(LN, s, &x, &f, None, &g, Exec::serial(), 1);
        for r in 0..2 {
            for j in 0..4 {
                assert_eq!(dx[at(r, j)], want[r][j], "s={s:?} r={r} j={j}");
            }
        }
        let f = fwd(LN, s, 0.0, &x, Some(&w), None, Exec::serial(), 1);
        let dx = vjp_in(LN, s, &x, &f, Some(&w), &g, Exec::serial(), 1);
        for r in 0..2 {
            for j in 0..4 {
                assert_eq!(dx[at(r, j)], want_w[r][j], "weighted s={s:?} r={r} j={j}");
            }
        }
    }
}

/// Long-row (`> chunk_elems` and `> split_min_elems`) LayerNorm input VJP with exact values,
/// contiguous and tiled, serial and split across threads. `x = [1, 3, 1, 3, ...]` has
/// `mean = 2`, `inv = 1`, `xhat = [-1, 1, -1, 1, ...]`; `dy = [1, 2, 4, 8, ...]` gives
/// `mean(g * xhat) = 5/4`, `mean(g) = mean(g_c) = 15/4` and `dx = [-3/2, -3, 3/2, 3, ...]`.
/// With weight `[1, 2, 0.5, 1, ...]`, `dx = [-1/2, -2, 1/2, 2, ...]`.
fn exact_long_row_vjp_input<T: F>() {
    let n = split_min_elems::<T>() + 4;
    let eps = T::f(0.0);
    let w: Vec<T> = (0..n).map(|j| T::f([1.0, 2.0, 0.5, 1.0][j % 4])).collect();
    let want = [-1.5, -3.0, 1.5, 3.0].map(T::f);
    let want_w = [-0.5, -2.0, 0.5, 2.0].map(T::f);
    let pool = zero_cost_pool(4);
    for s in [shape(1, n, 1), shape(2, n, 1)] {
        let len = s.inner * s.axis_len;
        let mut x = vec![T::f(0.0); len];
        let mut dy = vec![T::f(0.0); len];
        for i in 0..s.inner {
            for j in 0..n {
                let k = idx(s, i, j, 0);
                x[k] = T::f(if j % 2 == 0 { 1.0 } else { 3.0 });
                dy[k] = T::f([1.0, 2.0, 4.0, 8.0][j % 4]);
            }
        }
        for (wo, expected) in [(None, &want), (Some(&w[..]), &want_w)] {
            let f = fwd(LN, s, eps, &x, wo, None, Exec::serial(), 1);
            assert_eq!(f.mean, vec![T::f(2.0); s.inner]);
            assert_eq!(f.inv, vec![T::f(1.0); s.inner]);
            let dx = vjp_in(LN, s, &x, &f, wo, &dy, Exec::serial(), 1);
            for i in 0..s.inner {
                for j in 0..n {
                    assert_eq!(
                        dx[idx(s, i, j, 0)],
                        expected[j % 4],
                        "s={s:?} weighted={} i={i} j={j}",
                        wo.is_some()
                    );
                }
            }
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let dx4 = vjp_in(LN, s, &x, &f, wo, &dy, exec, 4);
            assert!(
                threadteam::ledger::installs(root) > 0,
                "long-row vjp must fan out for {s:?} weighted={}",
                wo.is_some()
            );
            assert_bits_eq(
                &dx4,
                &dx,
                &format!("exact long vjp s={s:?} w={}", wo.is_some()),
            );
        }
    }
}

#[test]
fn exact_long_row_vjp_input_f32() {
    exact_long_row_vjp_input::<f32>();
}

#[test]
fn exact_long_row_vjp_input_f64() {
    exact_long_row_vjp_input::<f64>();
}

/// Large-offset long-row LayerNorm input VJP (strided-rs#641): `x = [2^52, 2^52 + 1, ...]`
/// over a long row, where every `+1` is lost in the sum so `mean = 2^52` and
/// `xhat = [0, inv, 0, inv, ...]`. The corrected cotangent keeps `mean(g_c) = eps / (1 + 2 eps)`
/// instead of `1/2`, matching the primitive backward pass on contiguous and tiled schedules,
/// serially and split across threads.
#[test]
fn large_offset_long_row_layer_norm_vjp_input() {
    let n = split_min_elems::<f64>() + 2;
    let base = (1_u64 << 52) as f64;
    let eps = 1e-5_f64;
    let inv = 1.0 / (0.5 + eps).sqrt();
    let want = inv * eps / (1.0 + 2.0 * eps);
    let pool = zero_cost_pool(4);
    for s in [shape(1, n, 1), shape(2, n, 1)] {
        let len = s.inner * n;
        let mut x = vec![0.0; len];
        let mut dy = vec![0.0; len];
        for i in 0..s.inner {
            for j in 0..n {
                let k = idx(s, i, j, 0);
                x[k] = if j % 2 == 0 { base } else { base + 1.0 };
                dy[k] = if j % 2 == 0 { 0.0 } else { 1.0 };
            }
        }
        let f = fwd(LN, s, eps, &x, None, None, Exec::serial(), 1);
        assert_eq!(f.mean, vec![base; s.inner]);
        let dx = vjp_in(LN, s, &x, &f, None, &dy, Exec::serial(), 1);
        for i in 0..s.inner {
            for j in 0..n {
                let got = dx[idx(s, i, j, 0)];
                let expected = if j % 2 == 0 { -want } else { want };
                assert!(
                    (got - expected).abs() <= 1e-6 * want,
                    "long #641 s={s:?} i={i} j={j}: got {got}, want {expected}"
                );
            }
        }
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        let dx4 = vjp_in(LN, s, &x, &f, None, &dy, exec, 4);
        assert!(
            threadteam::ledger::installs(root) > 0,
            "long #641 vjp must fan out for {s:?}"
        );
        assert_bits_eq(&dx4, &dx, &format!("long #641 vjp s={s:?}"));
    }
}

/// Large-offset LayerNorm rows whose rounded centered values do not sum to zero (strided-rs#641):
/// `x = [2^52, 2^52 + 1]` rounds `mean` to `2^52`, leaving `c = [0, 1]` with `mean(c) = 0.5 != 0`.
/// The input VJP must center the corrected cotangent `g_c = g - xhat * mean(g * xhat)`, matching
/// the primitive backward pass `[-inv * eps / (1 + 2 * eps), +inv * eps / (1 + 2 * eps)]`
/// (~`[-1.4141711370268597e-5, +1.4141711370268597e-5]`) on both contiguous and tiled schedules.
#[test]
fn large_offset_layer_norm_vjp_input() {
    let base = (1_u64 << 52) as f64;
    let eps = 1e-5_f64;
    let inv = 1.0 / (0.5 + eps).sqrt();
    let want = inv * eps / (1.0 + 2.0 * eps);
    assert!((want - 1.4141711370268597e-5).abs() < 1e-18);

    // Contiguous (`inner = 1`) and tiled (`inner = 2`, two identical columns) without affine.
    for s in [shape(1, 2, 1), shape(2, 2, 1)] {
        let mut x = vec![0.0; s.inner * s.axis_len * s.outer];
        let mut dy = vec![0.0; x.len()];
        for i in 0..s.inner {
            x[idx(s, i, 0, 0)] = base;
            x[idx(s, i, 1, 0)] = base + 1.0;
            dy[idx(s, i, 0, 0)] = 0.0;
            dy[idx(s, i, 1, 0)] = 1.0;
        }
        let f = fwd(LN, s, eps, &x, None, None, Exec::serial(), 1);
        assert_eq!(f.mean, vec![base; s.inner]);
        let dx = vjp_in(LN, s, &x, &f, None, &dy, Exec::serial(), 1);
        for i in 0..s.inner {
            let d0 = dx[idx(s, i, 0, 0)];
            let d1 = dx[idx(s, i, 1, 0)];
            assert_eq!(d0, -d1, "s={s:?} col={i}: dx = [{d0}, {d1}]");
            assert!(d0 < 0.0 && d1 > 0.0, "s={s:?} col={i}: dx = [{d0}, {d1}]");
            assert!(
                (d0 - (-want)).abs() <= 1e-10 * want && (d1 - want).abs() <= 1e-10 * want,
                "s={s:?} col={i}: got [{d0}, {d1}], want [{}, {want}]",
                -want
            );
        }
    }

    // Non-power-of-two width with affine weight: `x = [base, base, base + 1]` rounds `mean` to
    // `base`, leaving `c = [0, 0, 1]` and `var = 1/3`.
    let w = [1.0, 1.5, 2.0];
    let inv3 = 1.0 / (1.0 / 3.0 + eps).sqrt();
    let dc2 = inv3 * w[2] * (3.0 * eps) / (1.0 + 3.0 * eps);
    let want3 = [-dc2 / 3.0, -dc2 / 3.0, 2.0 * dc2 / 3.0];
    for s in [shape(1, 3, 1), shape(2, 3, 1)] {
        let mut x = vec![0.0; s.inner * s.axis_len * s.outer];
        let mut dy = vec![0.0; x.len()];
        for i in 0..s.inner {
            x[idx(s, i, 0, 0)] = base;
            x[idx(s, i, 1, 0)] = base;
            x[idx(s, i, 2, 0)] = base + 1.0;
            dy[idx(s, i, 2, 0)] = 1.0;
        }
        let f = fwd(LN, s, eps, &x, Some(&w), None, Exec::serial(), 1);
        assert_eq!(f.mean, vec![base; s.inner]);
        let dx = vjp_in(LN, s, &x, &f, Some(&w), &dy, Exec::serial(), 1);
        for i in 0..s.inner {
            for (j, &expected) in want3.iter().enumerate() {
                let got = dx[idx(s, i, j, 0)];
                assert!(
                    (got - expected).abs() <= 1e-10 * expected.abs(),
                    "s={s:?} col={i} j={j}: got {got}, want {expected}"
                );
            }
        }
    }

    // f32 large-offset row (`2^23` base, where ULP = 1.0).
    let base32 = (1_u32 << 23) as f32;
    let eps32 = 1e-2_f32;
    let inv32 = 1.0_f64 / (0.5 + f64::from(eps32)).sqrt();
    let want32 = inv32 * f64::from(eps32) / (1.0 + 2.0 * f64::from(eps32));
    for s in [shape(1, 2, 1), shape(2, 2, 1)] {
        let mut x = vec![0.0_f32; s.inner * s.axis_len * s.outer];
        let mut dy = vec![0.0_f32; x.len()];
        for i in 0..s.inner {
            x[idx(s, i, 0, 0)] = base32;
            x[idx(s, i, 1, 0)] = base32 + 1.0;
            dy[idx(s, i, 1, 0)] = 1.0;
        }
        let f = fwd(LN, s, eps32, &x, None, None, Exec::serial(), 1);
        assert_eq!(f.mean, vec![base32; s.inner]);
        let dx = vjp_in(LN, s, &x, &f, None, &dy, Exec::serial(), 1);
        for i in 0..s.inner {
            let d0 = f64::from(dx[idx(s, i, 0, 0)]);
            let d1 = f64::from(dx[idx(s, i, 1, 0)]);
            assert_eq!(d0, -d1, "f32 s={s:?} col={i}: dx = [{d0}, {d1}]");
            assert!(
                (d0 - (-want32)).abs() <= 1e-4 * want32 && (d1 - want32).abs() <= 1e-4 * want32,
                "f32 s={s:?} col={i}: got [{d0}, {d1}], want [{}, {want32}]",
                -want32
            );
        }
    }
}

// ----------------------------------------------------------- general values (tolerance)

/// Random data against the `f64` reference over contiguous, long and tiled rows, both norms,
/// every affine variant. Tolerance: the reference sums in a different order and the f32
/// kernel rounds in f32.
fn random_case<T: F>(tol: f64) {
    let long = chunk_elems::<T>() + 11;
    for s in [
        shape(1, 9, 5),
        shape(1, long, 2),
        shape(7, 13, 3),
        shape(33, 4, 130),
    ] {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, 3, 2.0));
        let dy = conv::<T>(&rand(n, 4, 1.0));
        let w = conv::<T>(&rand(s.axis_len, 5, 1.5));
        let b = conv::<T>(&rand(s.axis_len, 6, 1.0));
        let eps = T::f(1e-3);
        for spec in [LN, RMS] {
            for (wo, bo) in [
                (None, None),
                (Some(&w[..]), None),
                (None, Some(&b[..])),
                (Some(&w[..]), Some(&b[..])),
            ] {
                let (ry, rm, ri, rdx, rdw, rdb) = reference(
                    spec,
                    s,
                    eps.to(),
                    &to64(&x),
                    wo.map(to64).as_deref(),
                    bo.map(to64).as_deref(),
                    &to64(&dy),
                );
                let f = fwd(spec, s, eps, &x, wo, bo, Exec::serial(), 1);
                close(&to64(&f.y), &ry, tol);
                close(&to64(&f.inv), &ri, tol);
                if spec.center {
                    close(&to64(&f.mean), &rm, tol);
                }
                let dx = vjp_in(spec, s, &x, &f, wo, &dy, Exec::serial(), 1);
                close(&to64(&dx), &rdx, tol * 10.0);
                let (dw, db) = vjp_par(spec, s, &x, &f, &dy, Exec::serial());
                let rows = (s.inner * s.outer) as f64;
                close(&to64(&dw), &rdw, tol * rows.sqrt() * 4.0);
                close(&to64(&db), &rdb, tol * rows.sqrt() * 4.0);
            }
        }
    }
}

#[test]
fn random_against_reference_f64() {
    random_case::<f64>(1e-12);
}

#[test]
fn random_against_reference_f32() {
    random_case::<f32>(5e-5);
}

/// Contiguous short rows are bit-identical to the existing `norm` entries (same lane order).
#[test]
fn contiguous_matches_norm_entries_bitwise() {
    let (width, rows) = (37, 300);
    let s = shape(1, width, rows);
    let x = rand(width * rows, 8, 3.0);
    let dy = rand(width * rows, 9, 1.0);
    let w = rand(width, 10, 1.0);
    let b = rand(width, 11, 1.0);
    let eps = 1e-5;
    let f = fwd(LN, s, eps, &x, Some(&w), Some(&b), Exec::serial(), 1);
    let mut y = vec![0.0; x.len()];
    let (mut m, mut iv) = (vec![0.0; rows], vec![0.0; rows]);
    crate::norm::layer_norm_forward_f64(
        width,
        eps,
        &x,
        Some(&w),
        Some(&b),
        &mut y,
        Some((&mut m, &mut iv)),
        Exec::serial(),
    )
    .unwrap();
    assert_eq!((&f.y, &f.mean, &f.inv), (&y, &m, &iv));
    let dx = vjp_in(LN, s, &x, &f, Some(&w), &dy, Exec::serial(), 1);
    let mut dx_old = vec![0.0; x.len()];
    crate::norm::layer_norm_vjp_input_f64(
        width,
        &x,
        &m,
        &iv,
        Some(&w),
        &dy,
        &mut dx_old,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(dx, dx_old);
    let (dw, db) = vjp_par(LN, s, &x, &f, &dy, Exec::serial());
    let (mut dw_old, mut db_old) = (vec![0.0; width], vec![0.0; width]);
    let mut sc = vec![0.0; crate::norm::layer_norm_params_scratch_len(rows, width).unwrap()];
    crate::norm::layer_norm_vjp_params_f64(
        width,
        &x,
        &m,
        &iv,
        &dy,
        Some(&mut dw_old),
        Some(&mut db_old),
        &mut sc,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!((dw, db), (dw_old, db_old));
    // RMSNorm without bias.
    let f = fwd(RMS, s, eps, &x, Some(&w), None, Exec::serial(), 1);
    let mut iv = vec![0.0; rows];
    crate::norm::rms_norm_forward_f64(
        width,
        eps,
        &x,
        Some(&w),
        &mut y,
        Some(&mut iv),
        Exec::serial(),
    )
    .unwrap();
    assert_eq!((&f.y, &f.inv), (&y, &iv));
}

// ----------------------------------------------------------------------- threading

fn thread_invariance<T: F>() {
    let long = chunk_elems::<T>() + 5;
    for s in [
        shape(1, 6, 5000),
        shape(1, long, 5),
        shape(50, 200, 3),
        shape(3000, 2, 4),
        shape(2, 8, 700),
    ] {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, 12, 2.0));
        let dy = conv::<T>(&rand(n, 13, 1.0));
        let w = conv::<T>(&rand(s.axis_len, 14, 1.0));
        for spec in [LN, RMS] {
            let mut r = vec![];
            both_execs(|mut exec, budget| {
                let f = fwd(
                    spec,
                    s,
                    T::f(1e-4),
                    &x,
                    Some(&w),
                    None,
                    exec.reborrow(),
                    budget,
                );
                let dx = vjp_in(spec, s, &x, &f, Some(&w), &dy, exec.reborrow(), budget);
                let p = vjp_par(spec, s, &x, &f, &dy, exec);
                r.push((f.y, f.mean, f.inv, dx, p));
            });
            assert!(r[0] == r[1], "{s:?} {spec:?}");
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

/// Bitwise (exact `to_bits()`) thread-count invariance across 1, 2, 4 and 8 threads for single
/// long contiguous rows, few long contiguous rows, and narrow-inner tiled long rows, for both
/// LayerNorm and RMSNorm forward and input VJP.
fn long_row_bitwise_thread_invariance<T: F>() {
    let split = split_min_elems::<T>();
    let pool = zero_cost_pool(8);
    let shapes = [
        shape(1, split + 13, 1),
        shape(1, split + 7, 3),
        shape(4, split + 11, 1),
    ];
    for s in shapes {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, (n as u64) ^ 0x2468, 2.5));
        let dy = conv::<T>(&rand(n, (n as u64) ^ 0x1357, 1.0));
        let w = conv::<T>(&rand(s.axis_len, 17, 1.2));
        let b = conv::<T>(&rand(s.axis_len, 18, 0.8));
        let eps = T::f(1e-5);
        for spec in [LN, RMS] {
            for (wo, bo) in [(None, None), (Some(&w[..]), Some(&b[..]))] {
                let f1 = fwd(spec, s, eps, &x, wo, bo, Exec::serial(), 1);
                let dx1 = vjp_in(spec, s, &x, &f1, wo, &dy, Exec::serial(), 1);
                for nt in [2usize, 4, 8] {
                    let mut exec = Exec::new(&pool, nt).unwrap();
                    let root = exec.ledger_root().unwrap();
                    let fn_ = fwd(spec, s, eps, &x, wo, bo, exec.reborrow(), nt);
                    let tag = format!("{s:?} {spec:?} affine={} nt={nt}", wo.is_some());
                    let after_fwd = threadteam::ledger::installs(root);
                    assert!(after_fwd > 0, "norm fwd {tag} must fan out");
                    assert_bits_eq(&fn_.y, &f1.y, &format!("fwd y {tag}"));
                    assert_bits_eq(&fn_.inv, &f1.inv, &format!("fwd inv {tag}"));
                    if spec.center {
                        assert_bits_eq(&fn_.mean, &f1.mean, &format!("fwd mean {tag}"));
                    }
                    let dxn = vjp_in(spec, s, &x, &f1, wo, &dy, exec, nt);
                    assert!(
                        threadteam::ledger::installs(root) > after_fwd,
                        "norm vjp_in {tag} must fan out"
                    );
                    assert_bits_eq(&dxn, &dx1, &format!("vjp_in {tag}"));
                }
            }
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

/// Confirm that a single long row and a narrow-inner tiled long row actually fan out across
/// threads in `norm_row_forward` and `norm_row_vjp_input`, with bit-identical results.
#[test]
fn single_long_row_fans_out_and_matches_serial_bits() {
    let pool = zero_cost_pool(4);
    for s in [shape(1, 262_144, 1), shape(4, 65_536, 1)] {
        let n = s.inner * s.axis_len * s.outer;
        let x = rand(n, 52, 2.0);
        let dy = rand(n, 53, 1.0);
        for spec in [LN, RMS] {
            let f1 = fwd(spec, s, 1e-5, &x, None, None, Exec::serial(), 1);
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let f4 = fwd(spec, s, 1e-5, &x, None, None, exec, 4);
            assert!(
                threadteam::ledger::installs(root) > 0,
                "norm fwd {s:?} {spec:?} must fan out"
            );
            assert_bits_eq(&f4.y, &f1.y, &format!("fanout norm fwd y {s:?} {spec:?}"));
            assert_bits_eq(
                &f4.inv,
                &f1.inv,
                &format!("fanout norm fwd inv {s:?} {spec:?}"),
            );
            if spec.center {
                assert_bits_eq(
                    &f4.mean,
                    &f1.mean,
                    &format!("fanout norm fwd mean {s:?} {spec:?}"),
                );
            }

            let dx1 = vjp_in(spec, s, &x, &f1, None, &dy, Exec::serial(), 1);
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let dx4 = vjp_in(spec, s, &x, &f1, None, &dy, exec, 4);
            assert!(
                threadteam::ledger::installs(root) > 0,
                "norm vjp_in {s:?} {spec:?} must fan out"
            );
            assert_bits_eq(&dx4, &dx1, &format!("fanout norm vjp_in {s:?} {spec:?}"));
        }
    }
}

/// A 1-thread pool (`width == 1`) stays on the whole-unit long-row path (zero pool installs)
/// and produces bit-identical results to `Exec::serial()` and a 4-thread split across all four
/// `(weight, bias)` combinations, for both `f32` and `f64`, LayerNorm and RMSNorm, contiguous
/// and tiled long rows.
fn long_row_width1_stays_whole_unit_and_matches_bits<T: F>() {
    let split = split_min_elems::<T>();
    let pool1 = zero_cost_pool(1);
    let pool4 = zero_cost_pool(4);
    let shapes = [shape(1, split + 13, 1), shape(4, split + 11, 1)];
    for s in shapes {
        let n = s.inner * s.axis_len * s.outer;
        let x = conv::<T>(&rand(n, (n as u64) ^ 0x7711, 2.5));
        let dy = conv::<T>(&rand(n, (n as u64) ^ 0x8822, 1.0));
        let w = conv::<T>(&rand(s.axis_len, 27, 1.2));
        let b = conv::<T>(&rand(s.axis_len, 28, 0.8));
        let eps = T::f(1e-5);
        for spec in [LN, RMS] {
            for (wo, bo) in [
                (None, None),
                (Some(&w[..]), None),
                (None, Some(&b[..])),
                (Some(&w[..]), Some(&b[..])),
            ] {
                let f_ser = fwd(spec, s, eps, &x, wo, bo, Exec::serial(), 1);
                let dx_ser = vjp_in(spec, s, &x, &f_ser, wo, &dy, Exec::serial(), 1);

                let mut e1 = Exec::new(&pool1, 1).unwrap();
                let root1 = e1.ledger_root().unwrap();
                // Even with oversized scratch, width == 1 must not enter split flat passes.
                let f1 = fwd(spec, s, eps, &x, wo, bo, e1.reborrow(), 4);
                let dx1 = vjp_in(spec, s, &x, &f_ser, wo, &dy, e1, 4);
                assert_eq!(
                    threadteam::ledger::installs(root1),
                    0,
                    "width==1 must not fan out for {s:?} {spec:?}"
                );
                let tag = format!("{s:?} {spec:?} w={} b={}", wo.is_some(), bo.is_some());
                assert_bits_eq(&f1.y, &f_ser.y, &format!("w1 fwd y {tag}"));
                assert_bits_eq(&f1.inv, &f_ser.inv, &format!("w1 fwd inv {tag}"));
                if spec.center {
                    assert_bits_eq(&f1.mean, &f_ser.mean, &format!("w1 fwd mean {tag}"));
                }
                assert_bits_eq(&dx1, &dx_ser, &format!("w1 vjp {tag}"));

                let mut e4 = Exec::new(&pool4, 4).unwrap();
                let f4 = fwd(spec, s, eps, &x, wo, bo, e4.reborrow(), 4);
                let dx4 = vjp_in(spec, s, &x, &f_ser, wo, &dy, e4, 4);
                assert_bits_eq(&f4.y, &f_ser.y, &format!("w4 fwd y {tag}"));
                assert_bits_eq(&f4.inv, &f_ser.inv, &format!("w4 fwd inv {tag}"));
                if spec.center {
                    assert_bits_eq(&f4.mean, &f_ser.mean, &format!("w4 fwd mean {tag}"));
                }
                assert_bits_eq(&dx4, &dx_ser, &format!("w4 vjp {tag}"));
            }
        }
    }
}

#[test]
fn long_row_width1_stays_whole_unit_and_matches_bits_f32() {
    long_row_width1_stays_whole_unit_and_matches_bits::<f32>();
}

#[test]
fn long_row_width1_stays_whole_unit_and_matches_bits_f64() {
    long_row_width1_stays_whole_unit_and_matches_bits::<f64>();
}

/// The long-row thread split starts only above `ROW_SPLIT_MIN_BYTES`: at the
/// threshold the call stays on the whole-unit path (zero pool installs), one
/// element above it fans out, and both match `Exec::serial()` bit for bit.
fn long_row_split_threshold_boundary<T: F>() {
    let split = split_min_elems::<T>();
    let pool = zero_cost_pool(4);
    for (n, splits) in [(split, false), (split + 1, true)] {
        let s = shape(1, n, 1);
        let x = conv::<T>(&rand(n, 0x661, 2.0));
        let dy = conv::<T>(&rand(n, 0x662, 1.0));
        let eps = T::f(1e-5);
        for spec in [LN, RMS] {
            let f_ser = fwd(spec, s, eps, &x, None, None, Exec::serial(), 1);
            let dx_ser = vjp_in(spec, s, &x, &f_ser, None, &dy, Exec::serial(), 1);
            let mut exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            let f4 = fwd(spec, s, eps, &x, None, None, exec.reborrow(), 4);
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
            assert_bits_eq(&f4.y, &f_ser.y, &format!("threshold fwd y n={n} {spec:?}"));
            assert_bits_eq(
                &f4.inv,
                &f_ser.inv,
                &format!("threshold fwd inv n={n} {spec:?}"),
            );
            let dx4 = vjp_in(spec, s, &x, &f_ser, None, &dy, exec, 4);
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

/// Bitwise (`to_bits()`) thread-count invariance across `Exec::serial()`, 1, 2, 4 and 8 threads
/// for `norm_row_vjp_params` across single-chunk (`outer <= PARAM_CHUNK`), few-chunk
/// (`1 < chunks < budget`), and many-chunk shapes, contiguous and tiled, LayerNorm and RMSNorm,
/// and every `(dweight, dbias)` output combination.
fn param_vjp_bitwise_thread_invariance<T: F>() {
    let pool1 = zero_cost_pool(1);
    let pool8 = zero_cost_pool(8);
    let shapes = [
        (shape(1, 16, 16), false),   // 16x16 axis 0 (single chunk, < COLUMN_BLOCK)
        (shape(1, 32, 300), false),  // multi-chunk, narrow axis (< COLUMN_BLOCK) stays serial
        (shape(16, 16, 1), true),    // 16x16 axis 1 (single chunk, tiled)
        (shape(128, 128, 1), true),  // tiled single chunk (mirrors 1024x1024 axis 1)
        (shape(1, 4096, 4), true),   // contiguous single chunk (mirrors 262144x4 axis 0)
        (shape(1, 8192, 1), true),   // single long row (mirrors 1048576x1 axis 0)
        (shape(1, 256, 200), true),  // 2 chunks (< 8 threads), contiguous
        (shape(1, 300, 300), true),  // 3 chunks (< 8 threads), non-power-of-two width
        (shape(16, 64, 200), true),  // 2 chunks (< 8 threads), tiled
        (shape(1, 128, 1024), true), // 8 chunks (>= 8 threads), contiguous (2 column blocks)
        (shape(1, 512, 1024), true), // 8 chunks (>= 8 threads), contiguous (8 column blocks)
        (shape(16, 64, 1024), true), // 8 chunks (>= 8 threads), tiled
    ];
    for (s, expect_fanout) in shapes {
        let len = s.inner * s.axis_len * s.outer;
        let rows = s.inner * s.outer;
        let x = conv::<T>(&rand(len, (len as u64) ^ 0x6441, 2.5));
        let dy = conv::<T>(&rand(len, (len as u64) ^ 0x6442, 1.2));
        let mean = conv::<T>(&rand(rows, (rows as u64) ^ 0x6443, 0.5));
        let inv: Vec<T> = rand(rows, (rows as u64) ^ 0x6444, 0.5)
            .into_iter()
            .map(|v| T::f(1.0 + v.abs()))
            .collect();
        let stats = NormStatsRef {
            mean: Some(&mean),
            inv: &inv,
        };
        let run = |spec: NormRow, want_w: bool, want_b: bool, exec: Exec<'_>| -> (Vec<T>, Vec<T>) {
            let budget = exec.budget().get();
            let mut dw = vec![T::f(9.0); s.axis_len];
            let mut db = vec![T::f(9.0); s.axis_len];
            let mut sc = uninit::<T>(norm_row_scratch_len::<T>(
                spec,
                s,
                NormEntry::VjpParams,
                budget,
            ));
            norm_row_vjp_params(
                spec,
                s,
                &x,
                stats,
                &dy,
                want_w.then_some(&mut dw[..]),
                want_b.then_some(&mut db[..]),
                &mut sc,
                exec,
            )
            .unwrap();
            (dw, db)
        };
        for spec in [LN, RMS] {
            for (want_w, want_b) in [(true, true), (true, false), (false, true)] {
                let (dw_ser, db_ser) = run(spec, want_w, want_b, Exec::serial());
                // 1-thread pool must stay serial (zero pool installs) and match bits.
                let e1 = Exec::new(&pool1, 1).unwrap();
                let root1 = e1.ledger_root().unwrap();
                let (dw1, db1) = run(spec, want_w, want_b, e1);
                assert_eq!(
                    threadteam::ledger::installs(root1),
                    0,
                    "param vjp width==1 must not fan out for {s:?} {spec:?}"
                );
                let tag = format!("{s:?} {spec:?} w={want_w} b={want_b}");
                if want_w {
                    assert_bits_eq(&dw1, &dw_ser, &format!("w1 dw {tag}"));
                }
                if want_b {
                    assert_bits_eq(&db1, &db_ser, &format!("w1 db {tag}"));
                }
                for nt in [2usize, 4, 8] {
                    let exec = Exec::new(&pool8, nt).unwrap();
                    let root = exec.ledger_root().unwrap();
                    let (dwn, dbn) = run(spec, want_w, want_b, exec);
                    if expect_fanout {
                        assert!(
                            threadteam::ledger::installs(root) > 0,
                            "param vjp {tag} nt={nt} must fan out"
                        );
                    }
                    if want_w {
                        assert_bits_eq(&dwn, &dw_ser, &format!("nt={nt} dw {tag}"));
                    }
                    if want_b {
                        assert_bits_eq(&dbn, &db_ser, &format!("nt={nt} db {tag}"));
                    }
                }
            }
        }
    }
}

#[test]
fn param_vjp_bitwise_thread_invariance_f32() {
    param_vjp_bitwise_thread_invariance::<f32>();
}

#[test]
fn param_vjp_bitwise_thread_invariance_f64() {
    param_vjp_bitwise_thread_invariance::<f64>();
}

/// Confirm the issue #644 shapes (`[1024, 1024]` axis 1, `[262144, 4]` axis 0, and a long
/// single row) fan out in `norm_row_vjp_params` and match `Exec::serial()` bit for bit.
#[test]
fn param_vjp_single_chunk_large_shapes_fan_out_and_match_serial_bits() {
    let pool = zero_cost_pool(8);
    for s in [
        shape(1024, 1024, 1), // [1024, 1024] axis 1 (outer = 1)
        shape(1, 262_144, 4), // [262144, 4] axis 0 (outer = 4)
        shape(1, 262_144, 1), // long single row (outer = 1)
    ] {
        let len = s.inner * s.axis_len * s.outer;
        let rows = s.inner * s.outer;
        let x = conv::<f32>(&rand(len, (len as u64) ^ 0x644a, 2.0));
        let dy = conv::<f32>(&rand(len, (len as u64) ^ 0x644b, 1.0));
        let mean = conv::<f32>(&rand(rows, (rows as u64) ^ 0x644c, 0.3));
        let inv: Vec<f32> = rand(rows, (rows as u64) ^ 0x644d, 0.5)
            .into_iter()
            .map(|v| (1.0 + v.abs()) as f32)
            .collect();
        let f = Fwd {
            y: Vec::new(),
            mean,
            inv,
        };
        assert_eq!(
            norm_row_scratch_len::<f32>(LN, s, NormEntry::VjpParams, 8),
            2 * s.axis_len
        );
        for spec in [LN, RMS] {
            let (dw1, db1) = vjp_par(spec, s, &x, &f, &dy, Exec::serial());
            let exec = Exec::new(&pool, 8).unwrap();
            let root = exec.ledger_root().unwrap();
            let (dw8, db8) = vjp_par(spec, s, &x, &f, &dy, exec);
            assert!(
                threadteam::ledger::installs(root) > 0,
                "param vjp {s:?} {spec:?} must fan out"
            );
            assert_bits_eq(&dw8, &dw1, &format!("large dw {s:?} {spec:?}"));
            assert_bits_eq(&db8, &db1, &format!("large db {s:?} {spec:?}"));
        }
    }
}

/// Negative zero (`-0.0`) inputs stay bitwise identical across `Exec::serial()` and 4 threads
/// (both single-chunk and multi-chunk, contiguous and tiled).
#[test]
fn param_vjp_negative_zero_bitwise() {
    let pool = zero_cost_pool(4);
    for s in [
        shape(1, 130, 1),
        shape(1, 130, 4),
        shape(1, 130, PARAM_CHUNK + 2),
        shape(16, 16, 1),
        shape(16, 16, PARAM_CHUNK + 2),
    ] {
        let len = s.inner * s.axis_len * s.outer;
        let rows = s.inner * s.outer;
        let x = vec![-0.0_f64; len];
        let dy = vec![-0.0_f64; len];
        let f = Fwd {
            y: Vec::new(),
            mean: vec![0.0_f64; rows],
            inv: vec![1.0_f64; rows],
        };
        for spec in [LN, RMS] {
            let (dw1, db1) = vjp_par(spec, s, &x, &f, &dy, Exec::serial());
            let exec = Exec::new(&pool, 4).unwrap();
            let (dw4, db4) = vjp_par(spec, s, &x, &f, &dy, exec);
            assert_bits_eq(&dw4, &dw1, &format!("-0.0 dw {s:?} {spec:?}"));
            assert_bits_eq(&db4, &db1, &format!("-0.0 db {s:?} {spec:?}"));
            // Every sum starts from `+0.0`, so `-0.0` sums normalize to `+0.0`.
            assert!(dw1.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));
            assert!(db1.iter().all(|v| v.to_bits() == 0.0_f64.to_bits()));
        }
    }
}

/// Non-finite inputs (`+inf`, `-inf`, `NaN`, and combinations producing `NaN` such as
/// `0.0 * inf` and `inf + (-inf)`) match across `Exec::serial()` and 1, 2, 4, 8 threads:
/// finite, signed-zero, and infinite outputs are bit-identical, and `NaN` positions match
/// identically (IEEE 754 / Rust does not guarantee canonical `NaN` bit payloads across all
/// targets/codegen).
fn param_vjp_non_finite_thread_invariance<T: F>() {
    let pool1 = zero_cost_pool(1);
    let pool8 = zero_cost_pool(8);
    let shapes = [
        shape(1, 130, 1),
        shape(1, 130, 4),
        shape(1, 130, PARAM_CHUNK + 5),
        shape(16, 16, 1),
        shape(16, 16, PARAM_CHUNK + 5),
    ];
    let inf = T::f(f64::INFINITY);
    let ninf = T::f(f64::NEG_INFINITY);
    let nan = T::f(f64::NAN);
    for s in shapes {
        let len = s.inner * s.axis_len * s.outer;
        let rows = s.inner * s.outer;
        let mut x = conv::<T>(&rand(len, (len as u64) ^ 0x7001, 2.0));
        let mut dy = conv::<T>(&rand(len, (len as u64) ^ 0x7002, 1.0));
        let mean = conv::<T>(&rand(rows, (rows as u64) ^ 0x7003, 0.5));
        let inv: Vec<T> = rand(rows, (rows as u64) ^ 0x7004, 0.5)
            .into_iter()
            .map(|v| T::f(1.0 + v.abs()))
            .collect();
        // Inject distinct non-finite cases into separate parameter entries `j` while leaving other
        // entries finite.
        let at = |i: usize, j: usize, o: usize| i + s.inner * (j + s.axis_len * o);
        x[at(0, 0, 0)] = inf;
        dy[at(0, 0, 0)] = T::f(1.0);
        x[at(0, 1, 0)] = ninf;
        dy[at(0, 1, 0)] = T::f(1.0);
        x[at(0, 2, 0)] = nan;
        dy[at(0, 3, 0)] = inf;
        x[at(0, 3, 0)] = T::f(0.0);
        dy[at(0, 4, 0)] = nan;
        if s.outer > 1 {
            // `inf + (-inf)` across slabs / chunks for parameter entry 5.
            dy[at(0, 5, 0)] = inf;
            dy[at(0, 5, s.outer - 1)] = ninf;
        }
        let f = Fwd {
            y: Vec::new(),
            mean,
            inv,
        };
        let assert_non_finite_eq = |got: &[T], want: &[T], tag: &str| {
            assert_eq!(got.len(), want.len(), "{tag}");
            for (k, (&a, &b)) in got.iter().zip(want).enumerate() {
                if b.to().is_nan() {
                    assert!(a.to().is_nan(), "{tag}[{k}]: expected NaN, got {a:?}");
                } else {
                    assert_eq!(
                        a.bits(),
                        b.bits(),
                        "{tag}[{k}]: bits differ ({a:?} vs {b:?})"
                    );
                }
            }
        };
        for spec in [LN, RMS] {
            let (dw_ser, db_ser) = vjp_par(spec, s, &x, &f, &dy, Exec::serial());
            assert!(dw_ser[0].to().is_infinite());
            assert!(dw_ser[1].to().is_infinite());
            assert!(dw_ser[2].to().is_nan());
            if !spec.center {
                assert!(dw_ser[3].to().is_nan());
            }
            assert!(db_ser[4].to().is_nan());
            if s.outer > 1 {
                assert!(db_ser[5].to().is_nan());
            }
            // Spot-check that unrelated finite entries remain finite.
            assert!(dw_ser[s.axis_len - 1].to().is_finite());
            assert!(db_ser[s.axis_len - 1].to().is_finite());
            let e1 = Exec::new(&pool1, 1).unwrap();
            let (dw1, db1) = vjp_par(spec, s, &x, &f, &dy, e1);
            assert_non_finite_eq(&dw1, &dw_ser, &format!("w1 dw {s:?} {spec:?}"));
            assert_non_finite_eq(&db1, &db_ser, &format!("w1 db {s:?} {spec:?}"));
            for nt in [2usize, 4, 8] {
                let exec = Exec::new(&pool8, nt).unwrap();
                let (dwn, dbn) = vjp_par(spec, s, &x, &f, &dy, exec);
                assert_non_finite_eq(&dwn, &dw_ser, &format!("nt={nt} dw {s:?} {spec:?}"));
                assert_non_finite_eq(&dbn, &db_ser, &format!("nt={nt} db {s:?} {spec:?}"));
            }
        }
    }
}

#[test]
fn param_vjp_non_finite_thread_invariance_f32() {
    param_vjp_non_finite_thread_invariance::<f32>();
}

#[test]
fn param_vjp_non_finite_thread_invariance_f64() {
    param_vjp_non_finite_thread_invariance::<f64>();
}

/// `norm_row_scratch_len` for `NormEntry::VjpParams`: `0` when empty (`outer == 0`), and
/// `2 * ceil(outer / PARAM_CHUNK) * axis_len` for `outer > 0`.
#[test]
fn param_vjp_scratch_len_boundary() {
    let s0 = shape(4, 17, 0);
    assert_eq!(
        norm_row_scratch_len::<f32>(LN, s0, NormEntry::VjpParams, 8),
        0
    );
    for outer in [1, 4, PARAM_CHUNK - 1, PARAM_CHUNK] {
        let s = shape(4, 17, outer);
        assert_eq!(
            norm_row_scratch_len::<f32>(LN, s, NormEntry::VjpParams, 8),
            2 * 17,
            "outer={outer}"
        );
        assert_eq!(
            norm_row_scratch_len::<f64>(RMS, s, NormEntry::VjpParams, 1),
            2 * 17,
            "outer={outer}"
        );
    }
    let s2 = shape(4, 17, PARAM_CHUNK + 1);
    assert_eq!(
        norm_row_scratch_len::<f32>(LN, s2, NormEntry::VjpParams, 8),
        2 * 2 * 17
    );
    let s3 = shape(1, 8, 300);
    assert_eq!(
        norm_row_scratch_len::<f64>(RMS, s3, NormEntry::VjpParams, 4),
        3 * 8 * 2
    );
}

// -------------------------------------------------------------------------- errors

#[test]
fn errors_and_empty_calls() {
    let s = shape(2, 3, 1);
    let x = [0.5; 6];
    let mut y = uninit::<f64>(6);
    let mut sc = uninit::<f64>(64);
    let ex = Exec::serial;
    let lm = |name, expected, got| {
        Err(NormError::LengthMismatch {
            name,
            expected,
            got,
        })
    };
    assert_eq!(
        norm_row_forward(LN, s, 0.0, &x[..5], None, None, &mut y, None, &mut sc, ex()),
        lm("x", 6, 5)
    );
    assert_eq!(
        norm_row_forward(
            LN,
            s,
            0.0,
            &x,
            Some(&[1.0]),
            None,
            &mut y,
            None,
            &mut sc,
            ex()
        ),
        lm("weight", 3, 1)
    );
    let mut inv = [0.0; 1];
    let st = NormStats {
        mean: None,
        inv: &mut inv,
    };
    assert_eq!(
        norm_row_forward(LN, s, 0.0, &x, None, None, &mut y, Some(st), &mut sc, ex()),
        lm("inv", 2, 1)
    );
    assert_eq!(
        norm_row_forward(LN, s, 0.0, &x, None, None, &mut y, None, &mut sc[..3], ex()),
        Err(NormError::ScratchTooSmall { need: 4, got: 3 })
    );
    let inv = [1.0; 2];
    let st = NormStatsRef {
        mean: None,
        inv: &inv,
    };
    // LayerNorm VJPs need the means; RMSNorm ignores them.
    assert_eq!(
        norm_row_vjp_input(LN, s, &x, st, None, &x, &mut y, &mut sc, ex()),
        lm("mean", 2, 0)
    );
    assert_eq!(
        norm_row_vjp_input(RMS, s, &x, st, None, &x, &mut y, &mut sc, ex()),
        Ok(())
    );
    let mut dw = [0.0; 3];
    assert_eq!(
        norm_row_vjp_params(RMS, s, &x, st, &x, Some(&mut dw), None, &mut sc[..0], ex()),
        Err(NormError::ScratchTooSmall { need: 3, got: 0 })
    );
    // Multiple chunks (`outer > PARAM_CHUNK`) require `chunks * axis_len * planes` scratch.
    let s_multi = shape(1, 3, PARAM_CHUNK + 1);
    let x_multi = vec![0.5; 3 * (PARAM_CHUNK + 1)];
    let inv_multi = vec![1.0; PARAM_CHUNK + 1];
    let st_multi = NormStatsRef {
        mean: None,
        inv: &inv_multi,
    };
    let mut db_multi = [0.0; 3];
    assert_eq!(
        norm_row_vjp_params(
            RMS,
            s_multi,
            &x_multi,
            st_multi,
            &x_multi,
            Some(&mut dw),
            None,
            &mut sc[..5],
            ex()
        ),
        Err(NormError::ScratchTooSmall { need: 6, got: 5 })
    );
    assert_eq!(
        norm_row_vjp_params(
            RMS,
            s_multi,
            &x_multi,
            st_multi,
            &x_multi,
            Some(&mut dw),
            Some(&mut db_multi),
            &mut sc[..11],
            ex()
        ),
        Err(NormError::ScratchTooSmall { need: 12, got: 11 })
    );
    assert!(matches!(
        norm_row_forward(
            LN,
            shape(usize::MAX, 2, 1),
            0.0,
            &x,
            None,
            None,
            &mut y,
            None,
            &mut sc,
            ex()
        ),
        Err(NormError::SizeOverflow { .. })
    ));
    // `axis_len == 0`: `Ok`, statistics of an empty row are NaN.
    let (mut m, mut iv) = ([0.0; 2], [0.0; 2]);
    let st = NormStats {
        mean: Some(&mut m),
        inv: &mut iv,
    };
    let z = shape(2, 0, 1);
    assert_eq!(
        norm_row_forward(
            LN,
            z,
            0.0,
            &[],
            None,
            None,
            &mut [],
            Some(st),
            &mut [],
            ex()
        ),
        Ok(())
    );
    assert!(m.iter().chain(&iv).all(|v| v.is_nan()));
    // No rows: the parameter gradients are zero sums, overwritten.
    let z = shape(0, 3, 4);
    let mut db = [5.0; 3];
    let st = NormStatsRef {
        mean: Some(&[]),
        inv: &[],
    };
    assert_eq!(
        norm_row_vjp_params(LN, z, &[], st, &[], None, Some(&mut db), &mut [], ex()),
        Ok(())
    );
    assert_eq!(db, [0.0; 3]);
    assert_eq!(
        norm_row_scratch_len::<f64>(LN, z, NormEntry::VjpParams, 1),
        0
    );
}
