//! Values and one directional derivative through a small SiLU network, then the reverse of a row
//! normalization whose density depends on the same distances. Existing calls only, no model file.
//!
//! The caller owns the matrix products, the activation scale, the density `tanh(v^2)` and its
//! derivative. `strided-nn` supplies SiLU with its derivative; `strided-basic` supplies the
//! updates, the row scale and the dot product.
//!
//! `cargo run -p strided-nn --example radial_tangent_and_row_norm`

use strided_basic::{
    axpby, conj_dot, map_update_into, zip_update2_into, Exec, Identity, StridedView, StridedViewMut,
};
use strided_nn::activation::{scratch_len, silu_forward_f64};

type Error = Box<dyn std::error::Error>;

const EDGES: usize = 6;
/// Receiver of each edge.
const RECEIVER: [usize; EDGES] = [0, 0, 1, 1, 1, 2];
const ROWS: usize = 3;
const FEATURES: usize = 4;
const HIDDEN: usize = 8;
const CHANNELS: usize = 5;
const SCALE: f64 = 1.25;

/// Radial features of distance `r` and their derivative, column-major `[FEATURES, EDGES]`.
fn features(r: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k = |i: usize| 0.5 * (i % FEATURES + 1) as f64;
    let n = FEATURES * EDGES;
    (
        (0..n).map(|i| (k(i) * r[i / FEATURES]).sin()).collect(),
        (0..n)
            .map(|i| k(i) * (k(i) * r[i / FEATURES]).cos())
            .collect(),
    )
}

/// `out[:, e] = a * h[:, e]` for a column-major `a` of `h`'s row count columns.
fn apply(a: &[f64], h: &[f64], inputs: usize, outputs: usize) -> Result<Vec<f64>, Error> {
    let mut out = vec![0.0; h.len() / inputs * outputs];
    for (h, out) in h.chunks(inputs).zip(out.chunks_mut(outputs)) {
        for (&h, a) in h.iter().zip(a.chunks(outputs)) {
            axpby(h, a, 1.0, out)?;
        }
    }
    Ok(out)
}

struct Radial {
    /// Messages `w` and their derivative with respect to each distance, `[CHANNELS, EDGES]`.
    w: Vec<f64>,
    dw: Vec<f64>,
    /// `v = b . f` and `dv = b . f'` per edge, for the density.
    v: Vec<f64>,
    dv: Vec<f64>,
}

fn radial(r: &[f64]) -> Result<Radial, Error> {
    let weights = |n: usize, f: f64| -> Vec<f64> { (0..n).map(|i| (i as f64 * f).sin()).collect() };
    let first = weights(HIDDEN * FEATURES, 1.1);
    let last = weights(CHANNELS * HIDDEN, 0.7);
    let density = weights(FEATURES, 0.9);
    let (f, df) = features(r);

    // u = h A and du = h' A with the same matrix.
    let u = apply(&first, &f, FEATURES, HIDDEN)?;
    let du = apply(&first, &df, FEATURES, HIDDEN)?;

    // y = SCALE * silu(u); dy receives silu'(u), then SCALE * du multiplies it in place, so no
    // separate derivative array is needed.
    let n = u.len();
    let (mut y, mut dy) = (vec![0.0; n], vec![0.0; n]);
    let mut scratch = vec![0.0; scratch_len(n, 1)];
    silu_forward_f64(&u, &mut y, Some(&mut dy), &mut scratch, Exec::serial())?;
    map_update_into::<_, Identity>(
        &mut StridedViewMut::new(&mut y, &[n], &[1], 0)?,
        |y| y * SCALE,
        Exec::serial(),
    )?;
    zip_update2_into::<_, _, Identity, Identity>(
        &mut StridedViewMut::new(&mut dy, &[n], &[1], 0)?,
        &StridedView::<_>::new(&du, &[n], &[1], 0)?,
        |slope, du| slope * (SCALE * du),
        Exec::serial(),
    )?;

    let dots = |f: &[f64]| -> Result<Vec<f64>, Error> {
        f.chunks(FEATURES)
            .map(|f| Ok(conj_dot(&density, f)?))
            .collect()
    };
    Ok(Radial {
        w: apply(&last, &y, HIDDEN, CHANNELS)?,
        dw: apply(&last, &dy, HIDDEN, CHANNELS)?,
        v: dots(&f)?,
        dv: dots(&df)?,
    })
}

/// `z = m / (1 + rho)` per receiver, with `m = sum_e w_e` and `rho = sum_e tanh(v_e^2)`.
/// Returns `z` and `1 / (1 + rho)`.
fn normalized(radial: &Radial) -> Result<(Vec<f64>, [f64; ROWS]), Error> {
    let mut m = vec![0.0; ROWS * CHANNELS];
    let mut rho = [0.0; ROWS];
    for (e, &row) in RECEIVER.iter().enumerate() {
        let w = &radial.w[e * CHANNELS..(e + 1) * CHANNELS];
        axpby(1.0, w, 1.0, &mut m[row * CHANNELS..(row + 1) * CHANNELS])?;
        rho[row] += (radial.v[e] * radial.v[e]).tanh();
    }
    let inv = rho.map(|rho| 1.0 / (1.0 + rho));
    let mut z = vec![0.0; m.len()];
    for ((m, z), &inv) in m.chunks(CHANNELS).zip(z.chunks_mut(CHANNELS)).zip(&inv) {
        axpby(inv, m, 0.0, z)?;
    }
    Ok((z, inv))
}

/// `loss = bar_z . z`, a fixed upstream gradient.
fn loss(r: &[f64], bar_z: &[f64]) -> Result<f64, Error> {
    Ok(conj_dot(bar_z, &normalized(&radial(r)?)?.0)?)
}

fn main() -> Result<(), Error> {
    let r = [1.1, 1.7, 0.9, 2.2, 1.4, 1.9];
    let bar_z: Vec<f64> = (0..ROWS * CHANNELS)
        .map(|i| (i as f64 * 0.6).cos())
        .collect();

    let radial = radial(&r)?;
    let (z, inv) = normalized(&radial)?;

    // Reverse of the normalization, one row at a time: bar_m = bar_z * inv and
    // bar_rho = -bar_m . z while the row is still in cache.
    let mut bar_m = vec![0.0; z.len()];
    let mut bar_rho = [0.0; ROWS];
    for row in 0..ROWS {
        let span = row * CHANNELS..(row + 1) * CHANNELS;
        axpby(inv[row], &bar_z[span.clone()], 0.0, &mut bar_m[span.clone()])?;
        bar_rho[row] = -conj_dot(&bar_m[span.clone()], &z[span])?;
    }

    for (e, &row) in RECEIVER.iter().enumerate() {
        let (v, dv) = (radial.v[e], radial.dv[e]);
        let t = (v * v).tanh();
        let message = conj_dot(
            &bar_m[row * CHANNELS..(row + 1) * CHANNELS],
            &radial.dw[e * CHANNELS..(e + 1) * CHANNELS],
        )?;
        let bar_r = message + bar_rho[row] * (1.0 - t * t) * 2.0 * v * dv;

        let h = 1e-5;
        let at = |step: f64| {
            let mut r = r;
            r[e] += step;
            loss(&r, &bar_z)
        };
        let fd = (at(h)? - at(-h)?) / (2.0 * h);
        println!("edge {e}: d loss / d r = {bar_r:+.9}  finite difference {fd:+.9}");
        assert!((bar_r - fd).abs() <= 1e-7 * (1.0 + bar_r.abs()));
    }
    Ok(())
}
