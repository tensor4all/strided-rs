//! Runnable consumer of the two strided-rs#669 compositions, with no checkpoint or model
//! dependency.
//!
//! Two small MLPs of shape `10 -> 64 -> 64 -> 64 -> 512` and
//! `10 -> 64 -> 64 -> 64 -> 1280` run a forward value and an incoming tangent through the
//! hidden scaled-SiLU layers (`y = scale * SiLU(u)`, `dy = scale * SiLU'(u) * du`). The
//! final linear projection is separate. Then one row-normalization stage computes
//! `z = m / (1 + rho)`, `bar_m = bar_z / (1 + rho)` and `bar_rho = -dot(bar_m, z)`, and the
//! caller applies its own density derivative. All matrices are column-major.
//!
//! ```text
//! cargo run -p strided-nn --example radial_stage
//! ```

use strided_basic::{axpby, conj_dot, Exec};
use strided_nn::activation::{scratch_len, silu_forward_f64};

fn fill(n: usize, seed: u64, scale: f64) -> Vec<f64> {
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

/// Column-major `[batch, out] = [batch, input] * [input, out]`, built from the existing
/// strided-basic column axpy primitive (`y_col = alpha * x_col + beta * y_col`).
fn matmul_col_major(batch: usize, input: usize, out: usize, x: &[f64], a: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), batch * input);
    assert_eq!(a.len(), input * out);
    assert_eq!(y.len(), batch * out);
    for j in 0..out {
        let y_col = &mut y[j * batch..(j + 1) * batch];
        for k in 0..input {
            let x_col = &x[k * batch..(k + 1) * batch];
            let alpha = a[k + input * j];
            let beta = if k == 0 { 0.0 } else { 1.0 };
            axpby(alpha, x_col, beta, y_col).unwrap();
        }
    }
}

/// Public composition for one hidden layer: `silu_forward` caches the derivative, then the
/// caller scales the values and multiplies the derivative by `scale * du`.
#[allow(clippy::too_many_arguments)]
fn hidden_layer(
    batch: usize,
    input: usize,
    out: usize,
    x: &[f64],
    dx: &[f64],
    a: &[f64],
    scale: f64,
    exec: Exec<'_>,
) -> (Vec<f64>, Vec<f64>) {
    let mut u = vec![0.0; batch * out];
    let mut du = vec![0.0; batch * out];
    matmul_col_major(batch, input, out, x, a, &mut u);
    matmul_col_major(batch, input, out, dx, a, &mut du);

    let n = u.len();
    let mut y = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut scratch = vec![0.0; scratch_len(n, 1)];
    silu_forward_f64(&u, &mut y, Some(&mut d), &mut scratch, exec).unwrap();
    let mut dy = vec![0.0; n];
    for i in 0..n {
        y[i] *= scale;
        dy[i] = d[i] * (scale * du[i]);
    }
    (y, dy)
}

fn run_mlp(batch: usize, final_width: usize) {
    let mut exec = Exec::serial();
    let (d0, d1, d2, d3) = (10, 64, 64, 64);
    let w0 = fill(d0 * d1, 1, 0.35);
    let w1 = fill(d1 * d2, 2, 0.35);
    let w2 = fill(d2 * d3, 3, 0.35);
    let w3 = fill(d3 * final_width, 4, 0.20);
    let x = fill(batch * d0, 5, 1.5);
    let dx = fill(batch * d0, 6, 0.5);
    let scale = 1.25;

    let (mut y, mut dy) = hidden_layer(batch, d0, d1, &x, &dx, &w0, scale, exec.reborrow());
    (y, dy) = hidden_layer(batch, d1, d2, &y, &dy, &w1, scale, exec.reborrow());
    (y, dy) = hidden_layer(batch, d2, d3, &y, &dy, &w2, scale, exec.reborrow());
    // The final linear projection is separate and carries the tangent to W'.
    let mut out = vec![0.0; batch * final_width];
    let mut dout = vec![0.0; batch * final_width];
    matmul_col_major(batch, d3, final_width, &y, &w3, &mut out);
    matmul_col_major(batch, d3, final_width, &dy, &w3, &mut dout);
    assert!(out.iter().chain(&dout).all(|v| v.is_finite()));
    let norm = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    let dnorm = dout.iter().map(|v| v * v).sum::<f64>().sqrt();
    println!("MLP 10->64->64->64->{final_width} batch={batch}: ||W||={norm:.6} ||W'||={dnorm:.6}");
}

fn row_stage() {
    let (rows, width) = (4usize, 128usize);
    let n = rows * width;
    let m = fill(n, 7, 1.0);
    let rho: Vec<f64> = (0..rows).map(|r| 0.5 + 0.25 * r as f64).collect();
    let inv: Vec<f64> = rho.iter().map(|&v| 1.0 / (1.0 + v)).collect();
    let mut z = vec![0.0; n];
    for (r, &inv_r) in inv.iter().enumerate() {
        let span = r * width..(r + 1) * width;
        axpby(inv_r, &m[span.clone()], 0.0, &mut z[span]).unwrap();
    }
    let bar_z = fill(n, 8, 1.0);
    let mut bar_m = vec![0.0; n];
    let mut bar_rho = vec![0.0; rows];
    for (r, &inv_r) in inv.iter().enumerate() {
        let span = r * width..(r + 1) * width;
        axpby(inv_r, &bar_z[span.clone()], 0.0, &mut bar_m[span.clone()]).unwrap();
        bar_rho[r] = -conj_dot(&bar_m[span.clone()], &z[span]).unwrap();
    }
    // Caller-owned density derivative: bar_r = bar_rho * (1 - tanh(v^2)^2) * 2 v v'.
    let (v, vp): (Vec<f64>, Vec<f64>) = (fill(rows, 9, 1.0), fill(rows, 10, 0.5));
    let bar_r: Vec<f64> = (0..rows)
        .map(|r| {
            let t = (v[r] * v[r]).tanh();
            bar_rho[r] * (1.0 - t * t) * 2.0 * v[r] * vp[r]
        })
        .collect();
    assert!(bar_m.iter().chain(&bar_r).all(|v| v.is_finite()));
    println!(
        "rows={rows} width={width}: bar_rho={:?} bar_r_sum={:.6}",
        bar_rho,
        bar_r.iter().sum::<f64>()
    );
}

fn main() {
    run_mlp(4, 512);
    run_mlp(4, 1280);
    row_stage();
}
