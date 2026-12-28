//! Sparse message passing and an explicit fused VJP over public APIs.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p strided-multilinear --example sparse_message_vjp
//! ```
//!
//! The example builds two plans for `[batch, segments, lanes]` buffers:
//!
//! * forward: `h[recv] += c * x[src] * Y[edge] * W[edge]` over four segment
//!   paths, scattering into receiver runs;
//! * explicit fused VJP: `grad_x`, `grad_Y` and `grad_W` in one plan over the
//!   same edges, scattering `grad_x` into source runs.
//!
//! `grad_x[src]` sums every edge whose sender is `src`, while `grad_Y` and
//! `grad_W` stay batched per edge. The fixture in `fixture.rs` keeps the inputs,
//! scalar reference, expected results and tolerances reusable by another
//! implementation. A second edge ordering runs through the same plans and
//! scratch buffers with the topology refreshed in place.

mod fixture;

fn main() {
    match fixture::verify() {
        Ok(report) => {
            println!("sparse message + explicit fused VJP: all checks passed");
            println!(
                "  forward scratch reused: {} elements, capacity {}",
                report.forward_scratch_elems, report.forward_scratch_capacity
            );
            println!(
                "  fused VJP scratch reused: {} elements, capacity {}",
                report.fused_vjp_scratch_elems, report.fused_vjp_scratch_capacity
            );
            println!("  max |executor - scalar reference| (h, grad_x, grad_y, grad_w):");
            println!("    graph A: {:?}", report.max_errors_a);
            println!("    graph B: {:?}", report.max_errors_b);
            println!(
                "  directional finite difference vs analytic VJP: graph A {:?}, graph B {:?}",
                report.finite_difference_a, report.finite_difference_b
            );
            println!("  grad_x contributions that sum at each sender:");
            for (sender, edges) in report.sender_edges.iter().enumerate() {
                let note = if edges.len() > 1 {
                    " (summed in grad_x)"
                } else {
                    ""
                };
                println!("    sender {sender}: edges {edges:?}{note}");
            }
            println!(
                "  tolerances: reference {}, finite difference {} (eps {})",
                fixture::TOLERANCE,
                fixture::FINITE_DIFFERENCE_TOLERANCE,
                fixture::FINITE_DIFFERENCE_EPSILON,
            );
        }
        Err(error) => {
            eprintln!("sparse message example failed: {error}");
            std::process::exit(1);
        }
    }
}
