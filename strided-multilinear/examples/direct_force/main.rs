//! Direct force VJP on the existing sparse-multilinear executor.
//!
//! Run with:
//!
//! ```sh
//! cargo run -p strided-multilinear --example direct_force
//! ```
//!
//! For a fixed output cotangent `bar_M`, this computes `bar_X`, `bar_Y` and the
//! W-mediated scalar `bar_r` in one plan over the sender runs. `W'` is an input;
//! the per-edge `bar_W` tensor of the split descriptor is never allocated. The
//! split descriptor (`bar_X`, `bar_Y`, `bar_W` followed by a dot with `W'`) and a
//! mixed-stride split-view layout remain available in the same fixture and are
//! checked against the independent f64 scalar reference.

// The fixture is shared with `tests/direct_force.rs`; the example runs the
// default contract while the tests exercise the rest of the matrix.
#[allow(dead_code)]
mod fixture;

fn main() {
    match fixture::verify() {
        Ok(report) => {
            println!("direct force VJP: all checks passed");
            println!("  max |executor - scalar reference| (bar_X, bar_Y, bar_r):");
            println!("    direct plan:       {:?}", report.max_errors_direct);
            println!("    split bar_W + dot: {:?}", report.max_errors_split);
            println!("    split X views:     {:?}", report.max_errors_split_views);
            println!(
                "  directional identity: lhs {:e}, rhs {:e}, difference {:e}",
                report.directional.lhs, report.directional.rhs, report.directional.difference
            );
            println!(
                "  zero tangent: lhs {:e}, rhs {:e}, difference {:e}",
                report.directional_zero.lhs,
                report.directional_zero.rhs,
                report.directional_zero.difference
            );
            println!(
                "  macs at E={}: direct {}, bar_X only {}, bar_Y only {}, bar_r only {}",
                fixture::SHAPE.edges,
                report.direct_macs,
                report.bar_x_macs,
                report.bar_y_macs,
                report.bar_r_macs
            );
            println!(
                "  temporary scratch elements (budget 1): direct {}, split {}; \
                 split bar_W output {}; W' input {}",
                report.direct_scratch_elems,
                report.split_scratch_elems,
                report.split_bar_w_elems,
                report.w_prime_elems
            );
            println!(
                "  sender runs permuted: {}, duplicate radial pair {:?} bar_r kept separate: {}",
                report.sender_runs_permuted,
                report.duplicate_radial_pair,
                report.duplicate_radial_bar_r_separate
            );
            println!(
                "  omitted subset outputs left unwritten: {}",
                report.subset_outputs_unwritten
            );
            println!(
                "  tolerances: reference f64 {}, directional {}",
                fixture::TOLERANCE_F64,
                fixture::DIRECTIONAL_TOLERANCE_F64
            );
        }
        Err(error) => {
            eprintln!("direct force example failed: {error}");
            std::process::exit(1);
        }
    }
}
