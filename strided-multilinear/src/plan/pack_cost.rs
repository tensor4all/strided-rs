//! Whether packing an operation's lane-strided inputs pays for itself.
//!
//! The replay copies the segments the paths name through a lane-strided operand into
//! a tile at every batch point. That is at most one copy per path and operand, however
//! many segments the buffer has, so with enough work the lane kernel wins. What is left
//! to decide is the small operation: a few paths over a few lanes do not repay the
//! kernel's dispatch (strided-rs#672).
//!
//! [`packing_pays`] compares the two amounts of work for one batch point:
//!
//! ```text
//! cost   = ROW + segments copied * (SEGMENT + u * bytes * COPY_BYTE)
//! saving = paths * (PATH + PATH_INPUT * inputs + u * (LANE + LANE_INPUT * inputs))
//! ```
//!
//! Strides do not enter: both routes load the same cache lines.
//!
//! The coefficients are picoseconds measured on one Zen 5c core; the record is
//! `docs/worklogs/2027-01-01-issue-672-pack-cost.md`. Only their ratios matter. Both
//! routes give the same bits.

/// Fixed cost of one operation row in the lane kernel: dispatch and tile setup.
const ROW: u64 = 21_000;
/// Loop overhead of copying one segment.
const SEGMENT: u64 = 900;
/// Copying one byte into a tile.
const COPY_BYTE: u64 = 50;
/// Per-path overhead the lane kernel avoids, and its share per input.
const PATH: u64 = 2_000;
const PATH_INPUT: u64 = 1_000;
/// Scalar work per path and lane the lane kernel avoids, and its share per input.
const LANE: u64 = 1_300;
const LANE_INPUT: u64 = 250;

/// Whether the lane kernel, copies included, is expected to beat the scalar loop
/// for an operation of `inputs` inputs and `paths` paths over `u` lanes of
/// `elem_bytes` bytes that copies `segments` segments per batch point, summed over
/// its packed operands. An operation that packs nothing always takes the kernel.
///
/// Saturating: a layout may have a huge axis beside an empty one, and a saturated
/// cost must read as "does not pay".
pub(super) fn packing_pays(
    inputs: usize,
    paths: usize,
    u: usize,
    elem_bytes: usize,
    segments: usize,
) -> bool {
    if segments == 0 {
        return true;
    }
    let (inputs, u, elem_bytes) = (inputs as u64, u as u64, elem_bytes as u64);
    let cost = u
        .saturating_mul(elem_bytes * COPY_BYTE)
        .saturating_add(SEGMENT)
        .saturating_mul(segments as u64)
        .saturating_add(ROW);
    let saving = u
        .saturating_mul(LANE + LANE_INPUT * inputs)
        .saturating_add(PATH + PATH_INPUT * inputs)
        .saturating_mul(paths as u64);
    cost < saving
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_lanes_pay_even_for_one_path() {
        for bytes in [4, 8] {
            for inputs in 1..=3 {
                // One named segment per operand.
                assert!(packing_pays(inputs, 1, 128, bytes, inputs), "{inputs}");
            }
        }
    }

    #[test]
    fn many_paths_pay_whatever_they_name() {
        for bytes in [4, 8] {
            for inputs in 1..=3 {
                for u in [2, 8, 128] {
                    // The worst case: no two paths share a segment.
                    assert!(packing_pays(inputs, 32, u, bytes, 32 * inputs), "{inputs}");
                }
            }
        }
    }

    #[test]
    fn a_few_lanes_do_not_repay_the_dispatch_of_one_path() {
        for bytes in [4, 8] {
            for inputs in 1..=3 {
                for u in [1, 2, 8] {
                    assert!(!packing_pays(inputs, 1, u, bytes, 1), "{inputs}, {u}");
                }
            }
        }
    }

    #[test]
    fn the_decision_follows_the_copies() {
        // The same paths, sharing fewer and fewer segments.
        assert!(packing_pays(3, 3, 4, 8, 3));
        assert!(!packing_pays(3, 3, 4, 8, 9));
    }

    #[test]
    fn nothing_packed_always_takes_the_kernel_and_extremes_do_not_overflow() {
        assert!(packing_pays(3, 0, 1, 8, 0));
        assert!(!packing_pays(1, 1, usize::MAX, 8, usize::MAX));
        assert!(!packing_pays(3, usize::MAX, usize::MAX, 8, usize::MAX));
        // No path, nothing to save.
        assert!(!packing_pays(1, 0, 128, 8, 1));
    }
}
