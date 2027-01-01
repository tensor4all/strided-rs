//! Whether packing an operation's lane-strided inputs pays for itself.
//!
//! The replay copies *every* segment of a lane-strided input into a tile at every
//! batch point, while the scalar loop reads only the segments the paths name. So
//! the lane kernel wins when enough paths share the copies, and loses without
//! bound when few paths read a buffer of many segments (strided-rs#672: one path
//! over 256 segments ran up to 201x slower than the scalar loop).
//!
//! [`packing_pays`] compares the two amounts of work for one batch point:
//!
//! ```text
//! cost   = ROW + Σ over packed operand occurrences of
//!                segments * (SEGMENT + u * bytes * COPY_BYTE)
//!              + unread segments * u * span * UNREAD_BYTE
//! saving = paths * (PATH + PATH_INPUT * inputs + u * (LANE + LANE_INPUT * inputs))
//! ```
//!
//! `span` is the memory one packed element occupies, up to a cache line. Only
//! segments no path names are charged for it: the scalar loop loads the others too.
//!
//! The coefficients are picoseconds, measured on one Zen 5 core and checked against
//! the i9-13900HX rows of the issue; the record is
//! `docs/worklogs/2027-01-01-issue-672-pack-cost.md`. Only their ratios matter, and
//! they lean towards the scalar loop: where the two hosts disagree, the operation
//! does not pack. Both routes give the same bits.

/// Fixed cost of one operation row in the lane kernel: dispatch and tile setup.
const ROW: u64 = 18_000;
/// Loop overhead of copying one segment.
const SEGMENT: u64 = 900;
/// Copying one byte into a tile.
const COPY_BYTE: u64 = 50;
/// Loading one byte of memory span that the scalar loop would not touch.
const UNREAD_BYTE: u64 = 20;
/// Per-path overhead the lane kernel avoids, and its share per input.
const PATH: u64 = 2_000;
const PATH_INPUT: u64 = 1_000;
/// Scalar work per path and lane the lane kernel avoids, and its share per input.
const LANE: u64 = 1_300;
const LANE_INPUT: u64 = 250;
/// The span one element is charged for at most.
const CACHE_LINE_BYTES: u64 = 64;

/// One occurrence of a lane-strided operand. A buffer an operation names twice is
/// two occurrences, because the replay packs it twice.
#[derive(Clone, Copy, Debug)]
pub(super) struct PackedOperand {
    /// Segments of the buffer, all of which the replay copies.
    pub segments: usize,
    /// Segments no path of the operation names through this operand.
    pub unread: usize,
    /// Element strides of the segment and the lane axis.
    pub segment_stride: isize,
    pub lane_stride: isize,
}

/// Whether the lane kernel, copies included, is expected to beat the scalar loop
/// for an operation of `inputs` inputs and `paths` paths over `u` lanes of
/// `elem_bytes` bytes. An operation that packs nothing always takes the kernel.
///
/// Saturating: a layout may have a huge axis beside an empty one, and a saturated
/// cost must read as "does not pay".
pub(super) fn packing_pays(
    inputs: usize,
    paths: usize,
    u: usize,
    elem_bytes: usize,
    packed: &[PackedOperand],
) -> bool {
    if packed.is_empty() {
        return true;
    }
    let (inputs, u, elem_bytes) = (inputs as u64, u as u64, elem_bytes as u64);
    let cost = packed.iter().fold(ROW, |cost, operand| {
        let stride = operand.lane_stride.unsigned_abs();
        // Neighbouring segments share cache lines when their stride is the smaller.
        let stride = stride.min(operand.segment_stride.unsigned_abs()) as u64;
        let span = stride.saturating_mul(elem_bytes).min(CACHE_LINE_BYTES);
        let copy = u
            .saturating_mul(elem_bytes * COPY_BYTE)
            .saturating_add(SEGMENT)
            .saturating_mul(operand.segments as u64);
        let load = u
            .saturating_mul(span * UNREAD_BYTE)
            .saturating_mul(operand.unread as u64);
        cost.saturating_add(copy).saturating_add(load)
    });
    let saving = u
        .saturating_mul(LANE + LANE_INPUT * inputs)
        .saturating_add(PATH + PATH_INPUT * inputs)
        .saturating_mul(paths as u64);
    cost < saving
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `inputs` packed operands of `segments` segments, `named` of them read, in the
    /// layout of the issue's table: lane stride `step`, segments one after another.
    fn pays(
        inputs: usize,
        paths: usize,
        (segments, named): (usize, usize),
        u: usize,
        step: isize,
        elem_bytes: usize,
    ) -> bool {
        let operand = PackedOperand {
            segments,
            unread: segments - named,
            segment_stride: u as isize * step,
            lane_stride: step,
        };
        packing_pays(inputs, paths, u, elem_bytes, &vec![operand; inputs])
    }

    #[test]
    fn every_measured_loss_of_the_issue_keeps_the_scalar_loop() {
        for bytes in [4, 8] {
            for inputs in 1..=3 {
                for segments in [16, 64, 256, 1024] {
                    for u in [8, 128] {
                        assert!(
                            !pays(inputs, 1, (segments, 1), u, 2, bytes),
                            "{inputs} inputs, {segments} segments, {u} lanes, {bytes} bytes"
                        );
                    }
                }
            }
        }
        // 32 paths over 64 segments in f64: 1.18x and 1.39x slower when packed.
        assert!(!pays(2, 32, (64, 32), 128, 2, 8));
        assert!(!pays(3, 32, (64, 32), 128, 2, 8));
    }

    #[test]
    fn every_measured_gain_with_many_paths_still_packs() {
        for inputs in 1..=3 {
            assert!(pays(inputs, 32, (64, 32), 128, 2, 4), "{inputs} inputs");
            for bytes in [4, 8] {
                // Three packed segments per path at three inputs: a fixed limit of two
                // would lose this one.
                assert!(pays(inputs, 64, (64, 64), 128, 2, bytes), "{inputs} inputs");
            }
        }
        assert!(pays(1, 32, (64, 32), 128, 2, 8));
        // So would this one, at four per path.
        assert!(pays(1, 1, (4, 1), 128, 2, 4));
    }

    #[test]
    fn the_decision_follows_each_part_of_the_work() {
        // More segments cost more, more paths save more.
        assert!(pays(1, 1, (2, 1), 128, 2, 8));
        assert!(!pays(1, 1, (4, 1), 128, 2, 8));
        assert!(pays(1, 2, (4, 2), 128, 2, 8));
        // A segment nobody reads costs its cache lines on top of the copy.
        assert!(pays(2, 32, (48, 48), 128, 16, 8));
        assert!(!pays(2, 32, (48, 32), 128, 16, 8));
        // A wider lane stride spreads those lines out.
        assert!(pays(1, 32, (64, 32), 128, 2, 4));
        assert!(!pays(1, 32, (64, 32), 128, 16, 4));
        // A few lanes do not pay for the dispatch of one path.
        assert!(!pays(1, 1, (1, 1), 8, 2, 8));
        assert!(pays(1, 1, (1, 1), 128, 2, 8));
    }

    #[test]
    fn neighbouring_segments_share_their_cache_lines() {
        let operand = |segment_stride, lane_stride| PackedOperand {
            segments: 64,
            unread: 32,
            segment_stride,
            lane_stride,
        };
        // The same copy, transposed: lane stride 64 both times.
        assert!(packing_pays(1, 32, 128, 4, &[operand(1, 64)]));
        assert!(!packing_pays(1, 32, 128, 4, &[operand(64 * 128, 64)]));
        // Only the size of a stride counts.
        assert!(packing_pays(1, 32, 128, 4, &[operand(-1, -64)]));
    }

    #[test]
    fn nothing_packed_always_takes_the_kernel_and_extremes_do_not_overflow() {
        assert!(packing_pays(3, 0, 1, 8, &[]));
        let huge = PackedOperand {
            segments: usize::MAX,
            unread: usize::MAX,
            segment_stride: isize::MIN,
            lane_stride: isize::MIN,
        };
        assert!(!packing_pays(1, 1, usize::MAX, 8, &[huge]));
        assert!(!packing_pays(3, usize::MAX, usize::MAX, 8, &[huge; 3]));
        // No path, nothing to save.
        assert!(!pays(1, 0, (1, 0), 128, 2, 8));
    }
}
