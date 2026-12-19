//! Layout- and footprint-aware serial cost of a copy.
//!
//! The rates live here, below `strided-basic`, so both the standalone
//! `strided-perm` copy engine and `strided-basic::CopyPlan` price a copy with
//! one model (strided-rs#363, #585).

use core::mem::size_of;
use core::time::Duration;

use tinyvec::TinyVec;

use crate::host::{copy_ns_per_element_of, HostClass};

/// Working set, in bytes, past which a copy pays L3/DRAM traffic instead of the
/// L2-resident rate: the L2 size of both hosts behind the `x86_64-avx512` `Copy`
/// row (1 MiB per core on the Zen 5 host of the worklog of `strided-rs#364` and
/// on the Xeon Platinum 9242 of `strided-rs#363`).
const COPY_L2_BYTES: usize = 1 << 20;

/// Serial throughput of a copy whose working set is past the class's L2 cache and
/// whose runs are one element long, in nanoseconds per element: the sum of the
/// `Copy` row and one DRAM line per element, 3.0 on the `x86_64-avx512` class
/// (the derivation is in the docs of [`copy_ns_per_element_for_plan`]).
const COPY_BEYOND_L2_NS_PER_RUN: f64 = 3.0;

/// Extra nanoseconds per run of the walk while the working set fits the class's
/// L2 cache: one further cache line touched per run, on the line-hitting side.
///
/// Derived from the three in-L2 transposing rows of strided-rs#363's table (Intel
/// Xeon Platinum 9242, serial and warm, `f64`, one-element runs) minus the 0.171
/// row: `n` = 64 measures 0.65-0.68 (0.48-0.51 over the row), 128 measures 0.78
/// (0.61 over) and 256 measures 0.90-0.94 (0.73-0.77 over). The median is 0.609
/// and is rounded to 0.61, which puts every one of those rows within 1.25x: 64
/// prices at 0.781 against 0.65-0.68 (1.20x), 128 at 0.781 against the measured
/// 0.78, and 256 at 0.781 against 0.90-0.94 (1.20x).
const COPY_NS_PER_RUN_RESIDENT: f64 = 0.61;

/// Serial throughput of a copy in nanoseconds per element on `host` for a plan
/// whose source and destination span `bytes` bytes together and whose walk covers
/// `run_len` elements per run: `Copy` row + one cache line per run (a hit line
/// while the working set fits `COPY_L2_BYTES`, one DRAM line past it), i.e. the
/// `segments * per_segment + elements * per_element` cost of strided-rs#364
/// divided by `elements`, since `segments = elements / run_len`.
///
/// A run is a contiguous stretch of the walk on both sides; a transposing plan
/// walks one element per run, so it pays a cache line per element. Inside the
/// class's L2 that line is a hit (`COPY_NS_PER_RUN_RESIDENT`); past it the plan
/// touches a new line per element and the line costs
/// `COPY_BEYOND_L2_NS_PER_RUN` minus the row.
///
/// Past `COPY_L2_BYTES` this is a calibration of the *tiled* transposing path;
/// a transposing `n x n` `f64` copy measures 2.33-2.45 ns per element at `n` =
/// 512 and 1024 on the Zen 5 host of
/// `docs/worklogs/2026-11-09-issue-364-copy-plan-footprint.md`, and 2.91-3.24 on
/// the Xeon Platinum 9242 (`n` = 512 and 1024, quoted from the table of #364), so
/// the beyond-L2 rate is 3.0: 3.0 / 2.33 = 1.29, 3.0 / 3.24 = 0.93, i.e. within
/// 1.3x of every one of those medians.
///
/// A *contiguous* copy streams 0.176-0.177 ns per element at 2 and 16 MiB on
/// that host, which is the row within 4%, so a plan that is one unit-stride run
/// keeps the row at every footprint.
///
/// `x86_64-avx2` uses the same per-run model: the beyond-L2 rate is within a
/// factor of two of the `Complex<f64>` permutation measurements of strided-rs#363
/// on an EPYC 7702P (3.37-5.59 ns per element at 65k-16M elements), and the
/// in-L2 line-hit term is the shared cache-line model (not separately measured
/// on that host). Every other class keeps the row at every layout and size.
pub fn copy_ns_per_element_for_plan(host: HostClass, bytes: usize, run_len: usize) -> f64 {
    let row = copy_ns_per_element_of(host);
    if !matches!(host, HostClass::X86_64Avx512 | HostClass::X86_64Avx2) {
        return row;
    }
    let per_run = if bytes > COPY_L2_BYTES {
        COPY_BEYOND_L2_NS_PER_RUN - row
    } else {
        COPY_NS_PER_RUN_RESIDENT
    };
    row + per_run / run_len.max(1) as f64
}

#[derive(Clone, Copy, Default)]
struct Axis {
    dim: usize,
    dst: isize,
    src: isize,
}

/// `(leading run length, that run is the whole walk)` of a raw layout pair,
/// using the destination-stride-ordered fused walk of `CopyPlan`. The
/// standalone permutation engine prices its own plan walk, not this one.
///
/// Size-one axes are dropped, remaining axes are ordered by destination stride
/// (stable, as the fusion walk does), and axes contiguous in both layouts are
/// merged. The leading run then extends while both strides are the current run
/// length with one consistent direction sign.
pub fn copy_walk_runs(
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
) -> (usize, bool) {
    debug_assert!(dims.len() == dst_strides.len() && dims.len() == src_strides.len());
    let mut axes: TinyVec<[Axis; strided_view::INLINE_RANK]> = TinyVec::with_capacity(dims.len());
    for axis in 0..dims.len() {
        if dims[axis] == 1 {
            continue;
        }
        if dims[axis] == 0 {
            axes.clear();
            axes.push(Axis {
                dim: 0,
                dst: 0,
                src: 0,
            });
            break;
        }
        let entry = Axis {
            dim: dims[axis],
            dst: dst_strides[axis],
            src: src_strides[axis],
        };
        let mut position = axes.len();
        while position > 0 && axes[position - 1].dst > entry.dst {
            position -= 1;
        }
        axes.insert(position, entry);
    }
    if axes.is_empty() {
        axes.push(Axis {
            dim: 1,
            dst: 0,
            src: 0,
        });
    }
    let mut fused = 0usize;
    for axis in 1..axes.len() {
        let next = axes[axis];
        let current = axes[fused];
        let merged = isize::try_from(current.dim)
            .ok()
            .filter(|&extent| {
                current.dst.checked_mul(extent) == Some(next.dst)
                    && current.src.checked_mul(extent) == Some(next.src)
            })
            .and_then(|_| current.dim.checked_mul(next.dim));
        if let Some(merged) = merged {
            axes[fused].dim = merged;
        } else {
            fused += 1;
            axes[fused] = next;
        }
    }
    let mut len = 1usize;
    let mut signs = None;
    for axis in &axes[..=fused] {
        if axis.dim == 1 {
            continue;
        }
        let axis_signs = (axis.dst < 0, axis.src < 0);
        if axis.dst.unsigned_abs() != len
            || axis.src.unsigned_abs() != len
            || *signs.get_or_insert(axis_signs) != axis_signs
        {
            return (len, false);
        }
        len = len.saturating_mul(axis.dim);
    }
    (len, true)
}

/// Elements one side of a layout spans: `1 + sum((dim - 1) * |stride|)`.
fn span_elements(dims: &[usize], strides: &[isize]) -> usize {
    dims.iter()
        .zip(strides)
        .fold(1usize, |span, (&dim, &stride)| {
            span.saturating_add(dim.saturating_sub(1).saturating_mul(stride.unsigned_abs()))
        })
}

/// Serial time of one copy over the raw layout pair for destination element `D`
/// and source element `S`, priced for `host` from the walk the permutation
/// engine actually takes (`crate::hptt::permutation_walk_runs`).
///
/// `copy_walk_runs` describes `CopyPlan`'s fused walk instead, which orders
/// axes by signed destination stride; the engine fuses in input order and
/// walks its `ConstStride1` inner axis first, so the two can differ (for
/// example `[128, 128]` with `[-1, -256]` on both sides: one-element runs for
/// `CopyPlan`, 128-element runs for the engine).
pub(crate) fn serial_cost_for_layout<D, S>(
    host: HostClass,
    dims: &[usize],
    dst_strides: &[isize],
    src_strides: &[isize],
) -> Duration {
    let elements = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .unwrap_or(usize::MAX);
    let (run_len, one_run) = crate::hptt::permutation_walk_runs(dims, src_strides, dst_strides);
    let rate = if one_run {
        copy_ns_per_element_of(host)
    } else {
        let bytes = span_elements(dims, dst_strides)
            .saturating_mul(size_of::<D>())
            .saturating_add(span_elements(dims, src_strides).saturating_mul(size_of::<S>()));
        copy_ns_per_element_for_plan(host, bytes, run_len)
    };
    Duration::from_secs_f64(elements as f64 * rate * 1e-9)
}

#[cfg(test)]
mod tests;
