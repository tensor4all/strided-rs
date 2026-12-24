//! Layout- and footprint-aware serial cost of a copy.
//!
//! The rates live here, below `strided-basic`, so both the standalone
//! `strided-perm` copy engine and `strided-basic::CopyPlan` price a copy with
//! one model (strided-rs#363, #585).

use core::mem::size_of;
use core::time::Duration;

use crate::host::{copy_ns_per_element_of, HostClass};

/// Working set, in bytes, past which a copy pays L3/DRAM traffic instead of the
/// L2-resident rate: 1 MiB per core on the Zen 5 hosts behind the
/// `x86_64-avx512` `Copy` row and calibration (EVO-X2, AMD Ryzen AI MAX+ 395,
/// `strided-rs#599`, and the Zen 5 / Xeon Platinum 9242 hosts of
/// `strided-rs#363`, `#364`).
const COPY_L2_BYTES: usize = 1 << 20;

/// Serial throughput of a copy whose working set is past the class's L2 cache
/// and whose runs are one element long, in nanoseconds per element, on
/// `x86_64-avx512`: 0.761 ns/element total (including the 0.171 `Copy` row),
/// fitted by equal-weight least squares over the 6 beyond-L2 one-element-run
/// cells (strided and transpose at 4, 16, and 64 MiB; Slurm jobs 534, 536, 540,
/// 542, 546, 548) on EVO-X2 (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5, `nproc = 16`,
/// governor `performance`, boost off, `scaling_cur_freq` 2970-2985 MHz,
/// `-C target-cpu=znver5`, `strided-rs`
/// `c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f`, `strided-rs-benchmark-suite#69`
/// `result/amd-cpu/strided-599-evo2-2026-12-20.md`; `strided-rs#599`).
const COPY_BEYOND_L2_NS_PER_RUN_AVX512: f64 = 0.761;

/// Extra nanoseconds per run of the walk while the working set fits the class's
/// L2 cache, on `x86_64-avx512`: 0.445 ns/element over the 0.171 `Copy` row
/// (0.616 ns/element total for one-element runs), fitted by equal-weight least
/// squares over the 6 in-L2 one-element-run cells (strided and transpose at 8,
/// 32, and 128 KiB; Slurm jobs 514, 516, 520, 522, 526, 528) on EVO-X2
/// (`strided-rs-benchmark-suite#69`; see [`COPY_BEYOND_L2_NS_PER_RUN_AVX512`]).
const COPY_NS_PER_RUN_RESIDENT_AVX512: f64 = 0.445;

/// Provisional `x86_64-avx2` beyond-cutoff total, including the 0.090 `Copy` row.
/// Equal-weight least squares on the seven strided/transpose cells above 1 MiB
/// combined span in `strided-rs-benchmark-suite#71` (`summary.tsv`, job 3270263,
/// ohtaka Rome, AMD EPYC 7702, AVX2, `-C target-cpu=znver2`). The untiled probe
/// fit has RMSE 3.863 and maximum absolute error 5.619 ns/element in this bucket.
const COPY_BEYOND_L2_NS_PER_RUN_AVX2: f64 = 4.057;

/// Provisional extra ns/run over the 0.090 `Copy` row, fitted to the five
/// strided/transpose cells at or below 1 MiB combined span from the same job.
/// RMSE 1.105 and maximum absolute error 1.389 ns/element in this bucket.
const COPY_NS_PER_RUN_RESIDENT_AVX2: f64 = 1.489;

/// Serial throughput of a copy in nanoseconds per element on `host` for a plan
/// whose source and destination span `bytes` bytes together and whose walk covers
/// `run_len` elements per run: `Copy` row + one cache line per run (a hit line
/// while the working set fits `COPY_L2_BYTES`, one beyond-L2 line past it), i.e.
/// the `segments * per_segment + elements * per_element` cost of strided-rs#364
/// divided by `elements`, since `segments = elements / run_len`.
///
/// A run is a contiguous stretch of the walk on both sides; a transposing or
/// strided plan that walks one element per run pays a line per element. Inside
/// the class's L2 that line is a hit (`COPY_NS_PER_RUN_RESIDENT_*`); past it the
/// plan pays `COPY_BEYOND_L2_NS_PER_RUN_*` minus the row.
///
/// On `x86_64-avx512`, both terms are fitted from the 12 one-element-run cells
/// (6 in-L2 at 8/32/128 KiB, 6 beyond-L2 at 4/16/64 MiB; strided and transpose
/// on warm reused `f64` buffers) recorded on EVO-X2 (`evo2`, AMD Ryzen AI MAX+
/// 395, Zen 5, 16 CPUs, 2970-2985 MHz, boost off, governor `performance`) in
/// `strided-rs-benchmark-suite#69` (`result/amd-cpu/strided-599-evo2-2026-12-20.md`)
/// at fixed base `0.171` ns/element: `0.445` ns/element in-L2 extra (`0.616`
/// total) and `0.761` ns/element beyond-L2 total. Warm copies reuse the same
/// buffers so beyond-L2 is not necessarily DRAM-only, and no cells lie between
/// 128 KiB and 4 MiB.
///
/// A *contiguous* copy stays near the `Copy` row at every footprint, so a plan
/// that is one unit-stride run keeps the row at every footprint.
///
/// The `x86_64-avx2` rates are provisional fits to standalone untiled probes,
/// not production replay measurements (`strided-rs#599`). The six contiguous
/// cells do not enter the fit; the base row and 1 MiB model cutoff are fixed.
/// Every other class keeps the row at every layout and size.
pub fn copy_ns_per_element_for_plan(host: HostClass, bytes: usize, run_len: usize) -> f64 {
    let row = copy_ns_per_element_of(host);
    let (resident, beyond_l2) = match host {
        HostClass::X86_64Avx512 => (
            COPY_NS_PER_RUN_RESIDENT_AVX512,
            COPY_BEYOND_L2_NS_PER_RUN_AVX512,
        ),
        HostClass::X86_64Avx2 => (
            COPY_NS_PER_RUN_RESIDENT_AVX2,
            COPY_BEYOND_L2_NS_PER_RUN_AVX2,
        ),
        _ => return row,
    };
    let per_run = if bytes > COPY_L2_BYTES {
        beyond_l2 - row
    } else {
        resident
    };
    row + per_run / run_len.max(1) as f64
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
