# Issue #648: thread-count-independent norm reductions

## Accuracy of the f32 / c32 reductions

The new `f32` and `Complex32` reductions accumulate in `f64`. Their references in
tenferro-rs / the existing strided kernels do not always do so:

- `reduce_axis` absolute sums of `f32` and `Complex32` (the `abs_sum` /
  `abs_sum_into` reference) accumulate in the scalar type (`f32`); for `Complex32`
  the magnitude is `Complex32::norm()` in `f32` (a plain `f32` hypot / square
  root), not `f64`.
- `reduce_axis_into` squared norms of `f32` and `Complex32` (the
  `squared_norm_into` reference) accumulate squares in `f32`.
- `norm` of `f32` / `Complex32` also sums in `f64` in the reference, so only the
  accumulation of the other two operations differs.

The new functions therefore pay for more accuracy on the f32/c32 `abs_sum` and
`squared_norm_into` cells; this is intentional and is not changed to win timing
without an owner decision.

## Repair of the f64 short/many-row shapes

The sweep loop already batched four rows and called the generic
`NormAcc::push` method inside its hot loop. `BlueAcc::push` mutated the three
bucket fields through `push_real`, and the `is_complex::<T>()` dispatch is a
compile-time `size_of` comparison, not a run-time check; LLVM still could not
keep the accumulators in vector registers across the four-row update. The
repair gives each accumulator a const generic `COMPLEX` flag and a concrete
inherent `add_value`, moves the sweep body into a per-accumulator
`NormAcc::sweep_run` using that concrete method, and hoists the single-axis
fold mode out of the per-output loop in `reduce_outputs_range`. The sweep uses
a select-style `unit_real` that returns a fresh `Self` added to the
accumulator; `BlueAcc::push_real` remains in use by the contiguous and strided
per-output paths through `BlueAcc::push`. Builds targeting AVX-512 skip the pulp wrapper for the
sweep body, keeping the target-tuned codegen; baseline and AVX2-only builds
still dispatch at run time (verified with `scripts/check-runtime-simd-dispatch.py`).

Local 1T ratios (new / reference, shared evo host, native `-C target-cpu=native`
build, not a baseline build, proportions only):
`norm` f64 300x300 axis0 0.85, 16x4000 axis0 0.86, 4000x16 axis1 0.74;
`squared_norm_into` f64 16x4000 axis0 1.02 (1T), 4000x16 axis1 0.62.

## Repair of the short contiguous reduced runs (16x4000 axis 0)

For the 16x4000 axis-0 shapes the reduction takes the single-axis unit-stride
path inside `reduce_outputs_range`, which folds each output's 16-element
contiguous run one output at a time. At length 16 the run is below both
`2 * LANES` and `DISPATCH_MIN_LEN`, so each output pays the odometer and
closure setup plus a scalar 16-element fold; for `norm` the f64 `BlueAcc`
`push_real` also branches per element. The reference loops batch the many
outputs, so the per-row overhead showed up as +5.6 % (`norm`) and +11.0 %
(`squared_norm_into`) on evo2 at 57da104e.

The repair adds `block_outputs_range` and a `NormAcc::block_run` kernel for the
layout where the single fused reduced axis has unit stride, a length below
`2 * LANES`, and the leading kept axis is contiguous in both source and
destination (`kept[0].src_stride == len`, `kept[0].dest_stride == 1`). The
kernel initializes each block of outputs to the identity and folds four
outputs at once in the same per-output element order, so results stay
bit-identical for every thread count and across `SWEEP_BLOCK` boundaries.
`BlueAcc` has a moderate-range fast path in `block_run` (sum squares directly
when every component of the output is in `[TSML, TBIG]` or zero) and falls back
to the scaled buckets otherwise; the redundant NaN branch was removed from
`push_real`/`unit_real` because NaN already falls through to `smed`.

Local baseline-build 1T numbers on evo (AMD Ryzen AI 9 HX 470, boost off,
performance governor, pinned to core 0, median of 15 interleaved rounds of 2000
calls, column-major 16x4000 axis 0, moderate finite data; proportions only):
`squared_norm_into` f64 new 8.20 us vs `reduce_axis_into` reference 11.91 us
(was 10.91 us at 57da104e); `norm` f64 new 31.21 us vs `reduce_axis_into` sum of
squares 11.85 us and a simple sqrt loop 7.53 us (was 44.82 us at 57da104e). The
evo2 rows will be re-measured at the new head.

## c64 norm rounding

The `Complex64` norm sweep and short contiguous block layouts now add
`s + (re^2 + im^2)` per element instead of `(s + re^2) + im^2` as at
5e8ecc22, because `BlueAcc::add_value` forms the per-element bucket sum first
and adds it to the accumulator. The full-reduction and outputs-path moderate
fast path added below also uses the combined `re^2 + im^2` term for slices of
at least `2 * LANES`; shorter slices and flagged fallbacks keep the old bucket
order. Results on those layouts can differ in the last bits from 5e8ecc22;
this is harmless and remains thread-count independent.

## c32 abs_sum magnitude

`Complex32` `abs_sum` now evaluates the magnitude as `sqrt(re^2 + im^2)` in
`f64` instead of `f64::hypot` (the `f32` squares cannot overflow or underflow in
`f64`; at most one `f64` epsilon difference, and after rounding to `f32` the
results differ rarely, by one `f32` ulp).
`Complex64` keeps `hypot`. For `(inf, NaN)`, `Complex32` now yields NaN (the
square sum is NaN) while `Complex64` still yields `+inf`; the docs and tests say
so. Local baseline-build 1T ratios (new / `reduce_axis`, column-major table
shapes, shared evo host, pinned to one idle core, proportions only): c32
`abs_sum` 300x300 axis0 0.28, 300x300 axis1 0.23, 16x4000 axis0 0.56, 4000x16
axis1 0.24.

## Short-block gate and c32 exclusion

The short contiguous block kernel batches four outputs, so the first gate
(`kept[0].extent >= 2`) took the block path for 2- and 3-wide leading kept
extents where it never batched, and for extents with leftover outputs where the
scalar tail lost time. The gate now requires `A::BLOCK_PATH`,
`kept[0].extent >= 8`, and
`kept[0].extent.is_multiple_of(4) || kept[0].extent >= 32`. The multiple-of-four
rule holds only for small extents (9..31), where a leftover scalar tail is a
large fraction of the work; large extents use the block path regardless of
whether they are a multiple of four. Each accumulator
advertises `NormAcc::BLOCK_PATH`: `SquaredAcc` and `SqrtSquaredAcc` disable it
for 32-bit complex scalars (`Complex32` `squared_norm_into` and `norm`), while
`AbsAcc` keeps it for `Complex32` `abs_sum`. The sweep test is checked before
the block test (they are mutually exclusive), keeping the existing sweep
dispatch first. The `block_run` safety note no longer lists the identity
precondition (it is a correctness condition, not a safety condition), the
unclosed comment parenthesis is fixed, and the committed thread-count test now
includes a mixed-magnitude `Complex64` short-block case.

Local baseline-build 1T numbers on evo (AMD Ryzen AI 9 HX 470, performance
governor, pinned to CPU 8, thread CPU time, 9 interleaved trials of 5 rounds of
1000 calls; shared host, proportions only; minimum across trials, with the
median noted where it differed), new / `57da104e`, column-major axis 0:

| Operation | Shape | new / `57da104e` |
| --- | --- | ---: |
| `squared_norm_into` f64 | 2x2x16000 | 0.99 |
| `squared_norm_into` f64 | 2x3x10666 | 0.99 |
| `squared_norm_into` f64 | 2x5x6400 | 1.00 |
| `squared_norm_into` f64 | 4x2x8000 | 1.00 |
| `squared_norm_into` f64 | 16x2x2000 | 1.05 (median 1.03) |
| `squared_norm_into` f64 | 16x3x1333 | 0.99 |
| `squared_norm_into` f64 | 16x5x800 | 1.00 |
| `squared_norm_into` f64 | 16x4000 | 0.77 (0.70 vs reference) |
| `abs_sum` f64 | 2x2x16000 | 1.03 |
| `abs_sum` f64 | 16x2x2000 | 1.00 |
| `abs_sum` f64 | 16x4000 | 0.69 |
| `norm` f64 | 2x2x16000 | 0.94 |
| `norm` f64 | 16x4000 | 0.74 |
| `squared_norm_into` c32 | 16x4000 | 1.02 (median 1.06) |
| `squared_norm_into` c32 | 8x8000 | 1.01 |
| `squared_norm_into` c32 | 31x2064 | 1.01 |
| `norm` c32 | 16x4000 | 1.01 (median 1.11) |
| `abs_sum` c32 | 16x4000 | 0.51 |

The tiny leading-extent shapes `squared_norm_into` f64 16x8..16x12 (128-192
elements) measure 1.02-1.04x, where fixed overhead dominates; small extents
9, 10, 11, 13..31 skip the block path, while 8 and 12 and every extent >= 32
pass the gate. On all-tiny data
(about `1e-200`) `norm` f64 is 1.37x slower than `57da104e` because
`BlueAcc::block_run` sums the fast moderate-range path first and then folds
each output a second time when the range check fails; this is left as a known
trade-off for the moderate-range fast path. The evo2 rows will be re-measured
at this head.


## Sweep path and the evo2 row-major target cells

The evo2 probe harness constructs every input with `StridedArray::row_major`
and names cells by those row-major dimensions. Its `16x4000 axis0` cell reduces
the outer length-16 axis with stride 4000 and contiguous kept output columns, so
it takes the `sweep` path, not `short_block`; the gate change did not switch it
off. The `short_block` layout is the opposite orientation: column-major
`16x4000 axis0`, which is row-major `4000x16 axis1` (contiguous length-16
reduced runs), and that cell was already repaired at `233d780`.

The sweep path had two avoidable costs on many-output short reductions:
`reduce_into` initialized the whole accumulator block to the identity before
sweeping, and `BlueAcc` evaluated its three-bucket range branch per element.
`sweep_run_init` now initializes each accumulator from the first reduced rows
without a separate identity pass, and `BlueAcc::sweep_run_init` has a
moderate-range fast path that accumulates squares directly into `smed`. If any
output in the block contains a value outside `[TSML, TBIG]` or nonzero below
`TSML`, the block is redone row by row with the existing scaled-bucket
`sweep_run_init_body` in the same per-output element order, instead of
recomputing each flagged output alone down its strided column. A flagged block
therefore costs the fast pass plus one old-style pass (about 1.1-2.1x the
`02961f85` sweep on the out-of-range cells, depending on the block); moderate
blocks keep the fast path and stay faster than `02961f85`. That remaining extra
pass is the documented trade-off of the moderate fast path. The fixed element
order keeps the result independent of thread count and block partitioning.

A crate unit test asserts the selected path for the target layouts, the gate
boundaries, the small-extent exclusions, the complex32 block-path exclusions,
and the row-major `16x4000 axis0` sweep cells. The committed sweep-layout test
`sweep_norm_handles_extreme_and_zero_values` covers row-major `16x8 axis0`
columns with zero, moderate, `1e200`, `1e-200`, single-outlier, and NaN values
for `f64` and `Complex64`. That mixed view only fails when both `sweep_term`
range flags are removed together, because either extreme triggers a whole-block
fallback; the added single-extreme views (all-tiny and all-huge `f64`, and
`Complex64` with zero real part and all-tiny or all-huge imaginary part) each
fail under the removal of the corresponding flag alone.
The thread-count test now also has mixed-magnitude `f64` and `Complex64` sweep
cases across `SWEEP_BLOCK` boundaries, the `Complex64` short-block case keeps
even outputs in the moderate range so the fast path is covered alongside the
mixed-magnitude fallback, and `short_block_norm_handles_extreme_and_zero_values`
uses `cols = 8` so it still reaches the block path. `SweepRunInit` is now a
separate entry in `scripts/check-runtime-simd-dispatch.py` (60 dispatched
bodies) so a loss of SIMD there is caught independently of `SweepRun`.

Local baseline-build 1T ratio probe on this host (shared evo slot, pinned CPU 0,
minimum of two interleaved runs, proportions only) for `norm` row-major axis 0,
new / `94cb1795`:

| dtype / shape | moderate | all tiny | one `1e200` per column | single `1e200` outlier (vs `02961f85`) |
| --- | ---: | ---: | ---: | ---: |
| `f64` 16x4000 | 1.01 | 0.81 | 0.88 | — |
| `f64` 300x300 | 1.01 | 0.83 | 0.78 | 1.63-1.70x |
| `f64` 2048x2048 | 0.99 | 0.23 | 0.18 | 1.63-1.70x |
| `Complex64` 16x4000 | 1.02 | 1.16 | 0.97 | — |

The first three ratio columns are new / `94cb1795`; a single `1e200` outlier
also forces the whole block to be redone, so the block is about 1.63-1.70x of
`02961f85` for `f64` 300x300 and 2048x2048 (reviewer measurement).

Relative to `02961f85`, the same out-of-range cells are about 1.1-2.1x slower
because the fast pass is discarded and the block is swept again, while moderate
cells are faster than `02961f85`; the `Complex64` all-tiny cell stays at the
same about 1.7x of `02961f85` as at `94cb1795`.

## Full-reduction and outputs-path moderate fast path

The evo2 gate at `0dd9d657` found two remaining slow paths: `norm` f64/c64 over
4194304 elements (full reduction) and `norm` f64 300x300 axis 0 column-major
(outputs path). Both still pushed every element through `BlueAcc::push`, i.e.
through the three-bucket branch per component.

`BlueAcc` now implements `NormAcc::push_fast` with the same `sweep_term`
moderate-range check as the sweep path: plain `re^2 + im^2` accumulation into
`smed` plus a range flag (`[TSML, TBIG]` or zero; NaN stays on the fast path and
finishes as NaN). The contiguous leaf kernel is generic over a `FAST` mode and
is dispatched as a separate `FoldSliceFast` body so baseline builds reach
AVX2/AVX-512. Full reductions run the fast path per leaf of the existing fixed
split tree and redo the whole flagged leaf with the scaled buckets; partial
reductions run it per output and redo the whole flagged output. Short slices
below `2 * LANES` keep the bucket path, where there are no lanes to amortize
the range flag; strided runs on the outputs path also stay on the scaled-bucket
`push` path because they have no lanes (full-reduction strided leaves keep the
fast path). The first version of the fast leaf kept an array of `BlueAcc` lanes,
which stayed scalar for `BlueAcc<false>, f64` (0 `vaddpd`, 17 `vaddsd` in both
AVX2 and AVX-512 bodies); the dispatch check passed only because it matched any
`FoldSliceFast` instantiation (`AbsAcc` supplied `vaddpd`). `BlueAcc` now folds
flat `[f64; LANES]` sums with per-lane `u64` range flags and combines the lane
sums in the same left-to-right order, so the f64/c64 fast leaves vectorize with
unchanged bits, and `scripts/check-runtime-simd-dispatch.py` names
`FoldSliceFast<BlueAcc<false>, f64>` explicitly (61 dispatched bodies). The
reviewer measured 1T `norm` f64 4194304 full reduction 4.43 -> 2.01 ms, c64
full 7.06 -> 4.57 ms, and f64 300x300 axis 0 column-major 98 -> 42 us. The leaf
boundaries and per-output element order are unchanged, so results stay
bit-identical for every thread count. On all-tiny data the full reduction pays
the same two-pass cost
as the sweep: it is 1.9x `0dd9d657` (5.0 -> 9.5 ms on the reviewer's host).
The tests `full_reduce_and_outputs_norm_handle_extreme_values` (multi-leaf full
reduction, column-major outputs path, strided outputs path, f64 and c64) and
the mixed full/outputs cases in
`norm_reductions_are_bit_identical_for_1_2_4_8_16_threads` cover the fast path
and its fallback; `runtime_simd_probe.rs` and
`scripts/check-runtime-simd-dispatch.py` cover `FoldSliceFast` (61 dispatched
bodies). The full-reduction branch is gated on
`kept_rank == 0 || dest_total == 1`: a true full reduction, or a partial
reduction whose kept axes all have extent one. In the latter case every kept
extent is one, so folding all source axes visits exactly the requested elements,
keeps the fixed split tree shared with `[N]` (bit-identical results), and lets
the reduction fan out under a thread budget instead of being capped to one
thread. The test `single_output_partial_reduction_reduces_only_selected_axes`
covers `[2, 1]` over axis 0 and `[1, 2]` over axis 1, and the parallel test
`single_output_partial_reduction_fans_out_and_matches_full_reduction` checks
that `[N, 1]` over axis 0 fans out and matches `[N]` bit for bit.

Local before/after probe on the shared evo slot (default release, pinned CPU 0,
median of 11 interleaved samples, not publishable) for `norm` f64 on the three
reviewer strided layouts, `ec6f025` -> this change: `300x300` strides `[2,600]`
axis 1 63.5 -> 63.5 us; `8x300` strides `[1,32]` axis 1 3.66 -> 3.65 us;
`1x12` strides `[1,16]` axis 1 0.30 -> 0.31 us. The reviewer's slowdown did not
reproduce on this host, but the strided outputs path now matches `0dd9d657`
again.

`strided-basic/examples/norm_quick_check.rs` is the quick local timing check
(`cargo run --release -p strided-basic --example norm_quick_check`); it now
contains the three gate cells plus the two small column-major cells below.

Local before/after on the shared evo slot (default release settings, pinned to
CPU 0, not publishable; before is `0dd9d657`, after is this change; the example
prints the median of 11 adaptive-repetition samples):

| Cell | Before (0dd9d657) | After | Ratio |
| --- | ---: | ---: | ---: |
| `norm` f64 4194304 full reduction | 13.61 ms | 1.223 ms | 11.1x faster |
| `norm` c64 4194304 full reduction | 24.82 ms | 2.475 ms | 10.0x faster |
| `norm` f64 300x300 axis0 column-major (outputs) | 275.3 us | 29.38 us | 9.4x faster |
| `norm` f64 16x9 axis0 column-major (outputs) | 0.379 us | 0.418 us | 1.10x (layout/noise) |
| `norm` f64 16x12 axis0 column-major (short_block) | 0.378 us | 0.388 us | 1.03x (layout/noise) |

Cause of the two small evo2 cells above 3 % (1.15-1.50x, 0.25-0.6 us):

- `f64 16x9 axis0` column-major is a gate decision: the short-block width gate
  requires the leading kept extent to be at least 8 and a multiple of 4 or at
  least 32, so extent 9 stays on the `outputs` path. It runs nine separate
  16-element scalar folds (below `2 * LANES` and `DISPATCH_MIN_LEN`) plus the
  per-output odometer/finish; at 0.4 us, fixed per-call and per-output overhead
  dominates. The earlier gate measurements kept 9 and 11 off the block path
  because the four-output batching leaves one scalar output there.
- `f64 16x12 axis0` column-major takes `short_block` (12 is a multiple of 4).
  The earlier explanation that the 48 KiB stack accumulator array and its probe
  loop caused the gap is not supported: shrinking the array to 64 entries
  changed nothing. Most of it is fixed per-call overhead (a 2x12 call already
  costs about 0.80 us; 16x12 is about 0.95 us here against 1.10-1.14 us at
  `57da104e`), and the real evo2 cause is still open. It is not caused by the
  moderate fast path.

## Accepted cells

The owner accepted the cells that stay slower than the reference (2027-01-01):
f64 16x9 and 16x12 axis 0 (1.15-1.50x, below 0.6 us), plus `norm` 2048x2048
with all values tiny (1.68x) and `norm` 2048x2048 with one huge value (1.43x,
from the scaled-bucket fallback), which stay above the 3 % band. The paths for
the two small column-major cells are described above: 16x9 stays on the
`outputs` path with nine separate 16-element scalar bucket folds (below
`2 * LANES`), while 16x12 takes `short_block` and its four-output
moderate-range fast path; the real evo2 cause for 16x12 is still open.
