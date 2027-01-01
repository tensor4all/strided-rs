# Packing for the lane kernel, issue #672

[Issue #672](https://github.com/tensor4all/strided-rs/issues/672): the replay packed
every segment of a lane-strided input at every batch point, so few paths over many
segments ran up to 201x slower through the lane kernel than through the scalar loop.

## Decisions

- **Pack only what the paths name.** A packed operand's tile holds one slot of `u`
  lanes per distinct segment its paths name, in increasing order; the plan stores the
  list and compiles the path offsets to slots. The copies are bounded by the path
  count, whatever the buffer holds. Tiles stay per operand occurrence.
- **A cost gate on top, decided by the work.** `plan/pack_cost.rs` compares the copies
  with the scalar work the paths save, from the path count, the segments copied, the
  lanes, the element size and the arity. It keeps the scalar loop for a few paths over
  a few lanes, which do not repay the kernel's dispatch.
- **Why not the gate alone.** The first version of this change kept the full copies
  and only gated them. At 32 paths over 64 segments, half of them unread, no gate was
  right: in `f64` at stride 2 the issue measured packing 1.18x and 1.39x slower than
  the scalar loop on an i9-13900HX (two and three inputs), while on Zen 5 it was about
  2x faster with 64 batch rows and even with four. The copies of unread segments were
  the cause, and the plan cannot see the batch extent or the host's cache.
- **Runs, and two copy loops.** The first named-segment tiles kept a plain list of
  segments. With every segment named and 4 to 8 lanes the work per segment made a row
  1.07x to 1.41x slower than the base. The plan now stores ranges of consecutive
  segments, and the copy steps its pointers up to `STEPPED_COPY_LANES` = 64 lanes.
  Above, the indexed loop is faster: the compiler vectorises it behind an overlap check
  per segment.
- **The ranges are `Range<u64>`.** As `Range<u32>` the end overflowed when a path named
  segment `u32::MAX` of a broadcast segment axis: a panic in debug, wrong results in
  release. A start with a `usize` or `u32` length is as correct, but the compiler then
  unrolled the stepped loop worse (32 lanes: up to 1.18x and 1.25x of the base).
- **One segment of many lanes is copied in the caller.** Out of line, the call made
  one path over a one-segment buffer 1.03x to 1.05x slower than the base.
- **Strides do not enter the estimate.** Both routes now load the same cache lines.
- **Four inputs use the new tiles but keep their limit** of two buffer segments per
  path. It was measured with full copies, so it is stricter than it has to be.

## Coefficients

Picoseconds; only ratios matter. Host: Ryzen AI 9 HX 470, one pinned core, serial,
performance governor, boost on, other jobs running, Rust 1.100. Both routes were forced
in one process and alternated, with AVX2 and with AVX-512. The grid: 1 to 3 inputs, all
or some of them packed, 1 to 86 paths, 1 to 256 segments, 2 to 512 lanes, strides 2 to
64 and transposed, `f32` and `f64`, batches of 4, 16 and 64 rows; 4272 cells, same bits
on both routes in every cell.

| Constant | Value | What it covers |
| --- | ---: | --- |
| `ROW` | 21000 | dispatch and tile setup of one operation row |
| `SEGMENT` | 900 | loop overhead of copying one segment |
| `COPY_BYTE` | 50 | copying one byte |
| `PATH`, `PATH_INPUT` | 2000, 1000 | scalar overhead per path, and per input |
| `LANE`, `LANE_INPUT` | 1300, 250 | scalar work per path and lane, and per input |

They were fitted on the host's Zen 5c cores (CPU 4 and 5, 8 MB L3) with the
plain-list tiles, `ROW` from the cells near break-even. `ROW` from 20000 to 22000 gives
nearly the same decisions. The grid was then run with the final copy loops on a Zen 5
core (CPU 3, 16 MB L3), without changing a constant:

- 32 paths or more (1968 cells): packing takes at most 0.993x the scalar loop's time.
- Scalar loop kept where packing was more than 3 % faster: two cells, 0.965x and 0.966x.
- Packed where packing was more than 3 % slower: 42 cells, all with one or four paths;
  the worst is 1.32x, one path over two segments at a lane stride of 64 elements. The
  base packed those too.

## The switch between the copy loops

32 paths over 32 segments, 1 to 3 inputs, both types, Zen 5 core; time over the base,
lowest of three runs:

| Lanes | Stepped | Indexed |
| ---: | ---: | ---: |
| 32 | 0.89 to 0.97 | 0.99 to 1.05 |
| 48 | 0.93 to 0.99 | 1.00 to 1.03 |
| 64 | 0.96 to 1.01 | 1.01 to 1.03 |
| 96 | 1.01 to 1.10 | 0.99 to 1.03 |

Testing the lane count once, outside the loop over the ranges, changed nothing.

## Before and after

Zen 5 core (CPU 3), AVX-512, base `bfd4f44` with the same bench file, candidate
`b1fc131`, order A B B A twice, lowest of four process medians. `b1fc131` was squashed
into the commit that adds this section, with the same `strided-multilinear/src`. All outputs have the same bits. Times in
microseconds for 64 batch rows.

| Paths x segments x lanes, stride | Type | 1 input | 2 inputs | 3 inputs |
| --- | --- | ---: | ---: | ---: |
| 1 x 256 x 128, 2 | f32 | 424 -> 4.1 | 1020 -> 5.6 | 1583 -> 7.2 |
| 1 x 256 x 128, 2 | f64 | 849 -> 5.6 | 1882 -> 7.5 | 2954 -> 9.3 |
| 1 x 256 x 8, 2 | f64 | 28.8 -> 2.2 | 56.3 -> 2.4 | 85.5 -> 2.5 |
| 32 x 64 x 128, 2 | f32 | 78.2 -> 43.4 | 155 -> 101 | 274 -> 165 |
| 32 x 64 x 128, 2 | f64 | 112 -> 62.1 | 401 -> 152 | 742 -> 443 |
| 32 x 64 x 8, 2 | f64 | 9.3 -> 5.6 | 17.5 -> 10.1 | 25.9 -> 16.7 |
| 32 x 64 x 128, 16 | f64 | 933 -> 401 | 1924 -> 973 | 2641 -> 1506 |
| 1 x 1 x 128, 2 (all named) | f64 | 5.2 -> 5.2 | 6.6 -> 6.6 | 8.3 -> 8.3 |
| 64 x 64 x 4, 2 (all named) | f64 | 11.0 -> 10.7 | 16.9 -> 16.4 | 23.7 -> 22.5 |
| 32 x 32 x 128, 2 (all named) | f32 | 41.8 -> 43.2 | 82.3 -> 85.5 | 128 -> 130 |

Six of 185 rows read 1.03x to 1.05x: five-input `packed-128` (`f64`), four- and
five-input `packed-sparse` (`f32`), and two-input `packed-128` and one- and two-input
32 x 32 x 128 (`f32`). In 16 alternating pairs each paired median is at most 1.028x.
The `f32` rows with every segment named at 128 lanes stay at 1.01x to 1.03x: both
builds copy the same segments there.

**Borderline.** 4 paths over 4 segments, 128 lanes, two `f64` inputs: 1.03x to 1.04x in
ten alternating pairs. The bench has a row for it since.

**The grid binary overstates small differences.** With routes forced, one `f64` input
over 2 or 4 lanes with every segment named read 1.06x to 1.24x of the base in repeated
pairs. The same shapes in the ordinary bench build read 0.90x to 1.01x. So the grid
serves to compare the two routes, and the bench to compare two builds.

## Also found

- **Buffer placement in the bench.** `cubic/f32` read 1.36x with identical kernel code:
  the builds' heap blocks had different offsets to a cache line. The bench now places
  its blocks at fixed alignments, and the row reads the same in both builds.
- **Prefetching the next named segment** made almost every row slower, up to 1.69x.

Not measured: NEON, and an idle host under the shared benchmark protocol.

## Fix round: a single run of many lanes stays in the caller

The evo2 before/after rows of the head `70072e3` showed `gate-4x4x128` at +4.5 % to
+4.7 % (`f64`, arity 2 and 3), above the 3 % gate. The gate already packs it: for
`4 paths x 4 segments x 128 lanes` and two `f64` inputs the estimate is
`cost = 21_000 + 8 * (900 + 128 * 8 * 50) = 437_800` against
`saving = 4 * (128 * (1300 + 250 * 2) + (2000 + 1000 * 2)) = 937_600`, and for one
or three inputs as well. All 64 batch rows take the packed lane kernel (4 / 8 / 12
segments copied per row for 1 / 2 / 3 inputs); the scalar loop was 36.1 us against
16.7 us packed at arity 2, so sending it to the scalar loop is not the fix.

The regression was the copy call: the previous head inlined only a one-segment run,
so a single run of four segments went out of line to `pack_runs`. The caller now
copies any single consecutive run at more than `STEPPED_COPY_LANES` (64) lanes
itself; several runs, and lanes up to 64, still go through `pack_runs`. That is the
rule, not a shape: a single range of named segments is the common case, and its
indexed loop is cheap to keep inline while the stepped and multi-run cases keep the
out-of-line body (inlining those cost 5 to 10 % on `f32` rows whose segments are all
named).

### Measurements (evo, 1T, pinned, idle guard)

Ryzen AI 9 HX 470, one pinned core (CPU 3 in the L3 domain 0-3), serial, AVX-512,
performance governor, boost on. ABBA, 15 rounds; a round is discarded when another
CPU of the measured L3 domain was more than 5 % busy during any of its four runs.
6 rounds were valid; 9 were discarded because another worker was running on CPUs
0-2. Median of the valid rounds, microseconds, base `bfd4f44` (with this PR's bench
file) -> new, and the paired median ratio:

| `gate-4x4x128` | base us | new us | ratio (paired) |
| --- | ---: | ---: | ---: |
| arity 1, f32 | 7.742 | 7.782 | 1.0052 |
| arity 1, f64 | 10.088 | 10.027 | 0.9941 |
| arity 2, f32 | 12.567 | 12.575 | 1.0006 |
| arity 2, f64 | 17.023 | 17.093 | 1.0041 |
| arity 3, f32 | 18.052 | 17.780 | 0.9849 |
| arity 3, f64 | 24.718 | 24.965 | 1.0100 |

All output bits are equal. The other GATE rows did not regress:

- `gate-1x1x128`, 15-round cell ABBA (5 valid rounds): 0.992 to 1.023 paired median.
- `gate-64x64x128/f64`, 15-round cell ABBA (3 valid rounds): 0.990 / 1.001 / 1.009.
- `gate-32x32x128/f64`, 15-round cell ABBA (12 valid rounds): 1.005 / 1.002 / 1.001.
- `gate-64x64x4/f64` and `gate-32x32x32/f32`, the out-of-line stepped cases, 3-round
  ABBA: 0.87 to 0.93, keeping the earlier wins.
- One clean full GATE round (132 rows, paired ABBA): every row at most 1.025 except
  `arity-1/gate-64x64x128/f64` at 1.057; the 15-round cell measurement above puts
  that row at 0.990 (arity 1, 3 valid rounds).

## Second fix round: all-named operands keep the old copy loop

The evo2 15-round run of head `75e9242` still read the two `gate-4x4x128`
`f64` cells (arity 2 and 3) at +4.5 % to +4.7 %. For that layout every path
names every segment of every packed operand, so the named tile is the whole
`[segments, u]` block in buffer order, exactly the old tile. The remaining cost
was the named-tile path itself: a per-operand `Vec<Vec<Range<u64>>>` lookup, the
run-list match, and the extra loop bounds.

Head `df02dd8` adds `full_mask`: a packed operand whose paths name all its buffer
segments is copied by the old whole-block loop (`pack_all`), without a run list.
The named runs of the remaining operands are stored in one flat
`Vec<Range<u64>>` per operation with per-operand offsets, removing the
per-operand `Vec` indirection. Sparse shapes still copy only the segments their
paths name, so their gains are unchanged.

### Measurements (evo, 1T, pinned, no idle guard)

Ryzen AI 9 HX 470, one pinned core (CPU 3 in L3 domain 0-3; observer on CPU 4),
serial, AVX-512, performance governor, boost on, other workers on CPUs 0-2
running. ABBA, 20 rounds, paired median; base `bfd4f44` (with this PR's bench
file) -> `df02dd8`, microseconds, and the paired median ratio:

| `gate-4x4x128` | base us | new us | ratio (paired) |
| --- | ---: | ---: | ---: |
| arity 1, f32 | 7.685 | 7.703 | 1.0020 |
| arity 1, f64 | 10.015 | 10.130 | 1.0191 |
| arity 2, f32 | 12.463 | 12.690 | 1.0187 |
| arity 2, f64 | 16.840 | 16.845 | 1.0027 |
| arity 3, f32 | 17.722 | 17.715 | 0.9983 |
| arity 3, f64 | 24.450 | 24.523 | 1.0032 |

All output bits are equal. The two `f64` cells that motivated this round read
1.003; the other cells are within the noisy host's ~2 % spread. Sparse GATE rows
keep their gains in 3-round ABBA checks: `gate-1x256x128/f64` 0.004 to 0.007,
`gate-32x64x128/f64` 0.42 to 0.66, `gate-32x64x8/f64` 0.58 to 0.64,
`gate-1x256x8/f64` 0.03 to 0.08.

Not re-run: the evo2 promotion run, NEON.
