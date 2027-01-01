# Packing cost of one- to three-input operations for issue #672

[Issue #672](https://github.com/tensor4all/strided-rs/issues/672): the replay packs
every segment of a lane-strided input at every batch point, so few paths over many
segments ran up to 201x slower through the lane kernel than through the scalar loop.

## Decision

- **Decide by the work.** `plan/pack_cost.rs` estimates, for one batch point, what
  the copies cost and what the paths save, and packs only when the saving is larger.
  The inputs are the path count, the segments copied, the segments no path names,
  the lanes, the element size, both strides and the arity. The formula is in the
  module documentation.
- **No fixed limit of segments per path.** The four-input limit of two would send 64
  paths over 64 segments with three inputs (three per path) to the scalar loop, which
  the issue measured 1.4x to 2.1x slower.
- **Unread segments are charged for their cache lines.** The scalar loop loads the
  segments the paths name anyway; only the others are extra memory traffic.
- **Decided at compile time.** The batch extent is a call argument, so the estimate
  cannot see whether a whole call fits in cache. Where that changes the answer, the
  operation keeps the scalar loop (see the limits below).
- **Left out.** Packing only the segments that paths name would bound the copies by
  the path count and make most of the gate unnecessary. It changes the tile layout
  and the offsets, so it is a separate change. Four inputs keep their own limit.

## Coefficients

Picoseconds; only ratios matter. Measured on a Ryzen AI 9 HX 470 (Zen 5 core, 16 MB
L3 domain), one pinned core, serial, performance governor, boost on, other jobs
running, Rust 1.100, base `bfd4f44`, both routes forced in one process and
alternated, AVX2 and AVX-512. The grid: 1 to 3 inputs, all or some of them packed, 1
to 86 paths, 1 to 256 segments, 2 to 512 lanes, strides 2 to 64 and transposed, `f32`
and `f64`, batches of 4, 16 and 64 rows; 3336 cells, same bits on both routes in each.

A least-squares fit gave the form and the starting values. They were then adjusted on
the same cells, with the issue's i9-13900HX rows as constraints, so the grid is not an
independent check.

| Constant | Value | What it covers |
| --- | ---: | --- |
| `ROW` | 18000 | dispatch and tile setup of one operation row |
| `SEGMENT` | 900 | loop overhead of copying one segment |
| `COPY_BYTE` | 50 | copying one byte |
| `UNREAD_BYTE` | 20 | one byte of memory span only the copy touches, 64 per element at most |
| `PATH`, `PATH_INPUT` | 2000, 1000 | scalar overhead per path, and per input |
| `LANE`, `LANE_INPUT` | 1300, 250 | scalar work per path and lane, and per input |

Over the grid, always packing is a geometric mean of 1.29x to 1.39x from the better
route, and the estimate 1.02x to 1.06x. It packs in 10 cells where packing was more
than 5 % slower with AVX-512, at most 1.19x, and in one cell (1.05x) with AVX2. Of
the issue's 54 tabulated stride-2 cells it picks the slower route in three, all one
path in `f64`, where packing was 1 %, 4 % and 16 % faster.

## Measurements

Diagnostic only. Same host and conditions, AVX-512, `bfd4f44` against `8d3f64b`,
order A B B A, lower of the two process medians, 64 batch rows; `cargo bench --profile
release -p strided-multilinear --bench four_inputs`, with the bench file copied into
the base. All 143 outputs have the same bits. Microseconds, ratio in parentheses.

| Paths x segments x lanes, stride | Type | 1 input | 2 inputs | 3 inputs |
| --- | --- | ---: | ---: | ---: |
| 1 x 16 x 128, 2 | f32 | 31.6 -> 15.6 (0.50) | 59.6 -> 18.2 (0.31) | 89.7 -> 18.6 (0.21) |
| 1 x 16 x 128, 2 | f64 | 41.6 -> 13.5 (0.33) | 84.8 -> 16.7 (0.20) | 184 -> 20.5 (0.11) |
| 1 x 256 x 128, 2 | f32 | 597 -> 15.6 (0.026) | 1127 -> 18.6 (0.017) | 1765 -> 19.5 (0.011) |
| 1 x 256 x 128, 2 | f64 | 1016 -> 13.9 (0.014) | 2149 -> 17.2 (0.008) | 3113 -> 20.7 (0.007) |
| 1 x 256 x 8, 2 | f32 | 39.9 -> 3.4 (0.084) | 80.2 -> 3.6 (0.045) | 123 -> 3.9 (0.031) |
| 1 x 256 x 8, 2 | f64 | 44.0 -> 3.4 (0.078) | 86.8 -> 3.7 (0.043) | 156 -> 4.0 (0.025) |
| 32 x 64 x 128, 2 | f32 | 125 -> 127 (1.02) | 322 -> 343 (1.06) | 527 -> 528 (1.00) |
| 32 x 64 x 128, 2 | f64 | 275 -> 282 (1.03) | 546 -> 1253 (**2.30**) | 832 -> 1581 (**1.90**) |
| 32 x 64 x 8, 2 | f64 | 15.0 -> 15.4 (1.03) | 27.5 -> 41.8 (**1.52**) | 41.3 -> 57.8 (**1.40**) |
| 64 x 64 x 128, 2 | f64 | 282 -> 309 (1.10) | 593 -> 590 (1.00) | 893 -> 913 (1.02) |
| 32 x 64 x 128, 16 | f32 | 763 -> 1204 (**1.58**) | 1742 -> 1982 (**1.14**) | 2606 -> 2559 (0.98) |
| 32 x 64 x 128, 16 | f64 | 935 -> 1693 (**1.81**) | 1841 -> 3781 (**2.05**) | 2822 -> 5016 (**1.78**) |

The 26 gate rows that still pack read 0.94 to 1.10, median 1.02; the 53 rows outside
the gate 0.97 to 1.10, median 1.00. Their routes are the same as before, so this is
the noise of the run.

## Known limits

- **Hosts and cache states disagree at 32 paths over 64 segments, half of them
  unread.** For `f64` at stride 2 and 128 lanes the issue measured packing 1.18x and
  1.39x *slower* on the i9 (two and three inputs); here it is about 2x *faster* with
  64 batch rows, and at four rows 0.84x and 1.00x of the scalar time. At stride 16 and
  four rows packing loses 1.3x to 1.8x, and at 64 rows it wins. The gate keeps
  the scalar loop in these layouts, which costs this host the bold rows above.
- One path over two `f64` segments with two inputs loses 17 % here.
- No run on an idle host under the shared protocol, and no NEON timing.
