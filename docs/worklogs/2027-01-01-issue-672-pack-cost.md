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
