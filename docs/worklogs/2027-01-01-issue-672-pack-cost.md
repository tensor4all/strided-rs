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
  segments, and `pack_into` steps its pointers up to 64 lanes. Above, the indexed loop
  is faster: the compiler vectorises it behind an overlap check per segment.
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

- 32 paths or more (1968 cells): packing takes at most 1.048x the scalar loop's time.
- Scalar loop kept where packing was more than 3 % faster: one cell, 0.968x.
- Packed where packing was more than 3 % slower: 76 cells, nearly all with one to eight
  paths; the worst is 1.53x, one path over two segments at a lane stride of 64
  elements. The base packed those too.

## Before and after

Zen 5 core (CPU 3), AVX-512, base `bfd4f44` with the same bench file, order A B B A
twice, lowest of four process medians. All outputs have the same bits. Times in
microseconds for 64 batch rows.

| Paths x segments x lanes, stride | Type | 1 input | 2 inputs | 3 inputs |
| --- | --- | ---: | ---: | ---: |
| 1 x 256 x 128, 2 | f32 | 422 -> 4.2 | 1004 -> 5.7 | 1598 -> 7.6 |
| 1 x 256 x 128, 2 | f64 | 911 -> 5.3 | 1917 -> 7.8 | 2796 -> 10.4 |
| 1 x 256 x 8, 2 | f64 | 29.4 -> 2.1 | 57.8 -> 2.3 | 88.2 -> 2.5 |
| 32 x 64 x 128, 2 | f32 | 79.2 -> 43.4 | 156 -> 101 | 289 -> 161 |
| 32 x 64 x 128, 2 | f64 | 109 -> 63.0 | 403 -> 157 | 716 -> 472 |
| 32 x 64 x 8, 2 | f64 | 9.3 -> 5.5 | 17.4 -> 10.6 | 25.9 -> 16.3 |
| 32 x 64 x 128, 16 | f64 | 838 -> 397 | 1725 -> 967 | 2616 -> 1502 |
| 64 x 64 x 4, 2 (all named) | f64 | 11.2 -> 10.2 | 16.8 -> 14.8 | 23.4 -> 20.9 |
| 32 x 32 x 128, 2 (all named) | f32 | 42.0 -> 43.1 | 83.3 -> 85.3 | 130 -> 129 |

Three of 179 rows read more than 1.03x, all `f64` at 128 lanes with every segment
named, in samples that spread by up to 1.2x. In 24 alternating pairs they read 0.97x to
1.02x.

**What is still slower.** Of 2136 grid cells compared with the base, 122 read more than
1.03x; in ten alternating pairs 29 of them stayed there, at most 1.11x. In 22 of these
one path reads a buffer of one segment at 128 lanes: both builds copy that one segment,
and the out-of-line call costs up to 34 ns per batch row, mostly 4 to 10 ns. The bench
row for it, `gate-1x1x128`, reads 1.03x to 1.05x in 20 alternating pairs. The other
seven are single cells between 1.03x and 1.07x. Inlining the long-lane loop did not
remove this, and made short-lane rows up to 1.25x slower.

## Also found

- **Buffer placement in the bench.** `cubic/f32` read 1.36x with identical kernel code:
  the builds' heap blocks had different offsets to a cache line. The bench now places
  its blocks at fixed alignments, and the row reads the same in both builds.
- **Prefetching the next named segment** made almost every row slower, up to 1.69x.

Not measured: NEON, and an idle host under the shared benchmark protocol.
