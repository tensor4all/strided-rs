# Four-input lane kernel for issue #666

[Issue #666](https://github.com/tensor4all/strided-rs/issues/666): a
channel-weighted cubic and a direct scalar distance derivative both use four
inputs, which the lane kernel refused, so they ran the scalar per-lane loop.

## Decisions

- **One arity limit.** `MAX_LANE_INPUTS` in `plan.rs` decides the route. The
  replay's arity match and the kernel's mask table cover exactly that range; an
  arity the planner does not mark can no longer fall into the three-input case.
- **Tiles per occurrence.** A packed buffer that repeats gets one tile per operand,
  in planning and in replay. Sharing a tile is left out.
- **A packing gate for four inputs only.** The replay packs every segment of a
  lane-strided input at every batch point, while the scalar loop reads only the
  segments the paths name. Raising the limit alone, as the issue's experiment does,
  made one path over four 64-segment strided inputs 37x (`f32`) and 61x (`f64`)
  slower. A four-input operation with packed inputs therefore takes the kernel only
  up to two packed segments per path, counted per operand occurrence
  (`MAX_PACKED_SEGMENTS_PER_PATH`); one without packed inputs always takes it. The
  owner accepted the rule for now. Packing cost 0.5 to 0.9 ns per
  element and the scalar loop about 2.6 ns per path and lane, so break-even is near
  three to five; the bound is on the safe side. Both routes give the same bits.
- **Arities one to three are not gated.** They have the same weakness
  (`arity-3/packed-sparse`), but their routing is outside the issue.
- **Arithmetic.** Product in operand order from the rounded coefficient, then one
  add. No fused multiply-add and no reassociation.

## Correctness

`tests/four_inputs.rs` compares bits with an independent fixed-order oracle: all 16
masks in both types over lane extents around the vector and chunk widths, every
input and output mode, overwrite and accumulation, runs around `BLOCK_ROWS`, mixed
three-, four- and five-input operations on one packed buffer, exact scratch with a
guard behind it, and both sides of the packing gate. The pre-change scalar route
passes the same bit comparisons, and a seeded scratch under-reservation and a seeded
fused multiply-add each fail them.

## Measurements

Diagnostic only: 2027-01-01, i9-13900HX, one pinned performance core that was idle
before the run (load average 4 on 24 cores, no governor or boost control), Rust
1.100.0, baseline target with AVX2 selected at run time. Reference `c00eff2`,
candidate `4d7e31b`, serial, order A B B A, lower of the two process medians.
`cargo bench --profile release -p strided-multilinear --bench four_inputs` on each
commit reproduces the rows; the bench file is copied into the reference. All 59
outputs were the same bits.

| Row | Reference (us) | Candidate (us) | Ratio |
| --- | ---: | ---: | ---: |
| cubic, 367 terms, f32 | 15219 | 1126 | 0.074 |
| distance, direct, f32 | 163469 | 10913 | 0.067 |
| distance, three inputs then dot, f32 | 12439 | 12433 | 1.000 |
| arity 4, dense, 128 lanes, f32 / f64 | 685 / 725 | 84 / 198 | 0.12 / 0.27 |
| arity 4, one lane, f32 / f64 | 28.9 / 28.7 | 8.9 / 8.9 | 0.31 / 0.31 |
| arity 4, packed, f32 / f64 | 724 / 803 | 303 / 493 | 0.42 / 0.61 |
| arity 4, packed sparse, f32 / f64 | 26.9 / 31.0 | 29.2 / 33.6 | 1.09 / 1.08 |
| arities 1 to 3, 32 rows | | | 0.95 to 1.14, median 1.01 |
| arity 5, 12 rows | | | 0.97 to 1.07, median 1.03 |

The direct distance form needs 512 B of temporaries where the composed form needs
28.8 MiB, and takes 12 % less time here. The gain over the best existing route is the
memory; the 15x is against the scalar four-input route only.

The arity 1 to 3 row bodies have the same instruction counts as before, and the
scalar loop is unchanged in the source. Its rows (arity 5 and the gated sparse case)
still read a few percent slower. Moving that loop out of line scattered the arity 5
rows over 0.89 to 1.09 instead of removing the drift, which suggests code placement;
the attempt was dropped.

## Code generation

The four-input rows keep eight accumulator vectors in registers with no vector
spill on AVX2, AVX-512 and NEON, and hold no fused multiply-add. No AVX2 body holds
an EVEX-encoded instruction or a mask register, which
`scripts/check-runtime-simd-dispatch.py` now checks on the instruction bytes. The text
section of the benchmark binary grows by 219 KB (961 to 1180 KB), for 64 more AVX2
and AVX-512 bodies, and an uncached release build of the crate alone goes from 5.1 s
to 11.5 s.

## Not verified

- The real MACE coefficients, an AVX-512 host and NEON timings.
- An idle host under the shared protocol
  (tensor4all/strided-rs-benchmark-suite#90), so this is no promotion run.
