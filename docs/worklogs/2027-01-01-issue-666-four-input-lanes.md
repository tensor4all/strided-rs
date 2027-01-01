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
  slower. A four-input operation therefore takes the kernel only up to two packed
  segments per path (`MAX_PACKED_SEGMENTS_PER_PATH`). Packing cost 0.5 to 0.9 ns per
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

Diagnostic only: 2027-01-01, i9-13900HX, one pinned performance core, other jobs
running on every core, Rust 1.100.0, baseline target with AVX2 selected at run time.
Reference `c00eff2`, candidate `4d7e31b`, serial, order A B B A, lower of the two
process medians. `cargo bench --profile release -p strided-multilinear --bench
four_inputs` on each commit reproduces the rows; the bench file is copied into the
reference. All 58 outputs were the same bits.

| Row | Reference (us) | Candidate (us) | Ratio |
| --- | ---: | ---: | ---: |
| cubic, 367 terms, f32 | 15247 | 1132 | 0.074 |
| distance, direct, f32 | 163654 | 11560 | 0.071 |
| distance, three inputs then dot, f32 | 12992 | 12955 | 0.997 |
| arity 4, dense, 128 lanes, f32 / f64 | 688 / 726 | 81 / 198 | 0.12 / 0.27 |
| arity 4, one lane, f32 / f64 | 29.1 / 28.8 | 8.9 / 9.0 | 0.31 / 0.31 |
| arity 4, packed, f32 / f64 | 719 / 810 | 293 / 489 | 0.41 / 0.60 |
| arity 4, packed sparse, f32 / f64 | 27.2 / 31.6 | 29.4 / 33.7 | 1.08 / 1.07 |
| arities 1 to 3, 32 rows | | | 0.97 to 1.14 |
| arity 5, 12 rows | | | 0.96 to 1.05 |

The direct distance form needs 512 B of temporaries where the composed form needs
28.8 MiB, at about the same time. That is its case; it is not a speedup over the
composed form.

The arity 1 to 3 row bodies have the same instruction counts as before. The scalar
loop is unchanged too, but its rows read 2 to 5 % slower in both runs, which code
placement in the larger `accumulate_output` would explain; this host was too busy to
settle it.

## Code generation

The four-input rows keep eight accumulator vectors in registers with no vector
spill on AVX2, AVX-512 and NEON, and hold no fused multiply-add. No AVX2 body holds
an EVEX-only operand, which `scripts/check-runtime-simd-dispatch.py` now checks. The
text section of the benchmark binary grows by 219 KB (961 to 1180 KB), for 64 more
bodies.

## Not verified

- The real MACE coefficients, an AVX-512 host and NEON timings.
- An idle host under the shared protocol
  (tensor4all/strided-rs-benchmark-suite#90), so this is no promotion run.
