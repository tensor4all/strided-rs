# strided-rs#537: strided softmax block width x threads

Host `shinaoka-EVO-X1Pro` (Ryzen AI 9 HX 470), idle (load < 2), `f32`, `outer == 1`, shape `[inner, axis_len]`,
**21 samples per cell, median**, ~2 ms per sample (same harness as `#532`, `benches/softmax_axis.rs`).
Pins: 1T = cpu 7, 4T = cpu 4-7, 8T = cpu 0-7 (one thread per physical core). Raw: `block_sweep_evo-x1pro.txt`
(width sweep, via a measurement-only `MEASURE_BLOCK` override that is not in the PR) and
`policy_before_after_evo-x1pro.txt` (old vs new, interleaved). Noise between identical-code cells is up to ~±9%.
Bench: `cargo build --release -p strided-nn --bench softmax_axis_block`, then
`SAMPLES=21 THREADS=T AXIS=A taskset -c CPUS <binary> --bench`.

## What the old code did

`block_width` is `min(inner, cache block)` and the cache block is 2 MiB / (`axis_len * size`), so at `axis_len` 512 `f32`
it is 1024 columns. For `inner <= 1024`, `outer == 1` there is **one unit, hence one task**: the walk was serial at any
thread budget. That, not fork/join over cache lines, is why `#532`'s 8T speedup was 0.87-1.6x at rows 16 and 256.

## Width sweep, us (median), `axis_len` 512

| inner | T | 16 | 32 | 64 | 128 | 256 | old policy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 / 4 / 8 | 18.6 / 18.9 / 19.7 | 18.8 / 19.0 / 19.8 | 19.1 / 19.2 / 19.6 | 19.4 / 19.8 / 20.5 | 18.8 / 18.7 / 19.5 | 18.7 / 19.0 / 20.1 |
| 64 | 1 / 4 / 8 | 75.8 / 36.7 / 65.2 | 50.4 / 46.9 / 50.2 | 41.1 / 36.2 / 36.1 | 37.7 / 35.2 / 35.6 | 37.8 / 35.3 / 35.5 | 35.1 / 41.3 / 40.6 |
| 256 | 1 / 4 / 8 | 318 / 195 / 136 | 207 / 128 / 110 | 250 / 89 / 142 | 142 / 128 / 145 | 138 / 135 / 132 | 133 / 150 / 132 |
| 1024 | 1 / 4 / 8 | 1763 / 861 / 618 | 960 / 489 / 348 | 662 / 306 / 271 | 585 / **161** / 237 | 599 / 183 / 288 | **540** / 522 / 542 |

Widths above `inner` clamp to `inner`. `axis_len` 2048 (same file) tells the same story: 1T best is always the widest
block (`inner` 1024: 3.07 ms at 128, 8.1 ms at 16); 4T/8T best at `inner` 1024 is 128 (1.23 / 1.00 ms vs 3.5 ms serial).

## The two costs

* **Serial cost of one block.** Narrow blocks lose serial time: at `inner` 1024, 1T, width 16 is 3.3x the full-width walk
  (1763 vs 540 us), 32 is 1.8x, 64 is 1.2x, 128 is 1.08x. Each row visit pays a pulp dispatch and a pass over `inner`-strided
  lines, so per-row fixed cost is amortised only by wide rows. At `inner` 16 one block is 18.7 us for 512 rows x 3 passes
  (~12 ns per row-pass); that is the 2.86x of `#532` against the contiguous kernel and **no width can change it** (the floor
  is one 64 B line).
* **Per-call thread overhead.** When the call collapses to one task, a thread budget of 8 costs 0.0-1.4 us over serial
  (`inner` 16: 19.6 vs 18.5 us, `axis_len` 2048: 74.4 vs 75.2 us), inside the noise. The fixed cost of a *real* 8-way
  fork/join is not separable from memory-bandwidth effects with this harness; the visible number is 8T at `inner` 1024
  reaching 2.3x (234 vs 540 us), not 8x.

## Rule

**Split the strided walk into about `budget` column blocks, but never below 512 B of a row (128 `f32` / 64 `f64`
columns), so a small `inner` stays one serial block.** Width and threshold are one rule: the 1T optimum (widest) and the
4T/8T optimum (128) agree wherever there is anything to split, because a block of at least 128 columns costs <= 8% serial
time. A serial `Exec` keeps the cache block, so the 1T default is unchanged and a caller with a budget need not know its shape.

## Old vs new policy, us (median, 21 samples, interleaved)

| axis_len | inner | 1T old / new | 4T old / new | 8T old / new |
|---:|---:|---:|---:|---:|
| 512 | 16 | 18.8 / 18.5 | 18.7 / 18.9 | 19.5 / 19.6 |
| 512 | 64 | 35.5 / 37.5 | 37.5 / 40.6 | 45.9 / 40.5 |
| 512 | 256 | 133 / 147 | 134 / 128 | 132 / 130 |
| 512 | 1024 | 540 / 553 | 511 / **198 (2.58x)** | 554 / **234 (2.37x)** |
| 2048 | 16 | 75.2 / 77.0 | 76.3 / 75.8 | 74.8 / 74.4 |
| 2048 | 64 | 141 / 141 | 150 / 168 | 164 / 162 |
| 2048 | 256 | 544 / 543 | 541 / 480 | 537 / 518 |
| 2048 | 1024 | 3513 / 3489 | 1230 / 1234 | 891 / 831 |

1T rows run identical code (differences are noise, up to 9%). Below `inner` 256 the result is unchanged (still one
block). Only `inner` >= 1024 at small `axis_len` gains, which is exactly where the cache block was too wide to split.
Not fixed here: `inner` 16 / 64 / 256 do not scale (not splittable above the floor, or the split is break-even), and
`inner` 256 at 2048 gains ~1.1x; those need a cheaper per-row leaf, which is outside this issue.

Bit-identical: columns are independent and the per-column reductions run in source order, so no block width changes a bit;
`budget_dependent_block_width_is_bit_identical_to_serial` compares f32/f64 outputs bit for bit against serial at budgets 2/4/8.
