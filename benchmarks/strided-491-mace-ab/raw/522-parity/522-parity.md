# #522 — MACE A/B parity table, x86-64 and Apple M5

Reporting only: every number is regenerated from the recorded `raw/` data by
`raw/522-parity/522-parity-table.py` (output: `522-parity-table.txt`). Nothing was re-run.

**`ratio` = strided / llmlip, measured per platform; lower = strided faster. The two platforms'
absolute times are not comparable (different CPUs, different llmlip builds, different SIMD width,
unpinned on macOS); compare ratios within a platform, and only the *direction* across platforms.**

## What differs between the two platforms (read before comparing)

| | x86-64 | Apple M5 |
|---|---|---|
| host | EVO-X2, Ryzen AI MAX+ 395, Linux, `PIN=1 SETTLE=5` | Apple M5 Max, macOS 26.7.2, `PIN=0 SETTLE=5` (no core binding) |
| SIMD | V4 (AVX-512): 8 f64 / 16 f32 lanes | NEON: 2 f64 / 4 f32 lanes |
| **before** | `raw/496-after` — the state after the #496 fix (#497, fe97a7b), **before** #499 and #501 | `raw/500-before4` — main `dcdf3f0` (**includes** #499), **before** #501 |
| **after** | `raw/522-rebaseline` — main **`03e8760`** | `raw/500-after7` — code at **`6c86031`** (#501) |

- **The two "before" states are different commits**, so the before/after column is *not* the same change on both platforms:
  x86-64 spans #498/#499/#501 (and later), M5 spans #501 only.
- **The M5 was NOT re-run at `03e8760`.** Its "after" is the recorded `500-after7`, code at #501.
  Between #501 and `03e8760` main also gained #505, #526 (strided-basic tile walk), #524, #528, etc.; their
  effect on M5 is unmeasured. The x86-64 f32 4T observation below is exactly the kind of effect this leaves open.
- The vjp **before** and **after (split)** columns time strided's x/w/y as three separate calls, which is what
  `raw/496-after` recorded, so those two columns are like for like. **after (fused)** is the one-pass call added
  with #499 and is not comparable to `496-after`.
- llmlip is the out-of-repo tree recorded in each `host.txt`, assumed unchanged between campaigns, not verified.

## x86-64 — before = `496-after`, after = `03e8760`

| platform | cell | dtype | atoms | threads | before (ratio) | after (ratio, split) | after (ratio, fused) | after/before | strided ms before -> after |
|---|---|---|---|---|---|---|---|---|---|
| x86-64 | cg-fwd | f64 | 128 | 1T | 0.361 | 0.208 |  | 0.58 | 28.1 -> 16.2 |
| x86-64 | cg-fwd | f64 | 1024 | 1T | 0.364 | 0.228 |  | 0.63 | 231.4 -> 144.8 |
| x86-64 | cg-fwd | f64 | 128 | 4T | 0.707 | 0.432 |  | 0.61 | 7.2 -> 4.5 |
| x86-64 | cg-fwd | f64 | 1024 | 4T | 0.734 | 0.457 |  | 0.62 | 64.7 -> 39.6 |
| x86-64 | cg-fwd | f32 | 128 | 1T | 0.613 | 0.268 |  | 0.44 | 21.6 -> 9.3 |
| x86-64 | cg-fwd | f32 | 1024 | 1T | 0.653 | 0.331 |  | 0.51 | 182.7 -> 92.9 |
| x86-64 | cg-fwd | f32 | 128 | 4T | 0.580 | 0.281 |  | 0.48 | 5.2 -> 2.5 |
| x86-64 | cg-fwd | f32 | 1024 | 4T | 0.681 | 0.382 |  | 0.56 | 49.0 -> 27.5 |
| x86-64 | cg-vjp | f64 | 128 | 1T | 0.482 | 0.273 | 0.223 | 0.57 | 94.4 -> 53.4 |
| x86-64 | cg-vjp | f64 | 1024 | 1T | 0.555 | 0.286 | 0.242 | 0.52 | 859.9 -> 446.3 |
| x86-64 | cg-vjp | f64 | 128 | 4T | 0.769 | 0.420 | 0.341 | 0.55 | 28.9 -> 14.5 |
| x86-64 | cg-vjp | f64 | 1024 | 4T | 0.957 | 0.422 | 0.371 | 0.44 | 257.8 -> 110.8 |
| x86-64 | cg-vjp | f32 | 128 | 1T | 1.526 | 0.635 | 0.586 | 0.42 | 69.6 -> 29.1 |
| x86-64 | cg-vjp | f32 | 1024 | 1T | 1.384 | 0.591 | 0.511 | 0.43 | 596.4 -> 254.0 |
| x86-64 | cg-vjp | f32 | 128 | 4T | 1.512 | 0.671 | 0.583 | 0.44 | 18.2 -> 8.1 |
| x86-64 | cg-vjp | f32 | 1024 | 4T | 1.089 | 0.419 | 0.358 | 0.38 | 179.4 -> 67.8 |

## Apple M5 — before = `500-before4` (dcdf3f0), after = `500-after7` (#501, 6c86031; not re-run at 03e8760)

| platform | cell | dtype | atoms | threads | before (ratio) | after (ratio, split) | after (ratio, fused) | after/before | strided ms before -> after |
|---|---|---|---|---|---|---|---|---|---|
| Apple M5 | cg-fwd | f64 | 128 | 1T | 0.305 | 0.236 |  | 0.77 | 13.6 -> 10.5 |
| Apple M5 | cg-fwd | f64 | 1024 | 1T | 0.308 | 0.240 |  | 0.78 | 109.1 -> 86.1 |
| Apple M5 | cg-fwd | f64 | 128 | 4T | 0.479 | 0.373 |  | 0.78 | 3.5 -> 2.8 |
| Apple M5 | cg-fwd | f64 | 1024 | 4T | 0.500 | 0.391 |  | 0.78 | 29.9 -> 24.8 |
| Apple M5 | cg-fwd | f32 | 128 | 1T | 0.367 | 0.313 |  | 0.85 | 6.6 -> 5.7 |
| Apple M5 | cg-fwd | f32 | 1024 | 1T | 0.392 | 0.334 |  | 0.85 | 57.8 -> 49.7 |
| Apple M5 | cg-fwd | f32 | 128 | 4T | 0.348 | 0.275 |  | 0.79 | 1.8 -> 1.4 |
| Apple M5 | cg-fwd | f32 | 1024 | 4T | 0.370 | 0.315 |  | 0.85 | 15.9 -> 13.6 |
| Apple M5 | cg-vjp | f64 | 128 | 1T | 0.878 | 0.731 | 0.716 | 0.83 | 42.3 -> 35.4 |
| Apple M5 | cg-vjp | f64 | 1024 | 1T | 0.879 | 0.787 | 0.739 | 0.90 | 354.3 -> 309.4 |
| Apple M5 | cg-vjp | f64 | 128 | 4T | 0.914 | 0.766 | 0.718 | 0.84 | 13.6 -> 12.1 |
| Apple M5 | cg-vjp | f64 | 1024 | 4T | 0.913 | 0.793 | 0.732 | 0.87 | 116.2 -> 100.9 |
| Apple M5 | cg-vjp | f32 | 128 | 1T | 0.817 | 0.689 | 0.664 | 0.84 | 24.3 -> 20.9 |
| Apple M5 | cg-vjp | f32 | 1024 | 1T | 0.833 | 0.702 | 0.664 | 0.84 | 203.1 -> 172.9 |
| Apple M5 | cg-vjp | f32 | 128 | 4T | 0.813 | 0.700 | 0.672 | 0.86 | 7.7 -> 6.3 |
| Apple M5 | cg-vjp | f32 | 1024 | 4T | 0.827 | 0.707 | 0.656 | 0.85 | 62.9 -> 53.7 |

## Unexplained: f32 4T is 8-11 % slower at `03e8760` than at `131baaa` (x86-64)

| cell | dtype | atoms | 4T @131baaa | 4T @03e8760 | change | llmlip change |
|---|---|---|---|---|---|---|
| cg-fwd | f32 | 128 | 2.31 | 2.50 | +8.3 % | -7.5 % |
| cg-fwd | f32 | 1024 | 24.79 | 27.53 | +11.0 % | -0.4 % |
| cg-vjp | f32 | 128 | 6.37 | 7.01 | +10.1 % | +0.5 % |
| cg-vjp | f32 | 1024 | 53.53 | 57.87 | +8.1 % | +0.1 % |
| cg-fwd | f64 | 128 | 4.59 | 4.46 | -2.9 % | +0.9 % |
| cg-fwd | f64 | 1024 | 39.49 | 39.61 | +0.3 % | +0.2 % |
| cg-vjp | f64 | 128 | 11.81 | 11.81 | +0.0 % | -5.8 % |
| cg-vjp | f64 | 1024 | 97.01 | 97.54 | +0.5 % | +0.8 % |

All four **f32** 4T cells moved +8.1 / +8.3 / +10.1 / +11.0 % while **f64** 4T stayed within ±3 % and
llmlip's own medians stayed within ±0.5 % (one cell, f32 fwd 128, -7.5 %). `strided-multilinear` is unchanged
between the two commits but `strided-basic` changed (tile walk #526, alias checks #524, `serial_cost` #521); **it
was not bisected and is not attributed to noise.** The same anchor cell spans about 10 % within the one
`522-rebaseline` campaign, so +8.1 / +8.3 % are inside that floor and +10.1 / +11.0 % are not. Both tables are
measurements; neither supersedes the other. Not measured: `perf stat` counters (`perf_event_paranoid=4`, no root),
the Intel minisforum host, any M5 run at `03e8760`.

## What remains is a scaling difference, not a regression

f64 -> f32 speedup at 1T / 1024 atoms, x86-64 `03e8760`:

cg-fwd: strided 1.56x, llmlip 2.26x
cg-vjp: strided 1.72x, llmlip 3.63x

`cg-vjp f32` now sits below 1 on both platforms (x86-64 0.586 / 0.511 fused at 1T, M5 0.664 / 0.664). The
f32/f64 VJP code path is identical in kernel tier and instruction count (`raw/522-rebaseline/522-diagnosis.txt`), so
the remaining gap sits in how llmlip's f32 scales (3.63x vs strided 1.72x); no f32-specific cost is left in strided.
That reading of llmlip is an observation, not a proven cause (no llmlip profile).
