# #522 — MACE A/B parity table, x86-64 and Apple M5

Reporting only; nothing was re-run. The four tables below are generated from the recorded `raw/` data by
`raw/522-parity/522-parity-table.py` (output: `522-parity-table.txt`). The other figures quoted in the prose (per-cell delta ramp, anchor reads, split-basis recomputations, llmlip 1560 vs 393 ms, diagnosis counts) were recomputed by hand from the same records and are not in the script's output.

`after/before` in the main tables is **(after ratio) / (before ratio)**, a ratio of strided/llmlip ratios, not the strided-time ratio of the neighbouring `strided ms` column (e.g. x86 `cg-vjp f64 4T 128`: 0.55 here, strided time ratio 0.50).

**`ratio` = strided / llmlip, measured per platform; lower = strided faster. The two platforms'
absolute times are not comparable (different CPUs, different llmlip builds, different SIMD width,
unpinned on macOS); compare ratios within a platform, and only the *direction* across platforms.**

## What differs between the two platforms (read before comparing)

| | x86-64 | Apple M5 |
|---|---|---|
| host | EVO-X2, Ryzen AI MAX+ 395, Linux, `PIN=1 SETTLE=5` for the **after** campaign (`raw/522-rebaseline`); the `raw/496-after` before campaign pinned the same cpus (1T cpu 4, 4T cpus 4-7, per its `campaign.txt` headers; `campaign.sh` at `fe97a7b` always used `taskset`) but had **no settle pause** (`SETTLE` did not exist yet), and has no `host.txt`/`commands.txt` | Apple M5 Max, macOS 26.7.2, `PIN=0 SETTLE=5` (no core binding) |
| SIMD | V4 (AVX-512): 8 f64 / 16 f32 lanes | NEON: 2 f64 / 4 f32 lanes |
| **before** | `raw/496-after` — recorded on the #496 fix branch; I take it to be the state of #497 (`fe97a7b`), **before** #499 and #501. No commit is recorded, and the run (2026-11-17 21:58 +0900) **predates** the #496 branch commit (23:04) and `fe97a7b` (23:18), so it measured an uncommitted working tree: anything changed in the last ~hour before commit is unmeasured. The tie is inferred | `raw/500-before4` — main `dcdf3f0` (**includes** #499), **before** #501 |
| **after** | `raw/522-rebaseline` — main **`03e8760`** | `raw/500-after7` — `commands.txt` records the branch `perf/500-aarch64-m5` (main `dcdf3f0` + the #501 kernel), not a SHA; I take it to equal `6c86031` (#501, whose parent is `dcdf3f0`), inferred, not recorded |

- **The two "before" states are different commits**, so the before/after column is *not* the same change on both platforms:
  x86-64 spans #498/#499/#501 (and later), M5 spans #501 only.
- **The M5 was NOT re-run at `03e8760`.** Its "after" is the recorded `500-after7`, code at #501.
  Between #501 and `03e8760` main also gained #505, #526 (strided-basic tile walk), #524, #528, etc.; their
  effect on M5 is unmeasured. The x86-64 f32 4T observation below is exactly the kind of effect this leaves open.
- **The x86-64 harness also changed between the two campaigns** (`git diff fe97a7b 03e8760 -- src/main.rs src/measure.rs campaign.sh`): the measure loop gained a fifth interleaved side (`run_fused`) beside `run_llmlip, run_x, run_w, run_y`, and `campaign.sh` gained `SETTLE`. So `after/before` attributes to the library only what the library changed *plus* these protocol differences; the 131baaa vs 03e8760 comparison is not affected by *source* changes (harness files identical). **A third difference is data-driven, not in the source:** the per-side calibration (`timed_calls`/`inner`) differs between campaigns, e.g. strided forward `cg-fwd f64 1T 128` is 15 calls / inner 1 in `496-after` and 30 / 2 in `522-rebaseline`; `cg-fwd f64 4T 128` is 60 / 4 in `522-x86` (131baaa) and 120 / 8 in `522-rebaseline`. A sample is therefore a batch of a different size, correlated with the speed change being measured. For the four f32 4T cells behind the +8-11 % observation the calibration is identical in both campaigns (so it does not explain that finding); the only 4T calibration change there is `cg-fwd f64 4T 128`, which moved -2.9 %. It does affect the `after/before` columns against `496-after`.
- The vjp **before** and **after (split)** columns time strided's x/w/y as three separate calls, which is what
  `raw/496-after` recorded, so those two columns are like for like. **after (fused)** is the one-pass call added
  with #499 and is not comparable to `496-after`.
- llmlip is an out-of-repo tree. `raw/522-rebaseline/host.txt` records its pin (`6bfb0418`), as does `raw/500-before4/commands.txt` for the M5 before campaign; `raw/500-after7/commands.txt` (the M5 after campaign) records **no** llmlip pin; `raw/522-x86/host.txt` and `raw/496-after` do not either, so "llmlip unchanged between campaigns" is an assumption, not a verified fact, for the 131baaa and 496-after columns and for the M5 before/after pair.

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

Strided medians in this table are the **fused** VJP call for `cg-vjp` rows (as in `raw/522-rebaseline-table.txt`), so they differ from the split-total `strided ms` column of the tables above (e.g. vjp f32 1024 4T: 57.87 ms fused here, 67.8 ms split above). The percentages compare like with like (fused vs fused).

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
llmlip's own medians moved by ≤ 0.9 % in six of the eight cells, but by -7.5 % (f32 fwd 128) and -5.8 % (**f64** vjp 128) in two, so llmlip's own run-to-run movement at 4T is not negligible either. `strided-multilinear` is unchanged
between the two commits but `strided-basic` changed (tile walk #526, alias checks #524; `#521` `serial_cost` is the 131baaa commit itself, so it is not a candidate); **it
was not bisected and is not attributed to noise.** The noise floor is only roughly known: in the one `522-rebaseline` campaign the f64 **1T** anchor cell (`cg-fwd f64 1T 128`) was read three times, 16.95 -> 17.68 ms (the campaign's own line prints 4.2 %) and 16.16 ms (the cell's own run), a 9.4 % peak-to-peak spread (`raw/522-rebaseline-table.txt`). That floor comes from a 1T f64 cell, is applied here to 4T f32 cells, and llmlip's own 4T medians moved -5.8 / -7.5 % in two cells, so treat +8.1 / +8.3 % as not distinguishable from it and +10.1 / +11.0 % as probably above it, not as established. **Position and drift caveat (the attribution is undetermined):** both campaigns ran the same 16 cells in the same order, so the four f32 4T cells are the last two of each 8-cell block in both. The per-cell strided deltas in campaign order for the 128-atom block (fused basis) are -9.7, -6.3, -2.9, 0.0, +3.1, +1.0, +8.3, +10.1 % (f64 1T fwd, f64 1T vjp, f64 4T fwd, f64 4T vjp, f32 1T fwd, f32 1T vjp, f32 4T fwd, f32 4T vjp): a rough ramp with position in that block, spanning ~20 %. **The 1024-atom block does not ramp** (-1.3, +5.8, +0.3, +0.5, +0.1, -1.0, +11.0, +8.1 %: the two cells before the f32 4T pair move +0.1 / -1.0 %), so position alone cannot explain +11.0 / +8.1 %; the anchor-drift offset is the part of this caveat that applies to both blocks. The two campaigns' strided anchors also drifted in opposite directions (`522-rebaseline`: 16.9 -> 17.7 ms, +4.2 %; `522-x86` at 131baaa: 17.7 -> 17.0 ms, -3.5 %), so the 03e8760 run's strided anchor is -4.0 % relative to the 131baaa run's at the start and +3.7 % at the end (a ~8-point swing in the offset between the runs). Offsets of that size are comparable to the +8.1 / +8.3 % deltas but smaller than them, so they cannot be ruled out as a partial contributor. This does not show the regression is absent, only that "f32 4T" is not separable from drift (and, in the 128-atom block, position) in the recorded data; no anchor-normalised comparison was made. Both tables are
measurements; neither supersedes the other. Not measured: `perf stat` counters (`perf_event_paranoid=4`, no root),
the Intel minisforum host, any M5 run at `03e8760`.

## What remains: is strided at its width limit? (f64 -> f32 columns, so the reasoning can be checked)

(All `cg-vjp` rows of this table, including the two "strided ahead" columns, use strided's **fused** call; recomputed from the split totals the 1T VJP "ahead" figures are 3.66 / 3.50 (f64) and 1.57 / 1.69 (f32) rather than 4.1-4.5 / 1.7-2.0. So e.g. strided's x86 f64/f32 speedup is 1.62-1.72x here but 1.63-1.84x if recomputed from the split totals of the main tables (x86-64 VJP 128/1024 at 1T/4T: 1.84, 1.76, 1.80, 1.63); still at or below the 2x limit on either basis.)

Going f64 -> f32 doubles the lanes (x86-64 V4: 8 -> 16; M5 NEON: 2 -> 4), so a precision change alone can buy
**at most 2x** on a kernel that is bound by lane width. A speedup above 2x then cannot come from the f32 path
being better; the extra factor has to sit in the slower f64 path. *Assumption:* the kernel is lane-bound. f32 also halves the bytes moved (peak-live 1.97x in `522-diagnosis.txt`), so a memory-traffic- or page-fault-bound kernel could exceed 2x without an f64 defect; the evidence for lane-bound strided is the identical tier and instruction counts, not a derivation, and I have no llmlip profile. llmlip also makes 17 allocation calls per VJP call in f32 against 46 in f64 (`522-diagnosis.txt`), which is the one recorded non-width difference on its side. This is *not* "strided has headroom to reach
llmlip's 3.6x" — that would exceed the limit.

| platform | cell | atoms | threads | strided f64/f32 | llmlip f64/f32 | strided ahead f64 (1/ratio) | strided ahead f32 (1/ratio) |
|---|---|---|---|---|---|---|---|
| x86-64 @03e8760 | cg-fwd | 128 | 1T | 1.74x | 2.25x | 4.81x | 3.74x |
| x86-64 @03e8760 | cg-fwd | 128 | 4T | 1.79x | 1.16x | 2.31x | 3.56x |
| x86-64 @03e8760 | cg-fwd | 1024 | 1T | 1.56x | 2.26x | 4.38x | 3.02x |
| x86-64 @03e8760 | cg-fwd | 1024 | 4T | 1.44x | 1.20x | 2.19x | 2.62x |
| x86-64 @03e8760 | cg-vjp | 128 | 1T | 1.62x | 4.26x | 4.49x | 1.71x |
| x86-64 @03e8760 | cg-vjp | 128 | 4T | 1.68x | 2.88x | 2.93x | 1.72x |
| x86-64 @03e8760 | cg-vjp | 1024 | 1T | 1.72x | 3.63x | 4.13x | 1.96x |
| x86-64 @03e8760 | cg-vjp | 1024 | 4T | 1.69x | 1.63x | 2.69x | 2.79x |
| Apple M5 @6c86031 | cg-fwd | 128 | 1T | 1.83x | 2.42x | 4.23x | 3.20x |
| Apple M5 @6c86031 | cg-fwd | 128 | 4T | 1.92x | 1.42x | 2.68x | 3.64x |
| Apple M5 @6c86031 | cg-fwd | 1024 | 1T | 1.73x | 2.42x | 4.17x | 2.99x |
| Apple M5 @6c86031 | cg-fwd | 1024 | 4T | 1.82x | 1.47x | 2.56x | 3.17x |
| Apple M5 @6c86031 | cg-vjp | 128 | 1T | 1.72x | 1.60x | 1.40x | 1.51x |
| Apple M5 @6c86031 | cg-vjp | 128 | 4T | 1.87x | 1.75x | 1.39x | 1.49x |
| Apple M5 @6c86031 | cg-vjp | 1024 | 1T | 1.78x | 1.60x | 1.35x | 1.51x |
| Apple M5 @6c86031 | cg-vjp | 1024 | 4T | 1.87x | 1.67x | 1.37x | 1.52x |

Reading, scoped to what the rows show:

- **x86-64 VJP: strided is within the limit, llmlip is above it.** Strided's f64/f32 speedup is 1.62-1.72x (at or below the 2x limit; this is consistent with a lane-bound kernel but cannot show it runs at its own lane peak, since a kernel at 80 % of peak gives the same ratio) in all four VJP
  cells (limit 2x); llmlip's is 4.26x / 3.63x at 1T (and 2.88x at 128 atoms 4T), above the limit, so the extra factor is
  in llmlip's *f64* path. The consequence is where most of strided's advantage comes from: at 1T VJP strided is
  **4.1-4.5x ahead in f64 and 1.7-2.0x ahead in f32**.
- Forward, x86-64 1T: same shape (llmlip 2.25-2.26x, strided 1.56-1.74x), smaller effect on the ratio.
- **Not x86-only-proof, so not generalised:** at 4T the x86-64 llmlip speedups are 1.16-2.88x (forward 1.16-1.20x, VJP 1.63-2.88x; the 128-atom VJP cell at 2.88x is also above the 2x limit), and on
  **Apple M5** llmlip's VJP f64/f32 is 1.60-1.75x, *below* the limit, strided's 1.72-1.87x. There the f64 advantage
  is only 1.35-1.40x and the f32 one 1.49-1.52x, i.e. llmlip's f64 VJP is not unusually slow on the M5. (The record
  has llmlip's f64 VJP at 1560 ms on x86-64 vs 393 ms on M5, which is consistent with this but is an observation, not a
  proven cause: there is no llmlip profile.)
- `cg-vjp f32` is below 1 on both platforms (x86-64 0.586 / 0.511 fused at 1T; M5 0.664 / 0.664), so against llmlip there is no x86-only loss. (Strided's own f32 4T time did rise 8-11 % against `131baaa`, an unexplained x86-64 observation, see above; it does not push any cell near 1.) In `522-diagnosis.txt` the f32 and f64 VJP code are the same kernel tier with equal instruction counts in 10 sampled shape pairs (the `SegPolyPlan` entry points differ by ≤ 7 instructions); that file does not establish that the sampled shapes cover the hot path, and `perf` counters were unavailable. So: no f32-specific cost was *found* in strided, not proven absent.
- Cross-platform comparison is of direction only: absolute times and ratios come from different CPUs, llmlip builds and pinning.
