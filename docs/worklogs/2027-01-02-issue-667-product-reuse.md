# Product-reuse comparator run record for issue #667

[Issue #667](https://github.com/tensor4all/strided-rs/issues/667) evaluates two
private experimental treatments (Ordered prefix reuse and Reassociated grouped
products) against the existing compiled `SegPolyPlan` Control in
`strided-multilinear/benches/product_reuse.rs`, with zero public API changes and
zero changes to default `SegPolyPlan` dispatch.

## Environment and run record

- **Date:** 2027-01-02
- **Repository:** `tensor4all/strided-rs`, branch `perf/667-reuse-common-products`
- **Base SHA:** `bfd4f4421c8212a2e14bd40154015401ac4afd71`
- **Measured code SHA:** `ecf771d` (benchmark + test binary built at this commit)
- **Compiler:** `rustc 1.100.0 (0ef1bc386 2026-11-09)`
- **Build profile:** baseline `--profile release` (no `-C target-cpu`), runtime
  SIMD dispatch via `pulp::Arch::new().dispatch`
- **Host:** `minisforum` (Ubuntu 24.04, x86-64 Intel Core i9-13900HX)
  - Topology (`lscpu -e`): 24 logical CPUs = 8 physical P-cores (CPUs `0..7`,
    each with private L1d/L1i/L2, shared L3 domain `0`, max `2200 MHz`) +
    16 E-cores (CPUs `8..23`, 4 L2 clusters, max `1600 MHz`).
  - SMT: **off** (`/sys/devices/system/cpu/smt/active = 0`; no SMT siblings on
    any core).
  - CPU ISA flags (`/proc/cpuinfo`): `avx2`, `fma`, `bmi2`, `avx_vnni`; no
    `avx512f`. Runtime dispatch executes the `V3` (AVX2) path on this host
    (`lane_width: f32=8, f64=4`). `objdump -d -C --insn-width=15` confirms that
    both `V3` (`ymm`, `evex_v3=0`) and `V4` (`zmm`) variants are emitted in the
    baseline release binary, with `fma=0` in Control and Ordered; `V4` execution
    is not exercised on this CPU.
  - Power / governor state:
    - `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor = powersave`
      (worker slot is non-root and cannot change governor to `performance`)
    - `/sys/devices/system/cpu/intel_pstate/no_turbo = 1` (turbo disabled)
  - Multi-worker host caveat: `minisforum` is a shared CI/worker host. Because
    `scaling_governor=powersave` (not `performance`), background load was
    non-zero (`loadavg` `1.38–1.61` during `w=1`, `2.13–3.02` during `w=4`),
    and Apple Silicon was not measured here, these x86-64 Linux results are
    **diagnostic / provisional** rather than a full A3 dual-host production
    promotion campaign. Default `SegPolyPlan` is not modified.
- **Affinity and process isolation:**
  - Stage 1 preselection (serial): separate process pinned to 1 physical P-core
    (`taskset -c 0`).
  - Stage 2 `w=1` (serial): separate process pinned to 1 physical P-core
    (`taskset -c 0`), no worker pool created (`--stage 2 --workers 1`, running
    `f32` then `f64`).
  - Stage 2 `w=4` (4 workers): separate processes from `w=1`, pinned to the 8
    physical P-cores in shared L3 domain 0 (`taskset -c 0-7`, excluding all
    E-cores). The published `f64/w4` block came from the unfiltered
    `taskset -c 0-7 "$BIN" --stage 2 --workers 4` process (where `f32/w4` ran
    first and failed the `<= 10%` drift gate at `-51.78%`, followed by `f64/w4`
    passing at `-0.04%`), and the published `f32/w4` block was then re-run in a
    standalone process with `taskset -c 0-7 "$BIN" --stage 2 --workers 4 --dtype f32`.
    Summaries of the two invalidated `w=4` attempts (`taskset -c 0-3` and the
    contended `f32/w4` block from the unfiltered `taskset -c 0-7` process) are
    preserved below.
- **Allocation counting:** Process-wide atomic `GlobalAlloc` counter covering
  `alloc`, `alloc_zeroed`, and `realloc` across all participating threads,
  disabled during timed loops and enabled only during post-warmup steady-state
  replay at the exact timed worker configuration (`Exec::serial()` for `w=1`;
  reused `Exec::new(&pool, 4)` via `exec.reborrow()` for `w=4`).
- **Statistical protocol:** 12 paired samples per cell in alternating AB/BA
  order (warmed once outside timing), median of paired `candidate/control`
  ratios, 10,000-resample percentile bootstrap 95% CI (seed `234`). Fixed
  reference cell (`mp0b3-Si128` Control at the run's dtype and worker count)
  re-timed before (preflight) and after (postflight) each Stage 2 block with a
  `<= 10%` median drift gate.

## Invocations and rerun recipe

Build the baseline release comparator binary (code SHA `ecf771d`):

```sh
cargo +1.100.0 bench --profile release -p strided-multilinear --bench product_reuse --no-run
BIN=$(find target/release -maxdepth 4 -type f -name 'product_reuse-*' -executable | head -n 1)
```

### Actual invocations that produced the published samples

```sh
# Stage 1 preselection on 1 physical P-core (SMT off)
taskset -c 0 "$BIN" --stage 1

# Stage 2 w=1 (f32 then f64 in one serial process, no worker pool)
taskset -c 0 "$BIN" --stage 2 --workers 1

# Stage 2 w=4 unfiltered process (default --dtype all: runs f32 first, then f64).
# Its f32/w4 block failed the <=10% drift gate (-51.78%, summarized in Attempt 2);
# its subsequent f64/w4 block passed drift (-0.04%) and produced the published f64/w4 rows.
taskset -c 0-7 "$BIN" --stage 2 --workers 4

# Stage 2 w=4 f32 standalone rerun (passed drift at +1.09%; produced the published f32/w4 rows)
taskset -c 0-7 "$BIN" --stage 2 --workers 4 --dtype f32
```

### Standalone rerun recipe

For a fresh rerun isolating each `w=4` dtype in its own process:

```sh
taskset -c 0   "$BIN" --stage 1
taskset -c 0   "$BIN" --stage 2 --workers 1
taskset -c 0-7 "$BIN" --stage 2 --workers 4 --dtype f32
taskset -c 0-7 "$BIN" --stage 2 --workers 4 --dtype f64
```

## Stage 1: Candidate preselection (`taskset -c 0`, SMT off)

`host_state[start]: Cpus_allowed_list: 0 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="1.71 1.39 1.61 1/1251"`
`host_state[end]:   Cpus_allowed_list: 0 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="1.50 1.37 1.60 1/1224"`

Tuning graph: mixed receiver degrees `{0, 1, 7, 46, 257}` repeated 4x,
`C in {3, 32, 128, 129}` (independent of held-out graphs). Selected by geometric
mean of paired candidate/control ratios across the four `C` values:

| Treatment / Config | f32 C=128 ratio (geo) | f32 scratch/w | f64 C=128 ratio (geo) | f64 scratch/w |
| --- | --- | ---: | --- | ---: |
| `ordered/imm/E1/O1` | 5.206 (5.364) | 1,536 B | 3.898 (3.973) | 3,072 B |
| `ordered/imm/E2/O1` | 5.339 (5.225) | 1,536 B | 3.514 (3.752) | 3,072 B |
| `ordered/imm/E1/O2` | 4.404 (3.355) | 2,560 B | 3.404 (3.638) | 5,120 B |
| `ordered/imm/E2/O2` | 4.470 (3.396) | 2,560 B | 3.554 (3.754) | 5,120 B |
| `ordered/imm/E1/O4` | 4.986 (3.489) | 3,072 B | 4.372 (4.041) | 6,144 B |
| `ordered/imm/E2/O4` | 4.886 (3.413) | 3,072 B | 4.358 (4.107) | 6,144 B |
| `ordered/bnd/E1` | 1.882 (**2.228**) | 26,880 B | 1.622 (1.892) | 48,896 B |
| `ordered/bnd/E2` | 1.807 (2.243) | 33,280 B | 1.510 (**1.862**) | 56,832 B |
| `reassoc/scalar/E1/O4` | 3.817 (2.355) | 1,536 B | 3.404 (2.832) | 3,072 B |
| `reassoc/scalar/E2/O4` | 3.340 (2.147) | 3,072 B | 2.921 (2.576) | 6,144 B |
| `reassoc/bnd/E1` | 1.040 (1.079) | 7,472 B | 0.972 (1.102) | 9,312 B |
| `reassoc/bnd/E2` | 1.109 (**0.980**) | 14,944 B | 0.818 (**0.914**) | 18,624 B |
| `reassoc/reg/E1/O1` | 4.800 (4.106) | 1,536 B | 2.844 (2.963) | 3,072 B |
| `reassoc/reg/E2/O1` | 5.317 (4.315) | 3,072 B | 3.405 (3.383) | 6,144 B |
| `reassoc/reg/E1/O2` | 3.611 (2.439) | 1,536 B | 2.729 (2.616) | 3,072 B |
| `reassoc/reg/E2/O2` | 3.217 (2.265) | 3,072 B | 2.319 (2.335) | 6,144 B |
| `reassoc/reg/E1/O4` | 3.517 (2.178) | 1,536 B | 3.013 (2.566) | 3,072 B |
| `reassoc/reg/E2/O4` | 2.920 (1.951) | 3,072 B | 2.475 (2.259) | 6,144 B |

Preselected configurations carried into Stage 2:
- `f32`: Ordered = `BoundedScratch E=1`, Reassoc = `BoundedScratchTile E=2`.
- `f64`: Ordered = `BoundedScratch E=2`, Reassoc = `BoundedScratchTile E=2`.

## Stage 2: Drift-verified held-out comparison

### Reference drift summary (accepted blocks, all `|drift| <= 10%`)

| Block | Affinity | Preflight median (us) | Postflight median (us) | Drift | Gate (`<=10%`) | Loadavg (start -> end) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `f32/w1` | `taskset -c 0` | 10,698.1 | 10,266.2 | -4.04% | PASS | `1.38 1.35 1.59` -> `1.61 1.42 1.60` |
| `f64/w1` | `taskset -c 0` | 20,890.9 | 20,897.0 | +0.03% | PASS | `1.38 1.35 1.59` -> `1.61 1.42 1.60` |
| `f32/w4` | `taskset -c 0-7` | 2,698.6 | 2,728.1 | +1.09% | PASS | `2.57 1.88 1.74` -> `2.65 1.93 1.76` |
| `f64/w4` | `taskset -c 0-7` (unfiltered `--stage 2 --workers 4`, `f64` block after rejected `f32` block) | 5,398.2 | 5,396.2 | -0.04% | PASS | `2.13 1.61 1.65` -> `3.02 1.92 1.75` |

Note: `host_state[start]` and `host_state[end]` are emitted once per process in
`main()`. For `f64/w4`, the start `loadavg` (`2.13 1.61 1.65 29/1364`) is the
process start before the rejected `f32/w4` block in the same unfiltered
`--stage 2 --workers 4` invocation, and the end `loadavg` (`3.02 1.92 1.75 2/1238`)
is immediately after `f64/w4`.

### Summary table (`allocs(w) = 0/0/0` across all 16 rows, measured across all threads at each row's worker count)

| Case | Affinity | Control (us) | Ordered (us) | Ord/Ctrl [95% CI] | Reassoc (us) | Rea/Ctrl [95% CI] | Recv conv (us) | Allocs (w) | Scratch/w (ctrl / ord / rea) |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: | --- | --- |
| `mp0b3-Si128/f32/w1` | `0` | 9,633.6 | 17,999.0 | 1.867 [1.863, 1.871] | 9,117.0 | **0.951** [0.948, 0.957] | 526.6 | `0/0/0` | 42.5 / 26.9 / 14.9 KiB |
| `mp0b3-Si1024/f32/w1` | `0` | 94,729.3 | 147,654.2 | 1.560 [1.557, 1.566] | 85,910.9 | **0.910** [0.910, 0.913] | 4,608.6 | `0/0/0` | 42.5 / 26.9 / 14.9 KiB |
| `non-mace-poly/f32/w1` | `0` | 4,703.8 | 9,058.9 | 1.927 [1.919, 1.931] | 3,708.6 | **0.789** [0.788, 0.789] | 161.9 | `0/0/0` | 12.3 / 12.3 / 6.3 KiB |
| `no-reuse/f32/w1` | `0` | 2,208.4 | 2,274.5 | 1.030 [1.028, 1.030] | 2,218.6 | 0.998 [0.996, 1.010] | 96.8 | `0/0/0` | 8.2 / 4.1 / 8.2 KiB |
| `minimal-collision/f32/w1` | `0` | 187.5 | 253.6 | 1.353 [1.350, 1.356] | 154.3 | **0.822** [0.821, 0.825] | 8.3 | `0/0/0` | 6.2 / 6.4 / 6.3 KiB |
| `mp0b3-Si128/f32/w4` | `0-7` | 2,781.4 | 4,398.6 | 1.582 [1.562, 1.612] | 3,040.7 | 1.110 [1.083, 1.127] | 535.8 | `0/0/0` | 42.5 / 26.9 / 14.9 KiB |
| `mp0b3-Si1024/f32/w4` | `0-7` | 24,198.2 | 37,457.2 | 1.544 [1.534, 1.554] | 26,639.8 | 1.095 [1.091, 1.103] | 4,611.6 | `0/0/0` | 42.5 / 26.9 / 14.9 KiB |
| `non-mace-poly/f32/w4` | `0-7` | 1,408.6 | 2,573.0 | 1.820 [1.786, 1.863] | 1,335.5 | **0.946** [0.918, 0.975] | 164.7 | `0/0/0` | 12.3 / 12.3 / 6.3 KiB |
| `mp0b3-Si128/f64/w1` | `0` | 20,648.8 | 31,070.4 | 1.505 [1.501, 1.507] | 20,252.7 | **0.981** [0.979, 0.983] | 586.3 | `0/0/0` | 85.0 / 56.8 / 18.6 KiB |
| `mp0b3-Si1024/f64/w1` | `0` | 169,121.8 | 274,490.5 | 1.629 [1.623, 1.632] | 160,837.5 | **0.952** [0.948, 0.955] | 6,645.2 | `0/0/0` | 85.0 / 56.8 / 18.6 KiB |
| `non-mace-poly/f64/w1` | `0` | 9,046.2 | 18,169.7 | 2.009 [2.006, 2.024] | 7,674.4 | **0.859** [0.855, 0.862] | 177.4 | `0/0/0` | 24.6 / 24.6 / 6.5 KiB |
| `no-reuse/f64/w1` | `0` | 4,725.8 | 5,119.2 | 1.085 [1.080, 1.087] | 4,714.4 | 0.998 [0.997, 1.003] | 99.8 | `0/0/0` | 16.4 / 8.2 / 16.4 KiB |
| `minimal-collision/f64/w1` | `0` | 282.8 | 439.2 | 1.555 [1.552, 1.558] | 252.8 | **0.893** [0.892, 0.895] | 8.3 | `0/0/0` | 12.4 / 14.9 / 8.4 KiB |
| `mp0b3-Si128/f64/w4` | `0-7` | 5,370.2 | 8,048.4 | 1.504 [1.482, 1.515] | 5,506.3 | 1.011 [1.002, 1.025] | 557.2 | `0/0/0` | 85.0 / 56.8 / 18.6 KiB |
| `mp0b3-Si1024/f64/w4` | `0-7` | 42,634.0 | 69,217.1 | 1.625 [1.621, 1.630] | 43,482.8 | 1.020 [1.018, 1.023] | 6,461.5 | `0/0/0` | 85.0 / 56.8 / 18.6 KiB |
| `non-mace-poly/f64/w4` | `0-7` | 2,509.6 | 4,742.9 | 1.892 [1.858, 1.905] | 2,589.4 | 1.003 [0.988, 1.013] | 174.7 | `0/0/0` | 24.6 / 24.6 / 6.5 KiB |

### Decision (provisional on x86-64 `powersave`)

- **Ordered treatment: REJECT for default `SegPolyPlan` promotion.** Loses on
  every single row (`1.504x–2.009x` on reuse workloads, `1.030x–1.085x` on
  `no-reuse`). Default `SegPolyPlan` remains untouched.
- **Reassociated treatment: KEEP as private caller-side experiment only (out of
  default `SegPolyPlan`).** Single-worker pinned runs improve all reuse
  workloads (`0.789x–0.981x` across `f32`/`f64`, with `no-reuse` neutral at
  `0.998x`) while cutting per-worker scratch by `2.8x–4.6x` (`14.9–18.6 KiB` vs
  `42.5–85.0 KiB`, zero `[E, 22, C]`/`[E, 40, C]` temporary). However, **all
  four-worker MP-0b3 cells regress under Reassociated** (`mp0b3-Si128/f32/w4`:
  `1.110x` [1.083, 1.127] — previously `1.040x` unpinned;
  `mp0b3-Si1024/f32/w4`: `1.095x` [1.091, 1.103] — previously `1.083x` unpinned;
  `mp0b3-Si128/f64/w4`: `1.011x` [1.002, 1.025]; `mp0b3-Si1024/f64/w4`:
  `1.020x` [1.018, 1.023] — previously `1.026x` unpinned), and
  `non-mace-poly/f64/w4` is neutral (`1.003x` [0.988, 1.013]). Reassociated is
  therefore retained only as a private caller-side experimental comparator, not
  a default fast path.

## Raw paired samples (accepted runs)

### Run W1 (`taskset -c 0`, `--stage 2 --workers 1`, `f32` and `f64`)

```text
host_state[start]: Cpus_allowed_list: 0 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="1.38 1.35 1.59 2/1224"

[f32/w1]
ref_preflight (f32/w1 mp0b3-Si128 ctrl): median=10698.1us Q1=10690.1 Q3=10795.2 samples=[10825.5, 10795.2, 10738.3, 10698.1, 10921.9, 10673.2, 10690.1, 10697.5, 10742.7, 10695.1, 10625.0, 10623.1]
mp0b3-Si128/f32/w1:
  raw_ord_ctrl_us(AB/BA): [9534.5, 9664.7, 9599.7, 9646.5, 9626.8, 9606.6, 9665.9, 9623.4, 9806.8, 9630.6, 9633.6, 9680.7]
  raw_ord_cand_us(AB/BA): [18031.6, 18043.5, 17941.5, 17969.3, 17961.9, 18075.7, 18022.4, 17999.0, 17979.6, 17946.5, 18028.5, 17988.1]
  raw_ord_ratios:         [1.8912, 1.8669, 1.8690, 1.8628, 1.8658, 1.8816, 1.8645, 1.8703, 1.8334, 1.8635, 1.8714, 1.8581]
  raw_rea_ctrl_us(AB/BA): [9626.1, 9613.9, 9572.4, 9653.5, 9480.2, 9662.1, 9500.9, 9604.9, 9569.9, 9526.5, 9609.9, 9590.3]
  raw_rea_cand_us(AB/BA): [9134.2, 9113.9, 9156.8, 9109.6, 9110.0, 9082.7, 9152.9, 9129.0, 9117.8, 9102.3, 9113.3, 9117.0]
  raw_rea_ratios:         [0.9489, 0.9480, 0.9566, 0.9437, 0.9610, 0.9400, 0.9634, 0.9504, 0.9528, 0.9555, 0.9483, 0.9506]
mp0b3-Si1024/f32/w1:
  raw_ord_ctrl_us(AB/BA): [94729.3, 94545.1, 94474.0, 94946.9, 94575.4, 94473.3, 94535.2, 94825.8, 94805.3, 95000.7, 94810.7, 94380.9]
  raw_ord_cand_us(AB/BA): [148259.4, 147460.9, 148399.6, 147578.5, 148062.9, 148197.4, 147370.9, 147521.4, 147654.2, 148110.9, 147468.5, 147501.4]
  raw_ord_ratios:         [1.5651, 1.5597, 1.5708, 1.5543, 1.5656, 1.5687, 1.5589, 1.5557, 1.5574, 1.5591, 1.5554, 1.5628]
  raw_rea_ctrl_us(AB/BA): [94439.6, 94134.3, 94933.5, 94428.9, 94373.3, 94536.9, 94873.3, 94206.1, 94401.4, 94003.2, 94357.5, 94243.3]
  raw_rea_cand_us(AB/BA): [85662.1, 85664.6, 85798.5, 85920.5, 85910.9, 86626.4, 86345.4, 85804.0, 85839.4, 85801.6, 86052.2, 86832.3]
  raw_rea_ratios:         [0.9071, 0.9100, 0.9038, 0.9099, 0.9103, 0.9163, 0.9101, 0.9108, 0.9093, 0.9128, 0.9120, 0.9214]
non-mace-poly/f32/w1:
  raw_ord_ctrl_us(AB/BA): [4696.2, 4746.6, 4715.2, 4701.6, 4678.8, 4694.5, 4703.8, 4700.3, 4706.5, 4695.8, 4706.1, 4708.4]
  raw_ord_cand_us(AB/BA): [9092.2, 9058.9, 9047.8, 9073.8, 9034.2, 9047.9, 9118.7, 9068.0, 9062.6, 9028.8, 9024.8, 8987.4]
  raw_ord_ratios:         [1.9361, 1.9085, 1.9188, 1.9299, 1.9309, 1.9274, 1.9386, 1.9293, 1.9255, 1.9227, 1.9177, 1.9088]
  raw_rea_ctrl_us(AB/BA): [4715.8, 4694.5, 4694.7, 4703.5, 4715.2, 4694.1, 4710.1, 4691.0, 4705.8, 4704.8, 4714.0, 4689.7]
  raw_rea_cand_us(AB/BA): [3713.9, 3704.2, 3705.3, 3704.9, 3714.6, 3701.7, 3703.1, 3720.3, 3714.7, 3708.6, 3710.5, 3705.7]
  raw_rea_ratios:         [0.7875, 0.7890, 0.7892, 0.7877, 0.7878, 0.7886, 0.7862, 0.7931, 0.7894, 0.7883, 0.7871, 0.7902]
no-reuse/f32/w1:
  raw_ord_ctrl_us(AB/BA): [2206.9, 2210.3, 2217.6, 2205.8, 2216.4, 2207.7, 2209.9, 2206.1, 2205.2, 2208.4, 2210.9, 2205.7]
  raw_ord_cand_us(AB/BA): [2273.9, 2268.8, 2278.4, 2275.1, 2280.8, 2274.5, 2272.1, 2277.7, 2270.5, 2275.1, 2270.7, 2268.1]
  raw_ord_ratios:         [1.0304, 1.0265, 1.0274, 1.0314, 1.0291, 1.0302, 1.0282, 1.0324, 1.0296, 1.0302, 1.0271, 1.0283]
  raw_rea_ctrl_us(AB/BA): [2207.4, 2225.5, 2207.1, 2220.6, 2243.3, 2241.3, 2242.3, 2276.7, 2211.5, 2210.6, 2219.1, 2218.6]
  raw_rea_cand_us(AB/BA): [2199.6, 2199.2, 2248.7, 2230.1, 2266.7, 2310.8, 2218.6, 2238.2, 2211.3, 2205.2, 2210.4, 2212.8]
  raw_rea_ratios:         [0.9965, 0.9882, 1.0188, 1.0042, 1.0105, 1.0310, 0.9895, 0.9831, 0.9999, 0.9976, 0.9961, 0.9974]
minimal-collision/f32/w1:
  raw_ord_ctrl_us(AB/BA): [187.5, 187.1, 187.9, 186.4, 187.8, 188.0, 187.4, 187.7, 187.0, 187.4, 186.3, 187.7]
  raw_ord_cand_us(AB/BA): [253.9, 254.0, 254.0, 252.7, 253.6, 254.1, 252.8, 253.2, 253.6, 253.5, 253.3, 253.0]
  raw_ord_ratios:         [1.3543, 1.3573, 1.3517, 1.3554, 1.3502, 1.3518, 1.3490, 1.3490, 1.3560, 1.3528, 1.3599, 1.3478]
  raw_rea_ctrl_us(AB/BA): [187.6, 187.2, 186.4, 186.4, 186.8, 187.5, 190.4, 188.5, 189.5, 189.9, 189.5, 188.2]
  raw_rea_cand_us(AB/BA): [154.1, 153.8, 153.7, 154.2, 154.1, 154.0, 156.6, 155.6, 156.2, 155.3, 154.3, 154.8]
  raw_rea_ratios:         [0.8214, 0.8215, 0.8247, 0.8272, 0.8250, 0.8213, 0.8222, 0.8252, 0.8243, 0.8176, 0.8140, 0.8223]
ref_postflight (f32/w1 mp0b3-Si128 ctrl): median=10266.2us Q1=10227.8 Q3=10278.5 drift=-4.04% (gate<=10%: true) samples=[10482.3, 10290.7, 10254.8, 10267.6, 10189.1, 10195.2, 10273.1, 10242.8, 10266.2, 10227.8, 10278.5, 10208.5]

[f64/w1]
ref_preflight (f64/w1 mp0b3-Si128 ctrl): median=20890.9us Q1=20858.1 Q3=20918.9 samples=[20904.9, 20909.8, 20923.5, 21042.4, 20886.2, 20890.9, 20812.5, 20858.1, 20918.9, 20836.7, 20864.7, 20803.8]
mp0b3-Si128/f64/w1:
  raw_ord_ctrl_us(AB/BA): [20627.8, 20648.8, 20726.3, 20717.6, 20647.4, 20647.2, 20703.5, 20618.8, 20633.3, 20620.2, 20708.1, 20713.3]
  raw_ord_cand_us(AB/BA): [31104.8, 31074.3, 31005.5, 31061.8, 31054.2, 31070.4, 31098.3, 31066.5, 31147.1, 31058.1, 31063.9, 31089.1]
  raw_ord_ratios:         [1.5079, 1.5049, 1.4960, 1.4993, 1.5040, 1.5048, 1.5021, 1.5067, 1.5096, 1.5062, 1.5001, 1.5009]
  raw_rea_ctrl_us(AB/BA): [20782.2, 20709.8, 20672.5, 20638.2, 20646.8, 20553.0, 20678.9, 20665.2, 20694.4, 20603.5, 20707.6, 20602.0]
  raw_rea_cand_us(AB/BA): [20214.9, 20215.4, 20282.6, 20274.6, 20294.1, 20262.2, 20249.7, 20227.5, 20274.1, 20231.2, 20234.6, 20252.7]
  raw_rea_ratios:         [0.9727, 0.9761, 0.9811, 0.9824, 0.9829, 0.9859, 0.9792, 0.9788, 0.9797, 0.9819, 0.9772, 0.9830]
mp0b3-Si1024/f64/w1:
  raw_ord_ctrl_us(AB/BA): [167829.5, 167890.6, 167890.8, 167962.2, 167856.8, 169121.8, 169425.6, 168944.8, 169284.5, 169483.1, 169245.2, 170234.2]
  raw_ord_cand_us(AB/BA): [272321.2, 272430.3, 272451.8, 272368.2, 273478.1, 275418.8, 274490.5, 274093.3, 277121.9, 276369.2, 277886.6, 277750.2]
  raw_ord_ratios:         [1.6226, 1.6227, 1.6228, 1.6216, 1.6292, 1.6285, 1.6201, 1.6224, 1.6370, 1.6307, 1.6419, 1.6316]
  raw_rea_ctrl_us(AB/BA): [169373.6, 168455.7, 169561.3, 169025.4, 168767.0, 169624.1, 169399.4, 169365.6, 169309.3, 169126.7, 168741.9, 169193.9]
  raw_rea_cand_us(AB/BA): [160465.8, 161490.2, 174772.0, 160837.5, 160217.4, 160286.6, 160896.3, 160577.6, 161142.6, 161449.9, 160561.0, 160463.4]
  raw_rea_ratios:         [0.9474, 0.9587, 1.0307, 0.9516, 0.9493, 0.9450, 0.9498, 0.9481, 0.9518, 0.9546, 0.9515, 0.9484]
non-mace-poly/f64/w1:
  raw_ord_ctrl_us(AB/BA): [9046.2, 9126.6, 9023.1, 9073.5, 9028.3, 8967.7, 8923.3, 9093.7, 9055.0, 9022.1, 8964.5, 9058.2]
  raw_ord_cand_us(AB/BA): [18144.0, 18205.6, 18118.5, 18202.2, 18299.2, 18147.5, 18175.1, 18169.7, 18154.7, 18143.9, 18142.4, 18195.2]
  raw_ord_ratios:         [2.0057, 1.9948, 2.0080, 2.0061, 2.0269, 2.0237, 2.0368, 1.9981, 2.0049, 2.0110, 2.0238, 2.0087]
  raw_rea_ctrl_us(AB/BA): [8948.7, 8972.2, 8957.0, 9004.5, 8959.8, 8896.2, 8913.1, 8961.9, 8970.9, 8907.1, 8910.0, 8993.4]
  raw_rea_cand_us(AB/BA): [7674.8, 7674.4, 7657.1, 7646.9, 7694.9, 7659.9, 7687.9, 7619.9, 7672.1, 7652.9, 7676.7, 7756.6]
  raw_rea_ratios:         [0.8576, 0.8554, 0.8549, 0.8492, 0.8588, 0.8610, 0.8625, 0.8503, 0.8552, 0.8592, 0.8616, 0.8625]
no-reuse/f64/w1:
  raw_ord_ctrl_us(AB/BA): [4703.8, 4715.0, 4688.0, 4688.0, 4696.5, 4839.0, 4817.0, 4740.2, 4723.9, 4741.3, 4744.1, 4725.8]
  raw_ord_cand_us(AB/BA): [5107.2, 5043.1, 5096.0, 5062.8, 5102.9, 5097.5, 5119.2, 5123.4, 5126.3, 5144.6, 5135.7, 5139.5]
  raw_ord_ratios:         [1.0858, 1.0696, 1.0870, 1.0800, 1.0865, 1.0534, 1.0628, 1.0808, 1.0852, 1.0851, 1.0825, 1.0875]
  raw_rea_ctrl_us(AB/BA): [4718.4, 4726.1, 4735.8, 4715.2, 4731.6, 4744.0, 4709.8, 4706.5, 4714.4, 4713.7, 4681.2, 4702.2]
  raw_rea_cand_us(AB/BA): [4723.4, 4714.4, 4719.2, 4705.0, 4755.1, 4711.6, 4694.2, 4698.4, 4739.4, 4723.8, 4695.6, 4684.1]
  raw_rea_ratios:         [1.0011, 0.9975, 0.9965, 0.9978, 1.0050, 0.9932, 0.9967, 0.9983, 1.0053, 1.0021, 1.0031, 0.9962]
minimal-collision/f64/w1:
  raw_ord_ctrl_us(AB/BA): [283.2, 282.9, 282.8, 283.3, 281.8, 282.6, 282.6, 283.7, 281.9, 282.5, 285.3, 282.6]
  raw_ord_cand_us(AB/BA): [439.0, 439.2, 441.8, 441.2, 440.0, 440.3, 438.9, 438.3, 438.7, 438.3, 438.6, 439.3]
  raw_ord_ratios:         [1.5502, 1.5524, 1.5623, 1.5576, 1.5616, 1.5577, 1.5528, 1.5448, 1.5562, 1.5516, 1.5374, 1.5548]
  raw_rea_ctrl_us(AB/BA): [282.8, 283.5, 282.7, 282.4, 283.3, 283.7, 283.5, 283.6, 283.5, 283.4, 283.5, 281.9]
  raw_rea_cand_us(AB/BA): [252.5, 253.1, 253.0, 252.7, 252.4, 252.2, 252.8, 253.6, 252.4, 252.8, 253.1, 253.3]
  raw_rea_ratios:         [0.8929, 0.8926, 0.8949, 0.8949, 0.8910, 0.8888, 0.8919, 0.8945, 0.8903, 0.8919, 0.8928, 0.8984]
ref_postflight (f64/w1 mp0b3-Si128 ctrl): median=20897.0us Q1=20807.5 Q3=20950.8 drift=+0.03% (gate<=10%: true) samples=[20861.7, 20913.5, 20751.4, 20806.4, 20800.5, 20869.1, 20897.0, 20807.5, 20938.6, 21002.2, 20956.0, 20950.8]

host_state[end]: Cpus_allowed_list: 0 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="1.61 1.42 1.60 2/1253"
```

### Run W4-f32 (`taskset -c 0-7`, `--stage 2 --workers 4 --dtype f32`)

```text
host_state[start]: Cpus_allowed_list: 0-7 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="2.57 1.88 1.74 4/1250"
ref_preflight (f32/w4 mp0b3-Si128 ctrl): median=2698.6us Q1=2673.1 Q3=2754.5 samples=[2764.8, 2688.4, 2703.0, 2639.2, 2639.3, 2608.8, 2673.1, 2754.5, 2780.7, 2705.2, 2673.1, 2698.6]
mp0b3-Si128/f32/w4:
  raw_ord_ctrl_us(AB/BA): [2781.4, 2779.6, 2737.0, 2899.0, 2780.6, 2889.0, 2766.7, 2725.7, 2844.0, 2846.8, 2781.8, 2680.1]
  raw_ord_cand_us(AB/BA): [4448.7, 4482.1, 4352.6, 4401.3, 4318.2, 4316.1, 4378.2, 4398.6, 4441.9, 4452.1, 4356.4, 4355.7]
  raw_ord_ratios:         [1.5995, 1.6125, 1.5902, 1.5182, 1.5530, 1.4940, 1.5825, 1.6138, 1.5618, 1.5639, 1.5660, 1.6252]
  raw_rea_ctrl_us(AB/BA): [2747.9, 2768.5, 2797.1, 2743.9, 2808.2, 2844.6, 2720.8, 2701.1, 2845.9, 2680.5, 2831.6, 2922.8]
  raw_rea_cand_us(AB/BA): [3097.3, 3126.0, 3105.4, 3022.1, 3040.7, 3035.0, 3010.6, 3026.6, 3169.5, 3042.7, 3032.0, 3036.7]
  raw_rea_ratios:         [1.1271, 1.1292, 1.1102, 1.1014, 1.0828, 1.0669, 1.1065, 1.1205, 1.1137, 1.1351, 1.0708, 1.0390]
mp0b3-Si1024/f32/w4:
  raw_ord_ctrl_us(AB/BA): [24165.0, 24415.4, 24192.2, 24326.7, 24435.5, 24192.9, 24041.4, 24123.9, 24390.4, 24198.2, 24363.2, 24159.7]
  raw_ord_cand_us(AB/BA): [37717.7, 37299.8, 37233.6, 37513.3, 37473.4, 37591.8, 37487.0, 37401.9, 37370.7, 37457.2, 37313.4, 37304.2]
  raw_ord_ratios:         [1.5608, 1.5277, 1.5391, 1.5421, 1.5336, 1.5538, 1.5593, 1.5504, 1.5322, 1.5479, 1.5315, 1.5441]
  raw_rea_ctrl_us(AB/BA): [24263.5, 24338.1, 24202.4, 24364.2, 24339.2, 24242.4, 24251.8, 24213.0, 24246.5, 24399.8, 24319.5, 24418.7]
  raw_rea_cand_us(AB/BA): [26473.5, 26195.4, 26203.2, 26664.9, 26594.6, 26377.8, 26757.5, 26785.7, 26575.3, 27011.6, 26639.8, 26935.4]
  raw_rea_ratios:         [1.0911, 1.0763, 1.0827, 1.0944, 1.0927, 1.0881, 1.1033, 1.1063, 1.0960, 1.1070, 1.0954, 1.1031]
non-mace-poly/f32/w4:
  raw_ord_ctrl_us(AB/BA): [1522.3, 1410.2, 1489.2, 1408.1, 1408.6, 1407.0, 1402.7, 1347.7, 1428.8, 1456.5, 1356.2, 1377.9]
  raw_ord_cand_us(AB/BA): [2591.8, 2566.0, 2643.7, 2640.2, 2633.9, 2529.8, 2505.5, 2511.0, 2632.1, 2573.0, 2526.5, 2506.8]
  raw_ord_ratios:         [1.7026, 1.8196, 1.7753, 1.8751, 1.8699, 1.7980, 1.7863, 1.8631, 1.8422, 1.7666, 1.8629, 1.8193]
  raw_rea_ctrl_us(AB/BA): [1498.1, 1414.2, 1381.8, 1389.2, 1366.6, 1434.0, 1411.9, 1476.2, 1408.4, 1487.6, 1467.5, 1389.0]
  raw_rea_cand_us(AB/BA): [1306.8, 1298.8, 1317.4, 1314.6, 1336.0, 1350.7, 1332.5, 1398.1, 1373.4, 1335.5, 1324.9, 1358.6]
  raw_rea_ratios:         [0.8723, 0.9184, 0.9534, 0.9463, 0.9776, 0.9419, 0.9438, 0.9471, 0.9752, 0.8978, 0.9028, 0.9781]
ref_postflight (f32/w4 mp0b3-Si128 ctrl): median=2728.1us Q1=2694.0 Q3=2761.5 drift=+1.09% (gate<=10%: true) samples=[2780.6, 2728.1, 2708.1, 2597.3, 2644.8, 2700.8, 2694.0, 2626.1, 2771.8, 2745.1, 2730.8, 2761.5]
host_state[end]: Cpus_allowed_list: 0-7 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="2.65 1.93 1.76 1/1234"
```

### Run W4-f64 (`taskset -c 0-7 "$BIN" --stage 2 --workers 4`, unfiltered process, `f64` block)

Invocation: `taskset -c 0-7 "$BIN" --stage 2 --workers 4` (defaults to
`--dtype all`, running `f32` first and `f64` second). The preceding `f32/w4`
block in this process failed the `<= 10%` drift gate (`-51.78%`, summarized in
Attempt 2 below); the `f64/w4` block ran second in the same process and passed
(`-0.04%`). The process-level `host_state[start]` was emitted before that
preceding `f32/w4` block and `host_state[end]` immediately after `f64/w4`:

```text
host_state[start] (process start, before rejected f32/w4 block): Cpus_allowed_list: 0-7 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="2.13 1.61 1.65 29/1364"
ref_preflight (f64/w4 mp0b3-Si128 ctrl): median=5398.2us Q1=5353.8 Q3=5445.9 samples=[5491.6, 5398.2, 5451.4, 5434.3, 5445.9, 5319.3, 5383.1, 5366.1, 5353.8, 5440.0, 5325.8, 5344.6]
mp0b3-Si128/f64/w4:
  raw_ord_ctrl_us(AB/BA): [5524.1, 5314.9, 5370.2, 5387.3, 5447.9, 5323.7, 5305.3, 5448.1, 5349.2, 5398.7, 5320.6, 5334.4]
  raw_ord_cand_us(AB/BA): [8105.5, 8060.6, 7981.5, 7984.6, 8046.7, 8147.1, 8026.0, 8074.4, 8103.7, 8048.4, 8021.4, 8020.6]
  raw_ord_ratios:         [1.4673, 1.5166, 1.4863, 1.4821, 1.4770, 1.5303, 1.5128, 1.4821, 1.5149, 1.4908, 1.5076, 1.5035]
  raw_rea_ctrl_us(AB/BA): [5498.6, 5472.1, 5357.2, 5494.7, 5429.4, 5413.9, 5324.5, 5441.6, 5363.1, 5482.7, 5357.7, 5375.2]
  raw_rea_cand_us(AB/BA): [5360.5, 5514.4, 5660.0, 5506.3, 5497.4, 5549.1, 5398.4, 5448.8, 5579.8, 5523.4, 5418.0, 5341.6]
  raw_rea_ratios:         [0.9749, 1.0077, 1.0565, 1.0021, 1.0125, 1.0250, 1.0139, 1.0013, 1.0404, 1.0074, 1.0113, 0.9937]
mp0b3-Si1024/f64/w4:
  raw_ord_ctrl_us(AB/BA): [42580.4, 42554.9, 42493.9, 42634.0, 42793.2, 42683.9, 42434.4, 42647.3, 42672.9, 42516.8, 42554.0, 42914.1]
  raw_ord_cand_us(AB/BA): [69187.5, 69217.1, 69271.2, 69139.1, 69237.3, 69240.0, 69290.8, 69044.0, 69186.2, 69156.0, 69480.9, 69185.0]
  raw_ord_ratios:         [1.6249, 1.6265, 1.6301, 1.6217, 1.6179, 1.6222, 1.6329, 1.6190, 1.6213, 1.6266, 1.6328, 1.6122]
  raw_rea_ctrl_us(AB/BA): [42699.6, 42449.8, 42795.3, 42655.6, 42613.6, 42592.1, 42797.1, 42864.8, 42396.3, 42514.1, 42667.7, 42836.5]
  raw_rea_cand_us(AB/BA): [43482.8, 43373.6, 43638.0, 43960.8, 43323.6, 43388.0, 43792.9, 43513.3, 43244.1, 43584.3, 43471.7, 43470.6]
  raw_rea_ratios:         [1.0183, 1.0218, 1.0197, 1.0306, 1.0167, 1.0187, 1.0233, 1.0151, 1.0200, 1.0252, 1.0188, 1.0148]
non-mace-poly/f64/w4:
  raw_ord_ctrl_us(AB/BA): [2507.0, 2623.0, 2475.4, 2584.8, 2686.6, 2481.4, 2461.0, 2627.6, 2492.9, 2516.4, 2478.6, 2509.6]
  raw_ord_cand_us(AB/BA): [4742.9, 4839.5, 4716.4, 4716.9, 4781.6, 4773.2, 4743.7, 4881.2, 4729.1, 4730.6, 4710.9, 4716.8]
  raw_ord_ratios:         [1.8919, 1.8451, 1.9053, 1.8249, 1.7798, 1.9236, 1.9276, 1.8577, 1.8970, 1.8799, 1.9006, 1.8795]
  raw_rea_ctrl_us(AB/BA): [2620.8, 2629.4, 2527.4, 2703.7, 2676.2, 2606.3, 2492.9, 2603.2, 2563.5, 2687.6, 2524.7, 2573.1]
  raw_rea_cand_us(AB/BA): [2589.4, 2583.7, 2552.3, 2605.3, 2638.5, 2619.3, 2551.5, 2636.0, 2571.8, 2669.9, 2572.2, 2561.1]
  raw_rea_ratios:         [0.9880, 0.9826, 1.0098, 0.9636, 0.9859, 1.0050, 1.0235, 1.0126, 1.0032, 0.9934, 1.0188, 0.9953]
ref_postflight (f64/w4 mp0b3-Si128 ctrl): median=5396.2us Q1=5349.4 Q3=5427.7 drift=-0.04% (gate<=10%: true) samples=[5405.0, 5382.8, 5427.7, 5396.2, 5349.4, 5281.6, 5424.9, 5444.4, 5347.7, 5427.8, 5384.0, 5344.1]
host_state[end]: Cpus_allowed_list: 0-7 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="3.02 1.92 1.75 2/1238"
```

## Preserved invalidated attempt summaries (failed 10% drift gate due to background contention)

Per the A3 protocol ("Preserve all attempts. Never discard individual slow
cells."), summaries of the two earlier `w=4` attempts that failed the pre/post
drift gate under transient host contention are preserved here (the raw per-pair
stdout from those invalidated runs was not retained verbatim):

1. **Attempt 1 (`taskset -c 0-3 "$BIN" --stage 2 --workers 4`, `f32` + `f64`):**
   - `host_state[start]`: `Cpus_allowed_list: 0-3 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="1.47 1.40 1.59 1/1226"`
   - `host_state[end]`: `Cpus_allowed_list: 0-3 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="2.15 1.59 1.64 4/1278"`
   - `f32/w4`: `ref_preflight=2709.4us` -> `ref_postflight=5349.9us` (**drift `+97.46%`, INVALID**; background load contended on CPUs `0-3` starting mid-block). Summary rows: `mp0b3-Si128` ctrl `2544.9` ord `1.723` rea `1.027 [1.022,1.049]`; `mp0b3-Si1024` ctrl `22688.9` ord `1.734` rea `1.039 [1.036,1.044]`; `non-mace-poly` ctrl `2277.7` ord `2.032` rea `0.880 [0.854,0.912]`; `alloc 0/0/0` on all rows.
   - `f64/w4` (in same contended window): `ref_preflight=10282.7us` -> `ref_postflight=10225.2us` (both ~2x throttled by contention on `0-3`, bimodal 69ms/91ms on Si1024). Summary rows: `mp0b3-Si128` ctrl `10157.5` ord `1.621` rea `1.003`; `mp0b3-Si1024` ctrl `70299.2` ord `1.400` rea `1.015`; `non-mace-poly` ctrl `4277.7` ord `2.174` rea `0.823`; `alloc 0/0/0` on all rows.
2. **Attempt 2 (`taskset -c 0-7 "$BIN" --stage 2 --workers 4`, `f32` block only; the subsequent `f64` block of this same process passed drift at `-0.04%` and is reported in full under `Run W4-f64` above):**
   - `host_state[start]` (process start): `Cpus_allowed_list: 0-7 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="2.13 1.61 1.65 29/1364"` (29 runnable threads on the host at start of `f32/w4`).
   - `host_state[end]` (process end, after `f64/w4`): `Cpus_allowed_list: 0-7 | smt_active=0 | governor=powersave | intel_no_turbo=1 | loadavg="3.02 1.92 1.75 2/1238"`.
   - `f32/w4`: `ref_preflight=5747.6us` -> `ref_postflight=2771.5us` (**drift `-51.78%`, INVALID** as the 29-thread burst subsided mid-block). Summary rows: `mp0b3-Si128` ctrl `5398.9` ord `1.719` rea `0.990 [0.940,1.241]` `alloc 0/0/0`; `mp0b3-Si1024` ctrl `23257.7` ord `1.699` rea `0.949 [0.879,1.250]` `alloc 0/0/0`; `non-mace-poly` ctrl `1272.0` ord `1.941` rea `1.064 [1.047,1.089]` `alloc 1/0/0` (1 transient Rayon/crossbeam deque allocation under contention).
