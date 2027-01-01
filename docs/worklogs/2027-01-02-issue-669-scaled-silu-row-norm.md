# Issue #669: scaled SiLU with an incoming tangent and row scale/reduction

[Issue #669](https://github.com/tensor4all/strided-rs/issues/669): evaluate two CPU
compositions independently, with private fused benchmark candidates in `strided-nn` and no
public API change.

## What was built

- **G1 (`silu_tangent`)**: the existing composition is the public
  `activation::silu_forward_{f32,f64}` with a caller derivative array, then the caller scales
  `y` and multiplies the cached derivative by `scale * du`. The private candidate evaluates
  the stable sigmoid once per activation chunk into the existing `activation::scratch_len`
  scratch and writes `y` and `dy` directly; it allocates no derivative array of input length.
  It keeps the existing chunk partition, validation/error types, `±inf`/`NaN`/signed-zero
  behaviour and the zero-times-infinite rule (no zero shortcut), and the value-only route is
  untouched. The composition's post-activation scale/tangent loop is also parallelized with
  `for_unit_ranges`, so the 4-worker comparison is not serial on the baseline side.
- **G2 (`row_scale_reduce`)**: the existing composition uses `strided_basic::axpby` per row
  and `strided_basic::conj_dot` per row. The private candidate fuses `bar_m = inv * bar_z` and
  `bar_rho = -dot(bar_m, z)` in one pass, with one row owner per row, private lane partial
  sums and the same fixed reduction order as `conj_dot` (`K = 16` for `f32`, `8` for `f64`,
  left-to-right combine). The hot loop processes `as_chunks::<K>()` with explicit
  `pulp::Simd` lane operations over per-task disjoint row slices, keeping `acc[i % K]` and the
  left-to-right combine bit-identical to the composition. It takes separate input/output
  slices; no in-place aliasing path is exposed. The caller computes and applies its density
  derivative; the candidate adds no singularity or nonfinite policy.
- `strided-nn/src/candidates.rs` and its tests are private (`#[cfg(test)] mod candidates`) and
  are included by the two benchmark targets, never dispatched from the public API.
- `strided-nn/examples/radial_stage.rs` is a checkpoint-free runnable consumer: two MLPs of
  shape `10 -> 64 -> 64 -> 64 -> 512` and `... -> 1280` with hidden scaled-SiLU forward/tangent
  and a separate final linear projection, plus the row-normalization stage with a caller-owned
  density derivative. All matrices are column-major.
- `strided-nn/benches/silu_tangent.rs` measures the elementwise operation, populates the
  activation inputs before timing, and runs the complete three-hidden-layer MLP
  (`10 -> 64 -> 64 -> 64 -> 512/1280`) with packing, a SIMD-dispatched and `Exec`-parallel
  caller GEMM stand-in, the separate final projection, and separated matrix-product and
  activation times.

## Correctness

- `cargo test -p strided-nn` passes all crate tests and doctests, including the 13 new
  candidate tests.
- Candidate versus composition is bit-identical for both dtypes over lengths
  `0, 1, 3, 63, 64, 65, 1023, 1024, 1025` and widths `1, 3, 10, 11, 64, 65, 128, 129, 512,
  513, 1023, 1024, 1025, 1280, 1281, 2048, 2049` at 1 and 4 worker budgets, including zero
  row counts.
- Finite differences use `f64` and `h in {1e-4, 1e-5, 1e-6}`; at least two adjacent steps
  pass `1e-7 * (1 + abs(analytic))` for the G1 scalar directional loss and for the G2 scalar
  loss with both row (`bar_m`) and density (`bar_rho`) perturbations. Direct `f32` fixtures
  pass the shared bound `1e-5 + 1e-4 * abs(reference)`.
- Tests cover zero/non-unit scales, zero tangents, saturation, tails/subnormals (f64 tail
  `-720`/`-740`; f32 tail `-88`/`-103`), empty inputs, short scratch, nonfinite propagation,
  signed zero, the value-only route leaving scratch untouched, and thread-count bit
  invariance. Validation rejects bad lengths and scratch before writing outputs.
- `cargo run -p strided-nn --example radial_stage` runs and prints finite norms for both MLPs
  and the row stage.
- G2 codegen evidence: `cargo +1.100.0 rustc -p strided-nn --release --bench row_scale_reduce
  -- --emit=asm` emits the runtime-dispatched `pulp::x86::v3::vectorize::imp<...RowBatch...>`
  hot loop with `vmulps %ymm`/`vaddps %ymm` for `f32` (and a `zmm` v4 variant), and
  `vmulpd %ymm`/`vaddpd %ymm` for `f64`; the inner loop advances by 64 bytes (16 `f32` / 8
  `f64`) per iteration with no scalar indexing.

## Measurements

Local diagnostic only (not the shared publishable protocol of
tensor4all/strided-rs-benchmark-suite#90, and the host governor is `powersave` with
`no_turbo=1`):

- Host: minisforum, i9-13900HX, 24 logical CPUs, one 36 MiB L3 domain (`0-23`), Rust 1.100.0,
  baseline target release profile, `threadteam` pool width asserted (`1` and `4`).
- Affinity: benchmark process `taskset -c 0-7`; no other measurement run concurrently. Load
  average about `1.4`. Date: 2027-01-02 JST.
- Baseline source `bfd4f4421c82`; candidate code
  `8516af27ab418bb5a05b31654b4d6d335fed3bba`.
- Commands (each run independently, `SAMPLES=11`):

```text
taskset -c 0-7 cargo +1.100.0 bench -p strided-nn --bench silu_tangent
taskset -c 0-7 cargo +1.100.0 bench -p strided-nn --bench row_scale_reduce
```

### G1: scaled SiLU values and incoming tangents

Elementwise (existing composition / private candidate), all listed widths and odd tails:

| dtype / workers | min ratio | median ratio | max ratio |
| --- | ---: | ---: | ---: |
| f32, 1 | 0.633 | 0.841 | 0.888 |
| f32, 4 | 0.602 | 0.779 | 0.878 |
| f64, 1 | 0.667 | 0.809 | 0.920 |
| f64, 4 | 0.630 | 0.803 | 0.909 |

Peak temporary bytes for the elementwise operation drop from `N * size + scratch` to
`scratch` (the candidate removes the `N`-element derivative array; scratch is the same
`activation::scratch_len` for both), a 50 % to 94 % temporary-byte reduction over the tested
lengths. The candidate is therefore eligible under the shared memory-only rule (time ratio
at most 1.05 with at least 25 % temporary-byte reduction), and is also faster elementwise
(0.60-0.92x).

Complete three-hidden-layer MLP consumer (`10 -> 64 -> 64 -> 64 -> 512/1280`, `rows = 128`
and `1024`, packing, coupled `[h; h'] A` products, activation and separate final projection,
identical SIMD-dispatched/parallel caller GEMM stand-in in both arms):

- Activation alone (one hidden layer, `rows * 64` elements): f32 ratio 0.722-0.728; f64 ratio
  0.804-0.815.
- Complete stage ratio: f32 1T 0.991-0.995, f32 4T 0.967-0.978, f64 1T 0.994-0.997,
  f64 4T 0.962-0.993; overall 0.962-0.997 (median 0.992).
- Separated activation share of the complete stage: 1.8 %-17.7 % for the baseline arm and
  1.3 %-14.5 % for the candidate arm (largest at `rows=1024, width=512, T=4`; 2.1 %-9.0 % at
  `width=1280`). The extra derivative pass is not below 5 % of the complete stage in every
  cell.

**Disposition G1**: retain the existing public path. The isolated elementwise operation has a
clear temporary-memory benefit and a 0.60-0.92x time ratio, but the complete-stage improvement
is only 0.3-3.8 % (not at the shared 0.80 time gate), the activation pass is not uniformly
below 5 % of the stage, and public API expansion is outside this assignment. The tested
composition, private candidate, example and measurements are retained. Minimal API question
if promotion is later wanted: expose typed entries equivalent to
`silu_tangent_{f32,f64}(u, du, scale, y, dy, scratch, exec)` (reusing `scratch_len`) and keep
the value-only entry separate.

### G2: row scale and reduction

Ratio of candidate to existing composition (`axpby` + `conj_dot`), all widths and odd tails:

| dtype / workers | min ratio | median ratio | max ratio |
| --- | ---: | ---: | ---: |
| f32, 1 | 0.258 | 0.704 | 1.003 |
| f32, 4 | 0.344 | 0.729 | 1.016 |
| f64, 1 | 0.270 | 0.880 | 0.994 |
| f64, 4 | 0.271 | 0.840 | 1.004 |

The rewritten SIMD candidate is much faster than the earlier scalar candidate at widths
where the vector path runs (for example `f32 rows=1024 width=64 T=1` is 14.7 us versus
57.2 us, ratio 0.258; `width=2048` is 1.04 ms versus 1.57 ms, ratio 0.665). It is still not
consistently at or below the shared 0.80 time gate (`f32` medians 0.70-0.73, `f64` medians
0.84-0.88; some `f64` cells near 1.0). Both arms write the same `bar_m` and `bar_rho` outputs
and need no extra temporary array, so there is no temporary-byte reduction to qualify under
the memory-only rule.

**Disposition G2**: keep the existing `strided-basic` composition. The fused candidate is now
vectorized and faster in most cells, but does not consistently meet the shared time gate and
has no memory win; the tested candidate and measurements are retained as evidence. Minimal
API question if a future rewrite is wanted: a typed `row_scale_reduce_{f32,f64}` entry taking
separate `z`, `bar_z`, `inv`, `bar_m` and `bar_rho` views (with in-place modelled by a single
mutable slice, not aliased borrows); not proposed here.

## Not done

- No public API, feature, graph, device or dependency change.
- No MACE checkpoint/model dependency and no table path; analytic path only.
- No full strided-rs-benchmark-suite#90 campaign run (that belongs to the separate benchmark
  suite repository and the shared protocol).
