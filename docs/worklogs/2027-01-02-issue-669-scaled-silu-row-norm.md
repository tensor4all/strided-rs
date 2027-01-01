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
  untouched.
- **G2 (`row_scale_reduce`)**: the existing composition uses `strided_basic::axpby` per row
  and `strided_basic::conj_dot` per row. The private candidate fuses `bar_m = inv * bar_z` and
  `bar_rho = -dot(bar_m, z)` in one pass, with one row owner per row, private lane partial
  sums and the same fixed reduction order as `conj_dot` (`K = 16` for `f32`, `8` for `f64`,
  left-to-right combine). It takes separate input/output slices; no in-place aliasing path
  is exposed. The caller computes and applies its density derivative; the candidate adds no
  singularity or nonfinite policy.
- `strided-nn/src/candidates.rs` and its tests are private (`#[cfg(test)] mod candidates`) and
  are included by the two benchmark targets, never dispatched from the public API.
- `strided-nn/examples/radial_stage.rs` is a checkpoint-free runnable consumer: two MLPs of
  shape `10 -> 64 -> 64 -> 64 -> 512` and `... -> 1280` with hidden scaled-SiLU forward/tangent
  and a separate final linear projection, plus the row-normalization stage with a caller-owned
  density derivative. All matrices are column-major.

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
- Tests cover zero/non-unit scales, zero tangents, saturation, tails/subnormals, empty
  inputs, short scratch, nonfinite propagation, signed zero, the value-only route leaving
  scratch untouched, and thread-count bit invariance. Validation rejects bad lengths and
  scratch before writing outputs.
- `cargo run -p strided-nn --example radial_stage` runs and prints finite norms for both MLPs
  and the row stage.

## Measurements

Local diagnostic only (not the shared publishable protocol of
tensor4all/strided-rs-benchmark-suite#90, and the host governor is `powersave` with
`no_turbo=1`):

- Host: minisforum, i9-13900HX, 24 logical CPUs, one 36 MiB L3 domain (`0-23`), Rust 1.100.0,
  baseline target release profile, `threadteam` pool width asserted (`1` and `4`).
- Affinity: benchmark process `taskset -c 0-7`; observing agent process pinned to `8-23` for
  the run. Load average about `1.4`. Date: 2027-01-02 JST.
- Baseline source `bfd4f4421c82`; candidate code `04c0224eaccc1ad9fd1ab6a8350ba0c02ee89cb7`.
- Commands (each run independently, `SAMPLES=11`):

```text
taskset -c 0-7 cargo bench -p strided-nn --bench silu_tangent
taskset -c 0-7 cargo bench -p strided-nn --bench row_scale_reduce
```

### G1: scaled SiLU values and incoming tangents

Elementwise (existing composition / private candidate), all listed widths and odd tails:

| dtype / workers | min ratio | median ratio | max ratio |
| --- | ---: | ---: | ---: |
| f32, 1 | 0.783 | 0.862 | 0.899 |
| f32, 4 | 0.802 | 0.852 | 0.921 |
| f64, 1 | 0.766 | 0.847 | 0.934 |
| f64, 4 | 0.774 | 0.840 | 0.932 |

Selected 1-worker cells (base ns / candidate ns): f32 n=10 `188 / 151` (0.801), n=64
`207 / 162` (0.783), n=2048 `3441 / 2902` (0.843); f64 n=10 `208 / 168` (0.808), n=2048
`13147 / 10068` (0.766).

Peak temporary bytes for the elementwise operation drop from `N * size + scratch` to
`scratch` (the candidate removes the `N`-element derivative array; scratch is the same
`activation::scratch_len` for both), a 50 % to 94 % temporary-byte reduction over the tested
lengths. The candidate is therefore eligible under the shared memory-only rule (time ratio
at most 1.05 with at least 25 % temporary-byte reduction).

Complete hidden-layer consumer (`rows = 128` and `1024`, hidden width 64, separate final
projection to width 512/1280, packing and coupled `[h; h'] A` products included, identical
caller GEMM stand-in in both arms):

- Activation alone (rows*64 elements) ratio: 0.659 to 0.761.
- Complete stage ratio across both Si row counts, both final widths, both dtypes and both
  worker counts: 0.962 to 1.014 (median 0.993).
- The activation pass is below 5 % of the complete stage in both Si sizes (about 0.4 % to
  1.5 % of stage time depending on dtype and final width).

**Disposition G1**: retain the existing public path. The isolated elementwise operation has a
clear temporary-memory benefit and a 7-23 % time reduction, but the extra derivative pass is
below 5 % of the complete stage in both Si sizes, public API expansion is outside this
assignment, and production promotion needs the benchmark-suite protocol. The tested
composition, private candidate, example and measurements are retained. Minimal API question
if promotion is later wanted: expose typed entries equivalent to
`silu_tangent_{f32,f64}(u, du, scale, y, dy, scratch, exec)` (reusing `scratch_len`) and keep
the value-only entry separate.

### G2: row scale and reduction

Ratio of candidate to existing composition (`axpby` + `conj_dot`), all widths and odd tails:

| dtype / workers | min ratio | median ratio | max ratio |
| --- | ---: | ---: | ---: |
| f32, 1 | 0.805 | 1.415 | 1.668 |
| f32, 4 | 0.802 | 1.402 | 1.649 |
| f64, 1 | 0.390 | 0.832 | 1.098 |
| f64, 4 | 0.377 | 0.858 | 1.135 |

The `f32` candidate is 1.19-1.67x slower for widths of 64 and above; `f64` is near parity
or modestly faster for several large widths but not consistently at or below the 0.80 time
gate (and exceeds 1.0 in some cells). Both arms write the same `bar_m` and `bar_rho` outputs
and need no extra temporary array, so there is no temporary-byte reduction to qualify under
the memory-only rule.

**Disposition G2**: keep the existing `strided-basic` composition. The fused candidate does
not meet the shared time gate and has no memory win; the tested candidate and measurements
are retained as evidence. Minimal API question if a future rewrite is wanted: a typed
`row_scale_reduce_{f32,f64}` entry taking separate `z`, `bar_z`, `inv`, `bar_m` and `bar_rho`
views (with in-place modelled by a single mutable slice, not aliased borrows); not proposed
here.

## Not done

- No public API, feature, graph, device or dependency change.
- No MACE checkpoint/model dependency and no table path; analytic path only.
- No full strided-rs-benchmark-suite#90 campaign run (that belongs to the separate benchmark
  suite repository and the shared protocol).
