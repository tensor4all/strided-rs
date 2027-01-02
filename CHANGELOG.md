# Changelog

Crates: `strided-traits`, `strided-view`, `strided-perm`, `strided-basic`,
`strided-multilinear`, `strided-kernel`, `strided-fused`, `strided-nn`.
Per-release worklogs live in `docs/worklogs/`.

## 0.19.7

Bump all published crates together: the seven `0.19.x` crates move to 0.19.7
and `strided-multilinear` to 0.1.4, with every internal dependency pinned to
`=0.19.7` (including `strided-multilinear`'s exact `strided-basic` pin).

### `strided-basic` / `strided-kernel`: checked dtype cast (strided-rs#654)

- Add `CastFrom`, `cast_into` / `cast_into_uninit`, the dtype-erased one-shot
  `erased_cast_into` / `erased_cast_into_uninit` entries, and
  `validate_real_cast_to_i32` / `validate_real_cast_to_i64` over the shared
  explicit-cast table. Refused values return the new `CastError`: a structured
  `RefusedValue` carrying the `f64` value for float/complex sources,
  `RefusedInt` carrying the exact `i64` value for integer sources, both with
  source/target dtype labels, plus a `Strided(StridedError)` wrapper.
  `StridedError` gains no variant, so this release stays compatible with
  0.19.6.
- Real and complex values cast to `i32` or `i64` are range-checked by a fold
  over contiguous runs, split through the execution token, before any write.
- `i64 -> i32` no longer wraps silently: an out-of-range value is refused like
  the float casts, and nothing is written.

### `strided-basic` / `strided-kernel`: thread-count-independent norm reductions (strided-rs#648)

- Add `norm`, `norm_into`, `abs_sum`, `abs_sum_into` and `squared_norm_into`
  over any subset of axes for `f32`/`f64`/`Complex32`/`Complex64` with real
  output. `f32` and `Complex32` accumulate in `f64` and `norm` sums squares in
  `f64` before the square root; `f64` and `Complex64` `norm` use a scaled
  three-bucket accumulator. `squared_norm_into` writes the squared norm into
  caller storage and accumulates `f32`/`Complex32` in `f64`, unlike the
  contiguous-slice `squared_norm`, which accumulates in the scalar type. Full
  reductions split at fixed boundaries and partial reductions visit each
  output's reduced elements in a fixed order, so results are bit-identical
  across thread counts. Metadata and traversal allocate nothing up to the
  inline rank.

### `strided-basic` / `strided-fused`: accurate complex `expm1` and `log1p` (strided-rs#647)

- Fused complex `expm1` and `log1p` use accurate implementations that keep the
  tiny real and imaginary parts where `exp(z) - 1` or `ln(1 + z)` would round
  to zero, handle the near-`-1` region and large-argument overflow, and follow
  the real-component formulas used by tenferro-rs.

### `strided-nn`: center the corrected cotangent in LayerNorm input VJP (strided-rs#641)

- LayerNorm input VJP computes `g_c = g - xhat * mean(g * xhat)` and subtracts
  `mean(g_c)`, instead of subtracting `mean(g)` computed before the `xhat`
  correction. RMSNorm is unchanged.

### `strided-nn`: `f32` softmax forwards sum in `f64` (strided-rs#642)

- `f32` softmax and log-softmax forward sums accumulate in `f64` and narrow
  once, matching the `f64` accumulation of the VJP; this changes `f32` results
  on long rows and grows the strided axis forward scratch for the widened sum
  and `softmax_row_scratch_len` for the tiled `f32` forward.

### `strided-nn`: split long rows across threads at fixed chunks (strided-rs#643)

- Long rows (more than `ROW_CHUNK_BYTES`, 32 KiB) split across threads at fixed
  chunk boundaries when fewer whole units than workers exist, merging the chunk
  partials in ascending order so results stay bitwise identical at every thread
  count.

### `strided-nn`: split long rows across threads only above 128 KiB (strided-rs#661)

- Rows between 32 KiB and 128 KiB stay on the whole-unit path; longer rows split
  at the fixed 32 KiB chunks. Results remain bitwise identical at every thread
  count.

### `strided-nn`: one-pass LayerNorm input VJP reduction sums (strided-rs#650)

- LayerNorm input VJP accumulates the three reduction sums (`mean(g)`,
  `mean(g * xhat)`, `mean(xhat)`) in one pass on contiguous long rows, tiled
  long rows, and the split path; contiguous norm, fused `norm_silu` and short
  contiguous rows use `lane_sum3`, and short tiled rows accumulate per-column
  sums in one pass. RMSNorm keeps its single sum. #646's semantics and #641's
  large-offset accuracy are preserved (no test or tolerance loosened), and
  results stay bitwise identical across thread counts (serial vs split) and
  between fused `norm_silu` and composed norm + silu.
- Five `f64` rows stay 5-6 % slower than the pre-#656 two-pass baseline and are
  accepted: 16384-element rows at 1, 4 and 8 threads (1.053-1.055) and
  1M-element rows at 4 and 8 threads (1.052 and 1.058). Faster elsewhere:
  short rows 0.73 (`f32`) / 0.87 (`f64`), `f32` 16384 rows 0.93, `f32` 1M rows
  0.75/0.68/0.74 at 1/4/8 threads, `f64` 1M rows 0.89 at 1 thread.

### `strided-nn`: L1-strip-mine log-softmax VJP exp staging and split dispatch (strided-rs#663)

- Log-softmax VJP stages `exp` in an L1-resident buffer (1 KiB per chunk, 2 KiB
  batches for narrow rows, a 4 KiB task stride), pads the tiled staging buffer
  against 4 KiB aliasing, and routes the VJP through the split-row dispatch.
  Scratch sizes for log-softmax VJP follow the new staging buffers.

### `strided-nn`: scaled-SiLU tangent and row scale/reduction evaluation (strided-rs#669)

- Add private benchmark candidates and focused tests for a fused scaled-SiLU
  value/tangent pass and a fused row scale/dot pass, plus a checkpoint-free
  runnable example and two local benchmark targets. No public API change: the
  scaled-SiLU candidate shows a temporary-memory win but is below 5 % of the
  complete stage, and the row candidate does not meet the shared time gate; the
  existing compositions remain the public path.

### `strided-multilinear`: four-input operations on the lane kernel (strided-rs#666)

- Run four-input operations through the run-time dispatched SIMD row that one to
  three inputs already used, for `f32` and `f64`, repeated and lane-strided
  buffers and lane reductions included. Results are the same bits as before, and
  the public API is unchanged.
- `scratch_len` grows for a four-input operation with lane-strided inputs: one
  tile per packed operand occurrence, as for one to three inputs. When
  those operands hold more than two segments per path, the operation keeps the
  scalar loop and the old figure.

### `strided-multilinear`: pack only the segments the paths name (strided-rs#672)

- An operation with lane-strided inputs copies only the segments its paths name
  into the lane kernel's tiles, instead of every segment of the buffer. Few paths
  over many lane-strided segments no longer slow down with the segment count.
- An operation of one to three inputs compares, at compile time, the work of those
  copies with the scalar work its paths save, and keeps the scalar loop when packing
  would lose: a few paths over a few lanes.
- An operation of four inputs keeps its limit: the scalar loop when its packed
  buffers hold more than two segments per path. All segments of those buffers count,
  also the ones no path names and the replay no longer copies.
- Results are the same bits, and the public API is unchanged. `scratch_len` shrinks
  to one tile slot per named segment, and to no tiles on the scalar loop.

### `strided-multilinear`: direct force VJP example (strided-rs#668)

- Add the runnable `direct_force` example and fixture: for a fixed output
  cotangent it computes `bar_X`, `bar_Y` and the W-mediated scalar `bar_r` in
  one descriptor with `W'` as an input (no per-edge `bar_W` tensor), checked
  against an independent `f64` reference and the directional identity. Tests
  cover `f32`/`f64`, one and four workers, `execute_into`/`execute_acc`, compact
  radial rows, batched weights, empty inputs and a sender run longer than
  `BLOCK_ROWS`.

### Tests and docs

- `strided-nn` (strided-rs#651): the row norm reference helper centers the
  corrected cotangent to match #646.
- `strided-basic` (strided-rs#658): allow one ulp of platform libm in the `f32`
  `log1p(-inf)` pi test.
- `strided-basic` (strided-rs#665): record the owner-accepted norm cells in the
  #648 worklog.

## 0.19.6

Bump all published crates together: the seven `0.19.x` crates move to 0.19.6
and `strided-multilinear` to 0.1.3, with every internal dependency pinned to
`=0.19.6` (including `strided-multilinear`'s exact `strided-basic` pin).

### `strided-nn`: contiguous `SoftmaxRow` forward, short rows and `log` (strided-rs#636)

- Contiguous log-softmax takes the logs of up to 64 row sums in one `elem-simd-math` call instead
  of one padded single-element call per row.
- The contiguous row maximum uses an ordered compare (one `max` instruction per vector) instead of
  the `NaN`-propagating one. A kept `NaN` still makes its whole row `NaN`, through `exp` and the
  row sum.
- Maxima of rows below 32 elements and the tails of the lane sums keep their accumulators in
  registers. The reduction order and the results are unchanged.

## 0.19.5

Bump all published crates together: the seven `0.19.x` crates move to 0.19.5
and `strided-multilinear` to 0.1.2, with every internal dependency pinned to
`=0.19.5` (including `strided-multilinear`'s exact `strided-basic` pin).

### `strided-nn`: run-time SIMD dispatch for `f64` `SoftmaxRow` loops (strided-rs#632)

- Extends per-task `pulp` runtime SIMD dispatch in `strided_nn::row` (`softmax_row_forward` and
  `softmax_row_vjp`, plain/log and unmasked/masked, contiguous and tiled) from `f32` to `f64`, so
  baseline builds reach AVX2 and AVX-512 on `f64` rows as well.
- Contiguous byte masks (`Seg::Bytes`) now zip directly with chunked/element loops without
  per-element bounds checks, and `nan_max` uses a branchless bitwise OR; all reduction orders and
  numerical results remain identical. `NormRow` stays undispatched.

## 0.19.4

Bump all published crates together: the seven `0.19.x` crates move to 0.19.4
and `strided-multilinear` to 0.1.1, with every internal dependency pinned to
`=0.19.4` (including `strided-multilinear`'s exact `strided-basic` pin). This
resolves the published-content identity mismatch of tensor4all/strided-rs#630:
`strided-basic` and `strided-kernel` 0.19.3 on crates.io contain different
shipped files than `main`, so the identity gate rejects reusing 0.19.3.

Also ships the changes landed on `main` since 0.19.3:

### `strided-multilinear`: first publication (0.1.1)

`strided-multilinear` is now publishable: the `publish = false` gate and its
comment are removed. Publication history: the crate was prepared for
publication at version 0.1.0 with the exact `strided-basic = "=0.19.3"` pin;
this release publishes it as 0.1.1 with the exact `strided-basic = "=0.19.4"`
pin. The package carries `LICENSE-APACHE`, `LICENSE-MIT` and `NOTICE`; the
notice names NVIDIA cuEquivariance (Apache-2.0, commit `9ed8c761`) as the
origin of the `uniform_1d` execution contract and the generated test fixtures.
No cuEquivariance source code, including its Python frontend, is ported. The
crate keeps the exact `strided-basic` pin because it uses the
`strided_basic::execution` kernel-extension interface. Every strided release
that raises `strided-basic` also releases `strided-multilinear` with the new
pin.

### `strided-basic`: contiguous-slice SIMD `axpby`, conjugate dot and squared norm (strided-rs#514)

- Adds `axpby`, `conj_dot` and `squared_norm` over contiguous slices for
  `f32`, `f64`, `Complex32` and `Complex64`. `axpby` selects the `beta == 0`
  overwrite (strong zero: old `y` is not read) and `beta == 1` update cases once
  per call. Reductions use a fixed, target-independent accumulation order
  documented in the module, so the scalar and runtime-dispatched paths are
  bit-identical.

### `strided-basic`: transposed `[n, n, batch]` zip bitwise regression test (strided-rs#622)

- Adds a bitwise regression test pinning transposed `[n, n, batch]` zip results
  to the contiguous path. The wide-element scalar dispatch of strided-rs#590
  was reverted by strided-rs#623 and does not ship in 0.19.4.

## 0.19.3

Bump all seven published crates together and pin their internal dependencies to
`=0.19.3`. The `strided-basic`, `strided-perm`, and `strided-nn` 0.19.2
archives on crates.io contain different shipped files than the checkout, so the
published-content identity gate rejects reusing 0.19.2.

Also ships the post-0.19.2 changes landed on `main`:

- `strided-nn` (#614, #615): `softmax_row_vjp` accumulates `sum(y * dy)` /
  `sum(dy)` in `f64` for `f32` (log-softmax keeps the sum, multiplication, and
  subtraction in `f64` through the final narrow) and pins negative-infinity
  behavior; **`f32` softmax VJP values change** (`f64` values do not). The
  tiled (`inner > 1`) `f32` VJP and wider (>= 8 KiB) serial tiled row column
  blocks require a **larger caller scratch buffer**, as reported by
  `softmax_row_scratch_len` / `norm_row_scratch_len` (hand-sized buffers get
  `ScratchTooSmall`). `f32` `SoftmaxRow` loops now dispatch at run time via
  `pulp` over fixed-size chunks.
- `strided-basic` (#611): dense rank-3 `[n, n, batch]` (`n` in `{2, 3, 4, 8}`,
  `batch >= 16`) transposed `zip_map2_into`, `copy_into`, `copy_into_uninit`
  and `map_into` use compile-time block-extent kernels (bitwise unchanged).
- `strided-basic` (#618): parallel tiled replay makes one width decision and
  runs one flat section.
- `strided-perm` (#606): AVX-512 copy-cost constants recalibrated; can change
  the thread count chosen for a copy.

## 0.19.2

Release all seven published crates from the same commit and pin their internal
requirements to `=0.19.2`. Bumps past the `strided-kernel` 0.19.1 published
content mismatch (#604): `src/erased.rs`, `tests/erased_one_shot.rs` and
`tests/erased_uninit_elementwise.rs` changed on main after 0.19.1 was published.

## 0.19.1

Release all seven published crates from the same commit and pin their internal
requirements to `=0.19.1`. The published 0.19.0 `strided-basic` referenced a
copy-cost helper missing from the published `strided-perm` 0.19.0 (#583).

## 0.19.0 - 2026-12-16

### `strided-nn`: `SoftmaxRow` / `NormRow` row families; activations on `elem-simd-math`

New module `strided_nn::row` with the CPU row families of tenferro-rs `docs/design/nn-ops-speed.md` (§1-§2), over
buffers plus layout only (`AxisShape`, an optional byte `MaskRef` with `Map::{Linear, Table}` offsets, uninitialized
caller scratch, an explicit `Exec`):

- `softmax_row_forward` / `softmax_row_vjp` with `SoftmaxRow { log }`: softmax and log-softmax along any axis
  (contiguous rows grouped per `exp` call, strided rows walked per column block without a copy), masked or not.
  Masked entries are read as `-inf`; the masked VJP sums over kept entries and writes an exact `0` at masked ones
  (option (a) of the design's open decision D2e). Max and the sum clamp propagate `NaN`.
- `norm_row_forward` / `norm_row_vjp_input` / `norm_row_vjp_params` with `NormRow { center }`: LayerNorm and RMSNorm
  along any axis, optional weight and bias for both (RMSNorm gains a bias), optional row statistics, parameter
  gradients summed in fixed 128-slab chunks.
- Long rows (above 32 KiB) are reduced in fixed chunks whose partials add in ascending order; rows are split across
  threads, never a row; results are bitwise identical at every thread count. Zero-element calls are `Ok` no-ops.
- Row-family speedups: `SoftmaxRow` scales by the reciprocal row sum, takes contiguous-row maxima over eight lanes and
  dispatches the mask layout once per run; `NormRow` VJPs drop per-element branches. Refs #593.

`activation` (and so the `norm_silu` epilogue) now takes `sigmoid` / `silu` from `elem-simd-math`: the `f64` subnormal
tail for `x` in `[-745, -708]` is kept instead of flushing to `0`, and the values are those of the overflow-free form
tenferro's composite uses. `silu'(+-inf)` stays `NaN`, pinned by a test as the composite's AD value. The existing
entries keep their signatures.

### `strided-fused`: complex `(re, im)` chunked vectorized replay (#528)

Multi-instruction `Complex32` and `Complex64` fused plans over contiguous blocks now replay through a structure-of-arrays
`(re, im)` chunked register machine dispatched once per block through `pulp`, instead of falling back to the per-element
interpreter. Every arithmetic op (`Add`, `Subtract`, `Multiply`, `Negate`, `Conj`, `Abs`, `Maximum`, `Minimum`, `Clamp`)
uses its exact real-component formula without FMA contraction or reassociation, `Divide` keeps `robust_complex_divide_*`,
and all ops remain bitwise identical to the per-element interpreter. `has_vectorized_replay::<Complex32>()` and
`has_vectorized_replay::<Complex64>()` now return `true`.

### `strided-basic`: `copy_into_uninit` keeps the element map for tiles up to 64 elements (#526)

An `f64` copy over `[8, 8, batch]` with one operand's leading axes swapped went to the permutation engine, which plans
per tile: 7.6 ns per element against 1.4 ns through the element map. Non-contiguous `f32`/`f64` copies whose axes are,
in any order, a tile of at most 64 elements under one long axis now keep the map (the bound was 16). No result changes.

### `strided-fused`: `Log1p` uses the `elem-simd-math` kernel again (needs `elem-simd-math` 0.1.3)

`elem-simd-math` moves to 0.1.3, which fixes `log1p` returning `inf` above `1e307` (f64) / `1e38` (f32)
(elem-simd-math-rs#6). The chunked fused replay now routes `FusedOp::Log1p` through the SIMD kernel instead of the
scalar chunk loop.

### `strided-view`: `ranges_overlap` short-circuits on an empty extent (#561)

`ranges_overlap` compared two half-open byte intervals without an empty guard, so an erased input with
`byte_len == 0` whose base sat strictly inside the destination was reported as overlapping: `erased_map_into_uninit`
and every other erased entry that validates through `ErasedRawStridedPtr::overlaps_mut` / `overlaps_uninit_mut`
returned `StridedError::OverlappingInputOutput { .. }` for a legal empty input. A zero-length range holds no bytes,
so the predicate now returns `false` as soon as either length is zero. The typed path already treated a zero extent
as disjoint (`reachable_byte_range`); no public API changes.

### `strided-view`: zero-extent erased layouts touch no backing bytes (#564)

An erased layout with a zero dimension now reports no overlap even when its supplied `byte_len` is nonzero.
Empty erased descriptors expose empty storage, and pointer-to-reference conversion neither borrows nor validates
bool values in their backing bytes. Extent/alignment and layout metadata checks remain in place. This matches the
typed path's empty-layout behavior without weakening the whole-buffer overlap check for nonempty layouts.

## 0.18.0 (2026-12-05) — breaking

All seven crates move to 0.18.0 together; the intra-family pins are `0.18.0`. `strided-traits` and `strided-view` are
byte-identical to their published 0.17.0 archives and change only their version. `strided-perm` changes only its README
(the `0.17` pin, #550), which `scripts/published_identity.py` reports as a MISMATCH against 0.17.0. `strided-basic`
0.17.1 was never published: the #545 change (`RunIndex::rebuild_from_dest`) ships in 0.18.0, so 0.17.0 stays the
published line. The breaking change is the `dtype-*` features (#553, below): a dependency declared with
`default-features = false` has to name the dtypes it uses. `strided-multilinear` is `publish = false` and keeps 0.1.0.

### `strided-basic` / `strided-kernel` / `strided-fused`: `dtype-*` features (#553)

`strided-basic` gains `dtype-f64`, `dtype-f32`, `dtype-c64`, `dtype-c32`, `dtype-i32`, `dtype-i64` and `dtype-bool`;
`strided-kernel` and `strided-fused` forward them. `dtype-c32` implies `dtype-f32` and `dtype-c64` implies `dtype-f64`.
`default` enables every dtype (plus `simd`), so default-feature callers see no change. A dependency declared with
`default-features = false` now has to name the dtypes it uses. The features gate the per-dtype arms of the erased executors; a
call on a compiled-out dtype returns `StridedError::UnsupportedDType`, the error those executors already return for an
unimplemented tag.

### `strided-multilinear`: the graph topology is a call argument; a plan compiles once per shape class (#544) — breaking

`SegPolyPlan::compile` no longer captures a graph. It fixes the descriptor, the segment and lane geometry, every stride and
the index-mode kinds; the batch extent (`Layout::dims[0]`), a scattered output's row count, the gather lists' length and the
scatter topologies are arguments of each call. A neighbour graph that changes on every evaluation (MLIP Monte Carlo) needs
neither a new plan nor a heap allocation: with the capacities warm, `RunIndex::rebuild_from_dest` plus a call allocates
0 bytes, and every result is bit-identical to a plan compiled for that topology (summation order and `BLOCK_ROWS` are
unchanged). A scattered run longer than `BLOCK_ROWS` is now one task that sums its fixed blocks left to right inside it
instead of being split across workers; a shared reduction keeps its parallel block partials.

Breaking, `strided-multilinear` (`publish = false`, so no released crate breaks):

- `IndexMode::Scatter(&RunIndex)` becomes `IndexMode::Scatter(TopologySlot)`. Slots are numbered `0..k` without gaps
  (`SegPolyError::TopologySlotGap` otherwise). Scatters naming one slot share a traversal: fusion is declared, no longer
  discovered by comparing `ptr`/`perm` contents at compile time. **Migration:** give each distinct run index a slot
  (`Scatter(TopologySlot(0))`; two outputs scattered by the same `RunIndex` name the same slot) and pass the run indexes
  to the call.
- `execute_into` / `execute_acc` take `topologies: &[&RunIndex]`, one per slot in slot order, between `indexes` and
  `scratch`; a plan without scattered outputs passes `&[]`.
- `scratch_len(budget)` becomes `scratch_len(budget, max_batch)` (an upper bound on the batch of every call the buffer
  serves; monotone in `max_batch`); `macs()` becomes `macs(batch)`; `batch()` is removed (a plan has no batch);
  `num_topology_slots()` is added.
- `compile` ignores `dims[0]` of every layout except that a `Shared` buffer's must be 1. Gather index lengths and
  contents are free at compile. New call-time errors: `TopologyCount`, `TopologySlotMismatch`, `TopologyRows`,
  `TopologyRuns`, `TopologyPerm`; a mismatched batch is `BatchExtentMismatch` at the call, not at compile.

### `strided-basic`: `RunIndex::rebuild_from_dest` (#544)

`rebuild_from_dest(&mut self, dest, num_runs)` regroups into an existing `RunIndex` and equals `from_dest` exactly (offsets
and stable permutation). It reuses the `ptr` and `perm` storage (the counting sort runs in place in `ptr`), so once the
capacities cover the graph it allocates nothing; a larger graph grows the storage once. On error the index is unchanged.
Additive; `RunSumPlan` / `ScatterPlan` are unchanged and still compile against a row/run count.

## 0.17.0 (2026-11-30) — breaking

All seven crates move to 0.17.0 together (`strided-traits` 0.7.2, `strided-view` 0.8.1 and `strided-perm` 0.15.1 are
byte-identical to their published archives and change only their version); the intra-family pins are `0.17.0`. The
breaking change is `strided-fused` (#528, below).

### `strided-basic`: a stride-0 operand is loaded once in `map_into` / `zip_map3_into` (#533)

`inner_loop_map1` and `inner_loop_map3` read a broadcast (stride-0) operand on every element through a runtime-stride
pointer walk, which could not vectorize. With a unit-stride destination they now load each stride-0 operand once, as
`inner_loop_map2` already did; the element function still runs once per element. No API change, no planner change.
Serial, 16,384 `f32`: `map_into` from stride 0 6.45 -> 1.63 us, `zip_map3_into` with one stride-0 operand 14.9 -> 3.3 us
(all-compact 3.5 us). Bench: `strided-basic/benches/stride0_533.rs`.

### `strided-nn`: strided softmax block width follows the thread budget (#537)

The strided walk's column block was capped by cache only, so an `outer == 1` call with `inner` below the cache block was one
unit and one task at any budget. With a budget above 1 the block is now narrowed so the call has about `budget` blocks,
never below 512 B of a row (128 `f32` / 64 `f64` columns): a smaller `inner` stays one serial block. Serial calls,
the public API and every output bit are unchanged (columns are independent). `f32`, axis 512, `inner` 1024: 2.4-2.6x at
4 and 8 threads. Sweep and tables: `benchmarks/504-a4/block_sweep.md`.

### `strided-nn`: softmax over any axis, forward and VJP (#504, A4)

`softmax_axis_{f32,f64}` and `softmax_vjp_axis_{f32,f64}` take `AxisShape { inner, axis_len, outer }` (column-major
`[inner, axis_len, outer]`, softmax over the middle axis) plus `softmax_axis_scratch_len` / `softmax_vjp_axis_scratch_len`.
`inner == 1` delegates to `softmax_axis0_*` unchanged. `inner > 1` walks the strided axis in place (no transpose, no copy)
with per-column running max/sum in caller scratch. `SoftmaxError` gains `ShapeMismatch` (additive variant on a public
enum: exhaustive matches must add an arm). `softmax_axis0_*` is untouched. `softmax_plus_eps_axis_{f32,f64}` return `softmax(x) + eps` (routing form; `eps` added after
the division, not renormalised; its VJP is the plain softmax VJP at `y`). Numerics and measurements: see the PR.

### `strided-basic`: `UpdatePlan::serial_cost`, with the semantics of `CopyPlan::serial_cost`

`UpdatePlan::serial_cost::<T>()` returns the serial `Duration` one replay of the plan is priced at: the element count times the rate the update replay's own width decision uses. That rate is the one `CopyPlan` uses for the same layout, because both replay the same fused traversal. It does not depend on `alpha` or `beta`. `T` is a parameter because the working set in bytes picks the cache level. A caller that runs `UpdatePlan`s under its own outer split can price them without restating the model, as #521 allows for `CopyPlan`. Additive only.

### `strided-nn`: fused `LayerNorm/RMSNorm -> SiLU` rows, forward and VJP (#504, A3)

`strided_nn::norm_silu` adds `{layer,rms}_norm_silu_forward_{f32,f64}` (one pass; optionally caches `mean`/`inv_std` or
`inv_rms` and `silu'(z)`), `*_vjp_input_*` and `*_vjp_params_*` / `rms_norm_silu_vjp_weight_*`, plus
`norm_silu_scratch_len`. Additive only: no A1/A2 signature or result changes (`activation` gains a crate-private
`epilogue` that the standalone SiLU now also calls; `norm` gains crate-private statistics helpers and a `gate` in its
parameter reduction). Prologue = row statistics + normalize-scale-shift; epilogue = `activation::epilogue`, so A5's
linear/bias prologue replaces only the prologue. The fused results are bit-identical to the A1 + A2 composition
(tested bit for bit, f32/f64, serial and 4 threads). Measured on one core: forward 1.00-1.10x, VJP 1.2-1.4x of the
two-pass time, see the PR.

### `strided-fused`: `FusedOp::Subtract`; complex plans documented as unvectorized (#528) — breaking

- `FusedOp::Subtract` is `a - b` with the scalar's own subtraction (IEEE, componentwise complex, wrapping integers). It
  is bit-identical to the per-element interpreter and to `strided-kernel`'s `ErasedZipOp::Subtract`. It is not lowered
  to `Negate` + `Add`, so a NaN operand keeps its sign. `bool` rejects it.
- Breaking: `FusedOp` gains a variant (exhaustive matches must add an arm), and `FusedScalar` gains the required
  method `fused_subtract` (external implementors must add it). `strided-fused` goes 0.16.0 → 0.17.0 with this release.
- `has_vectorized_replay::<T>()` reports whether `T` has the chunked replay. Complex32/Complex64 (and integer and
  bool) plans that reach the interpreter (multi-instruction or multi-output, no static specialization) run element by
  element and are not expected to beat separate `zip_map2_into` passes. Single-instruction plans keep the ordinary
  kernels. Measurement (0.15.0, Apple M3, macOS 15.6.1, Rust 1.100.0, serial, ns/element, chain
  `((x*y + z) + x)*z + y`, from the #528 report):

  | elements | f64 fused | f64 unfused | c64 fused | c64 unfused |
  |---|---|---|---|---|
  | 65,536 | 1.05 | 0.89 | 15.4–15.7 | 2.2 |
  | 4,194,304 | 1.14–1.16 | 1.43–1.51 | 15.4–15.8 | 3.0 |
  | 16,777,216 | 1.14 | 1.44–1.52 | 15.4–15.8 | 2.9–3.0 |

- A vectorized complex replay is out of scope. It needs its own issue, with the acceptance criteria from #528: bitwise
  parity, `robust_complex_divide_*` kept, and fused ≤ 1.05 × unfused at 64 KiB and 16 Mi elements.

## 0.16.0 / `strided-perm` 0.15.1 (2026-11-24) — breaking

`0.15.0` shipped on crates.io on 2026-11-17 from `e9e6abe` (the per-crate `*-v0.15.0` tags). Since then `main` has
changed shipped files in `strided-basic`, `strided-kernel`, `strided-nn` and `strided-perm` without moving their
versions, so `python3 scripts/published_identity.py .` reported `4 mismatch(es)` on `main` (`dc7d27a`, `e2beae9`) while
the same check at the tags reports none: **the published 0.15.0 archives match their tags, and do not match `main`
before this bump** (#517, #518). The weekly `Packaged crate tests` job failed on it, and `cargo test` in the packaged
`strided-kernel` could not build (`cannot find trait ScatterScalar`) because it resolved `strided-basic` 0.15.0 from
crates.io. Nothing is yanked and the tags do not move: 0.15.0 is exactly what its tag says.

| crate | version | why |
|---|---|---|
| `strided-basic` | 0.15.0 → **0.16.0** | #510 narrows the public bound of `ScatterPlan::execute` from `Copy + Add<Output = T> + Send + Sync` to the sealed `ScatterScalar` (below): a type 0.15.0 accepts is rejected, so the 0.x major moves. #503/#507/#509 change behaviour and docs inside that release. |
| `strided-kernel` | 0.15.0 → **0.16.0** | `pub use strided_basic::*` re-exports the narrowed `ScatterPlan`, so the break is its own; #503 makes initialized erased integer scatter wrap. |
| `strided-nn` | 0.15.0 → **0.16.0** | #506 itself only adds items (`norm`, `activation`, `NormError`, `ActivationError`). It moves with `strided-basic` because its requirement becomes `^0.16`: as a 0.15.1 it would be selected by `^0.15` and pull `strided-basic` 0.16.0 into a 0.15 dependency graph next to the 0.15.0 that `strided-kernel`/`strided-basic` 0.15.0 require (two copies, with no edit by the user). |
| `strided-fused` | 0.15.0 → **0.16.0** | No source change; the identity check reports it `ok` only because the generated `Cargo.toml` is not compared. Its `strided-basic` requirement becomes `^0.16`, so a fused packaged from this tree is not the 0.15.0 archive (left at 0.15.0 the identity check cannot package it: exit 2). Its public API also names basic-owned items: the public fields `FusedInst::inputs` and `FusedPlan::outputs` / `ops` are `strided_basic::OperandVec<usize>` / `InlineVec<FusedInst>`, `tinyvec::TinyVec` aliases whose capacities (`OPERAND_CAP = 5`, and `strided-view`'s `INLINE_RANK`) only stay the same type across basic versions while those constants agree. Same reason as `strided-nn` to take the major. |
| `strided-perm` | 0.15.0 → **0.15.1** | #511/#512 change comments and turn a `_` match arm into the two explicit arms it covered; no API or behaviour change. It does not depend on `strided-basic`. Still a byte change in a shipped file. |
| `strided-view`, `strided-traits` | unchanged (0.8.1, 0.7.2) | Identical to the published archives. |

`strided-multilinear` (0.1.0, `publish = false`) also changed after the tag (#497, #499, #501, #507; entries below),
but it has never been published, so there is no archive to match and no version to move.

`[workspace.dependencies]` moves with the crates; no workspace crate pins an exact `=0.15.x`. The crate READMEs'
dependency snippets name the version they will ship in.

**Pinned to 0.15.0?** 0.15.0 stays on crates.io, still matches its tag, and is not yanked. Once this line is published,
`^0.15` selects only `strided-perm` 0.15.1 (comments and an equivalent match; no API or behaviour change); every crate
that depends on `strided-basic` moves to 0.16.0, which `^0.15` never selects, so a 0.15 graph gets no `strided-basic`
0.16.0 and no `ScatterScalar` bound or integer-wrap change without an explicit edit. Code read from `main` between
2026-11-17 and this bump describes 0.16.0, not 0.15.0.

**Between merging this and the publish, `main` is red in `Packaged crate tests`.** `cargo package` resolves
dependencies on crates.io, so the `.crate` jobs for `strided-basic` (needs `strided-perm` 0.15.1), `-fused`, `-nn` and
`-kernel` (need `strided-basic` 0.16.0) fail with `failed to select a version`, and on `main` the report job opens (or
appends to) a `package-tests-failure` issue. Only the identity job is green, as `unpublished` — which also means it
verifies nothing for the five moved crates until they are published. Publishing in dependency order (`strided-perm`
0.15.1 → `strided-basic` 0.16.0 → `strided-fused` / `strided-nn` 0.16.0 → `strided-kernel` 0.16.0) closes it.

### `strided-basic`: `CopyPlan::serial_cost` exposes the rate the plan's gate uses (#363)

`CopyPlan::serial_cost::<T>()` returns the serial `Duration` one replay is priced at: the element count times the plan's own rate, including the per-run cache-line term and the beyond-L2 term of #364. The element type is a parameter because `compile` stores only the layout; the working set in bytes, and so the cache level that selects the rate, needs `size_of::<T>()`. A caller composing many plans under an outer split can compare it with `Exec`'s dispatch cost without restating the model, so the two decisions stay consistent.

### `strided-basic`: `ScatterPlan::execute` is bound to the sealed `ScatterScalar` and wraps integers (#508) — breaking

`ScatterPlan::execute` (also reachable as `strided_kernel::ScatterPlan`) now takes `T: ScatterScalar` instead of
`T: Copy + Add<Output = T> + Send + Sync`, and accumulates with `ScatterScalar::wrapping_add`. `ScatterScalar` is a
new sealed trait implemented for `f32`, `f64`, `i32`, `i64`, `Complex32` and `Complex64`: integers wrap on overflow in
every build profile, floats and complex numbers use IEEE addition. Before, an `i32`/`i64` update past the dtype extrema
panicked under overflow checks (debug/test) and wrapped in release, while `ErasedScatterPlan::execute` and
`ErasedScatterPlan::execute_uninit` wrapped (#502, #503). The three scatter entries with a fixed combine
(`ScatterPlan::execute` and the two `ErasedScatterPlan` entries) now share `ScatterScalar::wrapping_add` and agree on the
same input: `ErasedScatterPlan::execute` calls the typed `execute` directly, and `ErasedScatterPlan::execute_uninit`
passes `ScatterScalar::wrapping_add` to `execution::scatter_into_uninit`.

The explicit-combine entries are unchanged in behavior. `ScatterPlan::execute_with_combine` and
`execution::scatter_into_uninit` apply whatever `combine` the caller passes, so they match `execute` only when that
combine is `ScatterScalar::wrapping_add`. A caller that passes `|a, b| a + b` still panics at integer extrema under
overflow checks. Other accumulating plans, such as `RunSumPlan::execute_acc`, still use `Add` and are not covered by
this change.

This is breaking for a generic caller whose element type is outside that set or that names only the old bound: use
`ScatterPlan::execute_with_combine(.., combine, ..)`, which keeps `fn(T, T) -> T` and now needs only
`T: Copy + Send + Sync`. The unused `Add` bound is dropped there and on `execution::scatter_into_uninit`, which is not
breaking.

### `strided-nn`: `norm` and `activation` row kernels (#504, phase 1)

`strided_nn::norm` adds LayerNorm (optional weight/bias) and RMSNorm over the last axis of a contiguous
`[rows, width]` slice, `f32`/`f64` (`*_f32` / `*_f64`): forward with optional per-row statistics (`mean`/`inv_std`,
`inv_rms`), input VJP, and weight/bias VJP that consume the cached statistics. `strided_nn::activation` adds SiLU and
sigmoid forward with an optionally written `f'(x)` and the matching VJP (`dx = dy * f'(x)`). New errors `NormError` and
`ActivationError`. Each entry takes the `Exec` token last and creates no pool; the forwards and input VJPs need no
scratch, the parameter VJPs and activation forwards take caller scratch (`layer_norm_params_scratch_len`,
`rms_norm_weight_scratch_len`, `activation::scratch_len`). Results are bitwise identical at every thread count. Written
independently from the mathematical definitions; llmlip.rs is a functional reference only. A3-A5 and B1-B3 of #504
follow separately.

### `strided-perm`: the serial fallbacks of the blocked executor state why they stay serial (#209)

Comments only, plus the `_` arm of the rootless-plan match spelled as its two cases (`Scalar`, `GroupedTranspose`),
both still `execute_serial` (#511, #512). No behaviour change.

### `strided-multilinear`: renamed from `strided-segpoly` (#505)

The crate is renamed from `strided-segpoly` to `strided-multilinear` before its first publish (#505, #507): the
executor computes a general sparse multilinear form (`Σ_paths c · Π_operands x[segment]`), and the polynomial is only
the special case where one buffer feeds several operands — the name cuEquivariance's `SegmentedPolynomial` comes from. The type names (`SegPolyPlan`, …) keep that vocabulary so the correspondence to the
upstream descriptor stays visible; the crate has never been published, so there is no alias.

### `strided-multilinear`: a dispatched lane kernel and a lane reduction (#496)

The lane loop is no longer left to auto-vectorisation. Operations with one to three operands run a
`pulp::Arch::new().dispatch(...)` body (`src/simd.rs`: `AxpyF64` / `AxpyF32`, `f64` 8 and `f32` 16 lanes on an
AVX-512 host, `1` on a scalar target), so a baseline `x86-64` build reaches AVX2 and AVX-512 at run time with no
`target_arch` case, no width constant and no `-C target-cpu` requirement; `scripts/check-runtime-simd-dispatch.py`
disassembles both levels, and `lane_width::<T>()` reports the width a call selected. The body multiplies and adds as
two operations -- never `mul_add` -- and keeps the coefficient-first association, so its result is bit-identical to the
scalar loop; an operand with a lane extent of 1 is splatted and one with a lane stride other than 0 or 1 is copied into
a per-worker tile first. Four-or-more-operand operations keep the scalar loop.

A destination whose own lane extent is 1 while the inputs' is `u` used to be rejected (`OutputLaneBroadcast`) and is now
the lane reduction it reads as: it sums each row's `u` lanes in increasing lane order after the block partials are
combined, which extends the documented order by one rule and leaves the rest in place. The VJP wrt the spherical
harmonics of a MACE layer-1 CG block, previously 11 008 scalar paths over `N x 5 120` rows, is 86 paths of 128 lanes:
11-16x faster in the layer-1 A/B and no `[E, 16, 128]` intermediate, with `f64` `bar_y` at the rounding level of the
sum (1.7e-15 -> 2.2e-15 relative to the scale at 128 atoms) and `f32` better (3.4e-6 -> 1.0e-6).
`scratch_len` now also covers one pack area per worker and reports the new floor through `ScratchTooSmall`. The
measurements, the per-cell before/after tables, the allocation evidence and the thread sweep are in
[`docs/worklogs/2026-11-17-issue-496-segpoly-simd-reduce.md`](docs/worklogs/2026-11-17-issue-496-segpoly-simd-reduce.md).

### `strided-multilinear`: a register-resident accumulator chunk (#500)

The dispatched row body keeps eight accumulator vectors in registers while it walks the paths of one segment, instead
of loading and storing the accumulator once per path. The per-lane statement is unchanged -- still
`((c·a_0)·a_1)·a_2` followed by one add, in path order, with no `mul_add` -- so the kernel remains bit-identical to
the scalar loop and the scalar level is the same chunk with one-lane vectors. The change removes two of the five
memory operations per path and vector, which is what the aarch64 NEON kernel (2 `f64` / 4 `f32` lanes) is bound by.
On the Apple M5 Max the f32 4T VJP ratio against llmlip is 0.672 / 0.656 at 128 / 1024 atoms (the target was <= 1.0;
the untuned floor was 0.775 / 0.786) and the x86-64 evo2 host is 1.30-1.51x faster on VJP than #499. The tests now
run 201 lanes so every vector level exercises a full chunk, a partial chunk and the scalar remainder. Before/after tables,
the host protocol and the raw campaigns are in
[`docs/worklogs/2026-11-18-issue-500-aarch64-m5.md`](docs/worklogs/2026-11-18-issue-500-aarch64-m5.md).

## 0.15.0 (2026-11-17) — minor

Published to crates.io on 2026-11-17 from `e9e6abe` (#493; tags `strided-{basic,fused,kernel,nn,perm}-v0.15.0`):
`strided-basic`, `strided-nn`, `strided-fused`, `strided-perm` and `strided-kernel` 0.15.0, with `strided-view` 0.8.1
(`strided-view-v0.8.1`); `strided-traits` stays 0.7.2. It supersedes the unpublished `0.14.1` patch (#452, #468) and
carries the `copy_into_col_major` signature change, a minor on the 0.x line. Entries below that say a crate or version
is "still unpublished in the tree" describe the state before this release.

### `strided-perm`: `copy_conj_into` and `copy_conj_into_uninit`

The permutation engine gained a conjugating copy for the complex element types (#467):
`copy_conj_into(dest, src, exec)` and `copy_conj_into_uninit(dest, src, exec)` apply `conj`
as each element is stored, the way HPTT's `conjA` template parameter does, so one plan
serves both stores and the conjugate costs no extra pass over memory. Validation, the
error set, the width decision and the plan are those of `copy_into` / `copy_into_uninit`;
a conjugating copy of a contiguous layout therefore takes the element store instead of
`memcpy`. `T: ElementOpApply` (re-exported by `strided-view`) is the bound, so a real
element type is accepted and copied unchanged through the generic element store: use
`copy_into` for those.

`strided_basic::copy_conj_into` now routes a non-contiguous complex copy to that entry when the engine is measured to
beat the element map, and keeps the element map otherwise (#467): a `Complex32`/`Complex64` copy whose source and
destination layouts differ and whose packed footprint (`total_len(dims) * size_of::<T>()`, not the address span of the
strided view) is below 24 MiB. The bound is measured, not guessed: `[64,64,64]`, the 32^3-96^3 3D rows, `[100,2,100]`,
112^3 and the 128^2-1024^2 2D rows are up to 2.7x faster on the engine, while contiguous copies stay on the map
1.2-2.7x faster there, and the 26-32 MiB 3D rows (120^3-128^3) keep the map where it is 1.09-1.15x faster.
The predicate is [`conj_perm_engine_route`](strided-basic/src/ops_view.rs), one measured constant plus two
layout/type properties. The two measured tables — one on the base the routing was developed against, one on the base
that carries the engine's L1-aliasing fix (#480) — label their rows, and `CONJ_ROUTE_GATE=1` passes on the current
base. `copy_conj_into` gains a `'static` bound (as `copy_into_uninit` and `copy_transpose_scale_into` already have):
this is breaking for a caller whose element type is not `'static`, and it is what lets the type be tested and handed
to the engine. No other signature changes, and real element types keep the map.
The two tables, the protocol and the residual classes are in
[`docs/worklogs/2026-11-15-issue-467-conj-route.md`](docs/worklogs/2026-11-15-issue-467-conj-route.md), and
`strided-basic/benches/conj_route_467.rs` reproduces them (`CONJ_ROUTE_GATE=1` gates on them).

### `strided-perm`: the permutation fallback stops thrashing an L1 set (#466)

`copy_into` was 4.5x slower per element when the destination's strided-axis byte
stride was a multiple of the 4 KiB L1 way: every row of a macro tile then lands
in one set, and the fallback kernel walked the tile with `j` outermost, which
asks that set to hold `block_a` lines at once and refetches each for write
allocation.

The scalar fallback now decides per tile from the two strides it is handed. A
destination-only alias walks `i` outermost, writing each row's contiguous run in
one visit; when the source row aliases as well — a square transpose — the loop
order stays and the `a` extent is cut to six rows instead, the budget
`strided-basic`'s `block::fit_l1_sets` spends (#287), since moving the thrash to
the reads is not a win when the source collides too. Otherwise nothing changes.
Same plan, same blocking, same `f64`/`f32` micro-kernels, no API change.

Every row of #466's 2D and 3D tables now runs at or below its `2^d ± 1`
neighbours (`[1024, 32]` 5.75 -> 1.11 ns/element, `[96,96,96]` 5.56 -> 3.12,
`[32,32,32]` 5.67 -> 1.14, measured on a paired `main`-vs-branch run); `f64`
never enters this kernel and does not move (0.99-1.03x). Nothing regresses at
four threads either: the square power-of-two transposes this branch also had to
protect come out at 0.33x-0.98x of `main` in the `conj_copy` table, and no cell
of that table is above `main` outside 1%. Host, protocol, both tables and the
four rejected variants are in
[`docs/worklogs/2026-11-14-issue-466-l1-set-order.md`](docs/worklogs/2026-11-14-issue-466-l1-set-order.md).

### `strided-basic`: `copy_into_col_major` takes its `Exec` token

`strided_basic::copy_into_col_major(dst, src)` hard-coded `Exec::serial()` and handed that to the permutation engine, so a
4096x4096 transpose asked for on a four-slot pool ran on one core and the signature said nothing about it (#212). It now
takes the token last, like `copy_into` and every other entry that can fan out ([`docs/threading-contract.md`]), and
forwards the caller's token unchanged.

```rust
// before
copy_into_col_major(&mut dst, &src)?;
// after
copy_into_col_major(&mut dst, &src, exec)?;   // Exec::serial() restores the old route
```

Same result, same layout rules; only the route changes. `strided-perm::copy_into_col_major` already took an `Exec`.

[`docs/threading-contract.md`]: https://github.com/tensor4all/strided-rs/blob/main/docs/threading-contract.md

### `strided-basic`: `replay_*_raw` allocate nothing at any rank on a serial token

`replay_copy_raw`, `replay_copy_raw_uninit`, `replay_map_raw` and `replay_map_raw_uninit` allocated rank-sized buffers
above `RAW_FUSED_RANK_LIMIT` (8) axes: the axis list and range cursor, and, when the cache-block model ran, its slices,
stride-order table, costs, blocks and the tile walk's extents and origins (#469). They now hold that state in stack
arrays bounded by the moving-axis count, which a checked element count bounds by `usize::BITS - 1`, and allocate
nothing on a successful serial call at any rank, or on a pooled call whose replay is not tiled. A pooled tiled replay
with more than 8 moving axes may still allocate the dimension splitter's metadata. `RAW_FUSED_RANK_LIMIT` now only
selects the inline or the wide traversal. Serial `CopyPlan`/`UpdatePlan` execution of a spilled layout stops
allocating too; `copy_scale_raw`, `axpy_raw` and plan compilation keep their fusion scratch.

### `strided-basic`: `replay_map_raw_fused` and `replay_map_raw_uninit_fused`

The two additive entries fuse the pair inside the call (`copy_scale_raw`'s
rule, sorted by destination stride and merged where contiguous) and then replay
through the same allocation-free route as `replay_map_raw`, so a caller holding
unfused axes no longer pays its own fusion pass per call (#471). The fusion
scratch is two fixed stack arrays; a successful call allocates nothing at any
rank on a serial token, or on a pooled token whose replay is not tiled above
`RAW_FUSED_RANK_LIMIT` moving axes. The given-axis entries are unchanged and
remain the cheaper choice when the axes are already fused.

### `strided-basic`: `replay_map_raw_serial`

The additive entry `replay_map_raw_serial(dest, src, f)` is `replay_map_raw` on the calling thread, with only
`D: Copy`, `S: Copy` and `F: FnMut(&mut D, S)`: no `Send`, no `Sync`, no `Exec` (#469). A generic `T: Copy` copy is
`replay_map_raw_serial(dst, src, |d, s| *d = s)`. It shares the route and the leaves of `replay_map_raw` under
`Exec::serial()`, whose serial token now walks that same function, so the traversal, the errors and the visit order are
the same: column-major over the given axes, or tile by tile for a destination proven injective that the cache-block
model tiles. A successful call allocates nothing at any rank. There is no `_uninit` form: with `D = MaybeUninit<T>` the
destination is initialized when `f` writes every slot. The parallel entries keep their bounds.

### `strided-basic`: `RunSumPlan`, the sorted-run reduction (#479)

`RunSumPlan` computes `dest[r, ..] (=|+=) Σ_{j in ptr[r]..ptr[r+1]} src[perm[j], ..]` over CSR runs, the edge -> node
accumulation of a message-passing loop. `RunIndex::from_dest(dest, num_runs)` derives that topology from an unsorted
destination list with a stable counting sort, so rows keep their order inside a run; `RunIndex::from_ptr(ptr)` takes
offsets a caller already grouped. Both allocate at topology time, and one index can be replayed by any number of plans.

`RunSumPlan::compile(src_dims, src_strides, dest_dims, dest_strides, &runs)` proves the layout facts it can without the
buffers — matching strides and ranks, the two row extents against `runs`, the trailing extents, a checked element count,
and an injective destination layout — and fuses the payload traversal. `execute_into` / `execute_acc` take a
`RawStridedMut`, a `RawStridedRef`, the index and an `Exec`, and allocate nothing while the payload fuses to at most
eight axes; a payload of more than eight fused axes walks through `kernel_nd_inner_iterative`, whose cursor is a `Vec`
by contract, as in the `replay_*` entries.

A run is summed by exactly one worker, in increasing `j`, and destination rows are disjoint between runs, so the
partition cannot change a result: every budget produces identical bits, on `f32`, `f64` and complex types alike. A run
with no rows writes zeros under `execute_into` and adds nothing under `execute_acc`; the two agree bit for bit on a
destination seeded with `T::zero()`.

Two error variants carry the new preconditions, `StridedError::InvalidRunIndex` for offsets that do not start at zero or
step downwards, and `StridedError::IndexOutOfRange { index, runs }` for a destination index outside `0..runs`. Validation
reuses the existing `StrideLengthMismatch`, `RankMismatch`, `ShapeMismatch`, `OffsetOverflow`,
`NonInjectiveOutputLayout` and `PlanLayoutMismatch`.

The two `strided-view` variants are an addition to a `StridedError` that is not `#[non_exhaustive]`, so they break a
downstream exhaustive `match`. `strided-view` is still unpublished in the tree (`scripts/published_identity.py` reports
`unpublished strided-view 0.8.1`), so no published content changes; whether that body is published as it stands or as a
`strided-view` minor, and whether `StridedError` gains the attribute, are release decisions for the maintainer.

This is the typed half of #479, and the executor that consumes the index for its scattered outputs is the
`strided-multilinear` section below. The dtype-erased replay (`strided-kernel`) is not in it.

### `strided-multilinear` (then `strided-segpoly`): the segmented-polynomial executor (#479 part 2)

A new unpublished crate (`publish = false`, so no published content changes) executes a lowered segmented-polynomial
descriptor. `SegPolyPlan::compile` takes the operations, paths and per-buffer `IndexMode`s together with the inputs' and
outputs' layouts, and `execute_into` / `execute_acc` compute
`out[..] (=|+=) Σ_path coeff_path · Π_operand operand[..]` over one batch axis, with that axis read out of a gather list,
a `RunIndex` scatter or a single shared row instead of being the row itself. The lowering this consumes is the one a
cuEquivariance-shaped front end produces (one undefined primal per output, `num_segments × u` payload); producing it is
out of scope, reading it is the whole crate.

Contract points that shape the code. At most one batch axis, else `MultiBatchAxis`. `f32`/`f64` only, with coefficients
rounded at compile time to the element type (`SegPolyElem` is sealed). A negative or out-of-range gather/scatter index,
and a batch extent that disagrees between buffers, are typed errors rather than panics. A scattered destination reads
through the existing `RunIndex`, so the row mapping is the stable one `sort_paths` derives. An empty run writes zero
under `execute_into` and adds nothing under `execute_acc`. Scratch is the caller's, sized by
`scratch_len(token budget)`, and a call whose scratch is too small fails with `ScratchTooSmall` instead of truncating a
sum. Inputs may alias each other; an output may not alias any other buffer, including another output. `compile` rejects
what the layouts alone can show — an output whose own elements repeat is `NonInjectiveOutputLayout` — while two buffers
over the same storage stay the caller's obligation, as `run_sum.rs` states it for its plan.

The summation order is part of the result, not an implementation detail. Rows are visited inside their unit in run
order, paths in descriptor order, rows grouped in fixed `BLOCK_ROWS = 256` blocks whose partials are combined left to
right after the fork joins. The result is therefore bitwise invariant under the `Exec` budget, the worker count and the
layout the caller reaches the same array through — not under a change of `BLOCK_ROWS`, which is a constant for that
reason. The sign of zero in a later block's partial is the one documented exception. One
`tree_width(..., KernelClass::Map, macs)` fork per call, children partitioned by cumulative row count, no nested forks,
no atomics and no locks; a counting-allocator test asserts that `execute_into` and `execute_acc` allocate nothing on a
serial token.

Tests are generated, never hand-written: `tests/fixtures/generate.py` drives a pinned cuEquivariance commit
(`9ed8c7613a79861415071027249cc458e423be30`) to lower each descriptor and to compute the expected output with its own
naive executor, and checks in the `.npy` seeds plus a generated `cases.rs`. The cases cover symmetric contractions of
degree 1, 2 and 3, spherical harmonics (uniform lane extent 1), a jvp and the backward pass of a degree-2 case, and a
gather+scatter message-passing case with a run of several rows. On top of those, finite differences against the
analytic derivative, the transpose as a discrete adjoint, one-token and n-token bitwise equality, and the rejection
table. `benches/executor.rs` measures the fused path against the two-pass alternative (materialise every product, then
`RunSumPlan`).

### `strided-view` 0.8.1: `auxiliary::index_order_into`

`index_order_into(strides, out)` writes the stride order into caller storage and returns `StrideLengthMismatch` when
the lengths differ; `index_order` is its allocating form and is unchanged. The injectivity check's difference search no
longer allocates when it enumerates more than eight axes.

## 0.14.1 (superseded by 0.15.0) — patch

`0.14.0` shipped on crates.io on 2026-11-08. Since then `main` has changed shipped files in all six
crates, so the weekly `Packaged crate tests` job's `published content identity` step (#409) reports
`6 mismatch(es)` at `34ec19c` (run 42670871078); the same check run locally
(`python3 scripts/published_identity.py .`) reports the same six. The version number no longer
identified one body of content, so this patch was to move it. It was superseded before publication: #468 moved the
five retained crates straight to `0.15.0`, and the changes listed below are part of that release.

What changed under 0.14.0:

- **SAFETY documentation** (#219 wave): the `unsafe` blocks in `strided-view`, `strided-perm`,
  `strided-basic` (including `map_view.rs` and `ops_view.rs`), `strided-kernel`, `strided-fused` and
  `strided-nn` name the site that validates them (#435, #438, #440–#442, #444, #446, #448, #449).
  That is what those PRs say they changed; the identity check compares bytes, not intent. Apart from
  two new unit tests in #449 and a rustfmt reflow in #440, those diffs change comments only (checked
  by removing comment lines from `git show` of each merge commit).
- **Fixes**: `CopyPlan` costed by its footprint (#424), per-operand element size in the block model
  (#431), tile placement for the transposed, spilled and view paths (#422, #429, #433), tiled
  segments in `ConcatenatePlan`'s whole-plan parallel replay (#432), alignment of zero-length erased
  buffers (#436), and the `get_unchecked` index-arity contract (#439).
- **Docs**: the crate READMEs follow the published 0.14 / view 0.8 line (#417, #418, #420).

`[workspace.dependencies]` moves with the crates, so a dependent packages against the version it
needs. This list is drawn from the commit subjects between the 0.14.0 publish and `34ec19c`; it is
not a re-audit of each diff.

This patch was never published: #468 folded its version move for the published-content identity check (#409, #452) into
`0.15.0` above. It does not carry the `copy_into_col_major` signature change: that is a new minor in `0.15.0`.

## 0.14.0 (2026-11-08) — breaking

Bumped to **0.14.0**: `strided-basic`, `strided-perm`, `strided-kernel`, `strided-fused`, `strided-nn`.
`strided-view` goes to **0.8.0** and `strided-traits` to **0.7.2**; the table below says why each one moves.

### `strided-view`: `MaybeUninit` storage for the `*_uninit` constructors

`StridedArray::col_major_uninit`, `try_col_major_uninit`, `col_major_from_buffer_uninit` and
`try_col_major_from_buffer_uninit` now return `StridedArray<MaybeUninit<T>>` and store their data as
`Vec<MaybeUninit<T>>`. `Vec::set_len` over uninitialised slots is gone.

**Why this is breaking, and why it had to be.** The old constructors built a `Vec<T>` whose `0..len` was not initialised.
`Vec::set_len` is a claim that those slots *are* initialised; deferring that to the caller is not something it permits. With
`T: Copy` admitting `bool`, `char`, `&U` and `NonNull<U>`, the `Vec` invariant was already broken before anyone wrote, so a
later reborrow, reallocation or drop was UB — and a caller writing every element first did not make it sound.

Migration, one line at a time:

```rust
use std::mem::MaybeUninit;

// before
let a: StridedArray<f64> = unsafe { StridedArray::col_major_uninit(&[3]) };
let a = unsafe { a.write_all(...) };          // whatever wrote every element

// after
let mut a = unsafe { StridedArray::<f64>::col_major_uninit(&[3]) };
// write every slot before any of them is read:
a.set(&[0], MaybeUninit::new(1.0));
a.set(&[1], MaybeUninit::new(2.0));
a.set(&[2], MaybeUninit::new(3.0));
// SAFETY: every slot was written above.
let first: f64 = unsafe { a.get(&[0]).assume_init() };
```

There is deliberately no `StridedArray<MaybeUninit<T>> -> StridedArray<T>` conversion in this release: such a
method would be an `unsafe fn` whose contract is "every slot is initialised", which is precisely the claim the old
`set_len` made without evidence. A caller that wants the initialised type can build it from the values it wrote, or use the
safe constructors from the start.

Callers that do not need an uninitialised buffer should use the safe constructors and are unaffected.

### Why the five other crates move too

`strided-view` types are part of four other public APIs, so 0.8.0 is their change as well: `strided-basic` re-exports
the whole crate, `strided-kernel` re-exports `strided-basic`, and `strided-fused` and `strided-perm` take
`&StridedView` / `&mut StridedViewMut` in their own signatures. `strided-nn` follows so the graph keeps one `strided-basic`.

| crate | before | after | why |
| --- | --- | --- | --- |
| `strided-view` | 0.7.2 | **0.8.0** | the four `*_uninit` constructors return `StridedArray<MaybeUninit<T>>` |
| `strided-basic` | 0.13.0 | **0.14.0** | `pub use strided_view::*` (`src/lib.rs:157`): the changed constructors are its API |
| `strided-kernel` | 0.13.0 | **0.14.0** | `pub use strided_basic::*` (`src/lib.rs:5`) |
| `strided-fused` | 0.13.0 | **0.14.0** | `fused_elementwise_into` takes `&[StridedView]` / `&mut [StridedViewMut]` (`src/fused.rs:1868`) |
| `strided-perm` | 0.13.0 | **0.14.0** | `copy_into*` take `&StridedView` / `&mut StridedViewMut` (`src/copy.rs:228`) |
| `strided-nn` | 0.13.0 | **0.14.0** | depends on `strided-basic`; a 0.13.x line would put two of them in one graph |
| `strided-traits` | 0.7.1 | **0.7.2** | #412 rewrote shipped code; no public item changed |

A patch on the 0.13.x line would be the wrong number: in 0.x the minor is the breaking position, and a downstream that
keeps `strided-view = "0.7"` while taking the new `strided-perm` gets two view types and `E0308` at the boundary — the
failure the version number has to announce, and one no workspace test can see, because the workspace builds on paths.
`[workspace.dependencies]` names these versions, so a dependent packages against the dependency it needs. All seven were published bottom-up on 2026-11-08, so there is no
missing version for a dependent to meet; the order was (`traits`, `view`,
`perm`, `basic`, `fused`, `nn`, `kernel`).

### The fused planner no longer overflows its ordering weights (#450)

`compute_importance` packs each array's axis level `n - order` `g = ceil(log2(m + 2))` bits
apart, which needs 98 bits at rank 32 with four planner operands (the highest term is
`2^97`: a 93-bit level shift times the `2^4` output weight). `1u64 << shift` panicked in
debug ("attempt to shift left with overflow") and wrapped in release, where the plan order for a
high-rank pointwise call came out scrambled. The packing is now tried first under checked
arithmetic and kept whenever it fits, so weights and plan order are unchanged wherever the old
code worked; on an actual overflow the per-level width narrows to the widest one that fits,
which keeps every level distinct below rank ~62. Past that, the levels above the cap share the
top weight.

### The unpublished 0.13.1 batch

`strided-view` 0.7.3, `strided-basic`/`strided-perm`/`strided-kernel` 0.13.1 and `strided-traits` 0.7.2 were staged and
never published (crates.io carries 0.7.2 / 0.13.0 / 0.7.1), so that work ships in the numbers above. After 0.13.0 was
published from `25b6dad`, #405 added comments to the `strided-basic`, `strided-fused` and `strided-kernel` sources (a
one-line rationale on each silenced lint), so the published 0.13.0 is not this tree; no code changed. #412
(`cargo clippy -D warnings`) rewrote code in the shipped sources of `strided-basic`, `strided-perm`, `strided-view` and
`strided-traits`. The rewrites are equivalent (`iter().any(|&d| d == 0)` → `contains(&0)`, `x % n != 0` →
`!x.is_multiple_of(n)`, index loops → `enumerate()`, `#[allow]` attributes with rationales, test-only edits); no public
item changed. `strided-view` now calls `usize::is_multiple_of`, so it needs **Rust 1.87 or newer** (no `rust-version` is
declared).

## 0.13.0 (2026-11-08)

This is a **minor** release, not a patch, because 0.12.0 already shipped on
crates.io with the old names: renaming inside a patch version would break every
downstream that runs `cargo update` without a version constraint change.

Bumped to 0.13.0: `strided-basic`, `strided-perm`, `strided-kernel`,
`strided-fused`, `strided-nn`. `strided-traits` goes to **0.7.1**: tests moved to
their own modules and a doc example became a doctest, so the published 0.7.0 is
not this tree; the public API is unchanged.
`strided-view` goes to **0.7.2**: the published 0.7.1 still multiplies strides with
wrapping `isize` arithmetic. This tree replaces that with two behaviours, and they are
not the same:

- a **non-empty** shape whose stride or element count does not fit `isize` now **panics**;
- a shape with a **zero extent** does not panic — it saturates at `isize::MAX`, so
  `col_major_strides(&[usize::MAX, 0])` returns `[1, isize::MAX]` where published 0.7.1
  returns `[1, -1]` (the wrapped value). Callers that indexed a zero-extent shape with a
  negative stride will see the saturation, not an abort.

### Breaking changes

Public functions renamed to the suffix vocabulary of `REPOSITORY_RULES.md`
(`_acc` = accumulate into the destination, `_into` = write the destination,
`_view` = take a view). Semantics are unchanged; only the name is.

| 0.12.0 | 0.13.0 |
| --- | --- |
| `add` | `add_acc` |
| `mul` | `mul_acc` |
| `fma` | `fma_acc` |
| `axpy` | `axpy_acc` |
| `copy_scale` | `copy_scale_into` |
| `copy_conj` | `copy_conj_into` |

All six live in `strided-basic` and are re-exported by `strided-kernel`
(`pub use strided_basic::*`), so both crates change together.

Other breaking changes:

- `strided_perm::HostClass` is now a re-export of `threadteam::HostClass`
  instead of a copy; the variants and `HostClass::detect` are unchanged.
- The four erased `from_raw_parts` constructors in `strided-view`
  (`ErasedRawStridedPtr`, `ErasedRawStridedRef`, `ErasedRawStridedMut`,
  `ErasedRawStridedUninitMut`) now return `StridedError::DataAlignmentMismatch`
  for a zero-length buffer whose base is misaligned (#434). They used to return
  `Ok`, leaving `data_as*` to form an unaligned `&[T]`, which is UB.
- `strided_view::StridedView::get_unchecked` now states `indices.len() ==
  ndim()` in its `# Safety` contract and checks it with `debug_assert_eq!` in
  debug builds (#437). A shorter `indices` never meant "the missing axes are
  indexed with 0": on a view with a zero-extent axis it dereferenced the
  dangling base pointer. Release code generation is unchanged.

Listed for completeness, not a downstream change: `strided-perm`'s own copy of
`SMALL_TENSOR_THRESHOLD` (`src/kernel.rs`) is gone. That module was never public
(`mod kernel`, not re-exported), so no path a downstream could name disappears;
`strided_basic::execution::SMALL_TENSOR_THRESHOLD` is unchanged.

### Migrating

```
cargo add strided-basic@0.13 strided-perm@0.13 strided-kernel@0.13 strided-fused@0.13 strided-nn@0.13
# then rename the resolved calls: `add`→`add_acc`, `mul`→`mul_acc`, `fma`→`fma_acc`,
# `axpy`→`axpy_acc`, `copy_scale`→`copy_scale_into`, `copy_conj`→`copy_conj_into`
# (unqualified matching is unsafe: `ptr.add(1)` and `impl Add` are not these calls)

cargo build   # then fix the remaining call sites the compiler names
```

Code that only calls `strided-traits` / `strided-view` needs no source change.
`strided-view` 0.7.2 replaces a silently wrapping stride with a panic for non-empty shapes,
and with a saturation at `isize::MAX` for zero-extent shapes — the two cases differ, and
only the first aborts.

### Additive

- `strided_basic::replay_copy_raw`, `replay_copy_raw_uninit`,
  `replay_map_raw`, `replay_map_raw_uninit`: replay a copy or map over
  caller-fused dims and strides.
- `#![doc = include_str!("../README.md")]` on the maintained crates, so the
  README examples now run as doctests.
