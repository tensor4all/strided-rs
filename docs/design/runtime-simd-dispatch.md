# Runtime SIMD dispatch

tensor4all/strided-rs#340. tenferro ships prebuilt binaries for Julia and Python, built for the
x86-64 baseline. Auto-vectorization only uses the target features enabled at compile time, so a
leaf loop that relies on it alone runs with SSE2 on every user's machine: 2 `f64` lanes, where
AVX2 gives 4 and AVX-512 gives 8. The elementwise leaf loops in this workspace therefore pick
their level at run time: strided-basic's map/zip/mul, ops, update and reduce leaves, its line
kernels (norm, scan), and the contiguous-slice BLAS-1 kernels (`axpby`, `conj_dot`,
`squared_norm`), the strided-fused chunk replay and static specializations, strided-multilinear's
contracted-product kernel, and strided-nn's softmax. Not yet covered: the `raw_ops` copy-scale
loops, `outer_product`, `arg_reduce`, and the gather/indexing plans (which are index-bound).

## Distribution builds

Distribution builds (and anything built for another machine) never use `-C target-cpu=native`
or another `target-cpu` above the baseline. The runtime dispatch reaches AVX2/FMA and AVX-512 on
hosts that have them. A native build is only for local experiments, such as the baseline-vs-native
comparison below.

One exception to runtime dispatch: the norm-reduction sweep body
(`strided_basic::norm_reduce::dispatch_sweep_run`) calls its body directly when the build targets
`avx512f`, because pulp's `#[target_feature]` wrapper loses target-tuned auto-vectorization
(measured on Zen 5: 42 us vs 53 us for the 300x300 f64 sweep). Baseline and AVX2-only (`x86-64-v3`)
builds still dispatch at run time, so a v3 build reaches AVX-512 on an AVX-512 host; only the
`avx512f` build skips the wrapper.

## Mechanism

A leaf loop runs inside `pulp::Arch::new().dispatch(...)`. pulp compiles the dispatched body once
per level (`V4` = AVX-512, `V3` = AVX2/FMA, scalar; NEON on aarch64), each inside a function with
those target features enabled, and picks one at run time. `Arch::new()` caches the detection.
The workspace enables pulp's `x86-v4` feature. AVX-512 target features are stable since Rust 1.89.
The loop bodies are ordinary Rust loops, and LLVM auto-vectorizes them at the dispatched level.

- Dispatch once per leaf call, outside the element loop: `strided_basic::simd::dispatch_if_large`
  per contiguous run in `map_view`, `ops_view`, `update_view` and the reduce kernels, one per
  slice call in `slice_blas`, one dispatch per worker range in `erased/line.rs`, one per block in
  the fused chunk replay, one per group in `strided-nn`, and one per **operation row** in
  `strided-multilinear` -- a row runs every
  path of its operation, so the layer-1 VJP's 86 paths × 3 gradients are 6 dispatches, not 258
  (tensor4all/strided-rs#498; per-path dispatch was 1.5-1.7x on that cell).
- A body may keep more than one vector of an accumulator in registers while an inner loop runs;
  the loop structure is the body's business as long as each lane's operation order is unchanged.
  `strided-multilinear`'s row body keeps eight accumulator vectors across its path loop
  (tensor4all/strided-rs#500), which removes two memory operations per path and vector without
  changing the per-lane rounding sequence.
- The dispatched body must be inlined into pulp's target-feature function, or it keeps the build
  target's instructions. pulp calls a closure through a plain call. A small closure (one loop) is
  inlined, but a large one is not (see the note on `map_contiguous`, tensor4all/strided-rs#301).
  A large body goes into a struct that implements `pulp::WithSimd` with an `#[inline(always)]`
  `with_simd`, and every helper with an element loop that it calls is `#[inline(always)]` (plain
  copies can stay `memcpy`). A loop written with zipped iterators instead of indexed slices also
  keeps a closure small enough to inline, because there are no bounds checks. The fused chunk replay
  (`ReplayBlock`) and the `strided-nn` group kernels do this. `slice_blas` uses
  `WithSimd` bodies for the same reason, with `beta == 0`, `beta == 1` and the
  general case selected once per call via a const generic mode.
- The slice BLAS-1 reductions keep a fixed number of logical accumulators per
  dtype (`16` for `f32`/`Complex32`, `8` for `f64`/`Complex64`) independent of
  the SIMD width, and combine them left to right, so the scalar and dispatched
  paths are bit-identical. Complex products use the same fused-multiply-add
  association in the scalar path (`mul_add`) as pulp's complex SIMD intrinsics;
  pulp's wasm SIMD has no fused multiply-add, so complex dot stays on the scalar
  path there.
- `strided_nn::row`'s `SoftmaxRow` dispatches once per task for `f32` and `f64`, in the fan-out
  helper (tensor4all/strided-rs#607, tensor4all/strided-rs#632). The task closures and their
  element-loop helpers are `#[inline(always)]`. The reductions walk fixed-size slice chunks
  (`as_chunks`) and zip dense byte masks directly, not an indexing closure, so LLVM vectorizes
  them without per-element bounds checks; their sums keep a fixed eight-lane or source order, so
  the level does not change a result. `NormRow` is not dispatched: dispatch alone made several
  `NormRow` loops slower, so they need the same rewrite and a measurement first.
- `strided-nn`'s `f32` max and scale reductions do not auto-vectorize without fast-math, so
  they are written over pulp's generic vectors (`splat`/`max`/`div`). The `f32` forward sum
  accumulates in `f64` over eight fixed lanes, so its order does not depend on the level.

## Regression check

`python3 scripts/check-runtime-simd-dispatch.py` builds `strided-kernel/examples/runtime_simd_probe.rs`
and `strided-multilinear/examples/simd_probe.rs` in release mode without a `target-cpu` (the only
flag is the `--cfg strided_four_input_lanes` that compiles multilinear's opt-in four-input rows),
runs them, and disassembles them. For each dispatched body
(map `sqrt`, zip `add`, fused chunk `sqrt`, the four-input fused `sqrt`/`rsqrt` specialization,
softmax `f32` max and divide, softmax `f64` divide, multilinear's `f64` and `f32` operation row,
and the slice BLAS-1 `axpby`, conjugate dot and squared norm bodies for `f32`/`f64`/`Complex32`/`Complex64`),
the `V4` version must use the named instruction on `zmm` registers and the `V3` version on `ymm`,
with no EVEX-encoded instruction and no mask register. The encoding is read from the instruction
bytes, because an EVEX instruction may name low `ymm` registers only. CI
runs it on the ubuntu test job. A body that pulp does not inline fails it. A new dispatched path
should get a probe call and a `CHECKS` entry (`strided-multilinear`'s `simd_probe` example exists for
that).

## Baseline vs native comparison (evo)

This is not measured on shared machines. On an AVX2 host and an AVX-512 host, follow the campaign
protocol: boost and frequency scaling off, one run at a time, nothing else on the measured cores.
Build the same rows twice in separate target directories and compare the rows within the noise band:

```bash
for mode in baseline native; do
  if [ "$mode" = native ]; then flags="-C target-cpu=native"; else flags=""; fi
  RUSTFLAGS="$flags" CARGO_TARGET_DIR=target/simd-$mode \
    cargo bench -p strided-kernel --bench erased_uninit_elementwise | tee simd-$mode-kernel.csv
  RUSTFLAGS="$flags" CARGO_TARGET_DIR=target/simd-$mode \
    cargo bench -p strided-fused --bench fused_chunked_replay | tee simd-$mode-fused.txt
done
```

Neither command needs a thread pin, and neither reads an ambient thread variable. The kernel
benchmark runs every measured call on `Exec::serial()` and prints `context=serial` in its `CONFIG`
line, so the harness fixes the width. The fused benchmark builds its own `Pool` at the fixed widths
it reports (one and four workers with `parallel`, one otherwise) and asserts the effective budget on
each row, so it ignores the shell as well. The workspace has no Rayon dependency:
`RAYON_NUM_THREADS` would select nothing even if it were set.

The kernel rows cover contiguous map/zip, select and clamp. The fused rows cover the chunk replay,
including `ten_sqrt` (the scalar-method `sqrt` that tenferro's `sqrt`/`rsqrt` reach through
`strided_kernel::map_into`).
