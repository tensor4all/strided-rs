# Issue #648: thread-count-independent norm reductions

## Accuracy of the f32 / c32 reductions

The new `f32` and `Complex32` reductions accumulate in `f64`. Their references in
tenferro-rs / the existing strided kernels do not always do so:

- `reduce_axis` absolute sums of `f32` and `Complex32` (the `abs_sum` /
  `abs_sum_into` reference) accumulate in the scalar type (`f32`); for `Complex32`
  the magnitude is `Complex32::norm()` in `f32` (a plain `f32` hypot / square
  root), not `f64`.
- `reduce_axis_into` squared norms of `f32` and `Complex32` (the
  `squared_norm_into` reference) accumulate squares in `f32`.
- `norm` of `f32` / `Complex32` also sums in `f64` in the reference, so only the
  accumulation of the other two operations differs.

The new functions therefore pay for more accuracy on the f32/c32 `abs_sum` and
`squared_norm` cells; this is intentional and is not changed to win timing
without an owner decision.

## Repair of the f64 short/many-row shapes

The sweep loop was calling generic `NormAcc` trait methods (`single`/`combine`)
inside its hot loop. LLVM then failed to keep the accumulators in vector
registers across the four-row update (extra shuffle/mask work), and the
per-output fold path rebuilt the reduced-axis mode on every output. Moving the
sweep body into a per-accumulator `NormAcc::sweep_run` (concrete inherent
`add_value`), batching the four row updates before storing the accumulator, and
hoisting the single-axis fold mode out of `reduce_outputs_range` fixed both.
Builds whose target already carries AVX-512/AVX2 skip the pulp wrapper for the
sweep body, keeping the target-tuned codegen; baseline builds still dispatch at
run time (verified with `scripts/check-runtime-simd-dispatch.py`).

Local 1T ratios (new / reference, shared evo host, proportions only):
`norm` f64 300x300 axis0 0.85, 16x4000 axis0 0.86, 4000x16 axis1 0.74;
`squared_norm_into` f64 16x4000 axis0 1.02 (1T), 4000x16 axis1 0.62.
