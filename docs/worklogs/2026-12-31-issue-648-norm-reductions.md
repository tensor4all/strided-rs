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
`squared_norm_into` cells; this is intentional and is not changed to win timing
without an owner decision.

## Repair of the f64 short/many-row shapes

The sweep loop already batched four rows and called the generic
`NormAcc::push` method inside its hot loop. `BlueAcc::push` mutated the three
bucket fields through `push_real`, and the `is_complex::<T>()` dispatch is a
compile-time `size_of` comparison, not a run-time check; LLVM still could not
keep the accumulators in vector registers across the four-row update. The
repair gives each accumulator a const generic `COMPLEX` flag and a concrete
inherent `add_value`, moves the sweep body into a per-accumulator
`NormAcc::sweep_run` using that concrete method, and hoists the single-axis
fold mode out of the per-output loop in `reduce_outputs_range`. The sweep uses
a select-style `unit_real` that returns a fresh `Self` added to the
accumulator; `BlueAcc::push_real` remains in use by the contiguous and strided
per-output paths through `BlueAcc::push`. Builds targeting AVX-512 skip the pulp wrapper for the
sweep body, keeping the target-tuned codegen; baseline and AVX2-only builds
still dispatch at run time (verified with `scripts/check-runtime-simd-dispatch.py`).

Local 1T ratios (new / reference, shared evo host, native `-C target-cpu=native`
build, not a baseline build, proportions only):
`norm` f64 300x300 axis0 0.85, 16x4000 axis0 0.86, 4000x16 axis1 0.74;
`squared_norm_into` f64 16x4000 axis0 1.02 (1T), 4000x16 axis1 0.62.

## c64 norm rounding

The `Complex64` norm sweep now adds `s + (re^2 + im^2)` per element instead of
`(s + re^2) + im^2` as at 5e8ecc22, because `BlueAcc::add_value` forms the
per-element bucket sum first and adds it to the accumulator. Results on sweep
layouts can differ in the last bits from 5e8ecc22; this is harmless and remains
thread-count independent.

## c32 abs_sum magnitude

`Complex32` `abs_sum` now evaluates the magnitude as `sqrt(re^2 + im^2)` in
`f64` instead of `f64::hypot` (the `f32` squares cannot overflow or underflow in
`f64`; at most one `f64` epsilon difference, and after rounding to `f32` the
results differ rarely, by one `f32` ulp).
`Complex64` keeps `hypot`. For `(inf, NaN)`, `Complex32` now yields NaN (the
square sum is NaN) while `Complex64` still yields `+inf`; the docs and tests say
so. Local baseline-build 1T ratios (new / `reduce_axis`, column-major table
shapes, shared evo host, pinned to one idle core, proportions only): c32
`abs_sum` 300x300 axis0 0.28, 300x300 axis1 0.23, 16x4000 axis0 0.56, 4000x16
axis1 0.24.
