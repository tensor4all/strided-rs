# strided-nn

Fused neural-network kernels over contiguous strided CPU slices.

Kernels:

- `row`: the row families over any axis of a column-major `[inner, axis_len, outer]` slice (contiguous and strided
  rows), with uninitialized caller scratch: `softmax_row_forward` / `softmax_row_vjp` (softmax, log-softmax, and their
  masked variants through a byte `MaskRef` with broadcast offsets) and `norm_row_forward` / `norm_row_vjp_input` /
  `norm_row_vjp_params` (LayerNorm and RMSNorm with optional weight, bias and row statistics). Long rows are reduced in
  fixed 32 KiB chunks and, above 128 KiB, split across threads at those chunks when fewer rows than workers exist,
  merging partials in ascending order so results are bit-identical at every thread count.
- `softmax_axis0_{f32,f64}`: axis-0 softmax (below).
- `softmax_axis_{f32,f64}` / `softmax_vjp_axis_{f32,f64}`: softmax and its VJP over the middle axis of a column-major
  `[inner, axis_len, outer]` slice (`inner == 1` is `softmax_axis0`; `inner > 1` walks the strided axis without a copy).
- `softmax_plus_eps_axis_{f32,f64}`: `softmax(x) + eps` over the same axis (routing form; VJP = the plain softmax VJP at `y`).
- `norm`: LayerNorm and RMSNorm over the last axis of a `[rows, width]` slice, forward with optional
  per-row statistics, input VJP and weight/bias VJP that consume the cached statistics.
- `norm_silu`: fused LayerNorm/RMSNorm -> SiLU forward and VJP in one pass over each row, bit-identical to
  `norm` followed by `activation`, caching the row statistics and `silu'(z)` for the VJP.
- `activation`: SiLU and sigmoid forward (`elem-simd-math`'s kernels) with an optionally cached `f'(x)`, and the matching VJP.

All are deterministic across thread counts (fixed per-row reduction order; the parameter VJPs reduce in
fixed 128-row chunks through caller scratch).

Axis-0 softmax is per-slice max, shift, `exp`, sum and scale in
one pass over cache-sized groups, with no full-size intermediate. The API is
tensor-free: contiguous slices in and out, an explicit
[`strided_basic::Exec`] token, and caller-provided scratch. Placement and
threading stay with the caller, and `exp` comes from `elem-simd-math`.

```rust
use core::mem::MaybeUninit;
use strided_basic::Exec;
use strided_nn::{scratch_len, softmax_axis0_f32};

// Two columns of three, column-major.
let input = [1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0];
let mut output = [MaybeUninit::<f32>::uninit(); 6];
let mut scratch = vec![0.0f32; scratch_len::<f32>(3, 6, 1)];
softmax_axis0_f32(3, &input, &mut output, &mut scratch, Exec::serial())
.unwrap();
for slot in &mut output {
    slot.write(0.0);
}
```
