# strided-perm

Cache-efficient tensor permutation / transpose, inspired by
[HPTT](https://github.com/springer13/hptt) (Springer et al., 2017).

## Usage

Copy from any `strided-view` source view into a mutable destination view with
the same shape. The last argument is an [`Exec`] placement token:
the copy splits within that budget and never starts work of its own.

```rust
use strided_perm::{copy_into, Exec};
use strided_view::StridedArray;

let src = StridedArray::<f64>::from_fn_col_major(&[2, 3], |idx| {
    (idx[0] + 10 * idx[1]) as f64
});
let transposed = src.view().permute(&[1, 0]).unwrap();

let mut dst = StridedArray::<f64>::col_major(transposed.dims());
copy_into(&mut dst.view_mut(), &transposed, Exec::serial()).unwrap();
```

Use `copy_into_col_major` when the destination is known to be column-major and
you want to make that layout contract explicit.

`copy_into_uninit` takes a `StridedViewMut<MaybeUninit<T>>`
destination over fresh storage. It runs the same engine, selected on `T` rather than on
`MaybeUninit<T>`, so the native `f32`/`f64` kernels still apply; every element the views
describe is written exactly once, through raw pointers only.

## Threading

`Exec::serial()` runs the copy on the calling thread. A token minted from a
[`Pool`] with `Exec::new(&pool, budget)` splits the permutation
across at most `budget` tasks of that pool. The width is the token's decision
(`Exec::width_for`): the serial time of the copy against the dispatch cost of one
section, so a small copy stays on the calling thread. The serial estimate is
layout- and footprint-aware: a single contiguous run uses
`copy_ns_per_element()` (the `Copy` row for the detected `HostClass`) times its
elements at every footprint. Other walks use `copy_ns_per_element_for_plan()`;
crossing L2 changes only the per-run term on host classes that have one. A
caller that wants a large copy on one thread passes a serial token or narrows
the token with `Exec::limit`. Without the `parallel` feature every token runs
inline.

```toml
[dependencies]
strided-perm = { version = "0.18", features = ["parallel"] }
```

```rust
use strided_perm::{copy_into, Exec, Pool};
use strided_view::StridedArray;

let pool = Pool::builder().threads(2).build().unwrap();
let src = StridedArray::<f64>::col_major(&[2, 3]);
let mut dst = StridedArray::<f64>::col_major(&[2, 3]);
copy_into(&mut dst.view_mut(), &src.view(), Exec::new(&pool, 2).unwrap()).unwrap();
```

Benchmarks live in
[`strided-rs-benchmark-suite`](https://github.com/tensor4all/strided-rs-benchmark-suite).

## Acknowledgments and License

The transpose engine in `src/hptt/` reimplements the algorithm of
[HPTT](https://github.com/springer13/hptt) by Paul Springer, Tong Su, and
Paolo Bientinesi, following the structure of the original C++ implementation
(P. Springer, T. Su, P. Bientinesi, "HPTT: A High-Performance Tensor
Transposition C++ Library", ARRAY 2017). HPTT is licensed under BSD-3-Clause
(Copyright 2018 Paul Springer); see the packaged `THIRD-PARTY-LICENSES` file
for the full text.

This crate is therefore licensed as `(MIT OR Apache-2.0) AND BSD-3-Clause`.
