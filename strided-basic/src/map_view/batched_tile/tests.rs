use super::{BatchedTile, MIN_BATCH};
use crate::ops_view::copy_into_uninit_uses_map;
use crate::{copy_into, copy_into_uninit, map_into, zip_map2_into, Exec};
use crate::{StridedView, StridedViewMut};
use core::mem::MaybeUninit;
use num_complex::Complex64;

/// Distinctive sentinel bit pattern that never appears in [`value`] and can
/// detect out-of-bounds or gap writes to a destination buffer.
const GUARD: f64 = f64::from_bits(0x7ff8_0000_0000_cafe);

/// Fixed inputs whose bit patterns a reordered or re-associated evaluation
/// would be able to change: signed zeros, infinities, a NaN payload and
/// magnitudes that round.
fn value(i: usize) -> f64 {
    match i % 11 {
        0 => 0.0,
        1 => -0.0,
        2 => f64::INFINITY,
        3 => f64::from_bits(0x7ff8_0000_0000_1234),
        4 => 1.0e16,
        _ => (i as f64 + 0.1) / 7.0,
    }
}

fn bits(z: Complex64) -> (u64, u64) {
    (z.re.to_bits(), z.im.to_bits())
}

/// Exact comparison for floating-point arithmetic results: Rust does not
/// guarantee identical NaN sign or payload bits across separate evaluations,
/// so NaN references only require `got.is_nan()`, while every specified value
/// (finite numbers, signed zeros, infinities) must match bitwise.
fn assert_arith_f64(got: f64, expected: f64, ctx: impl core::fmt::Display) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{ctx}: expected NaN, got {got:?}");
    } else {
        assert_eq!(got.to_bits(), expected.to_bits(), "{ctx}");
    }
}

fn assert_arith_c64(got: Complex64, expected: Complex64, ctx: impl core::fmt::Display) {
    assert_arith_f64(got.re, expected.re, format_args!("{ctx} re"));
    assert_arith_f64(got.im, expected.im, format_args!("{ctx} im"));
}

struct Shape {
    dims: [usize; 3],
    straight: [isize; 3],
    swapped: [isize; 3],
}

impl Shape {
    fn new(n: usize, batch: usize) -> Self {
        Self {
            dims: [n, n, batch],
            straight: [1, n as isize, (n * n) as isize],
            swapped: [n as isize, 1, (n * n) as isize],
        }
    }

    fn len(&self) -> usize {
        self.dims.iter().product()
    }

    /// Storage index of the logical element stored at `p`, seen transposed.
    fn swap(&self, p: usize) -> usize {
        let n = self.dims[0];
        let (i, j, k) = (p % n, p / n % n, p / (n * n));
        j + n * i + n * n * k
    }
}

fn shapes() -> impl Iterator<Item = Shape> {
    [2, 3, 4, 8].into_iter().flat_map(|n| {
        [MIN_BATCH - 1, MIN_BATCH, 37]
            .into_iter()
            .map(move |batch| Shape::new(n, batch))
    })
}

#[test]
fn transposed_zip_matches_the_index_computed_result() {
    for s in shapes() {
        let a: Vec<f64> = (0..s.len()).map(value).collect();
        let b: Vec<f64> = (0..s.len()).map(|i| value(i * 7 + 3)).collect();
        for (ta, tb) in [(false, true), (true, false), (true, true)] {
            let strides = |t: bool| if t { &s.swapped } else { &s.straight };
            let av = StridedView::<f64>::new(&a, &s.dims, strides(ta), 0).unwrap();
            let bv = StridedView::<f64>::new(&b, &s.dims, strides(tb), 0).unwrap();
            let mut out = vec![7.0; s.len()];
            let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, 0).unwrap();
            zip_map2_into(&mut dv, &av, &bv, |x, y| x - y, Exec::serial()).unwrap();
            for (p, got) in out.iter().enumerate() {
                let x = a[if ta { s.swap(p) } else { p }];
                let y = b[if tb { s.swap(p) } else { p }];
                assert_arith_f64(*got, x - y, format_args!("{:?} {p}", s.dims));
            }
        }
    }
}

#[test]
fn transposed_copies_and_maps_are_bitwise_the_source() {
    for s in shapes() {
        let b: Vec<f64> = (0..s.len()).map(value).collect();
        let bt = StridedView::<f64>::new(&b, &s.dims, &s.swapped, 0).unwrap();
        let expected: Vec<u64> = (0..s.len()).map(|p| b[s.swap(p)].to_bits()).collect();
        let to_bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        let mut out = vec![7.0; s.len()];
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, 0).unwrap();
        copy_into(&mut dv, &bt, Exec::serial()).unwrap();
        assert_eq!(to_bits(&out), expected, "copy {:?}", s.dims);

        let mut scratch = vec![MaybeUninit::<f64>::uninit(); s.len()];
        let mut dv = StridedViewMut::new(&mut scratch, &s.dims, &s.straight, 0).unwrap();
        copy_into_uninit(&mut dv, &bt, Exec::serial()).unwrap();
        // SAFETY: the copy initialized every element of the dense buffer.
        let got: Vec<f64> = scratch.iter().map(|x| unsafe { x.assume_init() }).collect();
        assert_eq!(to_bits(&got), expected, "uninit {:?}", s.dims);

        let mut out = vec![7.0; s.len()];
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, 0).unwrap();
        map_into(&mut dv, &bt, |x: f64| -x, Exec::serial()).unwrap();
        let negated: Vec<u64> = (0..s.len()).map(|p| (-b[s.swap(p)]).to_bits()).collect();
        assert_eq!(to_bits(&out), negated, "map {:?}", s.dims);
    }
}

#[test]
fn element_ops_are_applied_to_complex_sources() {
    for s in shapes() {
        let a: Vec<Complex64> = (0..s.len())
            .map(|i| Complex64::new(value(i), value(i + 5)))
            .collect();
        let av = StridedView::<Complex64>::new(&a, &s.dims, &s.straight, 0).unwrap();
        let at = StridedView::<Complex64>::new(&a, &s.dims, &s.swapped, 0).unwrap();
        let zero = Complex64::new(0.0, 0.0);

        let mut out = vec![zero; s.len()];
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, 0).unwrap();
        copy_into(&mut dv, &at.conj(), Exec::serial()).unwrap();
        for (p, got) in out.iter().enumerate() {
            assert_eq!(bits(*got), bits(a[s.swap(p)].conj()), "{:?} {p}", s.dims);
        }

        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, 0).unwrap();
        zip_map2_into(&mut dv, &av, &at.conj(), |x, y| x + y, Exec::serial()).unwrap();
        for (p, got) in out.iter().enumerate() {
            let expected = a[p] + a[s.swap(p)].conj();
            assert_arith_c64(*got, expected, format_args!("{:?} {p}", s.dims));
        }
    }
}

#[test]
fn only_dense_batches_with_a_transposed_source_match() {
    let dst = [1, 3, 9];
    let swapped = [3, 1, 9];
    let of = |dims: &[usize], d: &[isize], s: &[isize]| BatchedTile::of(dims, d, [s]).is_some();
    assert!(of(&[3, 3, 16], &dst, &swapped));
    // Contiguous operands, a short batch, empty shapes, another extent or rank.
    assert!(!of(&[3, 3, 16], &dst, &dst));
    assert!(!of(&[3, 3, 15], &dst, &swapped));
    assert!(!of(&[3, 3, 0], &dst, &swapped));
    assert!(!of(&[0, 0, 16], &[1, 1, 1], &[1, 1, 1]));
    assert!(!of(&[5, 5, 64], &[1, 5, 25], &[5, 1, 25]));
    assert!(!of(&[3, 2, 64], &[1, 3, 6], &[2, 1, 6]));
    assert!(!of(&[3, 3], &[1, 3], &[3, 1]));
    // The #466 large-permutation shapes stay on the planned walk: rank 2
    // (`[512, 512]`, `[32, 1024]`, `[64, 2048]` transposes) and rank 3 with an
    // extent outside `{2, 3, 4, 8}`.
    assert!(!of(&[512, 512], &[1, 512], &[512, 1]));
    assert!(!of(&[32, 1024], &[1, 32], &[1024, 1]));
    assert!(!of(&[64, 2048], &[1, 64], &[2048, 1]));
    assert!(!of(&[64, 64, 64], &[1, 64, 4096], &[64, 1, 4096]));
    // A transposed destination, a gapped or reversed batch.
    assert!(!of(&[3, 3, 16], &swapped, &dst));
    assert!(!of(&[3, 3, 16], &[1, 3, 10], &swapped));
    assert!(!of(&[3, 3, 16], &dst, &[3, 1, -9]));
}

#[test]
fn copy_into_uninit_routes_every_matched_batched_tile_to_map() {
    for n in [2usize, 3, 4, 8] {
        for batch in [MIN_BATCH, MIN_BATCH + 1, 37] {
            let s = Shape::new(n, batch);
            assert!(BatchedTile::of(&s.dims, &s.straight, [&s.swapped]).is_some());
            assert!(
                copy_into_uninit_uses_map::<f64>(&s.dims, &s.straight, &s.swapped),
                "f64 {:?}",
                s.dims
            );
            assert!(
                copy_into_uninit_uses_map::<f32>(&s.dims, &s.straight, &s.swapped),
                "f32 {:?}",
                s.dims
            );
        }
        let short = Shape::new(n, MIN_BATCH - 1);
        assert!(BatchedTile::of(&short.dims, &short.straight, [&short.swapped]).is_none());
        assert!(
            !copy_into_uninit_uses_map::<f64>(&short.dims, &short.straight, &short.swapped),
            "short f64 {:?}",
            short.dims
        );
    }
    assert!(!copy_into_uninit_uses_map::<f64>(
        &[16, 16, 64],
        &[1, 16, 256],
        &[16, 1, 256]
    ));
    assert!(!copy_into_uninit_uses_map::<f64>(
        &[64, 64, 64],
        &[1, 64, 4096],
        &[64, 1, 4096]
    ));
    assert!(!copy_into_uninit_uses_map::<f64>(
        &[512, 512],
        &[1, 512],
        &[512, 1]
    ));
}

#[test]
fn nonzero_offset_dense_views_match_and_preserve_guards() {
    let (pre, post) = (5usize, 7usize);
    let (a_off, b_off) = (3usize, 7usize);
    for n in [2usize, 3, 4, 8] {
        let s = Shape::new(n, MIN_BATCH);
        assert!(BatchedTile::of(&s.dims, &s.straight, [&s.swapped]).is_some());
        let len = s.len();

        let mut a_buf = vec![GUARD; a_off + len + 4];
        let mut b_buf = vec![GUARD; b_off + len + 6];
        for p in 0..len {
            a_buf[a_off + p] = value(p);
            b_buf[b_off + p] = value(p * 7 + 3);
        }
        let av = StridedView::<f64>::new(&a_buf, &s.dims, &s.straight, a_off as isize).unwrap();
        let bt = StridedView::<f64>::new(&b_buf, &s.dims, &s.swapped, b_off as isize).unwrap();

        let assert_guards = |buf: &[f64], label: &str| {
            for &g in &buf[..pre] {
                assert_eq!(
                    g.to_bits(),
                    GUARD.to_bits(),
                    "{label} pre guard {:?}",
                    s.dims
                );
            }
            for &g in &buf[pre + len..] {
                assert_eq!(
                    g.to_bits(),
                    GUARD.to_bits(),
                    "{label} post guard {:?}",
                    s.dims
                );
            }
        };

        let mut out = vec![GUARD; pre + len + post];
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, pre as isize).unwrap();
        copy_into(&mut dv, &bt, Exec::serial()).unwrap();
        assert_guards(&out, "copy");
        for p in 0..len {
            assert_eq!(
                out[pre + p].to_bits(),
                b_buf[b_off + s.swap(p)].to_bits(),
                "copy {:?} {p}",
                s.dims
            );
        }

        let mut scratch = vec![MaybeUninit::<f64>::new(GUARD); pre + len + post];
        for slot in &mut scratch[pre..pre + len] {
            *slot = MaybeUninit::uninit();
        }
        let mut dv = StridedViewMut::new(&mut scratch, &s.dims, &s.straight, pre as isize).unwrap();
        copy_into_uninit(&mut dv, &bt, Exec::serial()).unwrap();
        // SAFETY: guards were initialized with `GUARD` and the copy initialized
        // every element in `pre..pre + len`.
        let got: Vec<f64> = scratch.iter().map(|x| unsafe { x.assume_init() }).collect();
        assert_guards(&got, "uninit");
        for p in 0..len {
            assert_eq!(
                got[pre + p].to_bits(),
                b_buf[b_off + s.swap(p)].to_bits(),
                "uninit {:?} {p}",
                s.dims
            );
        }

        let mut out = vec![GUARD; pre + len + post];
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, pre as isize).unwrap();
        map_into(&mut dv, &bt, |x: f64| -x, Exec::serial()).unwrap();
        assert_guards(&out, "map");
        for p in 0..len {
            assert_eq!(
                out[pre + p].to_bits(),
                (-b_buf[b_off + s.swap(p)]).to_bits(),
                "map {:?} {p}",
                s.dims
            );
        }

        let mut out = vec![GUARD; pre + len + post];
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.straight, pre as isize).unwrap();
        zip_map2_into(&mut dv, &av, &bt, |x, y| x - y, Exec::serial()).unwrap();
        assert_guards(&out, "zip");
        for p in 0..len {
            let expected = a_buf[a_off + p] - b_buf[b_off + s.swap(p)];
            assert_arith_f64(out[pre + p], expected, format_args!("zip {:?} {p}", s.dims));
        }
    }
}

/// End-to-end check for a rank-3 layout that misses [`BatchedTile`], verifying
/// every logical element against index-computed reference values and confirming
/// every guard or gap slot in the destination buffer stays bitwise untouched.
#[allow(clippy::too_many_arguments)]
fn check_fallback_layout_end_to_end(
    label: &str,
    dims: [usize; 3],
    dst_len: usize,
    dst_offset: isize,
    dst_strides: [isize; 3],
    a_buf: &[f64],
    a_offset: isize,
    a_strides: [isize; 3],
    b_buf: &[f64],
    b_offset: isize,
    b_strides: [isize; 3],
) {
    assert!(
        BatchedTile::of(&dims, &dst_strides, [&b_strides]).is_none(),
        "{label}: expected fallback, not BatchedTile"
    );
    assert!(
        BatchedTile::of(&dims, &dst_strides, [&a_strides, &b_strides]).is_none(),
        "{label}: expected zip fallback, not BatchedTile"
    );

    let av = StridedView::<f64>::new(a_buf, &dims, &a_strides, a_offset).unwrap();
    let bv = StridedView::<f64>::new(b_buf, &dims, &b_strides, b_offset).unwrap();

    let mut touched = vec![false; dst_len];
    let mut exp_copy = vec![GUARD; dst_len];
    let mut exp_map = vec![GUARD; dst_len];
    let mut exp_zip = vec![GUARD; dst_len];
    for k in 0..dims[2] as isize {
        for j in 0..dims[1] as isize {
            for i in 0..dims[0] as isize {
                let d_idx =
                    (dst_offset + i * dst_strides[0] + j * dst_strides[1] + k * dst_strides[2])
                        as usize;
                let a_idx =
                    (a_offset + i * a_strides[0] + j * a_strides[1] + k * a_strides[2]) as usize;
                let b_idx =
                    (b_offset + i * b_strides[0] + j * b_strides[1] + k * b_strides[2]) as usize;
                touched[d_idx] = true;
                exp_copy[d_idx] = b_buf[b_idx];
                exp_map[d_idx] = -b_buf[b_idx];
                exp_zip[d_idx] = a_buf[a_idx] - b_buf[b_idx];
            }
        }
    }

    let mut out = vec![GUARD; dst_len];
    let mut dv = StridedViewMut::new(&mut out, &dims, &dst_strides, dst_offset).unwrap();
    copy_into(&mut dv, &bv, Exec::serial()).unwrap();
    for idx in 0..dst_len {
        assert_eq!(
            out[idx].to_bits(),
            exp_copy[idx].to_bits(),
            "{label} copy {idx}"
        );
    }

    let mut scratch: Vec<MaybeUninit<f64>> = (0..dst_len)
        .map(|idx| {
            if touched[idx] {
                MaybeUninit::uninit()
            } else {
                MaybeUninit::new(GUARD)
            }
        })
        .collect();
    let mut dv = StridedViewMut::new(&mut scratch, &dims, &dst_strides, dst_offset).unwrap();
    copy_into_uninit(&mut dv, &bv, Exec::serial()).unwrap();
    // SAFETY: untouched slots hold `GUARD` and every touched slot was
    // initialized by `copy_into_uninit`.
    let got: Vec<f64> = scratch.iter().map(|x| unsafe { x.assume_init() }).collect();
    for idx in 0..dst_len {
        assert_eq!(
            got[idx].to_bits(),
            exp_copy[idx].to_bits(),
            "{label} uninit {idx}"
        );
    }

    let mut out = vec![GUARD; dst_len];
    let mut dv = StridedViewMut::new(&mut out, &dims, &dst_strides, dst_offset).unwrap();
    map_into(&mut dv, &bv, |x: f64| -x, Exec::serial()).unwrap();
    for idx in 0..dst_len {
        assert_eq!(
            out[idx].to_bits(),
            exp_map[idx].to_bits(),
            "{label} map {idx}"
        );
    }

    let mut out = vec![GUARD; dst_len];
    let mut dv = StridedViewMut::new(&mut out, &dims, &dst_strides, dst_offset).unwrap();
    zip_map2_into(&mut dv, &av, &bv, |x, y| x - y, Exec::serial()).unwrap();
    for idx in 0..dst_len {
        if touched[idx] {
            assert_arith_f64(out[idx], exp_zip[idx], format_args!("{label} zip {idx}"));
        } else {
            assert_eq!(
                out[idx].to_bits(),
                GUARD.to_bits(),
                "{label} zip guard {idx}"
            );
        }
    }
}

#[test]
fn fallback_and_empty_layouts_preserve_guards_and_match_reference() {
    let a_data: Vec<f64> = (0..512).map(value).collect();
    let b_data: Vec<f64> = (0..512).map(|i| value(i * 7 + 3)).collect();

    // Non-square [3, 2, 16] with nonzero offsets and destination guards.
    check_fallback_layout_end_to_end(
        "non_square",
        [3, 2, 16],
        4 + 3 * 2 * 16 + 5,
        4,
        [1, 3, 6],
        &a_data,
        2,
        [1, 3, 6],
        &b_data,
        3,
        [2, 1, 6],
    );

    // Gapped batch (2 guard elements between dst blocks, 1 between src blocks).
    check_fallback_layout_end_to_end(
        "gapped_batch",
        [3, 3, 16],
        3 + 16 * 11 + 5,
        3,
        [1, 3, 11],
        &a_data,
        4,
        [1, 3, 10],
        &b_data,
        5,
        [3, 1, 10],
    );

    // Reversed batch on source, forward destination.
    check_fallback_layout_end_to_end(
        "reversed_src_batch",
        [3, 3, 16],
        4 + 16 * 9 + 6,
        4,
        [1, 3, 9],
        &a_data,
        2,
        [1, 3, 9],
        &b_data,
        5 + 15 * 9,
        [3, 1, -9],
    );

    // Reversed batch on destination, forward transposed source.
    check_fallback_layout_end_to_end(
        "reversed_dst_batch",
        [3, 3, 16],
        4 + 16 * 9 + 6,
        4 + 15 * 9,
        [1, 3, -9],
        &a_data,
        2,
        [1, 3, 9],
        &b_data,
        3,
        [3, 1, 9],
    );

    // Transposed destination.
    check_fallback_layout_end_to_end(
        "transposed_dst",
        [3, 3, 16],
        3 + 16 * 9 + 4,
        3,
        [3, 1, 9],
        &a_data,
        2,
        [1, 3, 9],
        &b_data,
        5,
        [1, 3, 9],
    );

    // Unsupported square block size (n = 5).
    check_fallback_layout_end_to_end(
        "unsupported_extent",
        [5, 5, 16],
        3 + 25 * 16 + 4,
        3,
        [1, 5, 25],
        &a_data,
        2,
        [1, 5, 25],
        &b_data,
        1,
        [5, 1, 25],
    );

    // Empty views with nonzero offsets into guard-filled buffers.
    check_fallback_layout_end_to_end(
        "empty_batch",
        [3, 3, 0],
        16,
        4,
        [1, 3, 9],
        &a_data,
        2,
        [1, 3, 9],
        &b_data,
        3,
        [3, 1, 9],
    );
    check_fallback_layout_end_to_end(
        "empty_square",
        [0, 0, 16],
        16,
        4,
        [1, 1, 1],
        &a_data,
        2,
        [1, 1, 1],
        &b_data,
        3,
        [1, 1, 1],
    );
    check_fallback_layout_end_to_end(
        "empty_axis1",
        [3, 0, 16],
        16,
        4,
        [1, 3, 9],
        &a_data,
        2,
        [1, 3, 9],
        &b_data,
        3,
        [3, 1, 9],
    );
}

trait BitPattern: Copy + Send + Sync + 'static + std::ops::Sub<Output = Self> {
    type Pattern: PartialEq + core::fmt::Debug;
    fn pattern(self) -> Self::Pattern;
}

impl BitPattern for f64 {
    type Pattern = u64;
    fn pattern(self) -> u64 {
        self.to_bits()
    }
}

impl BitPattern for Complex64 {
    type Pattern = (u64, u64);
    fn pattern(self) -> (u64, u64) {
        bits(self)
    }
}

/// Transposed zip/copy over `[n, n, batch]` must produce exactly the bits of
/// the same operation on contiguous operands with the same logical values.
fn assert_transposed_matches_contiguous<T: BitPattern>(
    n: usize,
    batch: usize,
    a: &[T],
    b_logical: &[T],
) {
    let s = Shape::new(n, batch);
    let len = s.len();
    let mut b_transposed = vec![b_logical[0]; len];
    for p in 0..len {
        b_transposed[s.swap(p)] = b_logical[p];
    }
    let av = StridedView::<T>::new(a, &s.dims, &s.straight, 0).unwrap();
    let run = |b_buf: &[T], b_strides: &[isize; 3]| {
        let bv = StridedView::<T>::new(b_buf, &s.dims, b_strides, 0).unwrap();

        let mut zipped = vec![a[0]; len];
        let mut dv = StridedViewMut::new(&mut zipped, &s.dims, &s.straight, 0).unwrap();
        zip_map2_into(&mut dv, &av, &bv, |x, y| x - y, Exec::serial()).unwrap();
        let zipped: Vec<T::Pattern> = zipped.into_iter().map(BitPattern::pattern).collect();

        let mut copied = vec![a[0]; len];
        let mut dv = StridedViewMut::new(&mut copied, &s.dims, &s.straight, 0).unwrap();
        copy_into(&mut dv, &bv, Exec::serial()).unwrap();
        let copied: Vec<T::Pattern> = copied.into_iter().map(BitPattern::pattern).collect();

        let mut scratch = vec![MaybeUninit::<T>::uninit(); len];
        let mut dv = StridedViewMut::new(&mut scratch, &s.dims, &s.straight, 0).unwrap();
        copy_into_uninit(&mut dv, &bv, Exec::serial()).unwrap();
        // SAFETY: the successful copy initialized every element of `scratch`.
        let uninit: Vec<T::Pattern> = scratch
            .into_iter()
            .map(|x| unsafe { x.assume_init() }.pattern())
            .collect();

        (zipped, copied, uninit)
    };

    let transposed = run(&b_transposed, &s.swapped);
    let contiguous = run(b_logical, &s.straight);
    assert_eq!(transposed.0, contiguous.0, "zip n={n} batch={batch}");
    assert_eq!(transposed.1, contiguous.1, "copy n={n} batch={batch}");
    assert_eq!(transposed.2, contiguous.2, "uninit n={n} batch={batch}");
}

#[test]
fn transposed_results_match_contiguous_bitwise_for_f64_and_c64() {
    for n in [3usize, 4] {
        for batch in [MIN_BATCH, 37] {
            let len = n * n * batch;
            let a: Vec<f64> = (0..len).map(|i| (i % 29) as f64 - 14.25).collect();
            let b: Vec<f64> = (0..len).map(|i| ((i * 7 + 3) % 31) as f64 - 15.5).collect();
            assert_transposed_matches_contiguous(n, batch, &a, &b);

            let ac: Vec<Complex64> = (0..len)
                .map(|i| {
                    Complex64::new(
                        ((i * 13 + 1) % 31) as f64 - 15.25,
                        ((i * 5 + 7) % 17) as f64 - 8.5,
                    )
                })
                .collect();
            let bc: Vec<Complex64> = (0..len)
                .map(|i| {
                    Complex64::new(
                        ((i * 11 + 3) % 23) as f64 - 11.0,
                        ((i * 7 + 5) % 19) as f64 - 9.25,
                    )
                })
                .collect();
            assert_transposed_matches_contiguous(n, batch, &ac, &bc);
        }
    }
}

#[test]
fn a_split_batch_matches_the_serial_result() {
    let team = threadteam::Pool::builder()
        .threads(4)
        .dispatch_costs(crate::threading::test_dispatch_costs())
        .acquire_timeout(core::time::Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(4)
        .expect("an idle unit-test pool");
    let s = Shape::new(3, 1 << 15);
    let a: Vec<f64> = (0..s.len()).map(value).collect();
    let av = StridedView::<f64>::new(&a, &s.dims, &s.straight, 0).unwrap();
    let at = StridedView::<f64>::new(&a, &s.dims, &s.swapped, 0).unwrap();
    let mut zipped = vec![7.0; s.len()];
    let mut dv = StridedViewMut::new(&mut zipped, &s.dims, &s.straight, 0).unwrap();
    zip_map2_into(&mut dv, &av, &at, |x, y| x - y, team.exec(4)).unwrap();
    let mut copied = vec![7.0; s.len()];
    let mut dv = StridedViewMut::new(&mut copied, &s.dims, &s.straight, 0).unwrap();
    copy_into(&mut dv, &at, team.exec(4)).unwrap();
    for p in 0..s.len() {
        assert_arith_f64(zipped[p], a[p] - a[s.swap(p)], p);
        assert_eq!(copied[p].to_bits(), a[s.swap(p)].to_bits(), "{p}");
    }
}
