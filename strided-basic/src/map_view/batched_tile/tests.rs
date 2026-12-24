use super::{BatchedTile, MIN_BATCH};
use crate::{copy_into, copy_into_uninit, map_into, zip_map2_into, Exec};
use crate::{StridedView, StridedViewMut};
use core::mem::MaybeUninit;
use num_complex::Complex64;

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
fn transposed_zip_is_bitwise_the_index_computed_result() {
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
                assert_eq!(got.to_bits(), (x - y).to_bits(), "{:?} {p}", s.dims);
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
            assert_eq!(bits(*got), bits(expected), "{:?} {p}", s.dims);
        }
    }
}

#[test]
fn only_dense_batches_with_a_transposed_source_match() {
    let dst = [1, 3, 9];
    let swapped = [3, 1, 9];
    let of = |dims: &[usize], d: &[isize], s: &[isize]| BatchedTile::of(dims, d, [s]).is_some();
    assert!(of(&[3, 3, 16], &dst, &swapped));
    // Contiguous operands, a short batch, another extent or rank.
    assert!(!of(&[3, 3, 16], &dst, &dst));
    assert!(!of(&[3, 3, 15], &dst, &swapped));
    assert!(!of(&[5, 5, 64], &[1, 5, 25], &[5, 1, 25]));
    assert!(!of(&[3, 2, 64], &[1, 3, 6], &[2, 1, 6]));
    assert!(!of(&[3, 3], &[1, 3], &[3, 1]));
    // A transposed destination, a gapped or reversed batch.
    assert!(!of(&[3, 3, 16], &swapped, &dst));
    assert!(!of(&[3, 3, 16], &[1, 3, 10], &swapped));
    assert!(!of(&[3, 3, 16], &dst, &[3, 1, -9]));
}

#[test]
fn a_split_batch_is_bitwise_the_serial_result() {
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
        assert_eq!(zipped[p].to_bits(), (a[p] - a[s.swap(p)]).to_bits(), "{p}");
        assert_eq!(copied[p].to_bits(), a[s.swap(p)].to_bits(), "{p}");
    }
}
