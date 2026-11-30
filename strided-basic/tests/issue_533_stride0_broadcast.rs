//! A stride-0 (broadcast) operand is loaded once by the one- and three-operand inner loops
//! (tensor4all/strided-rs#533). The element function still runs once per element.

use std::sync::atomic::{AtomicUsize, Ordering};

use num_complex::Complex64;
use strided_basic::{map_into, zip_map3_into, Exec, StridedView, StridedViewMut};

/// Lengths below and above the SIMD-dispatch threshold, plus an odd tail.
const LENS: [usize; 4] = [1, 7, 37, 1031];

#[test]
fn map_into_stride0_source_calls_f_once_per_element() {
    for &n in &LENS {
        let src = [3.5f64];
        let mut out = vec![0.0f64; n];
        let counter = AtomicUsize::new(0);
        {
            let a: StridedView<_> = StridedView::new(&src, &[n], &[0], 0).unwrap();
            let mut d = StridedViewMut::new(&mut out, &[n], &[1], 0).unwrap();
            map_into(
                &mut d,
                &a,
                |x| x + counter.fetch_add(1, Ordering::Relaxed) as f64,
                Exec::serial(),
            )
            .unwrap();
        }
        assert_eq!(counter.load(Ordering::Relaxed), n);
        let mut seen: Vec<f64> = out.iter().map(|v| v - 3.5).collect();
        seen.sort_by(f64::total_cmp);
        let expect: Vec<f64> = (0..n).map(|i| i as f64).collect();
        assert_eq!(seen, expect, "n = {n}");
    }
}

macro_rules! map_case {
    ($name:ident, $T:ty, $mk:expr) => {
        #[test]
        fn $name() {
            let mk: fn(usize) -> $T = $mk;
            for &n in &LENS {
                let src = [mk(5)];
                let mut out = vec![mk(0); n];
                let a: StridedView<_> = StridedView::new(&src, &[n], &[0], 0).unwrap();
                let mut d = StridedViewMut::new(&mut out, &[n], &[1], 0).unwrap();
                map_into(&mut d, &a, |x| x * x + x, Exec::serial()).unwrap();
                let want = src[0] * src[0] + src[0];
                assert!(out.iter().all(|&v| v == want), "n = {n}");
            }
        }
    };
}
map_case!(map_into_stride0_f32, f32, |i| i as f32 + 0.25);
map_case!(map_into_stride0_f64, f64, |i| i as f64 + 0.25);
map_case!(map_into_stride0_c64, Complex64, |i| Complex64::new(
    i as f64 + 0.25,
    1.5 - i as f64
));

macro_rules! zip3_case {
    ($name:ident, $T:ty, $mk:expr) => {
        #[test]
        fn $name() {
            let mk: fn(usize) -> $T = $mk;
            for &n in &LENS {
                let full: Vec<Vec<$T>> = (0..3)
                    .map(|k| (0..n).map(|i| mk(i * 3 + k + 1)).collect())
                    .collect();
                let one: Vec<[$T; 1]> = (0..3).map(|k| [mk(40 + k)]).collect();
                // Bit k of `mask` set: operand k is stride-0.
                for mask in 0..8usize {
                    let operand = |k: usize| -> (&[$T], isize) {
                        if mask >> k & 1 == 1 {
                            (&one[k][..], 0)
                        } else {
                            (&full[k][..], 1)
                        }
                    };
                    let (da, sa) = operand(0);
                    let (db, sb) = operand(1);
                    let (dc, sc) = operand(2);
                    let at = |data: &[$T], s: isize, i: usize| data[if s == 0 { 0 } else { i }];
                    let want: Vec<$T> = (0..n)
                        .map(|i| at(da, sa, i) * at(db, sb, i) + at(dc, sc, i))
                        .collect();
                    let mut out = vec![mk(0); n];
                    {
                        let a: StridedView<_> = StridedView::new(da, &[n], &[sa], 0).unwrap();
                        let b: StridedView<_> = StridedView::new(db, &[n], &[sb], 0).unwrap();
                        let c: StridedView<_> = StridedView::new(dc, &[n], &[sc], 0).unwrap();
                        let mut d = StridedViewMut::new(&mut out, &[n], &[1], 0).unwrap();
                        zip_map3_into(&mut d, &a, &b, &c, |x, y, z| x * y + z, Exec::serial())
                            .unwrap();
                    }
                    assert_eq!(out, want, "n = {n}, stride-0 mask = {mask:03b}");
                }
            }
        }
    };
}
zip3_case!(zip_map3_into_stride0_f32, f32, |i| i as f32 * 0.5 + 0.25);
zip3_case!(zip_map3_into_stride0_f64, f64, |i| i as f64 * 0.5 + 0.25);
zip3_case!(zip_map3_into_stride0_c64, Complex64, |i| Complex64::new(
    i as f64 * 0.5,
    1.0 - i as f64
));

#[test]
fn zip_map3_into_stride0_call_count() {
    let n = 100;
    let full: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let one = [2.0f32];
    let mut out = vec![0.0f32; n];
    let counter = AtomicUsize::new(0);
    {
        let a: StridedView<_> = StridedView::new(&full, &[n], &[1], 0).unwrap();
        let b: StridedView<_> = StridedView::new(&one, &[n], &[0], 0).unwrap();
        let c: StridedView<_> = StridedView::new(&one, &[n], &[0], 0).unwrap();
        let mut d = StridedViewMut::new(&mut out, &[n], &[1], 0).unwrap();
        zip_map3_into(
            &mut d,
            &a,
            &b,
            &c,
            |x, y, z| {
                counter.fetch_add(1, Ordering::Relaxed);
                x + y + z
            },
            Exec::serial(),
        )
        .unwrap();
    }
    assert_eq!(counter.load(Ordering::Relaxed), n);
    assert_eq!(out, (0..n).map(|i| i as f32 + 4.0).collect::<Vec<_>>());
}

/// The element op on a broadcast operand is applied to the single loaded value.
#[test]
fn stride0_conj_operand_is_applied() {
    let n = 1031;
    let one = [Complex64::new(1.5, -2.0)];
    let full: Vec<Complex64> = (0..n).map(|i| Complex64::new(i as f64, 0.5)).collect();
    let mut out = vec![Complex64::new(0.0, 0.0); n];
    {
        let s: StridedView<Complex64> = StridedView::new(&one, &[n], &[0], 0).unwrap();
        let sc = s.conj();
        let mut d = StridedViewMut::new(&mut out, &[n], &[1], 0).unwrap();
        map_into(&mut d, &sc, |x| x, Exec::serial()).unwrap();
    }
    assert!(out.iter().all(|&v| v == one[0].conj()));
    {
        let a: StridedView<Complex64> = StridedView::new(&full, &[n], &[1], 0).unwrap();
        let b: StridedView<Complex64> = StridedView::new(&one, &[n], &[0], 0).unwrap();
        let bc = b.conj();
        let mut d = StridedViewMut::new(&mut out, &[n], &[1], 0).unwrap();
        zip_map3_into(&mut d, &a, &bc, &bc, |x, y, z| x * y + z, Exec::serial()).unwrap();
    }
    let w = one[0].conj();
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, full[i] * w + w);
    }
}
