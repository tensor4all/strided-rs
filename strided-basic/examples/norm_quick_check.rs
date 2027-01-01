//! Quick local timing check for the f64/c64 `norm` reductions.
//!
//! Covers the two paths that previously accumulated every element into the
//! three Blue buckets (`full_reduce` and `outputs`) plus the two tiny
//! column-major cells:
//!
//! ```text
//! cargo run --release -p strided-basic --example norm_quick_check
//! ```
//!
//! The timings are local proportions only (default settings, single thread,
//! not a publishable measurement).

use std::hint::black_box;
use std::time::Instant;

use num_complex::Complex64;
use strided_basic::{norm, Exec, StridedView};

fn fill_f64(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| ((i.wrapping_mul(2_654_435_761) % 2000) as f64) / 1000.0 - 1.0)
        .collect()
}

fn median_ns(mut sample: impl FnMut() -> f64) -> f64 {
    let mut samples: Vec<f64> = (0..11).map(|_| sample()).collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn measure(mut call: impl FnMut()) -> f64 {
    for _ in 0..3 {
        call();
    }
    let start = Instant::now();
    call();
    let single = start.elapsed().as_nanos().max(1) as f64;
    let reps = ((20_000_000.0 / single).ceil() as usize).clamp(1, 10_000);
    median_ns(|| {
        let start = Instant::now();
        for _ in 0..reps {
            call();
        }
        start.elapsed().as_nanos() as f64 / reps as f64
    })
}

fn main() {
    let n = 4_194_304usize;
    let f64_data = fill_f64(n);
    let c64_data: Vec<Complex64> = f64_data
        .iter()
        .map(|&x| Complex64::new(x, -0.5 * x))
        .collect();

    let full_f64 = StridedView::<f64>::new(&f64_data, &[n], &[1], 0).unwrap();
    let full_c64 = StridedView::<Complex64>::new(&c64_data, &[n], &[1], 0).unwrap();
    let matrix_f64 = fill_f64(300 * 300);
    let m300 = StridedView::<f64>::new(&matrix_f64, &[300, 300], &[1, 300], 0).unwrap();
    let data_16x9 = fill_f64(16 * 9);
    let m16x9 = StridedView::<f64>::new(&data_16x9, &[16, 9], &[1, 16], 0).unwrap();
    let data_16x12 = fill_f64(16 * 12);
    let m16x12 = StridedView::<f64>::new(&data_16x12, &[16, 12], &[1, 16], 0).unwrap();

    let rows = [
        (
            "norm f64 4194304 full reduction",
            measure(|| {
                black_box(norm(&full_f64, &[0], Exec::serial()).unwrap());
            }),
        ),
        (
            "norm c64 4194304 full reduction",
            measure(|| {
                black_box(norm(&full_c64, &[0], Exec::serial()).unwrap());
            }),
        ),
        (
            "norm f64 300x300 axis0 column-major (outputs)",
            measure(|| {
                black_box(norm(&m300, &[0], Exec::serial()).unwrap());
            }),
        ),
        (
            "norm f64 16x9 axis0 column-major (outputs)",
            measure(|| {
                black_box(norm(&m16x9, &[0], Exec::serial()).unwrap());
            }),
        ),
        (
            "norm f64 16x12 axis0 column-major (short_block)",
            measure(|| {
                black_box(norm(&m16x12, &[0], Exec::serial()).unwrap());
            }),
        ),
    ];
    for (label, ns) in rows {
        println!("{label:48} {:9.3} us", ns / 1e3);
    }
}
