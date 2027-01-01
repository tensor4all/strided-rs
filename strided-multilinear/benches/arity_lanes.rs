//! Focused lane-path regression benchmark across operation arities
//! (tensor4all/strided-rs#666).
//!
//! Each row runs one batched operation with `arity` occurrences of the same
//! input, either lane-contiguous (`stride=1`) or packed (`stride=2`), so the
//! dispatched rows for arities 1-4 and the scalar fallback for arity 5 share one
//! shape and one coefficient pattern. The harness is `harness = false`: it prints
//! a table and gates nothing.
//!
//! ```text
//! cargo bench --profile release -p strided-multilinear --bench arity_lanes
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use strided_basic::{Exec, RawStridedMut, RawStridedRef};
use strided_multilinear::{IndexMode, Layout, Operation, Path, SegPolyPlan, Spec};

const BATCH: usize = 256;
const SEGMENTS: usize = 8;
const U: usize = 32;
const SAMPLE_TARGET: Duration = Duration::from_millis(20);
const SAMPLES: usize = 15;

fn payload(len: usize) -> Vec<f64> {
    (0..len)
        .map(|index| {
            let mantissa = ((index as u64).wrapping_mul(2_654_435_761) % 10_007) as f64 / 10_007.0;
            mantissa - 0.5
        })
        .collect()
}

fn measure(mut call: impl FnMut()) -> f64 {
    call();
    let mut times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut calls = 0u32;
        while start.elapsed() < SAMPLE_TARGET || calls == 0 {
            call();
            calls += 1;
        }
        times.push(start.elapsed().as_secs_f64() * 1e9 / f64::from(calls));
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn row(arity: usize, lane_stride: isize) {
    let span = (U - 1) * lane_stride.unsigned_abs() + 1;
    let x: Vec<f64> = payload(BATCH * SEGMENTS * span);
    let mut out = vec![0.0f64; BATCH * SEGMENTS * U];
    let x_dims = [BATCH, SEGMENTS, U];
    let x_strides = [(SEGMENTS * span) as isize, span as isize, lane_stride];
    let out_dims = [BATCH, SEGMENTS, U];
    let out_strides = [(SEGMENTS * U) as isize, U as isize, 1];

    let mut buffers: Vec<u32> = vec![0; arity];
    buffers.push(1);
    let path_segments: Vec<Vec<u32>> = (0..SEGMENTS)
        .map(|segment| vec![segment as u32; arity + 1])
        .collect();
    let paths: Vec<Path<'_>> = path_segments
        .iter()
        .enumerate()
        .map(|(segment, segments)| Path {
            segments,
            coefficient: 1.0 + segment as f64 * 0.125,
        })
        .collect();
    let operations = [Operation {
        buffers: &buffers,
        path_start: 0,
        num_paths: SEGMENTS as u32,
    }];
    let indexes = [&[IndexMode::Batched][..], &[IndexMode::Batched][..]];
    let descriptor = Spec {
        num_batch_axes: 1,
        operations: &operations,
        paths: &paths,
        indexes: &indexes,
    };
    let plan = SegPolyPlan::<f64>::compile(
        &descriptor,
        &[Layout {
            dims: &x_dims,
            strides: &x_strides,
        }],
        &[Layout {
            dims: &out_dims,
            strides: &out_strides,
        }],
    )
    .expect("the arity benchmark plan compiles");
    let mut scratch = vec![0.0f64; plan.scratch_len(1, BATCH)];
    let input = RawStridedRef::new(&x, &x_dims, &x_strides, 0).expect("x view");
    let nanos = measure(|| {
        let mut output = RawStridedMut::new(&mut out, &out_dims, &out_strides, 0).expect("out");
        plan.execute_into(
            std::slice::from_mut(&mut output),
            &[input],
            descriptor.indexes,
            &[],
            &mut scratch,
            Exec::serial(),
        )
        .expect("executes");
    });
    let macs = plan.macs(BATCH) as f64;
    println!(
        "arity={arity} stride={lane_stride:<2} {:>10.0} ns/call {:>8.2} GFLOP/s",
        nanos,
        macs / nanos
    );
    black_box(&out);
    black_box(&scratch);
}

fn main() {
    println!("shape: batch={BATCH} segments={SEGMENTS} u={U}, serial Exec, one call per sample");
    for lane_stride in [1isize, 2] {
        for arity in 1..=5 {
            row(arity, lane_stride);
        }
    }
    println!(
        "GFLOP/s counts one multiply-add per path lane; it is a lower bound on the arithmetic."
    );
}
