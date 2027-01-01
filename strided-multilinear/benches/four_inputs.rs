//! One operation at every arity around the lane kernel's limit, and the two
//! four-input expressions behind tensor4all/strided-rs#666.
//!
//! `harness = false`: one run prints a table, it gates nothing. The file uses the
//! public API only, so it also builds on a commit before the limit moved: run both
//! builds and compare them row by row. `bits` is a hash of the output, which must
//! not differ between two builds on one host.
//!
//! - `arity-N/<layout>/<dtype>`: one dense row of `PATHS` paths over `N` inputs.
//!   Arities one to three are the regression guard, five is the scalar fallback.
//!   `unit-lane` has one lane; `packed` has lane stride 2; `splat` broadcasts every
//!   input but the first.
//! - `packed-sparse`: one path over 64-segment packed inputs. Three inputs copy
//!   the one segment each operand names; four and five take the scalar loop.
//! - `gate-PxSxU`: one to three packed inputs, `P` paths over `S` segments of `U`
//!   lanes at stride 2 (`-wide`: 16), around the packing decision of
//!   tensor4all/strided-rs#672.
//! - `cubic`: channel-weighted cubic, `coeff[p,c] * x[a,c] * x[b,c] * x[d,c]`.
//! - `distance/direct`: a scalar derivative per edge from four inputs, against
//!   `distance/composed`, the three-input gradient materialised and then dotted.
//!
//! Everything is serial, and setup is outside the timed window. Every buffer
//! starts at a page and every small block at a cache line: a build that allocates a
//! little more or less while it compiles a plan would otherwise move the operands
//! across cache lines or onto each other's page offsets, which alone is worth up to
//! 1.4x with 64-byte vectors.
//!
//! ```text
//! cargo bench --profile release -p strided-multilinear --bench four_inputs
//! ```

use std::alloc::{GlobalAlloc, Layout as Block, System};
use std::cell::RefCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use strided_basic::{conj_dot, Exec, RawStridedMut, RawStridedRef};
use strided_multilinear::IndexMode::{Batched, Gather, Shared};
use strided_multilinear::{IndexMode, Layout, Operation, Path, SegPolyElem, SegPolyPlan, Spec};

/// The system allocator with fixed block placement, whatever was allocated before.
struct Placed;

fn placed(block: Block) -> Block {
    let align = if block.size() < 4096 { 64 } else { 4096 };
    block.align_to(align).expect("a small alignment")
}

// SAFETY: the default `realloc` and `alloc_zeroed` go through these two methods, and
// both reach `System` with the same adjusted layout for the same requested one, which is at least
// as strict as the one the caller asked for.
unsafe impl GlobalAlloc for Placed {
    unsafe fn alloc(&self, block: Block) -> *mut u8 {
        unsafe { System.alloc(placed(block)) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, block: Block) {
        unsafe { System.dealloc(pointer, placed(block)) }
    }
}

#[global_allocator]
static ALLOCATOR: Placed = Placed;

/// Wall time one sample aims for.
const SAMPLE_TARGET: Duration = Duration::from_millis(10);
/// Samples per row; the median and the quartiles are reported.
const SAMPLES: usize = 15;
const PATHS: usize = 32;
const SEGMENTS: usize = 16;
const BATCH: usize = 64;

fn payload<T: SegPolyElem>(len: usize, seed: u64) -> Vec<T> {
    (0..len as u64)
        .map(|index| {
            let key = (index + seed * 7919).wrapping_mul(2_654_435_761) % 65_537;
            T::from_coefficient(key as f64 / 65_536.0 - 0.5)
        })
        .collect()
}

fn hash<T: SegPolyElem + Into<f64>>(values: &[T]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ value.into().to_bits()).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Time `call` and print its row; `bits` hashes the result afterwards.
fn report(name: &str, mut call: impl FnMut(), bits: impl FnOnce() -> u64) {
    call(); // warm up: fault in the pages the samples reuse
    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            let mut calls = 0u32;
            while calls == 0 || start.elapsed() < SAMPLE_TARGET {
                call();
                calls += 1;
            }
            start.elapsed().as_secs_f64() * 1e6 / f64::from(calls)
        })
        .collect();
    times.sort_by(f64::total_cmp);
    let at = |quarter: usize| times[(SAMPLES - 1) * quarter / 4];
    println!(
        "{name:<34} {:>10.2} {:>10.2} {:>10.2}  {:016x}",
        at(2),
        at(1),
        at(3),
        bits()
    );
}

/// One overwriting serial call.
fn run<T: SegPolyElem>(
    plan: &SegPolyPlan<T>,
    (out, dims, strides): (&mut [T], &[usize; 3], &[isize; 3]),
    inputs: &[RawStridedRef<'_, T>],
    indexes: &[&[IndexMode<'_>]],
    scratch: &mut [T],
) {
    let mut view = [RawStridedMut::new(out, dims, strides, 0).expect("output")];
    let exec = black_box(Exec::serial());
    plan.execute_into(&mut view, inputs, indexes, &[], scratch, exec)
        .expect("executes");
}

fn compile<T: SegPolyElem>(
    buffers: &[u32],
    paths: &[Path<'_>],
    indexes: &[&[IndexMode<'_>]],
    layouts: &[Layout<'_>],
) -> SegPolyPlan<T> {
    let (output, inputs) = layouts.split_last().expect("an output layout");
    SegPolyPlan::compile(
        &Spec {
            num_batch_axes: 1,
            operations: &[Operation {
                buffers,
                path_start: 0,
                num_paths: paths.len() as u32,
            }],
            paths,
            indexes,
        },
        inputs,
        std::slice::from_ref(output),
    )
    .expect("compiles")
}

/// One input buffer of an operation row.
#[derive(Clone, Copy)]
struct Input {
    segments: usize,
    lanes: usize,
    step: usize,
}

/// One batched operation row over `inputs`, one distinct buffer each.
fn operation_row<T: SegPolyElem + Into<f64>>(name: &str, inputs: &[Input], u: usize, paths: usize) {
    let arity = inputs.len();
    let (mut dims, mut strides) = (Vec::new(), Vec::new());
    for input in inputs {
        let segment = input.lanes * input.step;
        dims.push([BATCH, input.segments, input.lanes]);
        strides.push([
            (input.segments * segment) as isize,
            segment as isize,
            input.step as isize,
        ]);
    }
    let data: Vec<Vec<T>> = (0..arity)
        .map(|t| payload(BATCH * strides[t][0] as usize, t as u64))
        .collect();
    dims.push([BATCH, 4, u]);
    strides.push([4 * u as isize, u as isize, 1]);
    let ids: Vec<Vec<u32>> = (0..paths)
        .map(|path| {
            let input = |t: usize| ((path * (2 * t + 1) + t) % inputs[t].segments) as u32;
            (0..arity).map(input).chain([path as u32 % 4]).collect()
        })
        .collect();
    let paths: Vec<Path<'_>> = ids
        .iter()
        .enumerate()
        .map(|(path, segments)| Path {
            segments,
            coefficient: 0.1 + path as f64 / 7.0,
        })
        .collect();
    let buffers: Vec<u32> = (0..=arity as u32).collect();
    let indexes: Vec<&[IndexMode<'_>]> = vec![&[Batched]; arity + 1];
    let layouts: Vec<Layout<'_>> = dims
        .iter()
        .zip(&strides)
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();
    let plan = compile::<T>(&buffers, &paths, &indexes, &layouts);
    let views: Vec<RawStridedRef<'_, T>> = data
        .iter()
        .enumerate()
        .map(|(t, data)| RawStridedRef::new(data, &dims[t], &strides[t], 0).expect("input"))
        .collect();
    let mut scratch = vec![T::zero(); plan.scratch_len(1, BATCH)];
    let out = RefCell::new(vec![T::zero(); BATCH * 4 * u]);
    report(
        name,
        || {
            let out = &mut out.borrow_mut()[..];
            let output = (out, &dims[arity], &strides[arity]);
            run(&plan, output, &views, &indexes, &mut scratch);
        },
        || hash(&out.borrow()),
    );
}

/// The layouts of tensor4all/strided-rs#672: paths, segments, lanes, lane stride.
const GATE: [(usize, usize, usize, usize); 22] = [
    (1, 1, 128, 2),
    (1, 2, 128, 2),
    (1, 2, 128, 16),
    (4, 16, 8, 2),
    (1, 4, 128, 2),
    (1, 16, 128, 2),
    (1, 64, 128, 2),
    (1, 256, 128, 2),
    (1, 64, 8, 2),
    (1, 256, 8, 2),
    (4, 16, 128, 2),
    (4, 4, 128, 2),
    (32, 32, 128, 2),
    (32, 64, 128, 2),
    (64, 64, 128, 2),
    (32, 64, 8, 2),
    (32, 32, 8, 2),
    (32, 32, 32, 2),
    (64, 64, 4, 2),
    (32, 64, 4, 2),
    (1, 64, 128, 16),
    (32, 64, 128, 16),
];

fn gate_rows<T: SegPolyElem + Into<f64>>(dtype: &str) {
    for (paths, segments, lanes, step) in GATE {
        let input = Input {
            segments,
            lanes,
            step,
        };
        let wide = if step == 2 { "" } else { "-wide" };
        for arity in 1..=3 {
            let name = format!("arity-{arity}/gate-{paths}x{segments}x{lanes}{wide}/{dtype}");
            operation_row::<T>(&name, &vec![input; arity], lanes, paths);
        }
    }
}

fn arity_rows<T: SegPolyElem + Into<f64>>(dtype: &str) {
    let input = |segments, lanes, step| Input {
        segments,
        lanes,
        step,
    };
    for arity in 1..=5 {
        for (layout, u, step) in [
            ("dense-128", 128, 1),
            ("dense-8", 8, 1),
            ("unit-lane", 1, 1),
            ("packed-128", 128, 2),
        ] {
            let inputs = vec![input(SEGMENTS, u, step); arity];
            operation_row::<T>(
                &format!("arity-{arity}/{layout}/{dtype}"),
                &inputs,
                u,
                PATHS,
            );
        }
        let mut inputs = vec![input(SEGMENTS, 1, 1); arity];
        inputs[0] = input(SEGMENTS, 128, 1);
        let name = format!("arity-{arity}/splat-128/{dtype}");
        operation_row::<T>(&name, &inputs, 128, PATHS);
    }
    for arity in 3..=5 {
        let name = format!("arity-{arity}/packed-sparse/{dtype}");
        operation_row::<T>(&name, &vec![input(64, 128, 2); arity], 128, 1);
    }
}

const NODES: usize = 128;
const DEGREE: usize = 46;
const EDGES: usize = NODES * DEGREE;
const CHANNELS: usize = 128;

/// `out[n,o,c] += coeff[p,c] * x[n,a,c] * x[n,b,c] * x[n,d,c]` over 367 terms.
fn cubic() {
    let terms = 367usize;
    let ids: Vec<[u32; 5]> = (0..16u32)
        .flat_map(|a| (a..16).flat_map(move |b| (b..16).map(move |d| (a, b, d))))
        .take(terms)
        .enumerate()
        .map(|(p, (a, b, d))| [p as u32, a, b, d, p as u32 % 4])
        .collect();
    let paths: Vec<Path<'_>> = ids
        .iter()
        .map(|segments| Path {
            segments,
            coefficient: 1.0,
        })
        .collect();
    let dims = [
        [1, terms, CHANNELS],
        [NODES, 16, CHANNELS],
        [NODES, 4, CHANNELS],
    ];
    let strides = dims.map(|d| [(d[1] * d[2]) as isize, d[2] as isize, 1]);
    let layouts: [Layout<'_>; 3] = std::array::from_fn(|i| Layout {
        dims: &dims[i],
        strides: &strides[i],
    });
    let indexes: [&[IndexMode<'_>]; 3] = [&[Shared], &[Batched], &[Batched]];
    let plan = compile::<f32>(&[0, 1, 1, 1, 2], &paths, &indexes, &layouts);
    let coefficients = payload::<f32>(terms * CHANNELS, 1);
    let x = payload::<f32>(NODES * 16 * CHANNELS, 2);
    let views = [
        RawStridedRef::new(&coefficients, &dims[0], &strides[0], 0).expect("coefficients"),
        RawStridedRef::new(&x, &dims[1], &strides[1], 0).expect("x"),
    ];
    let mut scratch = vec![0.0f32; plan.scratch_len(1, NODES)];
    let out = RefCell::new(vec![0.0f32; NODES * 4 * CHANNELS]);
    report(
        "cubic/f32",
        || {
            let output = (&mut out.borrow_mut()[..], &dims[2], &strides[2]);
            run(&plan, output, &views, &indexes, &mut scratch);
        },
        || hash(&out.borrow()),
    );
}

/// `dr[e] += a * x[src[e],i,c] * y[e,j] * m[dst[e],o,c] * w'[e,k,c]`, summed over
/// 86 paths and the channels: directly, and through the materialised `bar_w`.
fn distance() {
    let ids: Vec<[u32; 5]> = (0..86u32)
        .map(|t| [t % 4, (3 * t + 1) % 16, (7 * t) % 40, (t / 4) % 10, 0])
        .collect();
    let table = |operands: usize| -> Vec<Path<'_>> {
        ids.iter()
            .enumerate()
            .map(|(path, ids)| Path {
                segments: &ids[..operands],
                coefficient: (path % 7) as f64 / 16.0 - 0.1,
            })
            .collect()
    };
    let to: Vec<i32> = (0..EDGES).map(|e| (e / DEGREE) as i32).collect();
    let from: Vec<i32> = (0..EDGES)
        .map(|e| ((e / DEGREE + 1 + e % DEGREE) % NODES) as i32)
        .collect();
    let indexes: [&[IndexMode<'_>]; 5] = [
        &[Gather(&from)],
        &[Batched],
        &[Gather(&to)],
        &[Batched],
        &[Batched],
    ];
    let dims = [
        [NODES, 4, CHANNELS],
        [EDGES, 16, 1],
        [NODES, 40, CHANNELS],
        [EDGES, 10, CHANNELS],
        [EDGES, 1, 1],
    ];
    let strides = dims.map(|d| [(d[1] * d[2]) as isize, d[2] as isize, 1]);
    let layouts: [Layout<'_>; 5] = std::array::from_fn(|i| Layout {
        dims: &dims[i],
        strides: &strides[i],
    });
    let gradient = compile::<f32>(&[0, 1, 2, 3], &table(4), &indexes[..4], &layouts[..4]);
    let direct = compile::<f32>(&[0, 1, 2, 3, 4], &table(5), &indexes, &layouts);
    let data: [Vec<f32>; 4] =
        std::array::from_fn(|i| payload(dims[i].iter().product(), 3 + i as u64));
    let views: [RawStridedRef<'_, f32>; 4] = std::array::from_fn(|i| {
        RawStridedRef::new(&data[i], &dims[i], &strides[i], 0).expect("input")
    });
    let out = RefCell::new(vec![0.0f32; EDGES]);

    let mut scratch = vec![0.0f32; direct.scratch_len(1, EDGES)];
    report(
        "distance/direct/f32",
        || {
            let output = (&mut out.borrow_mut()[..], &dims[4], &strides[4]);
            run(&direct, output, &views, &indexes, &mut scratch);
        },
        || hash(&out.borrow()),
    );
    let direct_bytes = std::mem::size_of_val(&scratch[..]);
    let direct_values = out.borrow().clone();

    let row = 10 * CHANNELS;
    let mut bar_w = vec![0.0f32; EDGES * row];
    let mut scratch = vec![0.0f32; gradient.scratch_len(1, EDGES)];
    let composed_bytes = std::mem::size_of_val(&bar_w[..]) + std::mem::size_of_val(&scratch[..]);
    report(
        "distance/composed/f32",
        || {
            let output = (&mut bar_w[..], &dims[3], &strides[3]);
            run(&gradient, output, &views[..3], &indexes[..4], &mut scratch);
            let mut out = out.borrow_mut();
            let rows = bar_w.chunks_exact(row).zip(data[3].chunks_exact(row));
            for (slot, (bar, slope)) in out.iter_mut().zip(rows) {
                *slot = conj_dot(bar, slope).expect("equal lengths");
            }
        },
        || hash(&out.borrow()),
    );
    // The two group the sum differently, so they agree to rounding only.
    let worst = direct_values
        .iter()
        .zip(out.borrow().iter())
        .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
    assert!(worst < 1e-4, "direct and composed differ by {worst:e}");
    println!(
        "distance temporaries: {direct_bytes} B direct, {composed_bytes} B composed; \
         max |direct - composed| {worst:.2e}"
    );
}

fn main() {
    println!(
        "{:<34} {:>10} {:>10} {:>10}  bits",
        "row", "median us", "q1", "q3"
    );
    arity_rows::<f32>("f32");
    arity_rows::<f64>("f64");
    gate_rows::<f32>("f32");
    gate_rows::<f64>("f64");
    cubic();
    distance();
}
