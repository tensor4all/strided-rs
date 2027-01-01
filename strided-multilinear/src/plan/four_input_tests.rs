//! Four-input operations against a fixed-order scalar oracle, on the default route
//! and on the opt-in one (tensor4all/strided-rs#666).
//!
//! These are unit tests because the opt-in is private: every case compiles once per
//! route through `compile_with`, whatever the build's own default is.
//!
//! The oracle below is a transcription of the documented summation order over
//! original-buffer coordinates; it shares no code with the plan. Every comparison
//! is on bits: the lane kernel, the packed tiles and the scalar fallback may not
//! change one.

#[allow(dead_code)] // each test binary uses a different part of the harness
#[path = "../../tests/support/mod.rs"]
mod support;

use strided_basic::{Exec, RawStridedMut, RawStridedRef};

use super::*;
use crate::spec::{Operation, Path};
use support::{Buffer, Case, Mode, Op, PathSpec};

trait Elem: SegPolyElem + Into<f64> {}
impl<T: SegPolyElem + Into<f64>> Elem for T {}

/// Deterministic values of mixed magnitude and sign, none of them zero, so a
/// regrouped sum, a fused multiply-add or a wrong operand moves the bits.
fn payload(len: usize, seed: u64) -> Vec<f64> {
    (0..len as u64)
        .map(|index| {
            let key = index.wrapping_mul(2_654_435_761).wrapping_add(seed * 7919);
            let mantissa = (key % 10_007) as f64 / 10_007.0 - 0.5001;
            mantissa * 2f64.powi((key % 13) as i32 - 6)
        })
        .collect()
}

/// A strided buffer over just enough storage, its offset placed for the signs of
/// its strides. `data` elements the layout does not name stay untouched padding.
fn buffer(dims: [usize; 3], strides: [isize; 3], mode: Mode, seed: u64) -> Buffer {
    let reach = |keep: fn(isize) -> bool| -> usize {
        dims.iter()
            .zip(strides)
            .filter(|&(_, stride)| keep(stride))
            .map(|(&dim, stride)| dim.saturating_sub(1) * stride.unsigned_abs())
            .sum()
    };
    let offset = reach(|stride| stride < 0);
    let len = offset + reach(|stride| stride > 0) + 1;
    Buffer::strided(dims, strides, offset as isize, mode, payload(len, seed))
}

/// How an operand carries its lanes.
#[derive(Clone, Copy, Debug)]
enum Lanes {
    /// Unit lane stride, with `pad` unused elements between segments.
    Slice { pad: usize },
    /// A lane stride the replay has to pack.
    Packed { step: isize },
    /// Lane extent 1.
    Unit,
    /// Lane extent `u`, lane stride 0.
    ZeroStride,
}

fn operand(rows: usize, segments: usize, u: usize, lanes: Lanes, mode: Mode, seed: u64) -> Buffer {
    let (extent, step, pad) = match lanes {
        Lanes::Slice { pad } => (u, 1, pad),
        Lanes::Packed { step } => (u, step, 1),
        Lanes::Unit => (1, 7, 1),
        Lanes::ZeroStride => (u, 0, 1),
    };
    let segment = extent.saturating_sub(1) * step.unsigned_abs() + 1 + pad;
    // A packed operand also walks its segments backwards.
    let sign = if step < 0 { -1 } else { 1 };
    buffer(
        [rows, segments, extent],
        [(segments * segment) as isize, sign * segment as isize, step],
        mode,
        seed,
    )
}

fn index_of(buffer: &Buffer, row: usize, segment: usize, lane: usize) -> usize {
    let lane = if buffer.dims[2] == 1 { 0 } else { lane };
    let at = buffer.offset
        + row as isize * buffer.strides[0]
        + segment as isize * buffer.strides[1]
        + lane as isize * buffer.strides[2];
    usize::try_from(at).expect("inside the storage")
}

fn convert<T: Elem>(data: &[f64]) -> Vec<T> {
    data.iter().map(|&v| T::from_coefficient(v)).collect()
}

/// The documented order, element by element: rows in run order, operations in
/// descriptor order, paths in descriptor order within their output segment,
/// `BLOCK_ROWS`-row partials left to right, then the lane reduction.
fn oracle<T: Elem>(case: &Case, outputs: &mut [Vec<T>], into: bool) {
    let inputs: Vec<Vec<T>> = case.inputs.iter().map(|b| convert(&b.data)).collect();
    let buffers = || case.inputs.iter().chain(case.outputs.iter());
    let u = buffers().map(|b| b.dims[2]).max().expect("a buffer");
    for (dense, (out, values)) in case.outputs.iter().zip(outputs).enumerate() {
        let out_id = (case.inputs.len() + dense) as u32;
        let units: Vec<Vec<usize>> = match &out.mode {
            Mode::Batched => (0..case.batch).map(|point| vec![point]).collect(),
            Mode::Shared => vec![(0..case.batch).collect()],
            Mode::Scatter(dest) => (0..out.dims[0])
                .map(|row| {
                    (0..case.batch)
                        .filter(|&p| dest[p] as usize == row)
                        .collect()
                })
                .collect(),
            mode => panic!("{mode:?} is not an output mode"),
        };
        for (dest_row, points) in units.iter().enumerate() {
            for segment in 0..out.dims[1] {
                let mut total = vec![T::zero(); u];
                if !into {
                    for lane in 0..out.dims[2] {
                        total[lane] = values[index_of(out, dest_row, segment, lane)];
                    }
                }
                for (block, rows) in points.chunks(BLOCK_ROWS).enumerate() {
                    let mut partial = if block == 0 {
                        total.clone()
                    } else {
                        vec![T::zero(); u]
                    };
                    for &point in rows {
                        for op in case
                            .ops
                            .iter()
                            .filter(|op| op.buffers.last() == Some(&out_id))
                        {
                            for path in &op.paths {
                                if path.segments[op.buffers.len() - 1] as usize != segment {
                                    continue;
                                }
                                for (lane, slot) in partial.iter_mut().enumerate() {
                                    let mut value = T::from_coefficient(path.coefficient);
                                    for (&id, &s) in op
                                        .buffers
                                        .iter()
                                        .zip(&path.segments)
                                        .take(op.buffers.len() - 1)
                                    {
                                        let input = &case.inputs[id as usize];
                                        let row = match &input.mode {
                                            Mode::Batched => point,
                                            Mode::Shared => 0,
                                            Mode::Gather(index) => index[point] as usize,
                                            Mode::Gather64(index) => index[point] as usize,
                                            Mode::Scatter(_) => unreachable!("an input"),
                                        };
                                        value = value
                                            * inputs[id as usize]
                                                [index_of(input, row, s as usize, lane)];
                                    }
                                    *slot = *slot + value;
                                }
                            }
                        }
                    }
                    if block == 0 {
                        total = partial;
                    } else {
                        for (slot, value) in total.iter_mut().zip(partial) {
                            *slot = *slot + value;
                        }
                    }
                }
                if out.dims[2] == u {
                    for (lane, &value) in total.iter().enumerate() {
                        values[index_of(out, dest_row, segment, lane)] = value;
                    }
                } else {
                    let sum = total[1..].iter().fold(total[0], |sum, &value| sum + value);
                    values[index_of(out, dest_row, segment, 0)] = sum;
                }
            }
        }
    }
}

/// Replay `case` on `outputs` with exactly `scratch`.
fn replay<T: Elem>(
    case: &Case,
    plan: &SegPolyPlan<T>,
    outputs: &mut [Vec<T>],
    scratch: &mut [T],
    exec: Exec<'_>,
    into: bool,
) -> Result<(), SegPolyError> {
    let inputs: Vec<Vec<T>> = case.inputs.iter().map(|b| convert(&b.data)).collect();
    let views: Vec<RawStridedRef<'_, T>> = inputs
        .iter()
        .zip(&case.inputs)
        .map(|(data, b)| RawStridedRef::new(data, &b.dims, &b.strides, b.offset).expect("input"))
        .collect();
    let mut out_views: Vec<RawStridedMut<'_, T>> = outputs
        .iter_mut()
        .zip(&case.outputs)
        .map(|(data, b)| RawStridedMut::new(data, &b.dims, &b.strides, b.offset).expect("output"))
        .collect();
    let slots = case.slots();
    let modes: Vec<[IndexMode<'_>; 1]> = case
        .inputs
        .iter()
        .chain(&case.outputs)
        .zip(slots)
        .map(|(buffer, slot)| [buffer.mode.of(slot)])
        .collect();
    let indexes: Vec<&[IndexMode<'_>]> = modes.iter().map(|mode| &mode[..]).collect();
    let topologies = case.topologies();
    if into {
        plan.execute_into(&mut out_views, &views, &indexes, &topologies, scratch, exec)
    } else {
        plan.execute_acc(&mut out_views, &views, &indexes, &topologies, scratch, exec)
    }
}

fn bits<T: Elem>(values: &[T]) -> Vec<u64> {
    values.iter().map(|&v| v.into().to_bits()).collect()
}

/// `case` with four-input operations kept on the scalar loop, or opted in to the
/// lane kernel.
fn compile_route<T: Elem>(case: &Case, four_input_lanes: bool) -> SegPolyPlan<T> {
    case.with_spec(|spec, inputs, outputs| {
        SegPolyPlan::compile_with(spec, inputs, outputs, BLOCK_ROWS, four_input_lanes)
    })
    .expect("the case compiles")
}

/// [`check_route`] on the default route and on the opt-in one.
fn check<T: Elem>(case: &Case, what: &str) {
    for four_input_lanes in [false, true] {
        check_route::<T>(case, four_input_lanes, what);
    }
}

/// Overwrite poisoned outputs and accumulate into nonzero ones, each with exactly
/// the scratch the plan asks for and a guard behind it, and compare the bits of
/// the whole output storage (padding included) with the oracle's.
fn check_route<T: Elem>(case: &Case, four_input_lanes: bool, what: &str) -> SegPolyPlan<T> {
    let plan = compile_route::<T>(case, four_input_lanes);
    let what = format!("{what}, four-input lanes {four_input_lanes}");
    let need = plan.scratch_len(1, case.batch);
    let guard = T::from_coefficient(-77.25);
    for into in [true, false] {
        let start: Vec<Vec<T>> = case
            .outputs
            .iter()
            .map(|b| {
                if into {
                    vec![T::from_coefficient(f64::NAN); b.data.len()]
                } else {
                    convert(&b.data)
                }
            })
            .collect();
        let mut want = start.clone();
        oracle(case, &mut want, into);
        let mut got = start;
        let mut scratch = vec![guard; need + 64];
        let exec = Exec::serial();
        replay(case, &plan, &mut got, &mut scratch[..need], exec, into).expect("executes");
        for (dense, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(bits(got), bits(want), "{what}, into {into}, output {dense}");
        }
        assert!(
            bits(&scratch[need..]) == bits(&[guard; 64]),
            "{what}: a write past the reserved scratch"
        );
    }
    plan
}

/// Seven paths over two output segments in interleaved order, so the plan's stable
/// sort reorders them, with coefficients that round in both types.
fn paths(inputs: usize, segments: usize, out_segments: usize) -> Vec<PathSpec> {
    (0..7usize)
        .map(|path| PathSpec {
            segments: (0..inputs)
                .map(|t| ((path * (t + 2) + t) % segments) as u32)
                .chain([(path * 3 % out_segments) as u32])
                .collect(),
            coefficient: 0.1 + path as f64 / 3.0 - if path % 2 == 0 { 1.7 } else { 0.0 },
        })
        .collect()
}

const MASK_BATCH: usize = 5;

/// One four-input operation whose operand `t` is a slice when bit `t` of `slices`
/// is set and a splat otherwise; `flavour` rotates the index modes and the layouts
/// behind each of the two.
fn mask_case(slices: u32, u: usize, flavour: usize, output: usize) -> Case {
    let segments = 3usize;
    let inputs = (0..4usize)
        .map(|t| {
            let lanes = match (slices & (1 << t) != 0, (flavour + t) % 4) {
                (true, 0) => Lanes::Slice { pad: 0 },
                (true, 1) => Lanes::Packed { step: 2 },
                (true, 2) => Lanes::Slice { pad: 3 },
                (true, _) => Lanes::Packed { step: -3 },
                (false, 0 | 1) => Lanes::Unit,
                (false, _) => Lanes::ZeroStride,
            };
            let gathered = 4usize;
            let (rows, mode) = match (flavour / 4 + t) % 4 {
                0 => {
                    let index = (0..MASK_BATCH).map(|p| ((p * 3 + 1) % gathered) as i32);
                    (gathered, Mode::Gather(index.collect()))
                }
                1 => (MASK_BATCH, Mode::Batched),
                2 => (1, Mode::Shared),
                _ => {
                    let index = (0..MASK_BATCH).map(|p| ((p * 5 + 2) % gathered) as i64);
                    (gathered, Mode::Gather64(index.collect()))
                }
            };
            operand(rows, segments, u, lanes, mode, 11 + t as u64)
        })
        .collect();
    // Row 1 of the scattered output is an empty run.
    let scatter = || (3, Mode::Scatter(vec![2, 0, 2, 2, 0]));
    let batched = || (MASK_BATCH, Mode::Batched);
    let (dense, strided) = (Lanes::Slice { pad: 0 }, Lanes::Packed { step: 2 });
    let ((rows, mode), lanes) = match output {
        0 => (batched(), dense),
        1 => (batched(), strided),
        2 => (batched(), Lanes::Unit),
        3 => (scatter(), dense),
        4 => (scatter(), strided),
        5 => (scatter(), Lanes::Unit),
        6 => ((1, Mode::Shared), dense),
        _ => ((1, Mode::Shared), Lanes::Unit),
    };
    Case {
        batch: MASK_BATCH,
        inputs,
        outputs: vec![operand(rows, 2, u, lanes, mode, 5)],
        ops: vec![Op {
            buffers: vec![0, 1, 2, 3, 4],
            paths: paths(4, segments, 2),
        }],
        expected: vec![],
    }
}

/// Lane extents around the vector width the dispatch selected and around the
/// eight-vector chunk of the widest one.
fn widths<T: Elem>() -> Vec<usize> {
    let lanes = lane_width::<T>();
    let mut widths = vec![1, lanes - 1, lanes, lanes + 1, 2 * lanes + 1, 127, 128, 129];
    widths.retain(|&u| u > 0);
    widths.sort_unstable();
    widths.dedup();
    widths
}

fn every_mask<T: Elem>() {
    for slices in 0..16u32 {
        for (position, u) in widths::<T>().into_iter().enumerate() {
            for output in 0..8 {
                // Sixteen flavours, walked so every mask meets each of them.
                let flavour = (position * 8 + output + slices as usize) % 16;
                let case = mask_case(slices, u, flavour, output);
                check::<T>(
                    &case,
                    &format!("mask {slices:#06b}, u {u}, flavour {flavour}, output {output}"),
                );
            }
        }
    }
}

#[test]
fn every_mask_width_and_output_mode_matches_the_oracle_f64() {
    every_mask::<f64>();
}

#[test]
fn every_mask_width_and_output_mode_matches_the_oracle_f32() {
    every_mask::<f32>();
}

fn long_runs<T: Elem>() {
    let lengths = [0, 1, BLOCK_ROWS - 1, BLOCK_ROWS, BLOCK_ROWS + 1];
    let batch: usize = lengths.iter().sum();
    // The runs arrive interleaved, so the run permutation is not the identity.
    let mut left = lengths;
    let mut dest = Vec::with_capacity(batch);
    while dest.len() < batch {
        for (run, count) in left.iter_mut().enumerate() {
            if *count > 0 {
                *count -= 1;
                dest.push(run as i32);
            }
        }
    }
    let u = lane_width::<T>() + 1;
    for x_lanes in [Lanes::Slice { pad: 0 }, Lanes::Packed { step: -2 }] {
        for (rows, mode) in [
            (lengths.len(), Mode::Scatter(dest.clone())),
            (1, Mode::Shared),
        ] {
            for out_lanes in [Lanes::Slice { pad: 0 }, Lanes::Unit] {
                let gather = (0..batch).map(|p| (p * 7 % 6) as i32).collect();
                let case = Case {
                    batch,
                    inputs: vec![
                        operand(6, 3, u, x_lanes, Mode::Gather(gather), 1),
                        operand(batch, 3, u, Lanes::Unit, Mode::Batched, 2),
                        operand(1, 3, u, Lanes::Slice { pad: 2 }, Mode::Shared, 3),
                    ],
                    outputs: vec![operand(rows, 2, u, out_lanes, mode.clone(), 4)],
                    ops: vec![Op {
                        buffers: vec![0, 1, 0, 2, 3],
                        paths: paths(4, 3, 2),
                    }],
                    expected: vec![],
                };
                check::<T>(&case, &format!("{x_lanes:?} to {rows} rows, {out_lanes:?}"));
            }
        }
    }
}

#[test]
fn runs_around_a_block_match_the_oracle() {
    long_runs::<f64>();
    long_runs::<f32>();
}

/// Three-, four- and five-input operations that all read one packed `x`: the first
/// in tile space, the last in buffer space, and the second in either by its route.
fn mixed_case(u: usize, step: isize) -> Case {
    let (batch, segments) = (3usize, 4usize);
    let op = |buffers: &[u32]| Op {
        buffers: buffers.to_vec(),
        paths: paths(buffers.len() - 1, segments, 2),
    };
    Case {
        batch,
        inputs: vec![
            operand(1, segments, u, Lanes::Slice { pad: 0 }, Mode::Shared, 1),
            operand(batch, segments, u, Lanes::Packed { step }, Mode::Batched, 2),
        ],
        outputs: vec![operand(
            batch,
            2,
            u,
            Lanes::Slice { pad: 0 },
            Mode::Batched,
            3,
        )],
        ops: vec![
            op(&[0, 1, 1, 2]),
            op(&[0, 1, 1, 1, 2]),
            op(&[0, 1, 1, 1, 1, 2]),
        ],
        expected: vec![],
    }
}

fn mixed_arities<T: Elem>() {
    for u in widths::<T>() {
        for (step, four_input_lanes) in [(2, false), (-3, false), (2, true), (-3, true)] {
            let case = mixed_case(u, step);
            let what = format!("mixed arities, u {u}, step {step}");
            let plan = check_route::<T>(&case, four_input_lanes, &what);
            // One streamed row of two segments, and one four-segment tile for each
            // `x` occurrence of the widest lane operation: three when four inputs
            // opt in, else the two of the three-input one. The scalar loop packs
            // nothing. One lane is a splat.
            let occurrences = if four_input_lanes { 3 } else { 2 };
            let tiles = if u == 1 { 0 } else { occurrences * 4 * u };
            let need = 2 * u + tiles;
            assert_eq!(plan.scratch_len(1, case.batch), need, "{what}");
            let mut outputs = vec![convert::<T>(&case.outputs[0].data)];
            let before = bits(&outputs[0]);
            let mut short = vec![T::zero(); need - 1];
            let exec = Exec::serial();
            let error = replay(&case, &plan, &mut outputs, &mut short, exec, true)
                .expect_err("one element short");
            assert!(
                matches!(error, SegPolyError::ScratchTooSmall { need: n, got } if n == need && got == need - 1),
                "{error:?}"
            );
            assert_eq!(bits(&outputs[0]), before, "a rejected call wrote");
        }
    }
}

#[test]
fn a_packed_buffer_repeats_across_three_four_and_five_inputs() {
    mixed_arities::<f64>();
    mixed_arities::<f32>();
}

/// Seven paths read `x` twice: up to fourteen packed segments an opted-in plan
/// reserves tiles for the lane kernel, past that it keeps the scalar loop and
/// reserves none. By default no count reserves any. The bits are the oracle's on
/// both sides and both routes.
fn packing_gate<T: Elem>() {
    let (batch, u) = (3usize, 2 * lane_width::<T>() + 1);
    for (segments, tiles) in [(6, 2 * 6 * u), (7, 2 * 7 * u), (8, 0), (40, 0)] {
        let dense = Lanes::Slice { pad: 0 };
        let case = Case {
            batch,
            inputs: vec![
                operand(1, segments, u, dense, Mode::Shared, 1),
                operand(
                    batch,
                    segments,
                    u,
                    Lanes::Packed { step: -2 },
                    Mode::Batched,
                    2,
                ),
            ],
            outputs: vec![operand(batch, 2, u, dense, Mode::Batched, 3)],
            ops: vec![Op {
                buffers: vec![0, 1, 0, 1, 2],
                paths: paths(4, segments, 2),
            }],
            expected: vec![],
        };
        for (four_input_lanes, tiles) in [(false, 0), (true, tiles)] {
            let what = format!("{segments} packed segments");
            let plan = check_route::<T>(&case, four_input_lanes, &what);
            assert_eq!(plan.ops[0].lanes, tiles > 0, "{what}");
            assert_eq!(plan.scratch_len(1, batch), 2 * u + tiles, "{what}");
        }
    }
}

#[test]
fn few_paths_over_many_packed_segments_keep_the_scalar_route() {
    packing_gate::<f64>();
    packing_gate::<f32>();
}

#[test]
fn an_empty_batch_reduces_to_zero_or_the_seed() {
    let mut case = mask_case(0b1011, 9, 1, 6);
    case.batch = 0;
    for input in &mut case.inputs {
        input.mode = match &input.mode {
            Mode::Gather(_) => Mode::Gather(vec![]),
            Mode::Gather64(_) => Mode::Gather64(vec![]),
            mode => mode.clone(),
        };
        if matches!(input.mode, Mode::Batched) {
            input.dims[0] = 0;
        }
    }
    check::<f64>(&case, "empty batch");
    check::<f32>(&case, "empty batch");
}

#[test]
fn a_pathless_operation_never_touches_its_empty_inputs() {
    let mut case = mask_case(0b1111, 9, 1, 0);
    // An input without segments has no element to point at; only a pathless
    // operation can name it.
    case.inputs.push(Buffer::strided(
        [MASK_BATCH, 0, 9],
        [1 << 20, 1 << 10, 2],
        0,
        Mode::Batched,
        vec![],
    ));
    case.ops[0].buffers[4] = 5;
    case.ops.push(Op {
        buffers: vec![4, 4, 4, 4, 5],
        paths: vec![],
    });
    check::<f64>(&case, "pathless");
    check::<f32>(&case, "pathless");
}

#[test]
fn a_four_input_descriptor_keeps_its_errors() {
    let mut case = mask_case(0b1111, 9, 0, 0);
    case.inputs[3].dims[2] = 4;
    let error = case.with_spec(SegPolyPlan::<f32>::compile);
    assert!(
        matches!(
            error,
            Err(SegPolyError::LaneExtent {
                buffer: 3,
                lane: 4,
                u: 9
            })
        ),
        "{error:?}"
    );
    let mut case = mask_case(0b1111, 9, 0, 0);
    case.ops[0].paths[6].segments[3] = 3;
    let error = case.with_spec(SegPolyPlan::<f32>::compile);
    assert!(
        matches!(
            error,
            Err(SegPolyError::SegmentOutOfRange {
                buffer: 3,
                segment: 3,
                segments: 3
            })
        ),
        "{error:?}"
    );
}

/// Whether the only operation of a plan takes the lane kernel. `inputs` holds the
/// `[segments, lanes, lane stride]` of each buffer and `operands` names them.
fn takes_lanes(inputs: &[[usize; 3]], operands: &[u32], paths: usize, opt_in: bool) -> bool {
    let u = inputs.iter().map(|input| input[1]).max().expect("an input");
    let dims: Vec<[usize; 3]> = inputs
        .iter()
        .map(|&[segments, lanes, _]| [4, segments, lanes])
        .chain([[4, 1, u]])
        .collect();
    let strides: Vec<[isize; 3]> = inputs
        .iter()
        .map(|&[segments, lanes, step]| [segments * lanes * step, lanes * step, step])
        .chain([[u, u, 1]])
        .map(|strides| strides.map(|stride| stride as isize))
        .collect();
    let layouts: Vec<Layout<'_>> = dims
        .iter()
        .zip(&strides)
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();
    let buffers: Vec<u32> = operands
        .iter()
        .copied()
        .chain([inputs.len() as u32])
        .collect();
    let ids = vec![0u32; buffers.len()];
    let path = Path {
        segments: &ids,
        coefficient: 1.0,
    };
    let plan = SegPolyPlan::<f32>::compile_with(
        &Spec {
            num_batch_axes: 1,
            operations: &[Operation {
                buffers: &buffers,
                path_start: 0,
                num_paths: paths as u32,
            }],
            paths: &vec![path; paths],
            indexes: &vec![&[IndexMode::Batched][..]; layouts.len()],
        },
        &layouts[..inputs.len()],
        &layouts[inputs.len()..],
        BLOCK_ROWS,
        opt_in,
    )
    .expect("compiles");
    plan.ops[0].lanes
}

/// The routes of the shapes `benches/four_inputs.rs` times, by packed segments and
/// paths: the table of strided-rs#671.
#[test]
fn the_benchmarked_shapes_take_their_documented_route() {
    let (dense, packed, unit) = ([16, 128, 1], [16, 128, 2], [16, 1, 1]);
    let (dense_8, sparse) = ([16, 8, 1], [64, 128, 2]);
    let distance = [[4, 128, 1], [16, 1, 1], [40, 128, 1], [10, 128, 1]];
    let all = [0, 1, 2, 3, 4];
    // (shape, inputs, operands, paths, lanes by default, lanes when opted in)
    for (shape, inputs, operands, paths, default, opted_in) in [
        (
            "cubic",
            &[[367, 128, 1], dense][..],
            &[0, 1, 1, 1][..],
            367,
            false,
            true,
        ),
        ("distance", &distance, &all[..4], 86, false, true),
        ("dense-128", &[dense; 4], &all[..4], 32, false, true),
        ("dense-8", &[dense_8; 4], &all[..4], 32, false, true),
        ("unit-lane", &[unit; 4], &all[..4], 32, false, true),
        (
            "splat-128",
            &[dense, unit, unit, unit],
            &all[..4],
            32,
            false,
            true,
        ),
        // 64 packed segments for 32 paths: exactly two per path.
        ("packed-128", &[packed; 4], &all[..4], 32, false, true),
        (
            "packed-128, one path less",
            &[packed; 4],
            &all[..4],
            31,
            false,
            false,
        ),
        // 256 packed segments for one path.
        ("packed-sparse", &[sparse; 4], &all[..4], 1, false, false),
        // One to three inputs are not gated, five never reach the kernel.
        (
            "arity 1, packed-sparse",
            &[sparse],
            &all[..1],
            1,
            true,
            true,
        ),
        (
            "arity 2, packed-sparse",
            &[sparse; 2],
            &all[..2],
            1,
            true,
            true,
        ),
        (
            "arity 3, packed-sparse",
            &[sparse; 3],
            &all[..3],
            1,
            true,
            true,
        ),
        (
            "distance, three inputs",
            &distance[..3],
            &all[..3],
            86,
            true,
            true,
        ),
        ("arity 5", &[dense; 5], &all, 32, false, false),
    ] {
        let routes = [false, true].map(|opt_in| takes_lanes(inputs, operands, paths, opt_in));
        assert_eq!(routes, [default, opted_in], "{shape}");
    }
}

/// `compile` keeps the scalar route unless the build carries the opt-in `--cfg`.
#[test]
fn compile_follows_the_build_opt_in() {
    let case = mask_case(0b1111, 9, 0, 0);
    let plan = case
        .with_spec(SegPolyPlan::<f64>::compile)
        .expect("compiles");
    assert_eq!(plan.ops[0].lanes, cfg!(strided_four_input_lanes));
}

/// Each worker packs into its own tile, so the split may not move a bit of the
/// opt-in route either.
#[test]
fn a_budget_split_keeps_the_bits_of_packed_lanes() {
    use strided_basic::execution::{tree_width, KernelClass};
    use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};
    let (batch, segments, u) = (4096usize, 8usize, 9usize);
    let cheap = WidthCosts::flat(core::time::Duration::from_nanos(100));
    let pool = strided_basic::Pool::builder()
        .threads(4)
        .dispatch_costs(
            DispatchCosts::for_class(HostClass::Generic)
                .with(DispatchKind::Team, cheap)
                .with(DispatchKind::InPool, cheap)
                .with(DispatchKind::Outside, cheap),
        )
        .build()
        .expect("a test pool");
    for (rows, mode) in [(batch, Mode::Batched), (1, Mode::Shared)] {
        let dense = Lanes::Slice { pad: 0 };
        let packed = Lanes::Packed { step: 2 };
        let case = Case {
            batch,
            inputs: vec![
                operand(1, segments, u, dense, Mode::Shared, 1),
                operand(batch, segments, u, packed, Mode::Batched, 2),
            ],
            outputs: vec![operand(rows, 2, u, dense, mode, 3)],
            ops: vec![Op {
                buffers: vec![0, 1, 0, 0, 2],
                paths: paths(4, segments, 2),
            }],
            expected: vec![],
        };
        let plan = compile_route::<f64>(&case, true);
        assert!(plan.ops[0].lanes && plan.ops[0].pack_elems > 0);
        let mut want = vec![convert::<f64>(&case.outputs[0].data)];
        oracle(&case, &mut want, true);
        for budget in [2usize, 4] {
            let exec = Exec::new(&pool, budget).expect("a token");
            let width = tree_width(&exec, KernelClass::Map, plan.macs(batch)).get();
            assert_eq!(width, budget, "the width gate has to open");
            let mut got = vec![convert::<f64>(&case.outputs[0].data)];
            let mut scratch = vec![0.0; plan.scratch_len(budget, batch)];
            replay(&case, &plan, &mut got, &mut scratch, exec, true).expect("executes");
            assert_eq!(
                bits(&got[0]),
                bits(&want[0]),
                "{rows} rows, budget {budget}"
            );
        }
    }
}
