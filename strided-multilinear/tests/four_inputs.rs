//! Four-input operations, and the packing gate of one to three inputs, against a
//! fixed-order scalar oracle (tensor4all/strided-rs#666, #672).
//!
//! The oracle below is a transcription of the documented summation order over
//! original-buffer coordinates; it shares no code with the plan. Every comparison
//! is on bits: the lane kernel, the packed tiles and the scalar fallback may not
//! change one.

#[allow(dead_code)] // each test binary uses a different part of the harness
#[path = "support/mod.rs"]
mod support;

use std::collections::BTreeSet;

use strided_basic::{Exec, RawStridedMut, RawStridedRef};
use strided_multilinear::{
    lane_width, IndexMode, SegPolyElem, SegPolyError, SegPolyPlan, BLOCK_ROWS,
};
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
    let exec = Exec::serial();
    if into {
        plan.execute_into(&mut out_views, &views, &indexes, &topologies, scratch, exec)
    } else {
        plan.execute_acc(&mut out_views, &views, &indexes, &topologies, scratch, exec)
    }
}

fn bits<T: Elem>(values: &[T]) -> Vec<u64> {
    values.iter().map(|&v| v.into().to_bits()).collect()
}

/// Overwrite poisoned outputs and accumulate into nonzero ones, each with exactly
/// the scratch the plan asks for and a guard behind it, and compare the bits of
/// the whole output storage (padding included) with the oracle's.
fn check<T: Elem>(case: &Case, what: &str) -> SegPolyPlan<T> {
    let plan = case
        .with_spec(SegPolyPlan::<T>::compile)
        .expect("the case compiles");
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
        replay(case, &plan, &mut got, &mut scratch[..need], into).expect("executes");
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
/// two in tile space, the last in buffer space.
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
        for step in [2, -3] {
            let case = mixed_case(u, step);
            let plan = check::<T>(&case, &format!("mixed arities, u {u}, step {step}"));
            // One streamed row of two segments, and for each of the three `x`
            // occurrences of the widest lane operation a tile of the segments its
            // paths name; the five-input one packs nothing. One lane is a splat.
            let tiles = if u == 1 {
                0
            } else {
                named_tiles(&case.ops[1], 0b1110, u)
            };
            let need = 2 * u + tiles;
            assert_eq!(plan.scratch_len(1, case.batch), need, "u {u}");
            let mut outputs = vec![convert::<T>(&case.outputs[0].data)];
            let before = bits(&outputs[0]);
            let mut short = vec![T::zero(); need - 1];
            let error = replay(&case, &plan, &mut outputs, &mut short, true)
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

/// Seven paths read `x` twice: while the buffer holds up to seven segments (fourteen
/// for the two operands) the plan reserves tiles for those the paths name, past that
/// it keeps the scalar loop and reserves none.
/// The bits are the oracle's on both sides.
fn packing_gate<T: Elem>() {
    let (batch, u) = (3usize, 2 * lane_width::<T>() + 1);
    for (segments, packs) in [(6, true), (7, true), (8, false), (40, false)] {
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
        let tiles = if packs {
            named_tiles(&case.ops[0], 0b1010, u)
        } else {
            0
        };
        let plan = check::<T>(&case, &format!("{segments} packed segments"));
        assert_eq!(
            plan.scratch_len(1, batch),
            2 * u + tiles,
            "{segments} segments"
        );
    }
}

#[test]
fn few_paths_over_many_packed_segments_keep_the_scalar_route() {
    packing_gate::<f64>();
    packing_gate::<f32>();
}

/// The tile elements `op` needs when every operand in `packed` is packed: one slot of
/// `u` lanes per segment its paths name through that operand.
fn named_tiles(op: &Op, packed: u32, u: usize) -> usize {
    (0..op.buffers.len() - 1)
        .filter(|t| packed & (1 << t) != 0)
        .map(|t| {
            let named: BTreeSet<u32> = op.paths.iter().map(|path| path.segments[t]).collect();
            named.len() * u
        })
        .sum()
}

/// One to three inputs over a few or many lane-strided segments: with enough work the
/// operation reserves a tile slot for each segment the paths name and no more, with too
/// little it keeps the scalar loop and reserves none. The bits are the oracle's on both
/// sides, whatever the other operands are.
fn cost_gate<T: Elem>() {
    let batch = 3usize;
    let dense = Lanes::Slice { pad: 0 };
    for inputs in 1..=3usize {
        for step in [2, -3] {
            // Which operands are packed; the others are read in place or splatted.
            for packed in 1..1u32 << inputs {
                for segments in [4, 256] {
                    // 64 and 70: a tile is copied by another loop above 64 lanes.
                    for (u, count) in [(4 * lane_width::<T>() + 1, 7), (64, 7), (70, 7), (2, 1)] {
                        for (rows, mode) in [(batch, Mode::Batched), (1, Mode::Shared)] {
                            let lanes = |t: usize| match (packed & (1 << t) != 0, t) {
                                (true, _) => Lanes::Packed { step },
                                (false, 1) => Lanes::Unit,
                                (false, _) => dense,
                            };
                            // The last path of the table names high segment ids.
                            let op = Op {
                                buffers: (0..=inputs as u32).collect(),
                                paths: paths(inputs, segments, 2)[7 - count..].to_vec(),
                            };
                            let tiles = if count == 7 {
                                named_tiles(&op, packed, u)
                            } else {
                                0
                            };
                            let input = |t: usize| {
                                let seed = 1 + t as u64;
                                operand(batch, segments, u, lanes(t), Mode::Batched, seed)
                            };
                            let case = Case {
                                batch,
                                inputs: (0..inputs).map(input).collect(),
                                outputs: vec![operand(rows, 2, u, dense, mode, 9)],
                                ops: vec![op],
                                expected: vec![],
                            };
                            let what = format!(
                                "{inputs} inputs, packed {packed:#b}, step {step}, \
                                 {segments} segments, {u} lanes, {count} paths"
                            );
                            let plan = check::<T>(&case, &what);
                            assert_eq!(plan.scratch_len(1, batch), 2 * u + tiles, "{what}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn one_to_three_inputs_match_the_oracle_on_both_sides_of_the_packing_gate() {
    cost_gate::<f64>();
    cost_gate::<f32>();
}

/// Operations of one plan read the same lane-strided buffer, some from a tile and
/// one in place, so their path offsets live in different spaces; the two that pack
/// name different segments, so their tiles differ too.
fn one_buffer_on_both_routes<T: Elem>() {
    // Five lanes: one path does not pay for the dispatch, seven do.
    let (batch, segments, u) = (3usize, 40usize, 5usize);
    let dense = Lanes::Slice { pad: 0 };
    let op = |paths: Vec<PathSpec>| Op {
        buffers: vec![0, 1, 2],
        paths,
    };
    let low = op(paths(2, segments, 2));
    let high = op((0..14usize)
        .map(|path| PathSpec {
            segments: vec![(39 - path * 5 % 11) as u32, path as u32, (path % 2) as u32],
            coefficient: 0.3 + path as f64 / 7.0,
        })
        .collect());
    let single = op(paths(2, segments, 2)[6..].to_vec());
    let tiles = |ops: Vec<Op>, what: &str| {
        let case = Case {
            batch,
            inputs: vec![
                operand(
                    batch,
                    segments,
                    u,
                    Lanes::Packed { step: 2 },
                    Mode::Batched,
                    1,
                ),
                operand(1, segments, u, dense, Mode::Shared, 2),
            ],
            outputs: vec![operand(batch, 2, u, dense, Mode::Batched, 3)],
            ops,
            expected: vec![],
        };
        check::<T>(&case, what).scratch_len(1, batch) - 2 * u
    };
    let (narrow, wide) = (named_tiles(&low, 1, u), named_tiles(&high, 1, u));
    assert_eq!((narrow, wide), (7 * u, 11 * u));
    assert_eq!(tiles(vec![low.clone()], "low segments"), narrow);
    assert_eq!(tiles(vec![high.clone()], "high segments"), wide);
    assert_eq!(tiles(vec![single.clone()], "one path"), 0);
    // The widest operation sizes the one pack region they share.
    assert_eq!(tiles(vec![single, low, high], "all three"), wide);
}

#[test]
fn one_buffer_may_be_packed_by_one_operation_and_read_in_place_by_another() {
    one_buffer_on_both_routes::<f64>();
    one_buffer_on_both_routes::<f32>();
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
