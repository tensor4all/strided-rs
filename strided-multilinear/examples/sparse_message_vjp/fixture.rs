//! Reusable fixture for the sparse-message and explicit fused-VJP example.
//!
//! The inputs, expected outputs and tolerances live here as public items so
//! another implementation (an AD engine, a different kernel, or a test outside
//! this crate) can reuse the same contract:
//!
//! * [`Graph`] / [`EDGE_ORDER_A`] / [`EDGE_ORDER_B`]: a small directed graph with
//!   repeated senders and receivers, in two edge orders.
//! * [`Inputs`] / [`inputs`]: deterministic synthetic `f64` coefficients for `x`,
//!   `Y`, `W` and the fixed output cotangent.
//! * [`PATHS`]: four segment paths of
//!   `h[recv] += c * x[src] * Y[edge] * W[edge]`.
//! * [`reference`] / [`Outputs`]: an independent scalar implementation of `h`
//!   and the explicit VJP for `x`, `Y` and `W`.
//! * [`TOLERANCE`], [`FINITE_DIFFERENCE_EPSILON`] and
//!   [`FINITE_DIFFERENCE_TOLERANCE`]: the comparison bars.
//!
//! The layout is the executor's `[batch, num_segments, lanes]` convention:
//! `x` and `grad_x` are `[NODES, X_SEGMENTS, LANES]`, `Y` and `grad_Y` are
//! `[EDGES, Y_SEGMENTS, 1]` (a scalar per edge segment, broadcast over the lane
//! axis), `W` and `grad_W` are `[EDGES, W_SEGMENTS, LANES]`, and `h` and the
//! cotangent are `[NODES, H_SEGMENTS, LANES]`.

use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{IndexMode, Layout, Operation, Path, SegPolyPlan, Spec, TopologySlot};

pub const NODES: usize = 5;
pub const EDGES: usize = 9;
pub const X_SEGMENTS: usize = 2;
pub const H_SEGMENTS: usize = 2;
pub const Y_SEGMENTS: usize = 3;
pub const W_SEGMENTS: usize = 2;
pub const LANES: usize = 3;

/// Relative/scale tolerance for the executor against the scalar reference.
pub const TOLERANCE: f64 = 1e-12;
/// Central finite-difference step for the directional derivative check.
pub const FINITE_DIFFERENCE_EPSILON: f64 = 1e-6;
/// Scale-relative tolerance for the directional finite-difference check.
pub const FINITE_DIFFERENCE_TOLERANCE: f64 = 1e-6;

const X_DIMS: [usize; 3] = [NODES, X_SEGMENTS, LANES];
const X_STRIDES: [isize; 3] = [(X_SEGMENTS * LANES) as isize, LANES as isize, 1];
const H_DIMS: [usize; 3] = [NODES, H_SEGMENTS, LANES];
const H_STRIDES: [isize; 3] = [(H_SEGMENTS * LANES) as isize, LANES as isize, 1];
const Y_DIMS: [usize; 3] = [EDGES, Y_SEGMENTS, 1];
const Y_STRIDES: [isize; 3] = [Y_SEGMENTS as isize, 1, 1];
const W_DIMS: [usize; 3] = [EDGES, W_SEGMENTS, LANES];
const W_STRIDES: [isize; 3] = [(W_SEGMENTS * LANES) as isize, LANES as isize, 1];

/// One path: segment ids for `(x, Y, W, h)` and its scalar coefficient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathDef {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub out: u32,
    pub coefficient: f64,
}

/// Four segment paths; two write output segment 0 and two write segment 1.
pub const PATHS: [PathDef; 4] = [
    PathDef {
        x: 0,
        y: 0,
        w: 0,
        out: 0,
        coefficient: 1.0,
    },
    PathDef {
        x: 1,
        y: 1,
        w: 1,
        out: 1,
        coefficient: -0.5,
    },
    PathDef {
        x: 0,
        y: 2,
        w: 1,
        out: 0,
        coefficient: 0.25,
    },
    PathDef {
        x: 1,
        y: 0,
        w: 0,
        out: 1,
        coefficient: 0.75,
    },
];

/// A directed graph with one entry per edge (`senders[e] -> receivers[e]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graph {
    pub senders: Vec<i32>,
    pub receivers: Vec<i32>,
}

/// Canonical edge list: sender 0 sends three edges, sender 2 sends three, and
/// receivers 0, 2 and 3 each receive more than one edge.
pub const CANONICAL_SENDERS: [i32; EDGES] = [0, 0, 1, 2, 2, 2, 3, 4, 0];
pub const CANONICAL_RECEIVERS: [i32; EDGES] = [1, 2, 0, 1, 2, 3, 4, 0, 3];

/// The canonical edge order.
pub const EDGE_ORDER_A: [usize; EDGES] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
/// A second order of the same edges (`new edge index -> canonical edge index`).
pub const EDGE_ORDER_B: [usize; EDGES] = [8, 3, 0, 5, 1, 7, 2, 4, 6];

/// Build the graph in `edge_order`.
pub fn graph(edge_order: &[usize]) -> Graph {
    assert_eq!(edge_order.len(), EDGES);
    Graph {
        senders: edge_order
            .iter()
            .map(|&edge| CANONICAL_SENDERS[edge])
            .collect(),
        receivers: edge_order
            .iter()
            .map(|&edge| CANONICAL_RECEIVERS[edge])
            .collect(),
    }
}

/// All inputs of one call, in the executor's dense `[batch, segments, lanes]`
/// layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    /// `[NODES, X_SEGMENTS, LANES]`.
    pub x: Vec<f64>,
    /// `[EDGES, Y_SEGMENTS, 1]`.
    pub y: Vec<f64>,
    /// `[EDGES, W_SEGMENTS, LANES]`.
    pub w: Vec<f64>,
    /// Fixed output cotangent, `[NODES, H_SEGMENTS, LANES]`.
    pub cotangent: Vec<f64>,
}

/// Deterministic small coefficients in roughly `[-1.125, 1.125]`.
fn fill(len: usize, phase: i64) -> Vec<f64> {
    (0..len)
        .map(|index| {
            let numerator = ((index as i64 * 19 + phase * 31) % 37) - 18;
            numerator as f64 / 16.0
        })
        .collect()
}

/// Synthetic inputs for the graph in `edge_order`; `Y` and `W` rows follow the
/// same edge order as `senders` and `receivers`.
pub fn inputs(edge_order: &[usize]) -> Inputs {
    assert_eq!(edge_order.len(), EDGES);
    let x = fill(NODES * X_SEGMENTS * LANES, 1);
    let canonical_y = fill(EDGES * Y_SEGMENTS, 2);
    let canonical_w = fill(EDGES * W_SEGMENTS * LANES, 3);
    let mut y = vec![0.0; EDGES * Y_SEGMENTS];
    let mut w = vec![0.0; EDGES * W_SEGMENTS * LANES];
    let w_row = W_SEGMENTS * LANES;
    for (new_edge, &old_edge) in edge_order.iter().enumerate() {
        y[new_edge * Y_SEGMENTS..(new_edge + 1) * Y_SEGMENTS]
            .copy_from_slice(&canonical_y[old_edge * Y_SEGMENTS..(old_edge + 1) * Y_SEGMENTS]);
        w[new_edge * w_row..(new_edge + 1) * w_row]
            .copy_from_slice(&canonical_w[old_edge * w_row..(old_edge + 1) * w_row]);
    }
    let cotangent = fill(NODES * H_SEGMENTS * LANES, 4);
    Inputs { x, y, w, cotangent }
}

/// A deterministic tangent direction for the finite-difference check.
pub struct Tangent {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub w: Vec<f64>,
}

/// A tangent direction over `x`, `Y` and `W`.
pub fn tangent() -> Tangent {
    Tangent {
        x: fill(NODES * X_SEGMENTS * LANES, 5),
        y: fill(EDGES * Y_SEGMENTS, 6),
        w: fill(EDGES * W_SEGMENTS * LANES, 7),
    }
}

/// Expected results of the forward message and its explicit VJP.
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs {
    pub h: Vec<f64>,
    pub grad_x: Vec<f64>,
    pub grad_y: Vec<f64>,
    pub grad_w: Vec<f64>,
}

impl Outputs {
    pub fn zeros() -> Self {
        Self {
            h: vec![0.0; NODES * H_SEGMENTS * LANES],
            grad_x: vec![0.0; NODES * X_SEGMENTS * LANES],
            grad_y: vec![0.0; EDGES * Y_SEGMENTS],
            grad_w: vec![0.0; EDGES * W_SEGMENTS * LANES],
        }
    }
}

/// Independent scalar reference for the message and the fused VJP.
///
/// For each edge `e: src -> recv` and path `(x, y, w, out, c)`:
///
/// ```text
/// h[recv, out, l]     += c * x[src, x, l] * Y[e, y] * W[e, w, l]
/// grad_x[src, x, l]   += c * Y[e, y] * W[e, w, l] * g[recv, out, l]
/// grad_Y[e, y]        += c * x[src, x, l] * W[e, w, l] * g[recv, out, l]
/// grad_W[e, w, l]     += c * x[src, x, l] * Y[e, y] * g[recv, out, l]
/// ```
///
/// The `grad_x` loop accumulates at the sender, so every edge with the same
/// sender contributes to the same `grad_x[src]` row.
pub fn reference(graph: &Graph, inputs: &Inputs) -> Outputs {
    assert_eq!(graph.senders.len(), EDGES);
    assert_eq!(graph.receivers.len(), EDGES);
    let mut outputs = Outputs::zeros();
    for (edge, (&sender, &receiver)) in graph.senders.iter().zip(graph.receivers.iter()).enumerate()
    {
        let src = sender as usize;
        let recv = receiver as usize;
        for path in &PATHS {
            for lane in 0..LANES {
                let x = inputs.x[(src * X_SEGMENTS + path.x as usize) * LANES + lane];
                let y = inputs.y[edge * Y_SEGMENTS + path.y as usize];
                let w = inputs.w[(edge * W_SEGMENTS + path.w as usize) * LANES + lane];
                let g = inputs.cotangent[(recv * H_SEGMENTS + path.out as usize) * LANES + lane];
                let c = path.coefficient;
                outputs.h[(recv * H_SEGMENTS + path.out as usize) * LANES + lane] += c * x * y * w;
                outputs.grad_x[(src * X_SEGMENTS + path.x as usize) * LANES + lane] +=
                    c * y * w * g;
                outputs.grad_y[edge * Y_SEGMENTS + path.y as usize] += c * x * w * g;
                outputs.grad_w[(edge * W_SEGMENTS + path.w as usize) * LANES + lane] +=
                    c * x * y * g;
            }
        }
    }
    outputs
}

/// Compile the forward message plan (`h[recv] += c * x[src] * Y[e] * W[e]`).
pub fn compile_forward() -> Result<SegPolyPlan<f64>, String> {
    let segments: Vec<[u32; 4]> = PATHS
        .iter()
        .map(|path| [path.x, path.y, path.w, path.out])
        .collect();
    let paths: Vec<Path<'_>> = segments
        .iter()
        .zip(PATHS.iter())
        .map(|(segments, path)| Path {
            segments: segments.as_slice(),
            coefficient: path.coefficient,
        })
        .collect();
    let operations = [Operation {
        buffers: &[0, 1, 2, 3],
        path_start: 0,
        num_paths: PATHS.len() as u32,
    }];
    let gather_sender = [IndexMode::Gather(&[])];
    let batched = [IndexMode::Batched];
    let scatter_receiver = [IndexMode::Scatter(TopologySlot(0))];
    let indexes: [&[IndexMode<'_>]; 4] = [&gather_sender, &batched, &batched, &scatter_receiver];
    let spec = Spec {
        num_batch_axes: 1,
        operations: &operations,
        paths: &paths,
        indexes: &indexes,
    };
    SegPolyPlan::compile(
        &spec,
        &[
            Layout {
                dims: &X_DIMS,
                strides: &X_STRIDES,
            },
            Layout {
                dims: &Y_DIMS,
                strides: &Y_STRIDES,
            },
            Layout {
                dims: &W_DIMS,
                strides: &W_STRIDES,
            },
        ],
        &[Layout {
            dims: &H_DIMS,
            strides: &H_STRIDES,
        }],
    )
    .map_err(|error| error.to_string())
}

/// Compile the explicit fused VJP plan: one plan writes `grad_x`, `grad_Y` and
/// `grad_W`, sharing one traversal of the edges.
pub fn compile_fused_vjp() -> Result<SegPolyPlan<f64>, String> {
    let count = PATHS.len();
    let mut segments: Vec<[u32; 4]> = Vec::with_capacity(3 * count);
    let mut coefficients: Vec<f64> = Vec::with_capacity(3 * count);
    for path in &PATHS {
        segments.push([path.y, path.w, path.out, path.x]);
        coefficients.push(path.coefficient);
    }
    for path in &PATHS {
        segments.push([path.x, path.w, path.out, path.y]);
        coefficients.push(path.coefficient);
    }
    for path in &PATHS {
        segments.push([path.x, path.y, path.out, path.w]);
        coefficients.push(path.coefficient);
    }
    let paths: Vec<Path<'_>> = segments
        .iter()
        .zip(coefficients.iter())
        .map(|(segments, &coefficient)| Path {
            segments: segments.as_slice(),
            coefficient,
        })
        .collect();
    let path_count = count as u32;
    let operations = [
        // grad_x: Y * W * g, scattered over source runs.
        Operation {
            buffers: &[1, 2, 3, 4],
            path_start: 0,
            num_paths: path_count,
        },
        // grad_Y: x * W * g, batched per edge (lane-reduced output).
        Operation {
            buffers: &[0, 2, 3, 5],
            path_start: path_count,
            num_paths: path_count,
        },
        // grad_W: x * Y * g, batched per edge.
        Operation {
            buffers: &[0, 1, 3, 6],
            path_start: 2 * path_count,
            num_paths: path_count,
        },
    ];
    let gather_sender = [IndexMode::Gather(&[])];
    let gather_receiver = [IndexMode::Gather(&[])];
    let batched = [IndexMode::Batched];
    let scatter_source = [IndexMode::Scatter(TopologySlot(0))];
    let indexes: [&[IndexMode<'_>]; 7] = [
        &gather_sender,
        &batched,
        &batched,
        &gather_receiver,
        &scatter_source,
        &batched,
        &batched,
    ];
    let spec = Spec {
        num_batch_axes: 1,
        operations: &operations,
        paths: &paths,
        indexes: &indexes,
    };
    SegPolyPlan::compile(
        &spec,
        &[
            Layout {
                dims: &X_DIMS,
                strides: &X_STRIDES,
            },
            Layout {
                dims: &Y_DIMS,
                strides: &Y_STRIDES,
            },
            Layout {
                dims: &W_DIMS,
                strides: &W_STRIDES,
            },
            Layout {
                dims: &H_DIMS,
                strides: &H_STRIDES,
            },
        ],
        &[
            Layout {
                dims: &X_DIMS,
                strides: &X_STRIDES,
            },
            Layout {
                dims: &Y_DIMS,
                strides: &Y_STRIDES,
            },
            Layout {
                dims: &W_DIMS,
                strides: &W_STRIDES,
            },
        ],
    )
    .map_err(|error| error.to_string())
}

fn err<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

/// Execute the forward plan for `graph`, writing `h`.
pub fn execute_forward(
    plan: &SegPolyPlan<f64>,
    graph: &Graph,
    runs_receiver: &RunIndex,
    inputs: &Inputs,
    h: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), String> {
    let gather_sender = [IndexMode::Gather(&graph.senders)];
    let batched = [IndexMode::Batched];
    let scatter_receiver = [IndexMode::Scatter(TopologySlot(0))];
    let indexes: [&[IndexMode<'_>]; 4] = [&gather_sender, &batched, &batched, &scatter_receiver];
    let input_views = [
        RawStridedRef::new(&inputs.x, &X_DIMS, &X_STRIDES, 0).map_err(err)?,
        RawStridedRef::new(&inputs.y, &Y_DIMS, &Y_STRIDES, 0).map_err(err)?,
        RawStridedRef::new(&inputs.w, &W_DIMS, &W_STRIDES, 0).map_err(err)?,
    ];
    let mut outputs = [RawStridedMut::new(h, &H_DIMS, &H_STRIDES, 0).map_err(err)?];
    plan.execute_into(
        &mut outputs,
        &input_views,
        &indexes,
        &[runs_receiver],
        scratch,
        Exec::serial(),
    )
    .map_err(err)
}

/// Execute the fused VJP plan for `graph`, writing `grad_x`, `grad_Y` and
/// `grad_W`.
pub fn execute_fused_vjp(
    plan: &SegPolyPlan<f64>,
    graph: &Graph,
    runs_source: &RunIndex,
    inputs: &Inputs,
    outputs: &mut Outputs,
    scratch: &mut [f64],
) -> Result<(), String> {
    let gather_sender = [IndexMode::Gather(&graph.senders)];
    let gather_receiver = [IndexMode::Gather(&graph.receivers)];
    let batched = [IndexMode::Batched];
    let scatter_source = [IndexMode::Scatter(TopologySlot(0))];
    let indexes: [&[IndexMode<'_>]; 7] = [
        &gather_sender,
        &batched,
        &batched,
        &gather_receiver,
        &scatter_source,
        &batched,
        &batched,
    ];
    let input_views = [
        RawStridedRef::new(&inputs.x, &X_DIMS, &X_STRIDES, 0).map_err(err)?,
        RawStridedRef::new(&inputs.y, &Y_DIMS, &Y_STRIDES, 0).map_err(err)?,
        RawStridedRef::new(&inputs.w, &W_DIMS, &W_STRIDES, 0).map_err(err)?,
        RawStridedRef::new(&inputs.cotangent, &H_DIMS, &H_STRIDES, 0).map_err(err)?,
    ];
    let mut output_views = [
        RawStridedMut::new(&mut outputs.grad_x, &X_DIMS, &X_STRIDES, 0).map_err(err)?,
        RawStridedMut::new(&mut outputs.grad_y, &Y_DIMS, &Y_STRIDES, 0).map_err(err)?,
        RawStridedMut::new(&mut outputs.grad_w, &W_DIMS, &W_STRIDES, 0).map_err(err)?,
    ];
    plan.execute_into(
        &mut output_views,
        &input_views,
        &indexes,
        &[runs_source],
        scratch,
        Exec::serial(),
    )
    .map_err(err)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn add_scaled(target: &mut [f64], tangent: &[f64], scale: f64) {
    assert_eq!(target.len(), tangent.len());
    for (value, direction) in target.iter_mut().zip(tangent) {
        *value += scale * direction;
    }
}

fn check_vector(name: &str, actual: &[f64], expected: &[f64]) -> Result<f64, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{name}: length {} does not match expected length {}",
            actual.len(),
            expected.len()
        ));
    }
    let mut max_abs = 0.0f64;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let absolute = (actual - expected).abs();
        max_abs = max_abs.max(absolute);
        if !absolute.is_finite() || absolute / expected.abs().max(1.0) > TOLERANCE {
            return Err(format!(
                "{name}[{index}]: executor {actual:e}, reference {expected:e}, \
                 error {absolute:e} exceeds tolerance {TOLERANCE:e} or is not finite"
            ));
        }
    }
    Ok(max_abs)
}

fn check_outputs(
    label: &str,
    h: &[f64],
    actual: &Outputs,
    expected: &Outputs,
) -> Result<[f64; 4], String> {
    let errors = [
        check_vector(&format!("{label} h"), h, &expected.h)?,
        check_vector(&format!("{label} grad_x"), &actual.grad_x, &expected.grad_x)?,
        check_vector(&format!("{label} grad_y"), &actual.grad_y, &expected.grad_y)?,
        check_vector(&format!("{label} grad_w"), &actual.grad_w, &expected.grad_w)?,
    ];
    Ok(errors)
}

fn check_directional_finite_difference(
    plan: &SegPolyPlan<f64>,
    graph: &Graph,
    runs_receiver: &RunIndex,
    inputs: &Inputs,
    outputs: &Outputs,
    tangent: &Tangent,
    scratch: &mut [f64],
) -> Result<(f64, f64), String> {
    let analytic = dot(&outputs.grad_x, &tangent.x)
        + dot(&outputs.grad_y, &tangent.y)
        + dot(&outputs.grad_w, &tangent.w);

    let epsilon = FINITE_DIFFERENCE_EPSILON;
    let mut plus = inputs.clone();
    let mut minus = inputs.clone();
    add_scaled(&mut plus.x, &tangent.x, epsilon);
    add_scaled(&mut minus.x, &tangent.x, -epsilon);
    add_scaled(&mut plus.y, &tangent.y, epsilon);
    add_scaled(&mut minus.y, &tangent.y, -epsilon);
    add_scaled(&mut plus.w, &tangent.w, epsilon);
    add_scaled(&mut minus.w, &tangent.w, -epsilon);

    let mut h_plus = vec![0.0; NODES * H_SEGMENTS * LANES];
    let mut h_minus = vec![0.0; NODES * H_SEGMENTS * LANES];
    execute_forward(plan, graph, runs_receiver, &plus, &mut h_plus, scratch)?;
    execute_forward(plan, graph, runs_receiver, &minus, &mut h_minus, scratch)?;
    let value_plus = dot(&h_plus, &inputs.cotangent);
    let value_minus = dot(&h_minus, &inputs.cotangent);
    let finite_difference = (value_plus - value_minus) / (2.0 * epsilon);
    let error = (finite_difference - analytic).abs();
    if !error.is_finite()
        || !finite_difference.is_finite()
        || error > FINITE_DIFFERENCE_TOLERANCE * analytic.abs().max(1.0)
    {
        return Err(format!(
            "directional finite difference {finite_difference:e} does not match \
             VJP directional derivative {analytic:e} (error {error:e})"
        ));
    }
    Ok((finite_difference, analytic))
}

/// Summary of one successful [`verify`] run.
pub struct Report {
    pub forward_scratch_elems: usize,
    pub fused_vjp_scratch_elems: usize,
    pub forward_scratch_capacity: usize,
    pub fused_vjp_scratch_capacity: usize,
    pub max_errors_a: [f64; 4],
    pub max_errors_b: [f64; 4],
    pub finite_difference_a: (f64, f64),
    pub finite_difference_b: (f64, f64),
    /// For each sender node, the edge indices whose `grad_x` contributions sum
    /// into that sender's row.
    pub sender_edges: Vec<Vec<usize>>,
}

/// Run the whole example contract: both edge orders through the same plans,
/// refreshed topology, reused scratch, reference checks and a directional
/// finite difference.
pub fn verify() -> Result<Report, String> {
    let forward_plan = compile_forward()?;
    let vjp_plan = compile_fused_vjp()?;
    let mut forward_scratch = vec![0.0f64; forward_plan.scratch_len(1, EDGES)];
    let mut vjp_scratch = vec![0.0f64; vjp_plan.scratch_len(1, EDGES)];
    let forward_ptr = forward_scratch.as_ptr();
    let forward_capacity = forward_scratch.capacity();
    let vjp_ptr = vjp_scratch.as_ptr();
    let vjp_capacity = vjp_scratch.capacity();
    let tangent = tangent();

    let graph_a = graph(&EDGE_ORDER_A);
    let inputs_a = inputs(&EDGE_ORDER_A);
    let mut runs_receiver = RunIndex::from_dest(&graph_a.receivers, NODES)
        .map_err(|error| format!("receiver runs: {error}"))?;
    let mut runs_source = RunIndex::from_dest(&graph_a.senders, NODES)
        .map_err(|error| format!("source runs: {error}"))?;

    let mut h_a = vec![0.0; NODES * H_SEGMENTS * LANES];
    execute_forward(
        &forward_plan,
        &graph_a,
        &runs_receiver,
        &inputs_a,
        &mut h_a,
        &mut forward_scratch,
    )?;
    let mut outputs_a = Outputs::zeros();
    execute_fused_vjp(
        &vjp_plan,
        &graph_a,
        &runs_source,
        &inputs_a,
        &mut outputs_a,
        &mut vjp_scratch,
    )?;
    let expected_a = reference(&graph_a, &inputs_a);
    let max_errors_a = check_outputs("graph A", &h_a, &outputs_a, &expected_a)?;
    let finite_difference_a = check_directional_finite_difference(
        &forward_plan,
        &graph_a,
        &runs_receiver,
        &inputs_a,
        &outputs_a,
        &tangent,
        &mut forward_scratch,
    )?;

    // Same plans, same scratch buffers, refreshed topology and edge order.
    let graph_b = graph(&EDGE_ORDER_B);
    let inputs_b = inputs(&EDGE_ORDER_B);
    runs_receiver
        .rebuild_from_dest(&graph_b.receivers, NODES)
        .map_err(|error| format!("receiver runs: {error}"))?;
    runs_source
        .rebuild_from_dest(&graph_b.senders, NODES)
        .map_err(|error| format!("source runs: {error}"))?;
    let mut h_b = vec![0.0; NODES * H_SEGMENTS * LANES];
    execute_forward(
        &forward_plan,
        &graph_b,
        &runs_receiver,
        &inputs_b,
        &mut h_b,
        &mut forward_scratch,
    )?;
    let mut outputs_b = Outputs::zeros();
    execute_fused_vjp(
        &vjp_plan,
        &graph_b,
        &runs_source,
        &inputs_b,
        &mut outputs_b,
        &mut vjp_scratch,
    )?;
    let expected_b = reference(&graph_b, &inputs_b);
    let max_errors_b = check_outputs("graph B", &h_b, &outputs_b, &expected_b)?;
    let finite_difference_b = check_directional_finite_difference(
        &forward_plan,
        &graph_b,
        &runs_receiver,
        &inputs_b,
        &outputs_b,
        &tangent,
        &mut forward_scratch,
    )?;

    // The reordered graph is the same graph, so h and grad_x must agree with
    // graph A, and grad_Y/grad_W must agree row for row under the permutation.
    check_vector("graph B h vs graph A h", &h_b, &h_a)?;
    check_vector(
        "graph B grad_x vs graph A grad_x",
        &outputs_b.grad_x,
        &outputs_a.grad_x,
    )?;
    for (new_edge, &old_edge) in EDGE_ORDER_B.iter().enumerate() {
        let y_range = Y_SEGMENTS;
        check_vector(
            &format!("graph B grad_y edge {new_edge}"),
            &outputs_b.grad_y[new_edge * y_range..(new_edge + 1) * y_range],
            &outputs_a.grad_y[old_edge * y_range..(old_edge + 1) * y_range],
        )?;
        let w_row = W_SEGMENTS * LANES;
        check_vector(
            &format!("graph B grad_w edge {new_edge}"),
            &outputs_b.grad_w[new_edge * w_row..(new_edge + 1) * w_row],
            &outputs_a.grad_w[old_edge * w_row..(old_edge + 1) * w_row],
        )?;
    }

    if forward_scratch.as_ptr() != forward_ptr
        || forward_scratch.capacity() != forward_capacity
        || vjp_scratch.as_ptr() != vjp_ptr
        || vjp_scratch.capacity() != vjp_capacity
    {
        return Err("scratch buffers were reallocated between graphs".to_owned());
    }

    let sender_edges: Vec<Vec<usize>> = (0..NODES)
        .map(|sender| {
            graph_a
                .senders
                .iter()
                .enumerate()
                .filter_map(|(edge, &source)| (source as usize == sender).then_some(edge))
                .collect()
        })
        .collect();
    if !sender_edges.iter().any(|edges| edges.len() > 1) {
        return Err("the fixture graph must have a repeated sender".to_owned());
    }
    let mut receiver_counts = [0usize; NODES];
    for &receiver in &graph_a.receivers {
        receiver_counts[receiver as usize] += 1;
    }
    if !receiver_counts.iter().any(|&count| count > 1) {
        return Err("the fixture graph must have a repeated receiver".to_owned());
    }

    Ok(Report {
        forward_scratch_elems: forward_scratch.len(),
        fused_vjp_scratch_elems: vjp_scratch.len(),
        forward_scratch_capacity: forward_scratch.capacity(),
        fused_vjp_scratch_capacity: vjp_scratch.capacity(),
        max_errors_a,
        max_errors_b,
        finite_difference_a,
        finite_difference_b,
        sender_edges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_vector_rejects_non_finite_residuals() {
        assert!(check_vector("nan actual", &[f64::NAN], &[0.0]).is_err());
        assert!(check_vector("inf actual", &[f64::INFINITY], &[0.0]).is_err());
        assert!(check_vector("nan expected", &[0.0], &[f64::NAN]).is_err());
        assert!(check_vector("finite", &[1.0], &[1.0]).is_ok());
    }
}
