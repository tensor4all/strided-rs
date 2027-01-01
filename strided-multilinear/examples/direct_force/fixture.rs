//! Deterministic fixture for the direct force VJP example.
//!
//! The logical lowering is the table from tensor4all/strided-rs#668:
//!
//! ```text
//! 0 X      [N, I, C]  Gather(sender)
//! 1 Y      [E, J, 1]  Batched
//! 2 W      [R, K, C]  Gather(radial_row), or Batched when R = E
//! 3 W'     [R, K, C]  Gather(radial_row), or Batched when R = E
//! 4 bar_M  [N, O, C]  Gather(receiver)
//! 5 bar_X  [N, I, C]  Scatter(TopologySlot(0)) over the sender runs
//! 6 bar_Y  [E, J, 1]  Batched, lane reduction over C
//! 7 bar_r  [E, 1, 1]  Batched, lane and path reduction over C
//! ```
//!
//! For one path `(i, j, k, o, a)` the three operations are
//!
//! ```text
//! bar_X[s, i, c] += a * bar_M[t, o, c] * Y[e, j] * W[row(e), k, c]
//! bar_Y[e, j]    += a * sum_c bar_M[t, o, c] * X[s, i, c] * W[row(e), k, c]
//! bar_r[e]       += a * sum_c bar_M[t, o, c] * X[s, i, c] * Y[e, j] * W'[row(e), k, c]
//! ```
//!
//! The example owns these equations and the path list; it needs no descriptor
//! lowering crate and no new executor entry point. The original split descriptor
//! (bar_X, bar_Y and a per-edge bar_W followed by a dot with W') is compiled beside
//! the direct descriptor so both can be checked against the same scalar reference.

use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{
    IndexMode, Layout, Operation, Path, SegPolyElem, SegPolyPlan, Spec, TopologySlot,
};

pub const NODES: usize = 6;
pub const EDGES: usize = 9;
pub const RADIAL_ROWS: usize = 5;
pub const X_SEGMENTS: usize = 2;
pub const Y_SEGMENTS: usize = 3;
pub const W_SEGMENTS: usize = 2;
pub const BAR_M_SEGMENTS: usize = 2;
pub const CHANNELS: usize = 3;

/// Relative/scale tolerance against the f64 scalar reference.
pub const TOLERANCE_F64: f64 = 1e-12;
/// Relative/scale tolerance for an f32 plan against the f64 scalar reference.
pub const TOLERANCE_F32: f64 = 1e-4;
/// Relative/scale tolerance for the directional identity.
pub const DIRECTIONAL_TOLERANCE_F64: f64 = 1e-12;
/// Relative/scale tolerance for an f32 plan's directional identity.
pub const DIRECTIONAL_TOLERANCE_F32: f64 = 5e-4;

/// Logical extents of one fixture instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub nodes: usize,
    pub edges: usize,
    pub radial_rows: usize,
    pub i_segs: usize,
    pub j_segs: usize,
    pub k_segs: usize,
    pub o_segs: usize,
    pub channels: usize,
}

/// The default fixture shape.
pub const SHAPE: Shape = Shape {
    nodes: NODES,
    edges: EDGES,
    radial_rows: RADIAL_ROWS,
    i_segs: X_SEGMENTS,
    j_segs: Y_SEGMENTS,
    k_segs: W_SEGMENTS,
    o_segs: BAR_M_SEGMENTS,
    channels: CHANNELS,
};

/// One coupling path: segment ids `(i, j, k, o)` and coefficient `a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathDef {
    pub i: u32,
    pub j: u32,
    pub k: u32,
    pub o: u32,
    pub coefficient: f64,
}

/// Four coupling paths, the same shape pattern as the existing sparse VJP
/// example: two output segments, with paths interleaved so the executor's stable
/// output-segment path sort is visible.
pub const PATHS: [PathDef; 4] = [
    PathDef {
        i: 0,
        j: 0,
        k: 0,
        o: 0,
        coefficient: 1.0,
    },
    PathDef {
        i: 1,
        j: 1,
        k: 1,
        o: 1,
        coefficient: -0.5,
    },
    PathDef {
        i: 0,
        j: 2,
        k: 1,
        o: 0,
        coefficient: 0.25,
    },
    PathDef {
        i: 1,
        j: 0,
        k: 0,
        o: 1,
        coefficient: 0.75,
    },
];

/// A directed graph with per-edge radial row ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graph {
    pub senders: Vec<i32>,
    pub receivers: Vec<i32>,
    pub radial_rows: Vec<i32>,
    /// Canonical edge id of each physical edge, used only to generate stable
    /// per-edge `Y` values when the same graph is presented in another order.
    pub edge_ids: Vec<usize>,
}

/// Sender 0 has repeated and independent destinations; edge 0 and edge 8 are a
/// duplicate physical edge (0 -> 1) with the same radial row; node 5 has no
/// outgoing edge; the sender list is unsorted so its `RunIndex` has a permutation.
pub const CANONICAL_SENDERS: [i32; EDGES] = [0, 0, 1, 2, 2, 2, 3, 4, 0];
pub const CANONICAL_RECEIVERS: [i32; EDGES] = [1, 2, 0, 1, 2, 3, 4, 0, 1];
/// Edges 0, 3 and 8 share radial row 0: identical `W`/`W'`, different angular `Y`.
pub const CANONICAL_RADIAL_ROWS: [i32; EDGES] = [0, 1, 2, 0, 3, 1, 4, 2, 0];

/// The canonical edge order.
pub const EDGE_ORDER_A: [usize; EDGES] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
/// A second order of the same physical edges (`new edge -> canonical edge`).
pub const EDGE_ORDER_B: [usize; EDGES] = [8, 3, 0, 5, 1, 7, 2, 4, 6];

/// Build the canonical graph in `edge_order`.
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
        radial_rows: edge_order
            .iter()
            .map(|&edge| CANONICAL_RADIAL_ROWS[edge])
            .collect(),
        edge_ids: edge_order.to_vec(),
    }
}

/// Build a graph directly from edge lists (used for the small edge cases).
pub fn graph_from_lists(senders: Vec<i32>, receivers: Vec<i32>, radial_rows: Vec<i32>) -> Graph {
    assert_eq!(senders.len(), receivers.len());
    assert_eq!(senders.len(), radial_rows.len());
    let edge_ids = (0..senders.len()).collect();
    Graph {
        senders,
        receivers,
        radial_rows,
        edge_ids,
    }
}

/// How the radial weights are presented to the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WMode {
    /// `W` and `W'` are `[R, K, C]` and gathered with `radial_row`.
    Compact,
    /// `W` and `W'` are `[E, K, C]` in physical edge order.
    Batched,
}

impl WMode {
    pub fn rows(self, shape: Shape) -> usize {
        match self {
            Self::Compact => shape.radial_rows,
            Self::Batched => shape.edges,
        }
    }

    /// The radial row read by physical edge `edge`.
    pub fn row(self, graph: &Graph, edge: usize) -> usize {
        match self {
            Self::Compact => graph.radial_rows[edge] as usize,
            Self::Batched => edge,
        }
    }
}

/// One scalar type the example plans and the fixture run.
pub trait Elem: SegPolyElem + PartialEq + 'static {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn name() -> &'static str;
}

impl Elem for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn to_f64(self) -> f64 {
        self as f64
    }

    fn name() -> &'static str {
        "f32"
    }
}

impl Elem for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }

    fn name() -> &'static str {
        "f64"
    }
}

/// All inputs of one call.
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs<T> {
    /// `[N, I, C]`.
    pub x: Vec<T>,
    /// `[E, J, 1]`.
    pub y: Vec<T>,
    /// `[R, K, C]` for compact radial rows, `[E, K, C]` for batched.
    pub w: Vec<T>,
    /// `[R, K, C]` or `[E, K, C]`, matching `w`.
    pub w_prime: Vec<T>,
    /// `[N, O, C]`.
    pub bar_m: Vec<T>,
}

/// The three requested gradients of the direct plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Outputs<T> {
    /// `[N, I, C]`.
    pub bar_x: Vec<T>,
    /// `[E, J, 1]`.
    pub bar_y: Vec<T>,
    /// `[E, 1, 1]`.
    pub bar_r: Vec<T>,
}

impl<T: Elem> Outputs<T> {
    pub fn zeros(shape: Shape) -> Self {
        Self::filled(shape, 0.0)
    }

    pub fn filled(shape: Shape, value: f64) -> Self {
        let value = T::from_f64(value);
        Self {
            bar_x: vec![value; shape.nodes * shape.i_segs * shape.channels],
            bar_y: vec![value; shape.edges * shape.j_segs],
            bar_r: vec![value; shape.edges],
        }
    }

    pub fn to_f64(&self) -> Outputs<f64> {
        Outputs {
            bar_x: self.bar_x.iter().map(|value| value.to_f64()).collect(),
            bar_y: self.bar_y.iter().map(|value| value.to_f64()).collect(),
            bar_r: self.bar_r.iter().map(|value| value.to_f64()).collect(),
        }
    }
}

fn fill(index: usize, phase: i64) -> f64 {
    let numerator = ((index as i64 * 19 + phase * 31) % 37) - 18;
    numerator as f64 / 16.0
}

fn fill_vec<T: Elem>(len: usize, phase: i64) -> Vec<T> {
    (0..len)
        .map(|index| T::from_f64(fill(index, phase)))
        .collect()
}

/// Deterministic synthetic inputs for `graph`.
pub fn inputs<T: Elem>(graph: &Graph, shape: Shape, w_mode: WMode) -> Inputs<T> {
    assert_eq!(graph.senders.len(), shape.edges);
    assert_eq!(graph.receivers.len(), shape.edges);
    assert_eq!(graph.radial_rows.len(), shape.edges);

    let x = fill_vec(shape.nodes * shape.i_segs * shape.channels, 1);
    let mut y = Vec::with_capacity(shape.edges * shape.j_segs);
    for edge in 0..shape.edges {
        let edge_id = graph.edge_ids.get(edge).copied().unwrap_or(edge);
        for j in 0..shape.j_segs {
            y.push(T::from_f64(fill(edge_id * shape.j_segs + j, 2)));
        }
    }
    let bar_m = fill_vec(shape.nodes * shape.o_segs * shape.channels, 4);

    let row_len = shape.k_segs * shape.channels;
    let base_w: Vec<f64> = (0..shape.radial_rows * row_len)
        .map(|index| fill(index, 3))
        .collect();
    let base_wp: Vec<f64> = (0..shape.radial_rows * row_len)
        .map(|index| fill(index, 5))
        .collect();
    let mut w = Vec::with_capacity(w_mode.rows(shape) * row_len);
    let mut w_prime = Vec::with_capacity(w_mode.rows(shape) * row_len);
    match w_mode {
        WMode::Compact => {
            w.extend(base_w.iter().map(|&value| T::from_f64(value)));
            w_prime.extend(base_wp.iter().map(|&value| T::from_f64(value)));
        }
        WMode::Batched => {
            for &radial_row in graph.radial_rows.iter().take(shape.edges) {
                let row = radial_row as usize;
                let range = row * row_len..(row + 1) * row_len;
                w.extend(
                    base_w[range.clone()]
                        .iter()
                        .map(|&value| T::from_f64(value)),
                );
                w_prime.extend(base_wp[range].iter().map(|&value| T::from_f64(value)));
            }
        }
    }

    Inputs {
        x,
        y,
        w,
        w_prime,
        bar_m,
    }
}

/// Independent perturbations of `X`, `Y` and per-physical-edge `r`.
pub struct Tangent<T> {
    pub x: Vec<T>,
    pub y: Vec<T>,
    pub r: Vec<T>,
}

pub fn tangent<T: Elem>(shape: Shape) -> Tangent<T> {
    Tangent {
        x: fill_vec(shape.nodes * shape.i_segs * shape.channels, 6),
        y: fill_vec(shape.edges * shape.j_segs, 7),
        r: fill_vec(shape.edges, 8),
    }
}

pub fn zero_tangent<T: Elem>(shape: Shape) -> Tangent<T> {
    Tangent {
        x: vec![T::from_f64(0.0); shape.nodes * shape.i_segs * shape.channels],
        y: vec![T::from_f64(0.0); shape.edges * shape.j_segs],
        r: vec![T::from_f64(0.0); shape.edges],
    }
}

fn to_f64_vec<T: Elem>(values: &[T]) -> Vec<f64> {
    values.iter().map(|value| value.to_f64()).collect()
}

/// Independent scalar reference accumulating each path directly, including
/// `bar_r` from `W'`. `bar_W` is never formed here.
pub fn reference_direct<T: Elem>(
    graph: &Graph,
    shape: Shape,
    inputs: &Inputs<T>,
    w_mode: WMode,
) -> Outputs<f64> {
    let x = to_f64_vec(&inputs.x);
    let y = to_f64_vec(&inputs.y);
    let w = to_f64_vec(&inputs.w);
    let w_prime = to_f64_vec(&inputs.w_prime);
    let bar_m = to_f64_vec(&inputs.bar_m);
    let mut out = Outputs::<f64>::zeros(shape);
    let c_count = shape.channels;
    let row_len = shape.k_segs * c_count;

    for edge in 0..shape.edges {
        let src = graph.senders[edge] as usize;
        let dst = graph.receivers[edge] as usize;
        let row = w_mode.row(graph, edge);
        for path in PATHS {
            let i = path.i as usize;
            let j = path.j as usize;
            let k = path.k as usize;
            let o = path.o as usize;
            let a = path.coefficient;
            for c in 0..c_count {
                let xv = x[(src * shape.i_segs + i) * c_count + c];
                let yv = y[edge * shape.j_segs + j];
                let wv = w[row * row_len + k * c_count + c];
                let wp = w_prime[row * row_len + k * c_count + c];
                let g = bar_m[(dst * shape.o_segs + o) * c_count + c];
                out.bar_x[(src * shape.i_segs + i) * c_count + c] += a * g * yv * wv;
                out.bar_y[edge * shape.j_segs + j] += a * g * xv * wv;
                out.bar_r[edge] += a * g * xv * yv * wp;
            }
        }
    }
    out
}

/// Scalar reference for the split descriptor: form `bar_W` per physical edge,
/// then contract it with `W'` for that same edge before any radial sharing
/// reduction. Shared radial rows are expanded to per-edge weights first.
pub struct SplitReference {
    pub outputs: Outputs<f64>,
    pub bar_w: Vec<f64>,
}

pub fn reference_split<T: Elem>(
    graph: &Graph,
    shape: Shape,
    inputs: &Inputs<T>,
    w_mode: WMode,
) -> SplitReference {
    let x = to_f64_vec(&inputs.x);
    let y = to_f64_vec(&inputs.y);
    let w = to_f64_vec(&inputs.w);
    let w_prime = to_f64_vec(&inputs.w_prime);
    let bar_m = to_f64_vec(&inputs.bar_m);
    let mut outputs = Outputs::<f64>::zeros(shape);
    let mut bar_w = vec![0.0; shape.edges * shape.k_segs * shape.channels];
    let c_count = shape.channels;
    let row_len = shape.k_segs * c_count;

    for edge in 0..shape.edges {
        let src = graph.senders[edge] as usize;
        let dst = graph.receivers[edge] as usize;
        let row = w_mode.row(graph, edge);
        for path in PATHS {
            let i = path.i as usize;
            let j = path.j as usize;
            let k = path.k as usize;
            let o = path.o as usize;
            let a = path.coefficient;
            for c in 0..c_count {
                let xv = x[(src * shape.i_segs + i) * c_count + c];
                let yv = y[edge * shape.j_segs + j];
                let wv = w[row * row_len + k * c_count + c];
                let g = bar_m[(dst * shape.o_segs + o) * c_count + c];
                outputs.bar_x[(src * shape.i_segs + i) * c_count + c] += a * g * yv * wv;
                outputs.bar_y[edge * shape.j_segs + j] += a * g * xv * wv;
                bar_w[(edge * shape.k_segs + k) * c_count + c] += a * g * xv * yv;
            }
        }
    }
    for edge in 0..shape.edges {
        let row = w_mode.row(graph, edge);
        let mut sum = 0.0;
        for index in 0..row_len {
            sum += bar_w[edge * row_len + index] * w_prime[row * row_len + index];
        }
        outputs.bar_r[edge] = sum;
    }
    SplitReference { outputs, bar_w }
}

/// One dot product of equal-length vectors.
pub fn dot(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// Result of the local directional identity check.
pub struct DirectionalReport {
    pub lhs: f64,
    pub rhs: f64,
    pub difference: f64,
}

/// Check `dot(bar_M, delta M) = dot(bar_X, delta X) + dot(bar_Y, delta Y) +
/// dot(bar_r, delta r)` with `delta W[e] = W'[row(e)] * delta r[e]`.
///
/// `delta r` is indexed by physical edge even when two edges share a radial row:
/// the reference expands the shared radial row to per-edge `W` and `W'` first, so
/// an independent per-edge perturbation stays independent.
pub fn directional_identity<T: Elem>(
    graph: &Graph,
    shape: Shape,
    inputs: &Inputs<T>,
    w_mode: WMode,
    tangent: &Tangent<T>,
    outputs: &Outputs<T>,
) -> Result<DirectionalReport, String> {
    let x = to_f64_vec(&inputs.x);
    let y = to_f64_vec(&inputs.y);
    let w = to_f64_vec(&inputs.w);
    let w_prime = to_f64_vec(&inputs.w_prime);
    let bar_m = to_f64_vec(&inputs.bar_m);
    let dx = to_f64_vec(&tangent.x);
    let dy = to_f64_vec(&tangent.y);
    let dr = to_f64_vec(&tangent.r);
    let out = outputs.to_f64();
    let c_count = shape.channels;
    let row_len = shape.k_segs * c_count;

    let mut delta_m = vec![0.0; shape.nodes * shape.o_segs * c_count];
    for edge in 0..shape.edges {
        let src = graph.senders[edge] as usize;
        let dst = graph.receivers[edge] as usize;
        let row = w_mode.row(graph, edge);
        for path in PATHS {
            let i = path.i as usize;
            let j = path.j as usize;
            let k = path.k as usize;
            let o = path.o as usize;
            let a = path.coefficient;
            for c in 0..c_count {
                let xv = x[(src * shape.i_segs + i) * c_count + c];
                let yv = y[edge * shape.j_segs + j];
                let wv = w[row * row_len + k * c_count + c];
                let wp = w_prime[row * row_len + k * c_count + c];
                let dxv = dx[(src * shape.i_segs + i) * c_count + c];
                let dyv = dy[edge * shape.j_segs + j];
                let dw = wp * dr[edge];
                delta_m[(dst * shape.o_segs + o) * c_count + c] +=
                    a * (dxv * yv * wv + xv * dyv * wv + xv * yv * dw);
            }
        }
    }

    let lhs = dot(&bar_m, &delta_m);
    let rhs = dot(&out.bar_x, &dx) + dot(&out.bar_y, &dy) + dot(&out.bar_r, &dr);
    if !lhs.is_finite() || !rhs.is_finite() {
        return Err(format!(
            "non-finite directional identity: lhs {lhs:e}, rhs {rhs:e}"
        ));
    }
    Ok(DirectionalReport {
        lhs,
        rhs,
        difference: (lhs - rhs).abs(),
    })
}

/// Maximum absolute error, or an error if a value is not finite or exceeds
/// `tolerance` relative to `max(|expected|, 1)`.
pub fn check_vector(
    label: &str,
    actual: &[f64],
    expected: &[f64],
    tolerance: f64,
) -> Result<f64, String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{label}: length {} does not match expected length {}",
            actual.len(),
            expected.len()
        ));
    }
    let mut max_abs = 0.0f64;
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let absolute = (actual - expected).abs();
        max_abs = max_abs.max(absolute);
        if !absolute.is_finite() || absolute / expected.abs().max(1.0) > tolerance {
            return Err(format!(
                "{label}[{index}]: actual {actual:e}, reference {expected:e}, \
                 error {absolute:e} exceeds tolerance {tolerance:e} or is not finite"
            ));
        }
    }
    Ok(max_abs)
}

pub fn check_outputs(
    label: &str,
    actual: &Outputs<f64>,
    expected: &Outputs<f64>,
    tolerance: f64,
) -> Result<[f64; 3], String> {
    Ok([
        check_vector(
            &format!("{label} bar_X"),
            &actual.bar_x,
            &expected.bar_x,
            tolerance,
        )?,
        check_vector(
            &format!("{label} bar_Y"),
            &actual.bar_y,
            &expected.bar_y,
            tolerance,
        )?,
        check_vector(
            &format!("{label} bar_r"),
            &actual.bar_r,
            &expected.bar_r,
            tolerance,
        )?,
    ])
}

fn err(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// Build the sender `RunIndex` over the original physical edge ids.
pub fn sender_runs(graph: &Graph, shape: Shape) -> Result<RunIndex, String> {
    RunIndex::from_dest(&graph.senders, shape.nodes).map_err(err)
}

/// Which direct outputs to include in a descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputSelection {
    pub bar_x: bool,
    pub bar_y: bool,
    pub bar_r: bool,
}

impl OutputSelection {
    pub const ALL: Self = Self {
        bar_x: true,
        bar_y: true,
        bar_r: true,
    };
    pub const BAR_X: Self = Self {
        bar_x: true,
        bar_y: false,
        bar_r: false,
    };
    pub const BAR_Y: Self = Self {
        bar_x: false,
        bar_y: true,
        bar_r: false,
    };
    pub const BAR_R: Self = Self {
        bar_x: false,
        bar_y: false,
        bar_r: true,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputKind {
    X,
    Y,
    W,
    WPrime,
    BarM,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputKind {
    BarX,
    BarY,
    BarR,
}

fn needed_inputs(selection: OutputSelection) -> Vec<InputKind> {
    let mut inputs = Vec::new();
    if selection.bar_y || selection.bar_r {
        inputs.push(InputKind::X);
    }
    if selection.bar_x || selection.bar_r {
        inputs.push(InputKind::Y);
    }
    if selection.bar_x || selection.bar_y {
        inputs.push(InputKind::W);
    }
    if selection.bar_r {
        inputs.push(InputKind::WPrime);
    }
    if selection.bar_x || selection.bar_y || selection.bar_r {
        inputs.push(InputKind::BarM);
    }
    inputs
}

fn selected_outputs(selection: OutputSelection) -> Vec<OutputKind> {
    let mut outputs = Vec::new();
    if selection.bar_x {
        outputs.push(OutputKind::BarX);
    }
    if selection.bar_y {
        outputs.push(OutputKind::BarY);
    }
    if selection.bar_r {
        outputs.push(OutputKind::BarR);
    }
    outputs
}

fn input_layout_spec(kind: InputKind, shape: Shape, w_mode: WMode) -> ([usize; 3], [isize; 3]) {
    let c = shape.channels;
    match kind {
        InputKind::X => (
            [shape.nodes, shape.i_segs, c],
            [(shape.i_segs * c) as isize, c as isize, 1],
        ),
        InputKind::Y => (
            [shape.edges, shape.j_segs, 1],
            [shape.j_segs as isize, 1, 1],
        ),
        InputKind::W | InputKind::WPrime => (
            [w_mode.rows(shape), shape.k_segs, c],
            [(shape.k_segs * c) as isize, c as isize, 1],
        ),
        InputKind::BarM => (
            [shape.nodes, shape.o_segs, c],
            [(shape.o_segs * c) as isize, c as isize, 1],
        ),
    }
}

fn output_layout_spec(kind: OutputKind, shape: Shape) -> ([usize; 3], [isize; 3]) {
    let c = shape.channels;
    match kind {
        OutputKind::BarX => (
            [shape.nodes, shape.i_segs, c],
            [(shape.i_segs * c) as isize, c as isize, 1],
        ),
        OutputKind::BarY => (
            [shape.edges, shape.j_segs, 1],
            [shape.j_segs as isize, 1, 1],
        ),
        OutputKind::BarR => ([shape.edges, 1, 1], [1, 1, 1]),
    }
}

fn bar_w_layout_spec(shape: Shape) -> ([usize; 3], [isize; 3]) {
    let c = shape.channels;
    (
        [shape.edges, shape.k_segs, c],
        [(shape.k_segs * c) as isize, c as isize, 1],
    )
}

/// A compiled direct descriptor over the contiguous logical table.
#[derive(Clone, Debug)]
pub struct DirectPlan<T> {
    pub plan: SegPolyPlan<T>,
    pub selection: OutputSelection,
    pub w_mode: WMode,
}

/// Compile the direct VJP descriptor for `selection`.
///
/// With [`OutputSelection::ALL`] the three operations are emitted in order
/// `bar_X`, `bar_Y`, `bar_r`, each with `P` paths and path starts `0`, `P`, `2P`.
/// A smaller selection omits the unused operations and the inputs only those
/// operations used, so it performs less arithmetic and needs less scratch.
pub fn compile_direct<T: Elem>(
    shape: Shape,
    w_mode: WMode,
    selection: OutputSelection,
) -> Result<DirectPlan<T>, String> {
    let input_kinds = needed_inputs(selection);
    let output_kinds = selected_outputs(selection);
    if output_kinds.is_empty() {
        return Err("at least one output must be selected".to_owned());
    }
    let input_id = |kind: InputKind| -> Result<u32, String> {
        input_kinds
            .iter()
            .position(|known| *known == kind)
            .map(|index| index as u32)
            .ok_or_else(|| format!("input {kind:?} was not selected"))
    };
    let output_id = |kind: OutputKind| -> Result<u32, String> {
        output_kinds
            .iter()
            .position(|known| *known == kind)
            .map(|index| (input_kinds.len() + index) as u32)
            .ok_or_else(|| format!("output {kind:?} was not selected"))
    };

    let path_count = u32::try_from(PATHS.len()).map_err(|_| "path count exceeds u32".to_owned())?;
    let mut op_buffers: Vec<Vec<u32>> = Vec::with_capacity(output_kinds.len());
    let mut op_ranges: Vec<(u32, u32)> = Vec::with_capacity(output_kinds.len());
    let mut segments_owned: Vec<Vec<u32>> = Vec::new();
    let mut coefficients: Vec<f64> = Vec::new();
    let mut path_cursor = 0usize;

    for &kind in &output_kinds {
        let path_start =
            u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())?;
        match kind {
            OutputKind::BarX => {
                op_buffers.push(vec![
                    input_id(InputKind::BarM)?,
                    input_id(InputKind::Y)?,
                    input_id(InputKind::W)?,
                    output_id(OutputKind::BarX)?,
                ]);
                for path in PATHS {
                    segments_owned.push(vec![path.o, path.j, path.k, path.i]);
                    coefficients.push(path.coefficient);
                    path_cursor += 1;
                }
            }
            OutputKind::BarY => {
                op_buffers.push(vec![
                    input_id(InputKind::BarM)?,
                    input_id(InputKind::X)?,
                    input_id(InputKind::W)?,
                    output_id(OutputKind::BarY)?,
                ]);
                for path in PATHS {
                    segments_owned.push(vec![path.o, path.i, path.k, path.j]);
                    coefficients.push(path.coefficient);
                    path_cursor += 1;
                }
            }
            OutputKind::BarR => {
                op_buffers.push(vec![
                    input_id(InputKind::BarM)?,
                    input_id(InputKind::X)?,
                    input_id(InputKind::Y)?,
                    input_id(InputKind::WPrime)?,
                    output_id(OutputKind::BarR)?,
                ]);
                for path in PATHS {
                    segments_owned.push(vec![path.o, path.i, path.j, path.k, 0]);
                    coefficients.push(path.coefficient);
                    path_cursor += 1;
                }
            }
        }
        let emitted = u32::try_from(path_cursor)
            .map_err(|_| "path cursor exceeds u32".to_owned())?
            - path_start;
        if emitted != path_count {
            return Err(format!(
                "operation emitted {emitted} paths, expected {path_count}"
            ));
        }
        op_ranges.push((path_start, path_count));
    }

    let paths: Vec<Path<'_>> = segments_owned
        .iter()
        .zip(coefficients.iter())
        .map(|(segments, &coefficient)| Path {
            segments: segments.as_slice(),
            coefficient,
        })
        .collect();
    let operations: Vec<Operation<'_>> = op_buffers
        .iter()
        .zip(op_ranges.iter())
        .map(|(buffers, &(path_start, num_paths))| Operation {
            buffers: buffers.as_slice(),
            path_start,
            num_paths,
        })
        .collect();

    let input_meta: Vec<([usize; 3], [isize; 3])> = input_kinds
        .iter()
        .map(|&kind| input_layout_spec(kind, shape, w_mode))
        .collect();
    let output_meta: Vec<([usize; 3], [isize; 3])> = output_kinds
        .iter()
        .map(|&kind| output_layout_spec(kind, shape))
        .collect();
    let input_layouts: Vec<Layout<'_>> = input_meta
        .iter()
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();
    let output_layouts: Vec<Layout<'_>> = output_meta
        .iter()
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();

    let empty_i32: [i32; 0] = [];
    let mut mode_lists: Vec<Vec<IndexMode<'_>>> =
        Vec::with_capacity(input_kinds.len() + output_kinds.len());
    for kind in &input_kinds {
        let mode = match kind {
            InputKind::X | InputKind::BarM => IndexMode::Gather(&empty_i32),
            InputKind::Y => IndexMode::Batched,
            InputKind::W | InputKind::WPrime => match w_mode {
                WMode::Compact => IndexMode::Gather(&empty_i32),
                WMode::Batched => IndexMode::Batched,
            },
        };
        mode_lists.push(vec![mode]);
    }
    for kind in &output_kinds {
        let mode = match kind {
            OutputKind::BarX => IndexMode::Scatter(TopologySlot(0)),
            OutputKind::BarY | OutputKind::BarR => IndexMode::Batched,
        };
        mode_lists.push(vec![mode]);
    }
    let indexes: Vec<&[IndexMode<'_>]> = mode_lists.iter().map(Vec::as_slice).collect();

    let spec = Spec {
        num_batch_axes: 1,
        operations: &operations,
        paths: &paths,
        indexes: &indexes,
    };
    let plan = SegPolyPlan::<T>::compile(&spec, &input_layouts, &output_layouts).map_err(err)?;
    Ok(DirectPlan {
        plan,
        selection,
        w_mode,
    })
}

/// Execute a compiled direct plan. Outputs not selected at compile are never
/// passed to the executor and keep their previous contents.
// The arguments are the call's own live values; a struct would only move the list.
#[allow(clippy::too_many_arguments)]
pub fn execute_direct<T: Elem>(
    compiled: &DirectPlan<T>,
    shape: Shape,
    graph: &Graph,
    sender_runs: &RunIndex,
    inputs: &Inputs<T>,
    outputs: &mut Outputs<T>,
    scratch: &mut [T],
    exec: Exec<'_>,
    into: bool,
) -> Result<(), String> {
    let input_kinds = needed_inputs(compiled.selection);
    let x_meta = input_layout_spec(InputKind::X, shape, compiled.w_mode);
    let y_meta = input_layout_spec(InputKind::Y, shape, compiled.w_mode);
    let w_meta = input_layout_spec(InputKind::W, shape, compiled.w_mode);
    let wp_meta = input_layout_spec(InputKind::WPrime, shape, compiled.w_mode);
    let bm_meta = input_layout_spec(InputKind::BarM, shape, compiled.w_mode);

    let mut input_views: Vec<RawStridedRef<'_, T>> = Vec::with_capacity(input_kinds.len());
    for kind in &input_kinds {
        let view = match kind {
            InputKind::X => RawStridedRef::new(&inputs.x, &x_meta.0, &x_meta.1, 0),
            InputKind::Y => RawStridedRef::new(&inputs.y, &y_meta.0, &y_meta.1, 0),
            InputKind::W => RawStridedRef::new(&inputs.w, &w_meta.0, &w_meta.1, 0),
            InputKind::WPrime => RawStridedRef::new(&inputs.w_prime, &wp_meta.0, &wp_meta.1, 0),
            InputKind::BarM => RawStridedRef::new(&inputs.bar_m, &bm_meta.0, &bm_meta.1, 0),
        }
        .map_err(err)?;
        input_views.push(view);
    }

    let bx_meta = output_layout_spec(OutputKind::BarX, shape);
    let by_meta = output_layout_spec(OutputKind::BarY, shape);
    let br_meta = output_layout_spec(OutputKind::BarR, shape);
    let mut output_views: Vec<RawStridedMut<'_, T>> = Vec::new();
    if compiled.selection.bar_x {
        output_views
            .push(RawStridedMut::new(&mut outputs.bar_x, &bx_meta.0, &bx_meta.1, 0).map_err(err)?);
    }
    if compiled.selection.bar_y {
        output_views
            .push(RawStridedMut::new(&mut outputs.bar_y, &by_meta.0, &by_meta.1, 0).map_err(err)?);
    }
    if compiled.selection.bar_r {
        output_views
            .push(RawStridedMut::new(&mut outputs.bar_r, &br_meta.0, &br_meta.1, 0).map_err(err)?);
    }

    let mut mode_lists: Vec<Vec<IndexMode<'_>>> =
        Vec::with_capacity(input_kinds.len() + output_views.len());
    for kind in &input_kinds {
        let mode = match kind {
            InputKind::X => IndexMode::Gather(&graph.senders),
            InputKind::Y => IndexMode::Batched,
            InputKind::W | InputKind::WPrime => match compiled.w_mode {
                WMode::Compact => IndexMode::Gather(&graph.radial_rows),
                WMode::Batched => IndexMode::Batched,
            },
            InputKind::BarM => IndexMode::Gather(&graph.receivers),
        };
        mode_lists.push(vec![mode]);
    }
    if compiled.selection.bar_x {
        mode_lists.push(vec![IndexMode::Scatter(TopologySlot(0))]);
    }
    if compiled.selection.bar_y {
        mode_lists.push(vec![IndexMode::Batched]);
    }
    if compiled.selection.bar_r {
        mode_lists.push(vec![IndexMode::Batched]);
    }
    let indexes: Vec<&[IndexMode<'_>]> = mode_lists.iter().map(Vec::as_slice).collect();
    let topologies: Vec<&RunIndex> = if compiled.selection.bar_x {
        vec![sender_runs]
    } else {
        Vec::new()
    };

    let result = if into {
        compiled.plan.execute_into(
            &mut output_views,
            &input_views,
            &indexes,
            &topologies,
            scratch,
            exec,
        )
    } else {
        compiled.plan.execute_acc(
            &mut output_views,
            &input_views,
            &indexes,
            &topologies,
            scratch,
            exec,
        )
    };
    result.map_err(err)
}

/// Outputs of the split descriptor: `bar_X`, `bar_Y` and the per-edge `bar_W`.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitBarWOutputs<T> {
    pub bar_x: Vec<T>,
    pub bar_y: Vec<T>,
    pub bar_w: Vec<T>,
}

impl<T: Elem> SplitBarWOutputs<T> {
    pub fn zeros(shape: Shape) -> Self {
        let zero = T::from_f64(0.0);
        Self {
            bar_x: vec![zero; shape.nodes * shape.i_segs * shape.channels],
            bar_y: vec![zero; shape.edges * shape.j_segs],
            bar_w: vec![zero; shape.edges * shape.k_segs * shape.channels],
        }
    }
}

/// A compiled split descriptor: the existing multi-output `bar_W` program.
#[derive(Clone, Debug)]
pub struct SplitBarWPlan<T> {
    pub plan: SegPolyPlan<T>,
    pub w_mode: WMode,
}

/// Compile the split descriptor (`bar_X`, `bar_Y`, `bar_W`).
pub fn compile_split_bar_w<T: Elem>(
    shape: Shape,
    w_mode: WMode,
) -> Result<SplitBarWPlan<T>, String> {
    // Inputs [X, Y, W, bar_M], outputs [bar_X, bar_Y, bar_W].
    const X: u32 = 0;
    const Y: u32 = 1;
    const W: u32 = 2;
    const BAR_M: u32 = 3;
    const BAR_X: u32 = 4;
    const BAR_Y: u32 = 5;
    const BAR_W: u32 = 6;
    let path_count = u32::try_from(PATHS.len()).map_err(|_| "path count exceeds u32".to_owned())?;
    let mut op_buffers: Vec<Vec<u32>> = Vec::new();
    let mut op_ranges: Vec<(u32, u32)> = Vec::new();
    let mut segments_owned: Vec<Vec<u32>> = Vec::new();
    let mut coefficients: Vec<f64> = Vec::new();
    let mut path_cursor = 0usize;

    op_buffers.push(vec![BAR_M, Y, W, BAR_X]);
    for path in PATHS {
        segments_owned.push(vec![path.o, path.j, path.k, path.i]);
        coefficients.push(path.coefficient);
        path_cursor += 1;
    }
    let start =
        u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())? - path_count;
    op_ranges.push((start, path_count));

    op_buffers.push(vec![BAR_M, X, W, BAR_Y]);
    let start = u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())?;
    for path in PATHS {
        segments_owned.push(vec![path.o, path.i, path.k, path.j]);
        coefficients.push(path.coefficient);
        path_cursor += 1;
    }
    op_ranges.push((start, path_count));

    op_buffers.push(vec![BAR_M, X, Y, BAR_W]);
    let start = u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())?;
    for path in PATHS {
        segments_owned.push(vec![path.o, path.i, path.j, path.k]);
        coefficients.push(path.coefficient);
        path_cursor += 1;
    }
    op_ranges.push((start, path_count));
    if path_cursor != 3 * PATHS.len() {
        return Err(format!(
            "split descriptor emitted {path_cursor} paths, expected {}",
            3 * PATHS.len()
        ));
    }

    let paths: Vec<Path<'_>> = segments_owned
        .iter()
        .zip(coefficients.iter())
        .map(|(segments, &coefficient)| Path {
            segments: segments.as_slice(),
            coefficient,
        })
        .collect();
    let operations: Vec<Operation<'_>> = op_buffers
        .iter()
        .zip(op_ranges.iter())
        .map(|(buffers, &(path_start, num_paths))| Operation {
            buffers: buffers.as_slice(),
            path_start,
            num_paths,
        })
        .collect();

    let input_meta = [
        input_layout_spec(InputKind::X, shape, w_mode),
        input_layout_spec(InputKind::Y, shape, w_mode),
        input_layout_spec(InputKind::W, shape, w_mode),
        input_layout_spec(InputKind::BarM, shape, w_mode),
    ];
    let output_meta = [
        output_layout_spec(OutputKind::BarX, shape),
        output_layout_spec(OutputKind::BarY, shape),
        bar_w_layout_spec(shape),
    ];
    let input_layouts: Vec<Layout<'_>> = input_meta
        .iter()
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();
    let output_layouts: Vec<Layout<'_>> = output_meta
        .iter()
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();

    let empty_i32: [i32; 0] = [];
    let w_mode_index = match w_mode {
        WMode::Compact => IndexMode::Gather(&empty_i32),
        WMode::Batched => IndexMode::Batched,
    };
    let mode_lists: Vec<Vec<IndexMode<'_>>> = vec![
        vec![IndexMode::Gather(&empty_i32)],
        vec![IndexMode::Batched],
        vec![w_mode_index],
        vec![IndexMode::Gather(&empty_i32)],
        vec![IndexMode::Scatter(TopologySlot(0))],
        vec![IndexMode::Batched],
        vec![IndexMode::Batched],
    ];
    let indexes: Vec<&[IndexMode<'_>]> = mode_lists.iter().map(Vec::as_slice).collect();
    let spec = Spec {
        num_batch_axes: 1,
        operations: &operations,
        paths: &paths,
        indexes: &indexes,
    };
    let plan = SegPolyPlan::<T>::compile(&spec, &input_layouts, &output_layouts).map_err(err)?;
    Ok(SplitBarWPlan { plan, w_mode })
}

/// Execute the split descriptor.
// The arguments are the call's own live values; a struct would only move the list.
#[allow(clippy::too_many_arguments)]
pub fn execute_split_bar_w<T: Elem>(
    compiled: &SplitBarWPlan<T>,
    shape: Shape,
    graph: &Graph,
    sender_runs: &RunIndex,
    inputs: &Inputs<T>,
    outputs: &mut SplitBarWOutputs<T>,
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), String> {
    let x_meta = input_layout_spec(InputKind::X, shape, compiled.w_mode);
    let y_meta = input_layout_spec(InputKind::Y, shape, compiled.w_mode);
    let w_meta = input_layout_spec(InputKind::W, shape, compiled.w_mode);
    let bm_meta = input_layout_spec(InputKind::BarM, shape, compiled.w_mode);
    let bx_meta = output_layout_spec(OutputKind::BarX, shape);
    let by_meta = output_layout_spec(OutputKind::BarY, shape);
    let bw_meta = bar_w_layout_spec(shape);

    let input_views = [
        RawStridedRef::new(&inputs.x, &x_meta.0, &x_meta.1, 0).map_err(err)?,
        RawStridedRef::new(&inputs.y, &y_meta.0, &y_meta.1, 0).map_err(err)?,
        RawStridedRef::new(&inputs.w, &w_meta.0, &w_meta.1, 0).map_err(err)?,
        RawStridedRef::new(&inputs.bar_m, &bm_meta.0, &bm_meta.1, 0).map_err(err)?,
    ];
    let mut output_views = [
        RawStridedMut::new(&mut outputs.bar_x, &bx_meta.0, &bx_meta.1, 0).map_err(err)?,
        RawStridedMut::new(&mut outputs.bar_y, &by_meta.0, &by_meta.1, 0).map_err(err)?,
        RawStridedMut::new(&mut outputs.bar_w, &bw_meta.0, &bw_meta.1, 0).map_err(err)?,
    ];

    let w_mode_index = match compiled.w_mode {
        WMode::Compact => IndexMode::Gather(&graph.radial_rows),
        WMode::Batched => IndexMode::Batched,
    };
    let mode_lists: Vec<Vec<IndexMode<'_>>> = vec![
        vec![IndexMode::Gather(&graph.senders)],
        vec![IndexMode::Batched],
        vec![w_mode_index],
        vec![IndexMode::Gather(&graph.receivers)],
        vec![IndexMode::Scatter(TopologySlot(0))],
        vec![IndexMode::Batched],
        vec![IndexMode::Batched],
    ];
    let indexes: Vec<&[IndexMode<'_>]> = mode_lists.iter().map(Vec::as_slice).collect();
    compiled
        .plan
        .execute_into(
            &mut output_views,
            &input_views,
            &indexes,
            &[sender_runs],
            scratch,
            exec,
        )
        .map_err(err)
}

/// Contract the split descriptor's per-edge `bar_W` with `W'` for that same
/// physical edge. This is the "followed by dot" step; it is done per edge before
/// any radial sharing reduction.
pub fn contract_bar_w<T: Elem>(
    graph: &Graph,
    shape: Shape,
    inputs: &Inputs<T>,
    w_mode: WMode,
    bar_w: &[T],
    bar_r: &mut [T],
) -> Result<(), String> {
    let row_len = shape.k_segs * shape.channels;
    if bar_w.len() != shape.edges * row_len {
        return Err(format!(
            "bar_W has {} elements, expected {}",
            bar_w.len(),
            shape.edges * row_len
        ));
    }
    if bar_r.len() != shape.edges {
        return Err(format!(
            "bar_r has {} elements, expected {}",
            bar_r.len(),
            shape.edges
        ));
    }
    if inputs.w_prime.len() != w_mode.rows(shape) * row_len {
        return Err(format!(
            "W' has {} elements, expected {}",
            inputs.w_prime.len(),
            w_mode.rows(shape) * row_len
        ));
    }
    for edge in 0..shape.edges {
        let row = w_mode.row(graph, edge);
        let mut sum = T::from_f64(0.0);
        for index in 0..row_len {
            sum = sum + bar_w[edge * row_len + index] * inputs.w_prime[row * row_len + index];
        }
        bar_r[edge] = sum;
    }
    Ok(())
}

/// One block of the mixed-stride split `X` layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSpec {
    pub start: usize,
    pub len: usize,
    pub dims: [usize; 3],
    pub strides: [isize; 3],
    pub storage_len: usize,
}

fn storage_len(dims: [usize; 3], strides: [isize; 3]) -> usize {
    if dims.contains(&0) {
        return 0;
    }
    let mut max_offset = 0isize;
    for (&dim, &stride) in dims.iter().zip(strides.iter()) {
        max_offset += (dim as isize - 1) * stride;
    }
    (max_offset + 1) as usize
}

/// Split the `X` segment axis into two views with different strides. Block 0 is
/// contiguous; block 1 has a gap between segments, so the two views cannot be
/// one strided view of `X`.
pub fn x_blocks(shape: Shape) -> Result<[BlockSpec; 2], String> {
    if shape.i_segs < 2 {
        return Err(format!(
            "split X views need at least two segments, got {}",
            shape.i_segs
        ));
    }
    let split = 1usize;
    let ranges = [(0usize, split), (split, shape.i_segs)];
    let mut blocks = [BlockSpec {
        start: 0,
        len: 0,
        dims: [0; 3],
        strides: [0; 3],
        storage_len: 0,
    }; 2];
    for (index, (start, end)) in ranges.into_iter().enumerate() {
        let len = end - start;
        let c = shape.channels;
        let dims = [shape.nodes, len, c];
        let strides = if index == 0 {
            [(len * c) as isize, c as isize, 1]
        } else {
            let segment_stride = (2 * c) as isize;
            let batch_stride = len as isize * segment_stride;
            [batch_stride, segment_stride, 1]
        };
        blocks[index] = BlockSpec {
            start,
            len,
            dims,
            strides,
            storage_len: storage_len(dims, strides),
        };
    }
    Ok(blocks)
}

/// Inputs of the split-view descriptor: `X` is two views with different strides,
/// the other inputs match the contiguous table.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitInputs<T> {
    pub x0: Vec<T>,
    pub x1: Vec<T>,
    pub y: Vec<T>,
    pub w: Vec<T>,
    pub w_prime: Vec<T>,
    pub bar_m: Vec<T>,
}

/// Move logical `X` into the two mixed-stride views.
pub fn split_inputs<T: Elem>(logical: &Inputs<T>, shape: Shape) -> Result<SplitInputs<T>, String> {
    let blocks = x_blocks(shape)?;
    let zero = T::from_f64(0.0);
    let mut x0 = vec![zero; blocks[0].storage_len];
    let mut x1 = vec![zero; blocks[1].storage_len];
    for (index, storage) in [&mut x0, &mut x1].into_iter().enumerate() {
        let block = blocks[index];
        for node in 0..shape.nodes {
            for local in 0..block.len {
                for c in 0..shape.channels {
                    let logical_index =
                        (node * shape.i_segs + block.start + local) * shape.channels + c;
                    let offset = node as isize * block.strides[0]
                        + local as isize * block.strides[1]
                        + c as isize * block.strides[2];
                    storage[offset as usize] = logical.x[logical_index];
                }
            }
        }
    }
    Ok(SplitInputs {
        x0,
        x1,
        y: logical.y.clone(),
        w: logical.w.clone(),
        w_prime: logical.w_prime.clone(),
        bar_m: logical.bar_m.clone(),
    })
}

/// Outputs of the split-view descriptor: two nonoverlapping `bar_X` views sharing
/// the sender topology slot, plus `bar_Y` and `bar_r`.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitOutputs<T> {
    pub bar_x0: Vec<T>,
    pub bar_x1: Vec<T>,
    pub bar_y: Vec<T>,
    pub bar_r: Vec<T>,
}

impl<T: Elem> SplitOutputs<T> {
    pub fn zeros(shape: Shape) -> Result<Self, String> {
        let blocks = x_blocks(shape)?;
        let zero = T::from_f64(0.0);
        Ok(Self {
            bar_x0: vec![zero; blocks[0].storage_len],
            bar_x1: vec![zero; blocks[1].storage_len],
            bar_y: vec![zero; shape.edges * shape.j_segs],
            bar_r: vec![zero; shape.edges],
        })
    }

    /// Gather the two mixed-stride `bar_X` views back into the logical table.
    pub fn to_logical(&self, shape: Shape) -> Result<Outputs<T>, String> {
        let blocks = x_blocks(shape)?;
        let mut bar_x = vec![T::from_f64(0.0); shape.nodes * shape.i_segs * shape.channels];
        for (index, storage) in [&self.bar_x0, &self.bar_x1].into_iter().enumerate() {
            let block = blocks[index];
            for node in 0..shape.nodes {
                for local in 0..block.len {
                    for c in 0..shape.channels {
                        let logical_index =
                            (node * shape.i_segs + block.start + local) * shape.channels + c;
                        let offset = node as isize * block.strides[0]
                            + local as isize * block.strides[1]
                            + c as isize * block.strides[2];
                        bar_x[logical_index] = storage[offset as usize];
                    }
                }
            }
        }
        Ok(Outputs {
            bar_x,
            bar_y: self.bar_y.clone(),
            bar_r: self.bar_r.clone(),
        })
    }
}

/// A compiled split-view descriptor.
#[derive(Clone, Debug)]
pub struct SplitPlan<T> {
    pub plan: SegPolyPlan<T>,
    pub w_mode: WMode,
}

/// Compile the split-view descriptor: `X0`/`X1`, matching `bar_X0`/`bar_X1`,
/// paths partitioned by block and segment/buffer ids remapped. Both `bar_X`
/// outputs name `TopologySlot(0)`.
pub fn compile_split_views<T: Elem>(shape: Shape, w_mode: WMode) -> Result<SplitPlan<T>, String> {
    let blocks = x_blocks(shape)?;
    // Inputs: X0, X1, Y, W, W', bar_M. Outputs: bar_X0, bar_X1, bar_Y, bar_r.
    const X0: u32 = 0;
    const X1: u32 = 1;
    const Y: u32 = 2;
    const W: u32 = 3;
    const W_PRIME: u32 = 4;
    const BAR_M: u32 = 5;
    const BAR_X0: u32 = 6;
    const BAR_X1: u32 = 7;
    const BAR_Y: u32 = 8;
    const BAR_R: u32 = 9;

    let paths_by_block: Vec<Vec<usize>> = blocks
        .iter()
        .map(|block| {
            PATHS
                .iter()
                .enumerate()
                .filter(|(_, path)| {
                    let i = path.i as usize;
                    i >= block.start && i < block.start + block.len
                })
                .map(|(index, _)| index)
                .collect()
        })
        .collect();
    if paths_by_block.iter().any(Vec::is_empty) {
        return Err("every X block needs at least one path".to_owned());
    }

    let mut op_buffers: Vec<Vec<u32>> = Vec::new();
    let mut op_ranges: Vec<(u32, u32)> = Vec::new();
    let mut segments_owned: Vec<Vec<u32>> = Vec::new();
    let mut coefficients: Vec<f64> = Vec::new();
    let mut path_cursor = 0usize;

    // bar_X block operations.
    for (index, block) in blocks.iter().enumerate() {
        let path_start =
            u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())?;
        let out_buffer = if index == 0 { BAR_X0 } else { BAR_X1 };
        op_buffers.push(vec![BAR_M, Y, W, out_buffer]);
        for &path_index in &paths_by_block[index] {
            let path = PATHS[path_index];
            let local_i = u32::try_from(path.i as usize - block.start)
                .map_err(|_| "segment id exceeds u32".to_owned())?;
            segments_owned.push(vec![path.o, path.j, path.k, local_i]);
            coefficients.push(path.coefficient);
            path_cursor += 1;
        }
        let count = u32::try_from(path_cursor).map_err(|_| "path count exceeds u32".to_owned())?
            - path_start;
        op_ranges.push((path_start, count));
    }

    // bar_Y block operations: both write the same batched output.
    for (index, block) in blocks.iter().enumerate() {
        let path_start =
            u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())?;
        let x_buffer = if index == 0 { X0 } else { X1 };
        op_buffers.push(vec![BAR_M, x_buffer, W, BAR_Y]);
        for &path_index in &paths_by_block[index] {
            let path = PATHS[path_index];
            let local_i = u32::try_from(path.i as usize - block.start)
                .map_err(|_| "segment id exceeds u32".to_owned())?;
            segments_owned.push(vec![path.o, local_i, path.k, path.j]);
            coefficients.push(path.coefficient);
            path_cursor += 1;
        }
        let count = u32::try_from(path_cursor).map_err(|_| "path count exceeds u32".to_owned())?
            - path_start;
        op_ranges.push((path_start, count));
    }

    // bar_r block operations: both write the same scalar-per-edge output.
    for (index, block) in blocks.iter().enumerate() {
        let path_start =
            u32::try_from(path_cursor).map_err(|_| "path start exceeds u32".to_owned())?;
        let x_buffer = if index == 0 { X0 } else { X1 };
        op_buffers.push(vec![BAR_M, x_buffer, Y, W_PRIME, BAR_R]);
        for &path_index in &paths_by_block[index] {
            let path = PATHS[path_index];
            let local_i = u32::try_from(path.i as usize - block.start)
                .map_err(|_| "segment id exceeds u32".to_owned())?;
            segments_owned.push(vec![path.o, local_i, path.j, path.k, 0]);
            coefficients.push(path.coefficient);
            path_cursor += 1;
        }
        let count = u32::try_from(path_cursor).map_err(|_| "path count exceeds u32".to_owned())?
            - path_start;
        op_ranges.push((path_start, count));
    }

    let paths: Vec<Path<'_>> = segments_owned
        .iter()
        .zip(coefficients.iter())
        .map(|(segments, &coefficient)| Path {
            segments: segments.as_slice(),
            coefficient,
        })
        .collect();
    let operations: Vec<Operation<'_>> = op_buffers
        .iter()
        .zip(op_ranges.iter())
        .map(|(buffers, &(path_start, num_paths))| Operation {
            buffers: buffers.as_slice(),
            path_start,
            num_paths,
        })
        .collect();

    let y_meta = input_layout_spec(InputKind::Y, shape, w_mode);
    let w_meta = input_layout_spec(InputKind::W, shape, w_mode);
    let wp_meta = input_layout_spec(InputKind::WPrime, shape, w_mode);
    let bm_meta = input_layout_spec(InputKind::BarM, shape, w_mode);
    let by_meta = output_layout_spec(OutputKind::BarY, shape);
    let br_meta = output_layout_spec(OutputKind::BarR, shape);
    let input_meta = [
        (blocks[0].dims, blocks[0].strides),
        (blocks[1].dims, blocks[1].strides),
        y_meta,
        w_meta,
        wp_meta,
        bm_meta,
    ];
    let output_meta = [
        (blocks[0].dims, blocks[0].strides),
        (blocks[1].dims, blocks[1].strides),
        by_meta,
        br_meta,
    ];
    let input_layouts: Vec<Layout<'_>> = input_meta
        .iter()
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();
    let output_layouts: Vec<Layout<'_>> = output_meta
        .iter()
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();

    let empty_i32: [i32; 0] = [];
    let w_mode_index = match w_mode {
        WMode::Compact => IndexMode::Gather(&empty_i32),
        WMode::Batched => IndexMode::Batched,
    };
    let mode_lists: Vec<Vec<IndexMode<'_>>> = vec![
        vec![IndexMode::Gather(&empty_i32)],
        vec![IndexMode::Gather(&empty_i32)],
        vec![IndexMode::Batched],
        vec![w_mode_index],
        match w_mode {
            WMode::Compact => vec![IndexMode::Gather(&empty_i32)],
            WMode::Batched => vec![IndexMode::Batched],
        },
        vec![IndexMode::Gather(&empty_i32)],
        vec![IndexMode::Scatter(TopologySlot(0))],
        vec![IndexMode::Scatter(TopologySlot(0))],
        vec![IndexMode::Batched],
        vec![IndexMode::Batched],
    ];
    let indexes: Vec<&[IndexMode<'_>]> = mode_lists.iter().map(Vec::as_slice).collect();
    let spec = Spec {
        num_batch_axes: 1,
        operations: &operations,
        paths: &paths,
        indexes: &indexes,
    };
    let plan = SegPolyPlan::<T>::compile(&spec, &input_layouts, &output_layouts).map_err(err)?;
    Ok(SplitPlan { plan, w_mode })
}

/// Execute the split-view descriptor.
// The arguments are the call's own live values; a struct would only move the list.
#[allow(clippy::too_many_arguments)]
pub fn execute_split_views<T: Elem>(
    compiled: &SplitPlan<T>,
    shape: Shape,
    graph: &Graph,
    sender_runs: &RunIndex,
    inputs: &SplitInputs<T>,
    outputs: &mut SplitOutputs<T>,
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), String> {
    let blocks = x_blocks(shape)?;
    let y_meta = input_layout_spec(InputKind::Y, shape, compiled.w_mode);
    let w_meta = input_layout_spec(InputKind::W, shape, compiled.w_mode);
    let wp_meta = input_layout_spec(InputKind::WPrime, shape, compiled.w_mode);
    let bm_meta = input_layout_spec(InputKind::BarM, shape, compiled.w_mode);
    let by_meta = output_layout_spec(OutputKind::BarY, shape);
    let br_meta = output_layout_spec(OutputKind::BarR, shape);

    let input_views = [
        RawStridedRef::new(&inputs.x0, &blocks[0].dims, &blocks[0].strides, 0).map_err(err)?,
        RawStridedRef::new(&inputs.x1, &blocks[1].dims, &blocks[1].strides, 0).map_err(err)?,
        RawStridedRef::new(&inputs.y, &y_meta.0, &y_meta.1, 0).map_err(err)?,
        RawStridedRef::new(&inputs.w, &w_meta.0, &w_meta.1, 0).map_err(err)?,
        RawStridedRef::new(&inputs.w_prime, &wp_meta.0, &wp_meta.1, 0).map_err(err)?,
        RawStridedRef::new(&inputs.bar_m, &bm_meta.0, &bm_meta.1, 0).map_err(err)?,
    ];
    let mut output_views = [
        RawStridedMut::new(&mut outputs.bar_x0, &blocks[0].dims, &blocks[0].strides, 0)
            .map_err(err)?,
        RawStridedMut::new(&mut outputs.bar_x1, &blocks[1].dims, &blocks[1].strides, 0)
            .map_err(err)?,
        RawStridedMut::new(&mut outputs.bar_y, &by_meta.0, &by_meta.1, 0).map_err(err)?,
        RawStridedMut::new(&mut outputs.bar_r, &br_meta.0, &br_meta.1, 0).map_err(err)?,
    ];

    let w_mode_index = match compiled.w_mode {
        WMode::Compact => IndexMode::Gather(&graph.radial_rows),
        WMode::Batched => IndexMode::Batched,
    };
    let wp_mode_index = match compiled.w_mode {
        WMode::Compact => IndexMode::Gather(&graph.radial_rows),
        WMode::Batched => IndexMode::Batched,
    };
    let mode_lists: Vec<Vec<IndexMode<'_>>> = vec![
        vec![IndexMode::Gather(&graph.senders)],
        vec![IndexMode::Gather(&graph.senders)],
        vec![IndexMode::Batched],
        vec![w_mode_index],
        vec![wp_mode_index],
        vec![IndexMode::Gather(&graph.receivers)],
        vec![IndexMode::Scatter(TopologySlot(0))],
        vec![IndexMode::Scatter(TopologySlot(0))],
        vec![IndexMode::Batched],
        vec![IndexMode::Batched],
    ];
    let indexes: Vec<&[IndexMode<'_>]> = mode_lists.iter().map(Vec::as_slice).collect();
    compiled
        .plan
        .execute_into(
            &mut output_views,
            &input_views,
            &indexes,
            &[sender_runs],
            scratch,
            exec,
        )
        .map_err(err)
}

/// Summary of one successful [`verify`] run.
pub struct Report {
    pub max_errors_direct: [f64; 3],
    pub max_errors_split: [f64; 3],
    pub max_errors_split_views: [f64; 3],
    pub directional: DirectionalReport,
    pub directional_zero: DirectionalReport,
    pub direct_macs: usize,
    pub bar_x_macs: usize,
    pub bar_y_macs: usize,
    pub bar_r_macs: usize,
    pub direct_scratch_elems: usize,
    pub split_scratch_elems: usize,
    pub split_bar_w_elems: usize,
    pub w_prime_elems: usize,
    pub sender_runs_permuted: bool,
    pub duplicate_radial_pair: (usize, usize),
    pub duplicate_radial_bar_r_separate: bool,
    pub subset_outputs_unwritten: bool,
}

fn check_directional(
    label: &str,
    report: DirectionalReport,
    tolerance: f64,
) -> Result<DirectionalReport, String> {
    let scale = report.lhs.abs().max(report.rhs.abs()).max(1.0);
    if report.difference / scale > tolerance {
        return Err(format!(
            "{label}: dot(bar_M, delta M) = {:e}, dot(bar_X, delta X) + \
             dot(bar_Y, delta Y) + dot(bar_r, delta r) = {:e}, difference {:e} \
             exceeds tolerance {tolerance:e}",
            report.lhs, report.rhs, report.difference
        ));
    }
    Ok(report)
}

/// Run the whole example contract on the deterministic fixture.
pub fn verify() -> Result<Report, String> {
    let shape = SHAPE;
    let graph_a = graph(&EDGE_ORDER_A);
    let sender_runs = sender_runs(&graph_a, shape)?;
    let inputs = inputs::<f64>(&graph_a, shape, WMode::Compact);

    let reference = reference_direct::<f64>(&graph_a, shape, &inputs, WMode::Compact);
    let split_reference = reference_split::<f64>(&graph_a, shape, &inputs, WMode::Compact);
    let max_errors_split_reference = check_outputs(
        "split reference vs direct reference",
        &split_reference.outputs,
        &reference,
        TOLERANCE_F64,
    )?;
    if max_errors_split_reference
        .iter()
        .any(|&error| error > TOLERANCE_F64)
    {
        return Err("the split and direct scalar references disagree".to_owned());
    }

    let direct_plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::ALL)?;
    let direct_scratch_elems = direct_plan.plan.scratch_len(1, shape.edges.max(1));
    let mut direct_scratch = vec![0.0f64; direct_scratch_elems];
    let mut outputs = Outputs::zeros(shape);
    execute_direct(
        &direct_plan,
        shape,
        &graph_a,
        &sender_runs,
        &inputs,
        &mut outputs,
        &mut direct_scratch,
        Exec::serial(),
        true,
    )?;
    let max_errors_direct = check_outputs("direct plan", &outputs, &reference, TOLERANCE_F64)?;

    // Missing sender (node 5) owns an empty run and receives a zero row.
    let missing = 5usize;
    if sender_runs.ptr()[missing] != sender_runs.ptr()[missing + 1] {
        return Err("the fixture graph must have a missing sender at node 5".to_owned());
    }
    let row = &outputs.bar_x
        [missing * shape.i_segs * shape.channels..(missing + 1) * shape.i_segs * shape.channels];
    if row.iter().any(|&value| value != 0.0) {
        return Err("a missing sender received a non-zero bar_X row".to_owned());
    }

    let split_plan = compile_split_bar_w::<f64>(shape, WMode::Compact)?;
    let split_scratch_elems = split_plan.plan.scratch_len(1, shape.edges.max(1));
    let mut split_scratch = vec![0.0f64; split_scratch_elems];
    let mut split_outputs = SplitBarWOutputs::zeros(shape);
    execute_split_bar_w(
        &split_plan,
        shape,
        &graph_a,
        &sender_runs,
        &inputs,
        &mut split_outputs,
        &mut split_scratch,
        Exec::serial(),
    )?;
    let mut split_logical = Outputs {
        bar_x: split_outputs.bar_x.clone(),
        bar_y: split_outputs.bar_y.clone(),
        bar_r: vec![0.0; shape.edges],
    };
    contract_bar_w(
        &graph_a,
        shape,
        &inputs,
        WMode::Compact,
        &split_outputs.bar_w,
        &mut split_logical.bar_r,
    )?;
    check_vector(
        "split bar_W",
        &split_outputs.bar_w,
        &split_reference.bar_w,
        TOLERANCE_F64,
    )?;
    let max_errors_split = check_outputs("split plan", &split_logical, &reference, TOLERANCE_F64)?;

    let split_view_plan = compile_split_views::<f64>(shape, WMode::Compact)?;
    let split_view_scratch_elems = split_view_plan.plan.scratch_len(1, shape.edges.max(1));
    let mut split_view_scratch = vec![0.0f64; split_view_scratch_elems];
    let split_inputs = split_inputs(&inputs, shape)?;
    let mut split_view_outputs = SplitOutputs::zeros(shape)?;
    execute_split_views(
        &split_view_plan,
        shape,
        &graph_a,
        &sender_runs,
        &split_inputs,
        &mut split_view_outputs,
        &mut split_view_scratch,
        Exec::serial(),
    )?;
    let split_view_logical = split_view_outputs.to_logical(shape)?;
    let max_errors_split_views = check_outputs(
        "split view plan",
        &split_view_logical,
        &reference,
        TOLERANCE_F64,
    )?;

    let tangent = tangent::<f64>(shape);
    let directional = check_directional(
        "directional identity",
        directional_identity(&graph_a, shape, &inputs, WMode::Compact, &tangent, &outputs)?,
        DIRECTIONAL_TOLERANCE_F64,
    )?;
    let zero = zero_tangent::<f64>(shape);
    let directional_zero = check_directional(
        "zero directional identity",
        directional_identity(&graph_a, shape, &inputs, WMode::Compact, &zero, &outputs)?,
        DIRECTIONAL_TOLERANCE_F64,
    )?;
    if directional_zero.lhs != 0.0 || directional_zero.rhs != 0.0 {
        return Err("the zero tangent did not give a zero identity".to_owned());
    }

    // Two edges with identical W/W' (same radial row) but different angular Y
    // must keep separate bar_r values.
    let duplicate_radial_pair = (0usize, 8usize);
    if graph_a.radial_rows[duplicate_radial_pair.0] != graph_a.radial_rows[duplicate_radial_pair.1]
    {
        return Err("the duplicate-radial pair must share a radial row".to_owned());
    }
    let y_row = |edge: usize| {
        let start = edge * shape.j_segs;
        &inputs.y[start..start + shape.j_segs]
    };
    if y_row(duplicate_radial_pair.0) == y_row(duplicate_radial_pair.1) {
        return Err("the duplicate-radial pair must have different angular values".to_owned());
    }
    if outputs.bar_r[duplicate_radial_pair.0] == outputs.bar_r[duplicate_radial_pair.1] {
        return Err("two edges sharing W must keep independent bar_r values".to_owned());
    }

    // Smaller descriptors: arithmetic drops, and omitted outputs are not written.
    let bar_x_plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::BAR_X)?;
    let bar_y_plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::BAR_Y)?;
    let bar_r_plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::BAR_R)?;
    let direct_macs = direct_plan.plan.macs(shape.edges);
    let bar_x_macs = bar_x_plan.plan.macs(shape.edges);
    let bar_y_macs = bar_y_plan.plan.macs(shape.edges);
    let bar_r_macs = bar_r_plan.plan.macs(shape.edges);
    if !(bar_x_macs < direct_macs && bar_y_macs < direct_macs && bar_r_macs < direct_macs) {
        return Err("omitting an output did not remove its arithmetic".to_owned());
    }
    let mut subset_outputs_unwritten = true;
    for (plan, which) in [
        (&bar_x_plan, OutputSelection::BAR_X),
        (&bar_y_plan, OutputSelection::BAR_Y),
        (&bar_r_plan, OutputSelection::BAR_R),
    ] {
        let mut canary = Outputs::<f64>::filled(shape, 42.0);
        let mut scratch = vec![0.0f64; plan.plan.scratch_len(1, shape.edges.max(1))];
        execute_direct(
            plan,
            shape,
            &graph_a,
            &sender_runs,
            &inputs,
            &mut canary,
            &mut scratch,
            Exec::serial(),
            true,
        )?;
        if !which.bar_x && canary.bar_x.iter().any(|&value| value != 42.0) {
            subset_outputs_unwritten = false;
        }
        if which.bar_x {
            check_vector("bar_X only", &canary.bar_x, &reference.bar_x, TOLERANCE_F64)?;
        }
        if !which.bar_y && canary.bar_y.iter().any(|&value| value != 42.0) {
            subset_outputs_unwritten = false;
        }
        if which.bar_y {
            check_vector("bar_Y only", &canary.bar_y, &reference.bar_y, TOLERANCE_F64)?;
        }
        if !which.bar_r && canary.bar_r.iter().any(|&value| value != 42.0) {
            subset_outputs_unwritten = false;
        }
        if which.bar_r {
            check_vector("bar_r only", &canary.bar_r, &reference.bar_r, TOLERANCE_F64)?;
        }
    }
    if !subset_outputs_unwritten {
        return Err("an unrequested gradient received writes".to_owned());
    }

    Ok(Report {
        max_errors_direct,
        max_errors_split,
        max_errors_split_views,
        directional,
        directional_zero,
        direct_macs,
        bar_x_macs,
        bar_y_macs,
        bar_r_macs,
        direct_scratch_elems,
        split_scratch_elems,
        split_bar_w_elems: shape.edges * shape.k_segs * shape.channels,
        w_prime_elems: inputs.w_prime.len(),
        sender_runs_permuted: sender_runs.perm().is_some(),
        duplicate_radial_pair,
        duplicate_radial_bar_r_separate: outputs.bar_r[duplicate_radial_pair.0]
            != outputs.bar_r[duplicate_radial_pair.1],
        subset_outputs_unwritten,
    })
}
