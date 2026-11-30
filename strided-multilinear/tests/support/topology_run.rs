//! The strided-rs#544 suite through the new API: one plan per element type, every
//! graph a call. Included next to `topology.rs`, which holds the graphs, the
//! fixed-seed values and the descriptor the pre-change generator also used.

use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{
    IndexMode, Layout, Operation, Path, SegPolyElem, SegPolyError, SegPolyPlan, Spec, TopologySlot,
};

use super::topology::*;

pub trait Float: SegPolyElem + PartialEq {
    const NAME: &'static str;
    fn from_f64(value: f64) -> Self;
    fn bits(self) -> u64;
}
impl Float for f64 {
    const NAME: &'static str = "f64";
    fn from_f64(value: f64) -> Self {
        value
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}
impl Float for f32 {
    const NAME: &'static str = "f32";
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

/// Every buffer of one graph's call.
pub struct Data<T> {
    pub x: Vec<T>,
    pub y: Vec<T>,
    pub w: Vec<T>,
    pub g: Vec<T>,
    pub out_r: Vec<T>,
    pub out_s: Vec<T>,
    pub shared: Vec<T>,
    pub per_edge: Vec<T>,
}

/// The values the pre-change generator drew for this graph, in the same order.
pub fn data<T: Float>(graph: &Graph, acc: bool) -> Data<T> {
    let (n, e) = (graph.nodes, graph.senders.len());
    let mut rng = Rng::new(1000 + n as u64 * 31 + e as u64);
    let conv = |v: Vec<f64>| -> Vec<T> { v.into_iter().map(T::from_f64).collect() };
    let x = conv(values(&mut rng, n * SEG * LANES));
    let y = conv(values(&mut rng, e * Y_SEG));
    let w = conv(values(&mut rng, e * SEG * LANES));
    let g = conv(values(&mut rng, n * SEG * LANES));
    let mut seed = |len: usize| -> Vec<T> {
        if acc {
            conv(values(&mut rng, len))
        } else {
            vec![T::from_f64(0.0); len]
        }
    };
    let out_r = seed(n * SEG * LANES);
    let out_s = seed(n * SEG * LANES);
    let shared = seed(SEG * LANES);
    let per_edge = seed(e * SEG * LANES);
    Data {
        x,
        y,
        w,
        g,
        out_r,
        out_s,
        shared,
        per_edge,
    }
}

/// One output's hash per buffer, in the generator's order.
pub fn hashes<T: Float>(data: &Data<T>) -> Vec<u64> {
    [&data.out_r, &data.out_s, &data.shared, &data.per_edge]
        .iter()
        .map(|buffer| fnv(buffer.iter().map(|value| (*value).bits())))
        .collect()
}

const NODE_STRIDES: [isize; 3] = [(SEG * LANES) as isize, LANES as isize, 1];
const Y_STRIDES: [isize; 3] = [Y_SEG as isize, 1, 1];

/// Compile the one plan every graph is called through. The batch extents are
/// placeholders: the plan reads none of them.
pub fn compile<T: Float>(extent: usize) -> Result<SegPolyPlan<T>, SegPolyError> {
    let desc = operations();
    let mut seg_store: Vec<Vec<u32>> = Vec::new();
    let mut coeffs: Vec<f64> = Vec::new();
    let mut starts = Vec::new();
    for (_, paths) in &desc {
        starts.push((seg_store.len() as u32, paths.len() as u32));
        for (segs, c) in paths {
            seg_store.push(segs.clone());
            coeffs.push(*c);
        }
    }
    let path_list: Vec<Path<'_>> = seg_store
        .iter()
        .zip(coeffs.iter())
        .map(|(segments, &coefficient)| Path {
            segments,
            coefficient,
        })
        .collect();
    let operations_v: Vec<Operation<'_>> = desc
        .iter()
        .zip(starts.iter())
        .map(|((buffers, _), (start, count))| Operation {
            buffers,
            path_start: *start,
            num_paths: *count,
        })
        .collect();
    let (gather, batched, shared) = (
        [IndexMode::Gather(&[])],
        [IndexMode::Batched],
        [IndexMode::Shared],
    );
    let scatter_r = [IndexMode::Scatter(TopologySlot(0))];
    let scatter_s = [IndexMode::Scatter(TopologySlot(1))];
    let indexes: [&[IndexMode<'_>]; 8] = [
        &gather, &batched, &batched, &gather, &scatter_r, &scatter_s, &shared, &batched,
    ];
    let spec = Spec {
        num_batch_axes: 1,
        operations: &operations_v,
        paths: &path_list,
        indexes: &indexes,
    };
    let node_dims = [extent, SEG, LANES];
    let y_dims = [extent, Y_SEG, 1];
    let shared_dims = [1, SEG, LANES];
    SegPolyPlan::<T>::compile(
        &spec,
        &[
            Layout {
                dims: &node_dims,
                strides: &NODE_STRIDES,
            },
            Layout {
                dims: &y_dims,
                strides: &Y_STRIDES,
            },
            Layout {
                dims: &node_dims,
                strides: &NODE_STRIDES,
            },
            Layout {
                dims: &node_dims,
                strides: &NODE_STRIDES,
            },
        ],
        &[
            Layout {
                dims: &node_dims,
                strides: &NODE_STRIDES,
            },
            Layout {
                dims: &node_dims,
                strides: &NODE_STRIDES,
            },
            Layout {
                dims: &shared_dims,
                strides: &NODE_STRIDES,
            },
            Layout {
                dims: &node_dims,
                strides: &NODE_STRIDES,
            },
        ],
    )
}

/// One call of the plan on one graph's data and topologies. Builds its views and
/// index lists on the stack, so it allocates nothing itself.
// The arguments are the call's own; a struct would only move the list.
#[allow(clippy::too_many_arguments)]
pub fn call<T: Float>(
    plan: &SegPolyPlan<T>,
    graph: &Graph,
    data: &mut Data<T>,
    runs_r: &RunIndex,
    runs_s: &RunIndex,
    acc: bool,
    scratch: &mut [T],
    exec: Exec<'_>,
) -> Result<(), SegPolyError> {
    let (n, e) = (graph.nodes, graph.senders.len());
    let node_dims = [n, SEG, LANES];
    let y_dims = [e, Y_SEG, 1];
    let edge_dims = [e, SEG, LANES];
    let shared_dims = [1, SEG, LANES];
    let gather_s = [IndexMode::Gather(&graph.senders)];
    let gather_r = [IndexMode::Gather(&graph.receivers)];
    let batched = [IndexMode::Batched];
    let shared_mode = [IndexMode::Shared];
    let scatter_r = [IndexMode::Scatter(TopologySlot(0))];
    let scatter_s = [IndexMode::Scatter(TopologySlot(1))];
    let indexes: [&[IndexMode<'_>]; 8] = [
        &gather_s,
        &batched,
        &batched,
        &gather_r,
        &scatter_r,
        &scatter_s,
        &shared_mode,
        &batched,
    ];
    let inputs = [
        RawStridedRef::new(&data.x, &node_dims, &NODE_STRIDES, 0).expect("x"),
        RawStridedRef::new(&data.y, &y_dims, &Y_STRIDES, 0).expect("y"),
        RawStridedRef::new(&data.w, &edge_dims, &NODE_STRIDES, 0).expect("w"),
        RawStridedRef::new(&data.g, &node_dims, &NODE_STRIDES, 0).expect("g"),
    ];
    let mut outputs = [
        RawStridedMut::new(&mut data.out_r, &node_dims, &NODE_STRIDES, 0).expect("out_r"),
        RawStridedMut::new(&mut data.out_s, &node_dims, &NODE_STRIDES, 0).expect("out_s"),
        RawStridedMut::new(&mut data.shared, &shared_dims, &NODE_STRIDES, 0).expect("shared"),
        RawStridedMut::new(&mut data.per_edge, &edge_dims, &NODE_STRIDES, 0).expect("per_edge"),
    ];
    let topologies = [runs_r, runs_s];
    if acc {
        plan.execute_acc(&mut outputs, &inputs, &indexes, &topologies, scratch, exec)
    } else {
        plan.execute_into(&mut outputs, &inputs, &indexes, &topologies, scratch, exec)
    }
}
