//! Deterministic fixtures and graph generators for tensor4all/strided-rs#667.
//!
//! No model checkout or checkpoint data is required by `cargo test` or default
//! benchmark runs. The MP-0b3 structural fixture computes exact real SO(3)
//! Clebsch-Gordan couplings for `(0e + 1o) x (0e + 1o + 2e + 3o) -> (0e + 1o + 2e + 3o)`
//! directly from the Racah formula, producing the exact `(86, 76, 22)` reuse
//! structure (86 terms, 76 `(i, k, o)` triples, 22 `(i, k)` pairs, 40 outputs,
//! 10 radial weight blocks). An optional `DATA`-env loader is also provided for
//! inspecting a local `mace_lite.json` export when present.

use std::collections::HashSet;

use strided_basic::{RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{IndexMode, Layout, Operation, Path, Spec, TopologySlot};

use super::key::MapId;
use super::oracle::ScalarElem;

/// Deterministic pseudo-random finite payload in `[-0.5, 0.5]`.
pub fn payload<T: ScalarElem>(len: usize, seed: u64) -> Vec<T> {
    (0..len as u64)
        .map(|i| {
            let x = (i
                .wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .wrapping_mul(0xbf58_476d_1ce4_e5b9))
                ^ (i >> 17);
            let frac = (x % 65_537) as f64 / 65_536.0 - 0.5;
            T::from_f64(frac)
        })
        .collect()
}

/// Deterministic graph topology for gathered/scattered benchmarks and tests.
#[derive(Clone, Debug)]
pub struct Graph {
    pub num_nodes: usize,
    pub senders: Vec<i32>,
    pub senders_i64: Vec<i64>,
    /// A distinct second gather map (e.g. auxiliary node/pair indices) used by
    /// the minimal collision fixture to verify distinct `MapId` handling.
    pub alt_map: Vec<i32>,
    pub receivers: Vec<i32>,
    pub runs_receiver: RunIndex,
}

impl Graph {
    pub fn num_edges(&self) -> usize {
        self.receivers.len()
    }

    /// Build a graph where receiver `r` has exact incoming degree `degrees[r]`.
    /// Edges are interleaved across receivers so `RunIndex::from_dest` builds a
    /// non-identity permutation, and consecutive edges for the same receiver
    /// include repeated senders to exercise cross-edge source-row reuse.
    pub fn from_receiver_degrees(degrees: &[usize], seed: u64) -> Self {
        let num_nodes = degrees.len().max(1);
        let total_edges: usize = degrees.iter().sum();
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(total_edges);
        for (recv, &deg) in degrees.iter().enumerate() {
            for k in 0..deg {
                // Repeat some senders consecutively to exercise cross-edge reuse,
                // while still covering diverse senders.
                let sender = if k % 3 == 1 && k > 0 {
                    pairs.last().map_or(0, |&(s, _)| s)
                } else {
                    (recv.wrapping_mul(131) + k.wrapping_mul(17) + seed as usize) % num_nodes
                };
                pairs.push((sender, recv));
            }
        }
        // Deterministically permute edge order so `RunIndex` has a real permutation.
        if pairs.len() > 1 {
            let mut state = seed ^ 0x517c_c1b7_2722_0a95;
            for i in (1..pairs.len()).rev() {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let j = (state as usize) % (i + 1);
                pairs.swap(i, j);
            }
        }
        let senders: Vec<i32> = pairs.iter().map(|&(s, _)| s as i32).collect();
        let senders_i64: Vec<i64> = senders.iter().map(|&s| i64::from(s)).collect();
        let receivers: Vec<i32> = pairs.iter().map(|&(_, r)| r as i32).collect();
        let alt_map: Vec<i32> = pairs
            .iter()
            .enumerate()
            .map(|(e, &(s, r))| {
                ((s.wrapping_mul(7) + r.wrapping_mul(3) + e + 1) % num_nodes) as i32
            })
            .collect();
        let runs_receiver = RunIndex::from_dest(&receivers, num_nodes).expect("valid receivers");
        Self {
            num_nodes,
            senders,
            senders_i64,
            alt_map,
            receivers,
            runs_receiver,
        }
    }

    /// Build a uniform-degree graph (e.g. Si128: `nodes=128, deg=46 -> E=5888`;
    /// Si1024: `nodes=1024, deg=46 -> E=47104`).
    pub fn uniform(nodes: usize, degree: usize, seed: u64) -> Self {
        let degrees = vec![degree; nodes];
        Self::from_receiver_degrees(&degrees, seed)
    }
}

/// Owned input/output buffer descriptor for a complete test/bench case.
#[derive(Clone, Debug)]
pub struct OwnedBuffer<T> {
    pub dims: [usize; 3],
    pub strides: [isize; 3],
    pub offset: isize,
    pub mode_kind: OwnedMode,
    pub map_id: Option<MapId>,
    pub data: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnedMode {
    Batched,
    Shared,
    GatherSenders,
    GatherSenders64,
    GatherAlt,
    ScatterReceiver,
}

/// Owned operation definition.
#[derive(Clone, Debug)]
pub struct OwnedOp {
    pub buffers: Vec<u32>,
    pub path_segments: Vec<Vec<u32>>,
    pub path_coeffs: Vec<f64>,
}

/// Complete self-contained polynomial problem instance.
#[derive(Clone, Debug)]
pub struct Problem<T> {
    pub name: String,
    pub graph: Graph,
    pub channels: usize,
    pub inputs: Vec<OwnedBuffer<T>>,
    pub outputs: Vec<OwnedBuffer<T>>,
    pub ops: Vec<OwnedOp>,
    /// Optional output block widths (for receiver layout conversion timing).
    pub out_block_dims: Vec<usize>,
}

impl<T: ScalarElem> Problem<T> {
    pub fn map_ids(&self) -> Vec<Option<MapId>> {
        self.inputs
            .iter()
            .chain(self.outputs.iter())
            .map(|b| b.map_id)
            .collect()
    }

    pub fn with_call<R>(
        &self,
        out_storage: &mut [Vec<T>],
        f: impl FnOnce(
            &Spec<'_>,
            &[Layout<'_>],
            &[Layout<'_>],
            &[RawStridedRef<'_, T>],
            &mut [RawStridedMut<'_, T>],
            &[&RunIndex],
        ) -> R,
    ) -> R {
        let mut operations: Vec<Operation<'_>> = Vec::with_capacity(self.ops.len());
        let mut flat_segs: Vec<&[u32]> = Vec::new();
        let mut flat_coeffs: Vec<f64> = Vec::new();
        let mut path_start = 0u32;
        for op in &self.ops {
            let n = op.path_segments.len();
            for i in 0..n {
                flat_segs.push(op.path_segments[i].as_slice());
                flat_coeffs.push(op.path_coeffs[i]);
            }
            operations.push(Operation {
                buffers: op.buffers.as_slice(),
                path_start,
                num_paths: n as u32,
            });
            path_start += n as u32;
        }
        let paths: Vec<Path<'_>> = flat_segs
            .iter()
            .zip(flat_coeffs.iter())
            .map(|(&segments, &coefficient)| Path {
                segments,
                coefficient,
            })
            .collect();

        let mode_of = |m: OwnedMode| -> [IndexMode<'_>; 1] {
            match m {
                OwnedMode::Batched => [IndexMode::Batched],
                OwnedMode::Shared => [IndexMode::Shared],
                OwnedMode::GatherSenders => [IndexMode::Gather(&self.graph.senders)],
                OwnedMode::GatherSenders64 => [IndexMode::Gather64(&self.graph.senders_i64)],
                OwnedMode::GatherAlt => [IndexMode::Gather(&self.graph.alt_map)],
                OwnedMode::ScatterReceiver => [IndexMode::Scatter(TopologySlot(0))],
            }
        };
        let owned_modes: Vec<[IndexMode<'_>; 1]> = self
            .inputs
            .iter()
            .chain(self.outputs.iter())
            .map(|b| mode_of(b.mode_kind))
            .collect();
        let indexes: Vec<&[IndexMode<'_>]> = owned_modes.iter().map(|m| m.as_slice()).collect();

        let in_layouts: Vec<Layout<'_>> = self
            .inputs
            .iter()
            .map(|b| Layout {
                dims: &b.dims,
                strides: &b.strides,
            })
            .collect();
        let out_layouts: Vec<Layout<'_>> = self
            .outputs
            .iter()
            .map(|b| Layout {
                dims: &b.dims,
                strides: &b.strides,
            })
            .collect();

        let in_views: Vec<RawStridedRef<'_, T>> = self
            .inputs
            .iter()
            .map(|b| {
                RawStridedRef::new(&b.data, &b.dims, &b.strides, b.offset).expect("valid in view")
            })
            .collect();
        let mut out_views: Vec<RawStridedMut<'_, T>> = self
            .outputs
            .iter()
            .zip(out_storage.iter_mut())
            .map(|(b, storage)| {
                RawStridedMut::new(storage, &b.dims, &b.strides, b.offset).expect("valid out view")
            })
            .collect();

        let spec = Spec {
            num_batch_axes: 1,
            operations: &operations,
            paths: &paths,
            indexes: &indexes,
        };
        let topos: [&RunIndex; 1] = [&self.graph.runs_receiver];
        let topo_slice: &[&RunIndex] = if self
            .outputs
            .iter()
            .any(|b| b.mode_kind == OwnedMode::ScatterReceiver)
        {
            &topos
        } else {
            &[]
        };

        f(
            &spec,
            &in_layouts,
            &out_layouts,
            &in_views,
            &mut out_views,
            topo_slice,
        )
    }
}

/// Real SO(3) Clebsch-Gordan coupling table for MP-0b3 layer-1 forward:
/// `(0e + 1o) x (0e + 1o + 2e + 3o) -> (0e + 1o + 2e + 3o)`.
///
/// Pure mathematics (Racah formula + standard real spherical harmonics basis):
/// zero checkpoint or model weights required. Produces exact `(86, 76, 22)` counts.
pub struct Mp0b3Paths {
    /// Narrow (`x0e`, `l1=0`) paths: `[x_seg(0), y_seg(0..16), w_seg(0..4), out_seg(0..16)]`.
    pub narrow_segs: Vec<Vec<u32>>,
    pub narrow_coeffs: Vec<f64>,
    /// Wide (`x1o`, `l1=1`) paths: `[x_seg(0..3), y_seg(0..16), w_seg(4..10), out_seg(16..40)]`.
    pub wide_segs: Vec<Vec<u32>>,
    pub wide_coeffs: Vec<f64>,
    /// Output segment counts per radial block (sums to 40).
    pub block_out_dims: Vec<usize>,
}

fn factorial(n: usize) -> f64 {
    let mut acc = 1.0f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

fn cg_complex(l1: i32, m1: i32, l2: i32, m2: i32, l3: i32, m3: i32) -> f64 {
    if m1 + m2 != m3 || m1.abs() > l1 || m2.abs() > l2 || m3.abs() > l3 {
        return 0.0;
    }
    if l3 < (l1 - l2).abs() || l3 > l1 + l2 {
        return 0.0;
    }
    let f = |v: i32| factorial(v as usize);
    let pref = ((2 * l3 + 1) as f64 * f(l3 + l1 - l2) * f(l3 - l1 + l2) * f(l1 + l2 - l3)
        / f(l1 + l2 + l3 + 1))
    .sqrt()
        * (f(l3 + m3) * f(l3 - m3) * f(l1 - m1) * f(l1 + m1) * f(l2 - m2) * f(l2 + m2)).sqrt();
    let kmin = 0.max(l2 - l3 - m1).max(l1 - l3 + m2);
    let kmax = (l1 + l2 - l3).min(l1 - m1).min(l2 + m2);
    let mut s = 0.0f64;
    for k in kmin..=kmax {
        let denom = f(k)
            * f(l1 + l2 - l3 - k)
            * f(l1 - m1 - k)
            * f(l2 + m2 - k)
            * f(l3 - l2 + m1 + k)
            * f(l3 - l1 - m2 + k);
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        s += sign / denom;
    }
    pref * s
}

/// Real-to-complex unitary matrix `U[l]` as `(re, im)` pairs.
fn real_to_complex(l: i32) -> Vec<Vec<(f64, f64)>> {
    let n = (2 * l + 1) as usize;
    let mut u = vec![vec![(0.0f64, 0.0f64); n]; n];
    let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
    for (idx, row) in u.iter_mut().enumerate() {
        let m = idx as i32 - l;
        if m == 0 {
            row[idx] = (1.0, 0.0);
        } else if m > 0 {
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            row[(l + m) as usize] = (sign * inv_s2, 0.0);
            row[(l - m) as usize] = (inv_s2, 0.0);
        } else {
            let am = -m;
            let sign = if am % 2 == 0 { 1.0 } else { -1.0 };
            row[(l + am) as usize] = (0.0, sign * inv_s2);
            row[(l - am) as usize] = (0.0, -inv_s2);
        }
    }
    u
}

/// Generate the exact `(86, 76, 22)` real SO(3) MP-0b3 layer-1 coupling table.
pub fn generate_mp0b3_so3_paths() -> Mp0b3Paths {
    // The 10 layer-1 instructions `(l1, l2, l3)` in MP-0b3:
    // y_base for l2 in {0,1,2,3} is l2*l2: 0, 1, 4, 9 (total 16).
    let insts: [(i32, i32, i32); 10] = [
        (0, 0, 0),
        (0, 1, 1),
        (0, 2, 2),
        (0, 3, 3),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 2),
        (1, 2, 1),
        (1, 2, 3),
        (1, 3, 2),
    ];

    let mut narrow_segs = Vec::new();
    let mut narrow_coeffs = Vec::new();
    let mut wide_segs = Vec::new();
    let mut wide_coeffs = Vec::new();
    let mut block_out_dims = Vec::with_capacity(insts.len());

    let mut out_base = 0u32;
    let mut triples = HashSet::new();
    let mut pairs = HashSet::new();

    for (w, &(l1, l2, l3)) in insts.iter().enumerate() {
        let y_base = (l2 * l2) as u32;
        let d1 = (2 * l1 + 1) as usize;
        let d2 = (2 * l2 + 1) as usize;
        let d3 = (2 * l3 + 1) as usize;
        block_out_dims.push(d3);

        let u1 = real_to_complex(l1);
        let u2 = real_to_complex(l2);
        let u3 = real_to_complex(l3);

        // Include a realistic per-instruction path weight `1 / sqrt(d1 * d2)`.
        let path_weight = 1.0 / ((d1 * d2) as f64).sqrt();

        for (i, u1_i) in u1.iter().enumerate() {
            for (j, u2_j) in u2.iter().enumerate() {
                for (k, u3_k) in u3.iter().enumerate() {
                    let mut re = 0.0f64;
                    for (a, &(u1r, u1i)) in u1_i.iter().enumerate() {
                        if u1r == 0.0 && u1i == 0.0 {
                            continue;
                        }
                        for (b, &(u2r, u2i)) in u2_j.iter().enumerate() {
                            if u2r == 0.0 && u2i == 0.0 {
                                continue;
                            }
                            let m1 = a as i32 - l1;
                            let m2 = b as i32 - l2;
                            let m3 = m1 + m2;
                            if m3.abs() > l3 {
                                continue;
                            }
                            let cg = cg_complex(l1, m1, l2, m2, l3, m3);
                            if cg == 0.0 {
                                continue;
                            }
                            let (u3r, u3i) = u3_k[(l3 + m3) as usize];
                            // Product u1 * u2 * conj(u3) * cg: real part only (l1+l2+l3 is even).
                            let p12_r = u1r * u2r - u1i * u2i;
                            let p12_i = u1r * u2i + u1i * u2r;
                            re += (p12_r * u3r + p12_i * u3i) * cg;
                        }
                    }
                    if re.abs() > 1e-12 {
                        let segs = vec![i as u32, y_base + j as u32, w as u32, out_base + k as u32];
                        let coeff = re * path_weight;
                        if l1 == 0 {
                            narrow_segs.push(segs);
                            narrow_coeffs.push(coeff);
                        } else {
                            wide_segs.push(segs);
                            wide_coeffs.push(coeff);
                        }
                        triples.insert(((l1, i), w, out_base + k as u32));
                        pairs.insert(((l1, i), w));
                    }
                }
            }
        }
        out_base += d3 as u32;
    }

    let total_terms = narrow_segs.len() + wide_segs.len();
    assert_eq!(
        (total_terms, triples.len(), pairs.len()),
        (86, 76, 22),
        "MP-0b3 SO(3) structure must match (86, 76, 22)"
    );
    assert_eq!(out_base, 40);

    Mp0b3Paths {
        narrow_segs,
        narrow_coeffs,
        wide_segs,
        wide_coeffs,
        block_out_dims,
    }
}

/// Build the MP-0b3-structured second-interaction forward problem:
/// `x0e[N, 1, C]` stride `[4C, 1, 1]` + `x1o[N, 3, C]` stride `[4C, 1, 3]`
/// (sharing the logical `[N, 4, C]` mixed-stride node buffer),
/// `Y[E, 16, 1]` stride `[16, 1, 1]`, `W[E, 10, C]` stride `[10C, C, 1]`,
/// `M[N, 40, C]` stride `[40C, C, 1]`.
pub fn mp0b3_problem<T: ScalarElem>(
    name: &str,
    graph: Graph,
    channels: usize,
    seed: u64,
    strided_output: bool,
) -> Problem<T> {
    let mp = generate_mp0b3_so3_paths();
    let n = graph.num_nodes;
    let e = graph.num_edges();
    let c = channels;

    // `X` storage `[N, 4 * C]`: `[0e: C scalars][1o: C vectors of 3]` (llmlip layout).
    let x_storage = payload::<T>(n * 4 * c, seed + 1);
    let y_storage = payload::<T>(e * 16, seed + 2);
    let w_storage = payload::<T>(e * 10 * c, seed + 3);

    let out_s2: isize = if strided_output { 2 } else { 1 };
    let out_s1: isize = (c as isize) * out_s2;
    let out_s0: isize = 40 * out_s1;
    let out_len = n * (out_s0 as usize);

    Problem {
        name: name.to_string(),
        graph,
        channels: c,
        inputs: vec![
            // 0: x0e `[N, 1, C]` stride `[4C, 1, 1]` at offset 0
            OwnedBuffer {
                dims: [n, 1, c],
                strides: [(4 * c) as isize, 1, 1],
                offset: 0,
                mode_kind: OwnedMode::GatherSenders,
                map_id: Some(MapId(0)),
                data: x_storage.clone(),
            },
            // 1: x1o `[N, 3, C]` stride `[4C, 1, 3]` at offset `C`
            OwnedBuffer {
                dims: [n, 3, c],
                strides: [(4 * c) as isize, 1, 3],
                offset: c as isize,
                mode_kind: OwnedMode::GatherSenders,
                map_id: Some(MapId(0)),
                data: x_storage,
            },
            // 2: Y `[E, 16, 1]`
            OwnedBuffer {
                dims: [e, 16, 1],
                strides: [16, 1, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: y_storage,
            },
            // 3: W `[E, 10, C]`
            OwnedBuffer {
                dims: [e, 10, c],
                strides: [(10 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: w_storage,
            },
        ],
        outputs: vec![OwnedBuffer {
            dims: [n, 40, c],
            strides: [out_s0, out_s1, out_s2],
            offset: 0,
            mode_kind: OwnedMode::ScatterReceiver,
            map_id: None,
            data: vec![T::zero(); out_len],
        }],
        ops: vec![
            OwnedOp {
                buffers: vec![0, 2, 3, 4],
                path_segments: mp.narrow_segs,
                path_coeffs: mp.narrow_coeffs,
            },
            OwnedOp {
                buffers: vec![1, 2, 3, 4],
                path_segments: mp.wide_segs,
                path_coeffs: mp.wide_coeffs,
            },
        ],
        out_block_dims: mp.block_out_dims,
    }
}

/// Minimal generated fixture with explicit collisions across:
/// - output IDs (multiple paths targeting same output AND multiple outputs sharing prefixes),
/// - path coefficients (identical bits, distinct bits, negative values, `+0.0` vs `-0.0`),
/// - distinct gather maps (`MapId(0)` vs `MapId(1)`, plus `Gather64`),
/// - repeated input IDs (an operation using the same input buffer twice `x[i] * x[j]`),
/// - strided input (`lane_stride = 3`) and strided or contiguous output.
pub fn minimal_collision_problem<T: ScalarElem>(
    graph: Graph,
    channels: usize,
    seed: u64,
    use_gather64: bool,
    strided_output: bool,
) -> Problem<T> {
    let n = graph.num_nodes;
    let e = graph.num_edges();
    let c = channels;

    let x_a = payload::<T>(n * 3 * c, seed + 10);
    // Strided buffer (`lane_stride = 3`) gathered by a DISTINCT map (`MapId(1)`).
    let x_b = payload::<T>(n * 2 * (c * 3), seed + 20);
    let y = payload::<T>(e * 4, seed + 30);
    let w = payload::<T>(e * 3 * c, seed + 40);
    let shared_s = payload::<T>(2, seed + 50);

    let out_s2: isize = if strided_output { 2 } else { 1 };
    let out_s1: isize = (c as isize) * out_s2;
    let out_s0: isize = 5 * out_s1;
    let out_len = n * (out_s0 as usize);

    let sender_mode = if use_gather64 {
        OwnedMode::GatherSenders64
    } else {
        OwnedMode::GatherSenders
    };

    Problem {
        name: "minimal-collision".to_string(),
        graph,
        channels: c,
        inputs: vec![
            // 0: X_a `[N, 3, C]`, Gather(MapId(0))
            OwnedBuffer {
                dims: [n, 3, c],
                strides: [(3 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: sender_mode,
                map_id: Some(MapId(0)),
                data: x_a,
            },
            // 1: X_b `[N, 2, C]` strided (`lane_stride=3`), Gather(MapId(1)) — DISTINCT map!
            OwnedBuffer {
                dims: [n, 2, c],
                strides: [(2 * 3 * c) as isize, (3 * c) as isize, 3],
                offset: 0,
                mode_kind: OwnedMode::GatherAlt,
                map_id: Some(MapId(1)),
                data: x_b,
            },
            // 2: Y `[E, 4, 1]` Batched splat
            OwnedBuffer {
                dims: [e, 4, 1],
                strides: [4, 1, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: y,
            },
            // 3: W `[E, 3, C]` Batched vector
            OwnedBuffer {
                dims: [e, 3, c],
                strides: [(3 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: w,
            },
            // 4: Shared scalar `[1, 2, 1]`
            OwnedBuffer {
                dims: [1, 2, 1],
                strides: [2, 1, 1],
                offset: 0,
                mode_kind: OwnedMode::Shared,
                map_id: None,
                data: shared_s,
            },
        ],
        outputs: vec![OwnedBuffer {
            dims: [n, 5, c],
            strides: [out_s0, out_s1, out_s2],
            offset: 0,
            mode_kind: OwnedMode::ScatterReceiver,
            map_id: None,
            data: vec![T::zero(); out_len],
        }],
        ops: vec![
            // Op 0: `(X_a, Y, W) -> Out`: shared ordered prefixes across outputs 0, 1, 2
            // AND output-ID collisions (multiple paths to output 0 & 1) AND signed zero coeff.
            OwnedOp {
                buffers: vec![0, 2, 3, 5],
                path_segments: vec![
                    vec![0, 0, 0, 0], // shared prefix (0.5, X_a[0], Y[0])
                    vec![0, 0, 1, 1], // shares (0.5, X_a[0], Y[0]) with path 0!
                    vec![0, 1, 0, 0], // output collision on out=0, same (X_a[0], W[0]), diff Y[1]
                    vec![0, 0, 0, 2], // full-product reuse with path 0 (same c, X_a[0], Y[0], W[0])!
                    vec![1, 2, 1, 1], // negative coeff
                    vec![1, 2, 1, 3], // shares (-0.25, X_a[1], Y[2], W[1]) with path 4
                    vec![2, 3, 2, 0], // +0.0 coeff
                    vec![2, 3, 2, 4], // -0.0 coeff (distinct bits from +0.0!)
                ],
                path_coeffs: vec![0.5, 0.5, 0.75, 0.5, -0.25, -0.25, 0.0, -0.0],
            },
            // Op 1: `(X_b, Y, W) -> Out`: DISTINCT gather map (`MapId(1)`), same segment IDs
            // as Op 0 — must NOT falsely share prefixes with `X_a`!
            OwnedOp {
                buffers: vec![1, 2, 3, 5],
                path_segments: vec![
                    vec![0, 0, 0, 0], // same segs/coeff as Op0[0], DIFFERENT MapId!
                    vec![0, 0, 1, 2], // shares (0.5, X_b[0], Y[0]) within Op1
                    vec![1, 1, 2, 3],
                ],
                path_coeffs: vec![0.5, 0.5, 0.375],
            },
            // Op 2: `(X_a, X_a, SharedS) -> Out`: REPEATED input buffer ID (0, 0)!
            OwnedOp {
                buffers: vec![0, 0, 4, 5],
                path_segments: vec![
                    vec![0, 1, 0, 1], // X_a[0] * X_a[1] * S[0]
                    vec![1, 0, 1, 1], // X_a[1] * X_a[0] * S[1] (same unordered pair for reassoc!)
                    vec![0, 1, 0, 4], // shares ordered prefix (0.625, X_a[0], X_a[1], S[0])
                ],
                path_coeffs: vec![0.625, -0.125, 0.625],
            },
        ],
        out_block_dims: vec![1, 1, 1, 1, 1],
    }
}

/// Non-MACE sparse bilinear polynomial with rich ordered-prefix sharing AND
/// reassociation sharing (`A[N, 6, C]`, `S[E, 8, 1]`, `B[E, 5, C]` -> `Out[N, 12, C]`).
pub fn non_mace_poly_problem<T: ScalarElem>(
    graph: Graph,
    channels: usize,
    seed: u64,
) -> Problem<T> {
    let n = graph.num_nodes;
    let e = graph.num_edges();
    let c = channels;

    let a_data = payload::<T>(n * 6 * c, seed + 101);
    let s_data = payload::<T>(e * 8, seed + 102);
    let b_data = payload::<T>(e * 5 * c, seed + 103);

    // Build 48 paths over 12 `(a, b)` pairs and 12 outputs, with shared coefficients
    // across ordered prefixes AND multiple scalar terms per `(a, b, o)`.
    let coeff_pool = [0.5, -0.25, 0.75, 0.125];
    let mut segs = Vec::with_capacity(48);
    let mut coeffs = Vec::with_capacity(48);
    for p in 0..48usize {
        let a_seg = (p / 8) as u32 % 6;
        let b_seg = (p / 4) as u32 % 5;
        let s_seg = ((p * 3 + 1) % 8) as u32;
        let o_seg = ((p / 2) % 12) as u32;
        let coeff = coeff_pool[p % coeff_pool.len()];
        // Put vector `A` first, `B` second, `S` third so ordered prefix `(c, A[i], B[k])`
        // IS shared across paths with the same `c`!
        segs.push(vec![a_seg, b_seg, s_seg, o_seg]);
        coeffs.push(coeff);
    }

    Problem {
        name: "non-mace-poly".to_string(),
        graph,
        channels: c,
        inputs: vec![
            OwnedBuffer {
                dims: [n, 6, c],
                strides: [(6 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::GatherSenders,
                map_id: Some(MapId(0)),
                data: a_data,
            },
            OwnedBuffer {
                dims: [e, 5, c],
                strides: [(5 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: b_data,
            },
            OwnedBuffer {
                dims: [e, 8, 1],
                strides: [8, 1, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: s_data,
            },
        ],
        outputs: vec![OwnedBuffer {
            dims: [n, 12, c],
            strides: [(12 * c) as isize, c as isize, 1],
            offset: 0,
            mode_kind: OwnedMode::ScatterReceiver,
            map_id: None,
            data: vec![T::zero(); n * 12 * c],
        }],
        ops: vec![OwnedOp {
            buffers: vec![0, 1, 2, 3],
            path_segments: segs,
            path_coeffs: coeffs,
        }],
        out_block_dims: vec![3, 3, 3, 3],
    }
}

/// No-reuse polynomial: every path has unique `(a, b, o)` and unique coefficient.
/// Used to verify fallback behavior and no-regression control bounds.
pub fn no_reuse_problem<T: ScalarElem>(graph: Graph, channels: usize, seed: u64) -> Problem<T> {
    let n = graph.num_nodes;
    let e = graph.num_edges();
    let c = channels;
    let num_segs = 8usize;

    let x_data = payload::<T>(n * num_segs * c, seed + 201);
    let y_data = payload::<T>(e * num_segs, seed + 202);
    let w_data = payload::<T>(e * num_segs * c, seed + 203);

    let mut segs = Vec::with_capacity(num_segs);
    let mut coeffs = Vec::with_capacity(num_segs);
    for s in 0..num_segs {
        segs.push(vec![s as u32, s as u32, s as u32, s as u32]);
        coeffs.push(0.125 * (s as f64 + 1.0));
    }

    Problem {
        name: "no-reuse".to_string(),
        graph,
        channels: c,
        inputs: vec![
            OwnedBuffer {
                dims: [n, num_segs, c],
                strides: [(num_segs * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::GatherSenders,
                map_id: Some(MapId(0)),
                data: x_data,
            },
            OwnedBuffer {
                dims: [e, num_segs, 1],
                strides: [num_segs as isize, 1, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: y_data,
            },
            OwnedBuffer {
                dims: [e, num_segs, c],
                strides: [(num_segs * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: w_data,
            },
        ],
        outputs: vec![OwnedBuffer {
            dims: [n, num_segs, c],
            strides: [(num_segs * c) as isize, c as isize, 1],
            offset: 0,
            mode_kind: OwnedMode::ScatterReceiver,
            map_id: None,
            data: vec![T::zero(); n * num_segs * c],
        }],
        ops: vec![OwnedOp {
            buffers: vec![0, 1, 2, 3],
            path_segments: segs,
            path_coeffs: coeffs,
        }],
        out_block_dims: vec![num_segs],
    }
}

/// Unsuitable-for-reassociation cubic polynomial (`3` vector operands per path):
/// verifies that [`super::reassoc::ReassocPlan`] cleanly falls back to
/// [`super::control::ControlPlan`] while [`super::ordered::OrderedPlan`] still runs.
pub fn cubic_unsuitable_reassoc_problem<T: ScalarElem>(
    graph: Graph,
    channels: usize,
    seed: u64,
) -> Problem<T> {
    let n = graph.num_nodes;
    let e = graph.num_edges();
    let c = channels;

    let x_data = payload::<T>(n * 4 * c, seed + 301);
    let w_data = payload::<T>(e * 4 * c, seed + 302);

    Problem {
        name: "cubic-unsuitable-reassoc".to_string(),
        graph,
        channels: c,
        inputs: vec![
            OwnedBuffer {
                dims: [n, 4, c],
                strides: [(4 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::GatherSenders,
                map_id: Some(MapId(0)),
                data: x_data,
            },
            OwnedBuffer {
                dims: [e, 4, c],
                strides: [(4 * c) as isize, c as isize, 1],
                offset: 0,
                mode_kind: OwnedMode::Batched,
                map_id: None,
                data: w_data,
            },
        ],
        outputs: vec![OwnedBuffer {
            dims: [n, 4, c],
            strides: [(4 * c) as isize, c as isize, 1],
            offset: 0,
            mode_kind: OwnedMode::ScatterReceiver,
            map_id: None,
            data: vec![T::zero(); n * 4 * c],
        }],
        ops: vec![OwnedOp {
            // 3 vector inputs -> unsuitable for bilinear reassociation!
            buffers: vec![0, 0, 1, 2],
            path_segments: vec![
                vec![0, 1, 0, 0],
                vec![0, 1, 1, 1],
                vec![2, 3, 2, 2],
                vec![2, 3, 3, 3],
            ],
            path_coeffs: vec![0.5, 0.5, -0.25, -0.25],
        }],
        out_block_dims: vec![4],
    }
}
