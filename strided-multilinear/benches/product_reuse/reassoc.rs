//! Reassociated product-reuse treatment (tensor4all/strided-rs#667).
//!
//! Caller-side alternative expression for finite gathered/scattered bilinear
//! polynomials (kept completely out of default `SegPolyPlan` evaluation).
//!
//! Given any descriptor (`Spec` + `Layout`s) whose paths have two vector operands
//! and zero to two scalar/broadcast operands writing a scattered output:
//! 1. Groups paths into stable, contiguous CSR ranges:
//!    `(vec_a, vec_b)` -> contiguous `PairUse` slice `(out_seg, term_range)`
//!    -> contiguous `AngularTerm` slice `(scalar_operands, coeff)`, plus an
//!    output-indexed view `out_seg -> (pair_id, triple_id)` for register-resident
//!    output accumulation.
//! 2. Processes ONLY present terms (never turns missing terms into `0 * x`).
//! 3. Never materializes `[edges, num_pairs, C]` or a global dense coefficient cube.
//! 4. Supports three grouped strategies (plus Control raw-paths baseline):
//!    - `ScalarGroupOnly`: sums `b = Σ a * Y[e, j]` per `(i, k, o)` triple,
//!      no `(i, k)` product reuse across outputs.
//!    - `BoundedScratchTile`: single pass over incoming edges per receiver (`E=1`
//!      or fused `E=2` edge tile with 1-edge remainder); computes scalar factors
//!      `b[0..num_triples]` once per edge, computes unique `(i, k)` products once
//!      per `(edge, ch_chunk)` into a tiny L1-resident scratch `[E, num_pairs, 8*V]`
//!      (~5.5-11 KiB), and updates each output segment with 8 SIMD vectors kept
//!      in registers across all pairs writing that output (and across both edges
//!      when `E=2`).
//!    - `RegisterReuse`: groups co-occurring outputs into tiles of `O_TILE`
//!      (`1, 2, 4`) kept in SIMD registers across the edge loop; computes each
//!      needed `(i, k)` product in registers and immediately accumulates into all
//!      outputs in the tile.
//! 5. Keeps a scalar channel tail (`C % lanes != 0`) and a 1-edge remainder
//!    (`edges % 2 != 0`).
//! 6. Falls back to [`ControlPlan`] whenever the grouped shape is unsuitable.

use std::collections::HashMap;
use std::mem::size_of;

use pulp::{Simd, WithSimd};
use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{lane_width, IndexMode, Layout, SegPolyError, Spec, MAX_INPUTS};

use super::control::ControlPlan;
use super::key::{LogicalIndexMode, MapId, PlanCache, PlanKey, StrideClass};
use super::oracle::ScalarElem;

/// Evaluation strategy for the reassociated grouped expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReassocStrategy {
    /// Sum scalar angular factors per `(i, k, o)` triple; do NOT reuse `(i, k)`
    /// lane-vector products across outputs.
    ScalarGroupOnly,
    /// Single pass over edges; compute unique `(i, k)` lane-vector products once
    /// per `(edge, ch_chunk)` into a tiny bounded L1 scratch `[E, num_pairs, CHUNK]`
    /// and accumulate each output in 8 SIMD registers.
    BoundedScratchTile,
    /// Keep `O_TILE` output accumulators in SIMD registers across edges; compute
    /// each needed `(i, k)` product in registers and immediately accumulate into
    /// all outputs in the tile that use it.
    RegisterReuse,
}

/// Candidate tiling configuration for [`ReassocPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReassocConfig {
    pub strategy: ReassocStrategy,
    /// Edges per tile: `1` or `2` (with 1-edge remainder).
    pub edge_tile: usize,
    /// Output accumulators per tile: `1`, `2`, or `4` (with incomplete-tile handling).
    pub out_tile: usize,
    /// When `false` (default), fall back to `ControlPlan` if grouping yields
    /// zero reduction (`num_triples == num_raw_paths && num_pairs == num_triples`).
    pub allow_no_reuse: bool,
}

impl Default for ReassocConfig {
    fn default() -> Self {
        Self {
            strategy: ReassocStrategy::BoundedScratchTile,
            edge_tile: 2,
            out_tile: 1,
            allow_no_reuse: false,
        }
    }
}

/// Vectors kept in registers per output segment in `BoundedScratchTile`.
const CHUNK_VECS: usize = 8;
const MAX_SIMD_LANES: usize = 16;
const MAX_CH_VECS: usize = 8;
/// Max channel chunk width in elements (`8 * 16 = 128` for AVX-512 f32,
/// `8 * 8 = 64` for AVX2 f32, `8 * 4 = 32` for AVX2 f64).
const MAX_CHUNK_ELEMS: usize = CHUNK_VECS * MAX_SIMD_LANES;

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    unsafe fn add(self, n: usize) -> Self {
        Self(unsafe { self.0.add(n) })
    }
}

#[derive(Clone, Copy)]
struct SyncConstPtr<T>(*const T);
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}

#[derive(Clone, Copy)]
enum RowIdx<'a> {
    Batched,
    Shared,
    I32(&'a [i32]),
    I64(&'a [i64]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PackedSeg {
    buf: u16,
    seg: u32,
    seg_off: isize,
    lane_stride: isize,
}

/// One present angular / scalar term in a `(vec_a, vec_b, out_seg)` group.
#[derive(Clone, Copy, Debug)]
struct AngularTerm<T> {
    y_count: u8,
    y_bufs: [u16; 2],
    y_seg_offs: [isize; 2],
    coeff: T,
}

/// One present `(vec_a, vec_b) -> out_seg` triple with a contiguous range of
/// [`AngularTerm`]s.
#[derive(Clone, Copy, Debug)]
struct PairUse {
    out_seg: u32,
    term_start: u32,
    term_end: u32,
}

/// Output-indexed entry: output `o` accumulates `scalars[triple_id] * pair_buf[pair_id]`.
#[derive(Clone, Copy, Debug)]
struct OutUse {
    pair_id: u16,
    triple_id: u32,
}

/// One unique `(vec_a, vec_b)` vector product pair with a contiguous range of
/// [`PairUse`]s.
#[derive(Clone, Copy, Debug)]
struct VecPair {
    a_buf: u16,
    a_seg: u32,
    a_seg_off: isize,
    a_packed: u16,
    b_buf: u16,
    b_seg: u32,
    b_seg_off: isize,
    b_packed: u16,
    use_start: u32,
    use_end: u32,
}

/// Local use of a [`VecPair`] inside a register output tile (`out_slot in 0..O`).
#[derive(Clone, Copy, Debug)]
struct TileUse {
    out_slot: u8,
    term_start: u32,
    term_end: u32,
}

/// Pair entry referenced by one register output tile.
#[derive(Clone, Copy, Debug)]
struct TilePair {
    a_buf: u16,
    a_seg_off: isize,
    a_packed: u16,
    b_buf: u16,
    b_seg_off: isize,
    b_packed: u16,
    use_start: u32,
    use_end: u32,
}

/// One output tile (`1..=4` output segments) for `RegisterReuse` and
/// `ScalarGroupOnly`.
#[derive(Clone, Debug)]
struct RegTile {
    out_segs: [u32; 4],
    len: usize,
    packed_segs: Vec<PackedSeg>,
    pairs: Vec<TilePair>,
    uses: Vec<TileUse>,
}

/// Structural counts reported for the grouped reassociated representation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupCounts {
    pub raw_paths: usize,
    pub triples: usize,
    pub pairs: usize,
    pub tile_pair_evals: usize,
    pub active_outputs: usize,
}

#[derive(Clone, Debug)]
struct FastReassoc<T> {
    u: usize,
    num_inputs: usize,
    out_segs: usize,
    out_s0: isize,
    out_s1: isize,
    out_s2: isize,
    out_lane_unit: bool,
    in_batch_strides: [isize; MAX_INPUTS],
    terms: Vec<AngularTerm<T>>,
    uses: Vec<PairUse>,
    pairs: Vec<VecPair>,
    /// Output-indexed CSR for single-pass register-resident output accumulation:
    /// `out_use_starts[o]..out_use_ends[o]` slices `out_uses`.
    out_use_starts: Vec<u32>,
    out_use_ends: Vec<u32>,
    out_uses: Vec<OutUse>,
    global_packed: Vec<PackedSeg>,
    reg_tiles: Vec<RegTile>,
    inactive_outputs: Vec<u32>,
    max_tile_packed: usize,
}

/// Compiled reassociated grouped plan with [`ControlPlan`] fallback.
#[derive(Clone, Debug)]
pub struct ReassocPlan<T> {
    pub config: ReassocConfig,
    pub fallback: ControlPlan<T>,
    fast: Option<FastReassoc<T>>,
    pub counts: GroupCounts,
    pub plan_bytes: usize,
}

impl<T: ScalarElem + ReassocDispatch> ReassocPlan<T> {
    pub fn compile(
        spec: &Spec<'_>,
        inputs: &[Layout<'_>],
        outputs: &[Layout<'_>],
        map_ids: &[Option<MapId>],
        config: ReassocConfig,
    ) -> Result<Self, SegPolyError> {
        assert!(
            matches!(config.edge_tile, 1 | 2),
            "edge_tile must be 1 or 2"
        );
        assert!(
            matches!(config.out_tile, 1 | 2 | 4),
            "out_tile must be 1, 2, or 4"
        );
        let fallback = ControlPlan::compile(spec, inputs, outputs)?;
        let (fast, counts) = try_build_reassoc::<T>(spec, inputs, outputs, map_ids, config);

        let plan_bytes = if let Some(ref f) = fast {
            let reg_bytes: usize = f
                .reg_tiles
                .iter()
                .map(|t| {
                    size_of::<RegTile>()
                        + t.packed_segs.len() * size_of::<PackedSeg>()
                        + t.pairs.len() * size_of::<TilePair>()
                        + t.uses.len() * size_of::<TileUse>()
                })
                .sum();
            size_of::<Self>()
                + fallback.plan_bytes
                + f.terms.len() * size_of::<AngularTerm<T>>()
                + f.uses.len() * size_of::<PairUse>()
                + f.pairs.len() * size_of::<VecPair>()
                + (f.out_use_starts.len() + f.out_use_ends.len()) * size_of::<u32>()
                + f.out_uses.len() * size_of::<OutUse>()
                + f.global_packed.len() * size_of::<PackedSeg>()
                + f.inactive_outputs.len() * size_of::<u32>()
                + reg_bytes
        } else {
            size_of::<Self>() + fallback.plan_bytes
        };

        Ok(Self {
            config,
            fallback,
            fast,
            counts,
            plan_bytes,
        })
    }

    pub fn uses_fast_path(&self) -> bool {
        self.fast.is_some()
    }

    fn worker_scratch_elems(&self) -> usize {
        let Some(ref f) = self.fast else {
            return 0;
        };
        match self.config.strategy {
            ReassocStrategy::ScalarGroupOnly | ReassocStrategy::RegisterReuse => {
                let chunk_lanes = MAX_CH_VECS * MAX_SIMD_LANES;
                self.config
                    .edge_tile
                    .saturating_mul(f.max_tile_packed)
                    .saturating_mul(chunk_lanes)
            }
            ReassocStrategy::BoundedScratchTile => {
                // Single-pass bounded L1 scratch per worker:
                // - `acc_tile`: `[out_segs, u]` ONLY when output is non-unit-stride (`!out_lane_unit`);
                //   0 when output lanes are contiguous (accumulates directly in receiver row in L1)!
                // - `pair_buf`: `[E, num_pairs, CHUNK_VECS * lane_width::<T>()]` (~11 KiB on AVX2!)
                // - `pack_buf`: `[E, global_packed, u]` (packed ONCE per edge!)
                // - `scalars`:  `[E, num_triples]` (computed ONCE per edge!)
                let acc_elems = if f.out_lane_unit { 0 } else { f.out_segs * f.u };
                let chunk_elems = (CHUNK_VECS * lane_width::<T>()).max(1);
                let pair_elems = self.config.edge_tile * f.pairs.len() * chunk_elems;
                let pack_elems = self.config.edge_tile * f.global_packed.len() * f.u;
                let scalar_elems = self.config.edge_tile * f.uses.len();
                acc_elems + pair_elems + pack_elems + scalar_elems
            }
        }
    }

    pub fn scratch_len(&self, workers: usize, max_batch: usize) -> usize {
        let fast_need = workers.max(1).saturating_mul(self.worker_scratch_elems());
        let fb_need = self.fallback.scratch_len(workers, max_batch);
        fast_need.max(fb_need)
    }

    pub fn scratch_bytes_per_worker(&self, max_batch: usize) -> usize {
        if self.fast.is_some() {
            self.worker_scratch_elems() * size_of::<T>()
        } else {
            self.fallback.scratch_bytes_per_worker(max_batch)
        }
    }

    pub fn execute_into(
        &self,
        outputs: &mut [RawStridedMut<'_, T>],
        inputs: &[RawStridedRef<'_, T>],
        indexes: &[&[IndexMode<'_>]],
        topologies: &[&RunIndex],
        scratch: &mut [T],
        exec: Exec<'_>,
    ) -> Result<(), SegPolyError> {
        self.execute(outputs, inputs, indexes, topologies, scratch, exec, true)
    }

    pub fn execute_acc(
        &self,
        outputs: &mut [RawStridedMut<'_, T>],
        inputs: &[RawStridedRef<'_, T>],
        indexes: &[&[IndexMode<'_>]],
        topologies: &[&RunIndex],
        scratch: &mut [T],
        exec: Exec<'_>,
    ) -> Result<(), SegPolyError> {
        self.execute(outputs, inputs, indexes, topologies, scratch, exec, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &self,
        outputs: &mut [RawStridedMut<'_, T>],
        inputs: &[RawStridedRef<'_, T>],
        indexes: &[&[IndexMode<'_>]],
        topologies: &[&RunIndex],
        scratch: &mut [T],
        exec: Exec<'_>,
        into: bool,
    ) -> Result<(), SegPolyError> {
        let Some(ref fast) = self.fast else {
            return if into {
                self.fallback
                    .execute_into(outputs, inputs, indexes, topologies, scratch, exec)
            } else {
                self.fallback
                    .execute_acc(outputs, inputs, indexes, topologies, scratch, exec)
            };
        };

        if inputs.len() != fast.num_inputs || outputs.len() != 1 || topologies.len() != 1 {
            return if into {
                self.fallback
                    .execute_into(outputs, inputs, indexes, topologies, scratch, exec)
            } else {
                self.fallback
                    .execute_acc(outputs, inputs, indexes, topologies, scratch, exec)
            };
        }
        let runs = topologies[0];
        let ptr = runs.ptr();
        let num_runs = ptr.len().saturating_sub(1);
        let batch = ptr.last().copied().unwrap_or(0);
        if outputs[0].dims()[0] != num_runs
            || outputs[0].dims()[1] != fast.out_segs
            || outputs[0].dims()[2] != fast.u
            || outputs[0].strides() != [fast.out_s0, fast.out_s1, fast.out_s2]
        {
            return if into {
                self.fallback
                    .execute_into(outputs, inputs, indexes, topologies, scratch, exec)
            } else {
                self.fallback
                    .execute_acc(outputs, inputs, indexes, topologies, scratch, exec)
            };
        }

        let mut in_ptrs = [SyncConstPtr(core::ptr::null::<T>()); MAX_INPUTS];
        let mut in_idx = [RowIdx::Batched; MAX_INPUTS];
        for b in 0..fast.num_inputs {
            in_ptrs[b] = SyncConstPtr(inputs[b].ptr());
            let view_rows = inputs[b].dims()[0];
            match &indexes[b][0] {
                IndexMode::Batched => {
                    if view_rows != batch {
                        return Err(SegPolyError::BatchExtentMismatch {
                            buffer: b,
                            extent: view_rows,
                            batch,
                        });
                    }
                    in_idx[b] = RowIdx::Batched;
                }
                IndexMode::Shared => {
                    if view_rows != 1 {
                        return Err(SegPolyError::BatchExtentMismatch {
                            buffer: b,
                            extent: view_rows,
                            batch: 1,
                        });
                    }
                    in_idx[b] = RowIdx::Shared;
                }
                IndexMode::Gather(idx) => {
                    if idx.len() != batch {
                        return Err(SegPolyError::BatchExtentMismatch {
                            buffer: b,
                            extent: idx.len(),
                            batch,
                        });
                    }
                    for &v in *idx {
                        if v < 0 || v as usize >= view_rows {
                            return Err(SegPolyError::IndexOutOfRange {
                                buffer: b,
                                index: i64::from(v),
                                extent: view_rows,
                            });
                        }
                    }
                    in_idx[b] = RowIdx::I32(idx);
                }
                IndexMode::Gather64(idx) => {
                    if idx.len() != batch {
                        return Err(SegPolyError::BatchExtentMismatch {
                            buffer: b,
                            extent: idx.len(),
                            batch,
                        });
                    }
                    for &v in *idx {
                        if v < 0 || v as usize >= view_rows {
                            return Err(SegPolyError::IndexOutOfRange {
                                buffer: b,
                                index: v,
                                extent: view_rows,
                            });
                        }
                    }
                    in_idx[b] = RowIdx::I64(idx);
                }
                IndexMode::Scatter(_) => {
                    return Err(SegPolyError::IndexModeNotAllowed { buffer: b });
                }
            }
        }

        if num_runs == 0 || fast.out_segs == 0 || fast.u == 0 {
            return Ok(());
        }

        let per_worker = self.worker_scratch_elems();
        let max_workers = match scratch.len().checked_div(per_worker) {
            None => exec.budget().get(),
            Some(0) => {
                return Err(SegPolyError::ScratchTooSmall {
                    need: per_worker,
                    got: scratch.len(),
                });
            }
            Some(fit) => fit.min(exec.budget().get()),
        };
        let width = if exec.is_serial() {
            1
        } else {
            max_workers.min(num_runs).max(1)
        };

        let out_ptr = SyncPtr(outputs[0].as_mut_ptr());
        let scratch_ptr = SyncPtr(scratch.as_mut_ptr());
        let perm = runs.perm();
        let config = self.config;

        if width <= 1 {
            unsafe {
                T::dispatch_reassoc(
                    fast,
                    config,
                    &in_ptrs,
                    &in_idx,
                    out_ptr,
                    ptr,
                    perm,
                    0..num_runs,
                    scratch_ptr,
                    per_worker,
                    into,
                );
            }
        } else {
            exec.fork(width, |child, _token| {
                let run_range = balanced_run_range(ptr, child, width);
                let worker_scratch = unsafe { scratch_ptr.add(child * per_worker) };
                unsafe {
                    T::dispatch_reassoc(
                        fast,
                        config,
                        &in_ptrs,
                        &in_idx,
                        out_ptr,
                        ptr,
                        perm,
                        run_range,
                        worker_scratch,
                        per_worker,
                        into,
                    );
                }
            });
        }
        Ok(())
    }
}

fn balanced_run_range(ptr: &[usize], child: usize, width: usize) -> core::ops::Range<usize> {
    let num_runs = ptr.len().saturating_sub(1);
    let total_edges = ptr.last().copied().unwrap_or(0);
    let boundary = |idx: usize| -> usize {
        if idx == 0 {
            return 0;
        }
        if idx >= width {
            return num_runs;
        }
        if total_edges == 0 {
            return (num_runs * idx) / width;
        }
        let target = (total_edges as u128 * idx as u128 / width as u128) as usize;
        let (mut lo, mut hi) = (0usize, num_runs);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ptr[mid] < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    };
    boundary(child)..boundary(child + 1)
}

/// Structural plan cache for [`ReassocPlan<T>`].
#[derive(Debug)]
pub struct ReassocCache<T> {
    inner: PlanCache<ReassocPlan<T>>,
    config: ReassocConfig,
}

impl<T: ScalarElem + ReassocDispatch> ReassocCache<T> {
    pub fn new(config: ReassocConfig) -> Self {
        Self {
            inner: PlanCache::new(),
            config,
        }
    }

    pub fn get_or_compile(
        &mut self,
        spec: &Spec<'_>,
        inputs: &[Layout<'_>],
        outputs: &[Layout<'_>],
        map_ids: &[Option<MapId>],
    ) -> Result<&ReassocPlan<T>, SegPolyError> {
        let key = PlanKey::from_spec::<T>(spec, inputs, outputs, map_ids);
        let config = self.config;
        self.inner.get_or_compile(key, || {
            ReassocPlan::compile(spec, inputs, outputs, map_ids, config)
        })
    }

    pub fn stats(&self) -> super::key::CacheStats {
        self.inner.stats()
    }
}

fn try_build_reassoc<T: ScalarElem>(
    spec: &Spec<'_>,
    inputs: &[Layout<'_>],
    outputs: &[Layout<'_>],
    map_ids: &[Option<MapId>],
    config: ReassocConfig,
) -> (Option<FastReassoc<T>>, GroupCounts) {
    let empty_counts = GroupCounts {
        raw_paths: spec.paths.len(),
        ..Default::default()
    };
    if outputs.len() != 1 || inputs.len() > MAX_INPUTS || spec.operations.is_empty() {
        return (None, empty_counts);
    }
    let num_inputs = inputs.len();
    if !matches!(spec.indexes[num_inputs][0], IndexMode::Scatter(slot) if slot.0 == 0) {
        return (None, empty_counts);
    }
    let u = inputs
        .iter()
        .chain(outputs.iter())
        .map(|l| l.dims[2])
        .max()
        .unwrap_or(1);
    let out_layout = &outputs[0];
    let out_segs = out_layout.dims[1];
    if out_layout.dims[2] != u || u == 0 || out_segs == 0 {
        return (None, empty_counts);
    }

    let in_classes: Vec<StrideClass> = inputs.iter().map(StrideClass::classify).collect();
    let in_modes: Vec<LogicalIndexMode> = (0..num_inputs)
        .map(|b| LogicalIndexMode::from_index_mode(&spec.indexes[b][0], map_ids[b]))
        .collect();
    let mut in_batch_strides = [0isize; MAX_INPUTS];
    for (b, layout) in inputs.iter().enumerate() {
        in_batch_strides[b] = layout.strides[0];
    }

    type PairKey = (u16, u32, u16, u32);
    let mut pair_order: Vec<PairKey> = Vec::new();
    let mut pair_map: HashMap<PairKey, usize> = HashMap::new();
    let mut per_pair_triples: Vec<Vec<(u32, Vec<AngularTerm<T>>)>> = Vec::new();
    let mut per_pair_out_idx: Vec<HashMap<u32, usize>> = Vec::new();
    let mut raw_paths = 0usize;

    for op in spec.operations {
        let nin = op.buffers.len().saturating_sub(1);
        let mut vec_pos = [0usize; 2];
        let mut vec_cnt = 0usize;
        let mut scl_pos = [0usize; 2];
        let mut scl_cnt = 0usize;
        for (t, &buf_u32) in op.buffers.iter().enumerate().take(nin) {
            let buf = buf_u32 as usize;
            if in_classes[buf].is_splat() {
                if scl_cnt >= 2 {
                    return (None, empty_counts);
                }
                scl_pos[scl_cnt] = t;
                scl_cnt += 1;
            } else {
                if vec_cnt >= 2 {
                    return (None, empty_counts);
                }
                vec_pos[vec_cnt] = t;
                vec_cnt += 1;
            }
        }
        if vec_cnt != 2 {
            return (None, empty_counts);
        }

        let a_buf = op.buffers[vec_pos[0]] as u16;
        let b_buf = op.buffers[vec_pos[1]] as u16;
        let start = op.path_start as usize;
        let end = start + op.num_paths as usize;
        for p in &spec.paths[start..end] {
            raw_paths += 1;
            let mut a_k = (a_buf, p.segments[vec_pos[0]]);
            let mut b_k = (b_buf, p.segments[vec_pos[1]]);
            if a_k.0 == b_k.0 && in_modes[a_k.0 as usize] == in_modes[b_k.0 as usize] && a_k > b_k {
                core::mem::swap(&mut a_k, &mut b_k);
            }
            let pk: PairKey = (a_k.0, a_k.1, b_k.0, b_k.1);
            let pid = match pair_map.get(&pk).copied() {
                Some(id) => id,
                None => {
                    let id = pair_order.len();
                    pair_order.push(pk);
                    pair_map.insert(pk, id);
                    per_pair_triples.push(Vec::new());
                    per_pair_out_idx.push(HashMap::new());
                    id
                }
            };
            let out_seg = p.segments[nin];
            let mut y_bufs = [0u16; 2];
            let mut y_seg_offs = [0isize; 2];
            for s in 0..scl_cnt {
                let yb = op.buffers[scl_pos[s]] as u16;
                let ys = p.segments[scl_pos[s]];
                y_bufs[s] = yb;
                y_seg_offs[s] = ys as isize * inputs[yb as usize].strides[1];
            }
            let term = AngularTerm {
                y_count: scl_cnt as u8,
                y_bufs,
                y_seg_offs,
                coeff: T::from_coefficient(p.coefficient),
            };
            let tidx = match per_pair_out_idx[pid].get(&out_seg).copied() {
                Some(i) => i,
                None => {
                    let i = per_pair_triples[pid].len();
                    per_pair_triples[pid].push((out_seg, Vec::new()));
                    per_pair_out_idx[pid].insert(out_seg, i);
                    i
                }
            };
            per_pair_triples[pid][tidx].1.push(term);
        }
    }

    if raw_paths == 0 {
        return (None, empty_counts);
    }

    let num_pairs = pair_order.len();
    let num_triples: usize = per_pair_triples.iter().map(Vec::len).sum();
    if !config.allow_no_reuse && num_triples == raw_paths && num_pairs == num_triples {
        return (
            None,
            GroupCounts {
                raw_paths,
                triples: num_triples,
                pairs: num_pairs,
                tile_pair_evals: num_pairs,
                active_outputs: 0,
            },
        );
    }

    let mut global_packed_map: HashMap<(u16, u32), u16> = HashMap::new();
    let mut global_packed: Vec<PackedSeg> = Vec::new();
    let mut intern_global_packed = |buf: u16, seg: u32| -> u16 {
        if !in_classes[buf as usize].is_packed() {
            return u16::MAX;
        }
        if let Some(&slot) = global_packed_map.get(&(buf, seg)) {
            return slot;
        }
        let slot = global_packed.len() as u16;
        global_packed.push(PackedSeg {
            buf,
            seg,
            seg_off: seg as isize * inputs[buf as usize].strides[1],
            lane_stride: inputs[buf as usize].strides[2],
        });
        global_packed_map.insert((buf, seg), slot);
        slot
    };

    let mut sorted_pair_indices: Vec<usize> = (0..num_pairs).collect();
    sorted_pair_indices.sort_by_key(|&i| {
        let (ab, asg, bb, bsg) = pair_order[i];
        (ab, bb, bsg, asg)
    });

    let mut terms: Vec<AngularTerm<T>> = Vec::with_capacity(raw_paths);
    let mut uses: Vec<PairUse> = Vec::with_capacity(num_triples);
    let mut pairs: Vec<VecPair> = Vec::with_capacity(num_pairs);
    let mut out_pair_sigs: Vec<Vec<(u16, u16, u32, usize)>> = vec![Vec::new(); out_segs];
    let mut per_out_uses: Vec<Vec<OutUse>> = vec![Vec::new(); out_segs];

    for orig_pid in sorted_pair_indices {
        let (a_buf, a_seg, b_buf, b_seg) = pair_order[orig_pid];
        let a_packed = intern_global_packed(a_buf, a_seg);
        let b_packed = intern_global_packed(b_buf, b_seg);
        let new_pid = pairs.len();
        let use_start = uses.len() as u32;

        let mut triples = core::mem::take(&mut per_pair_triples[orig_pid]);
        triples.sort_by_key(|(o, _)| *o);
        for (out_seg, tlist) in triples {
            let triple_id = uses.len() as u32;
            let term_start = terms.len() as u32;
            terms.extend(tlist);
            let term_end = terms.len() as u32;
            uses.push(PairUse {
                out_seg,
                term_start,
                term_end,
            });
            out_pair_sigs[out_seg as usize].push((a_buf, b_buf, b_seg, new_pid));
            per_out_uses[out_seg as usize].push(OutUse {
                pair_id: new_pid as u16,
                triple_id,
            });
        }
        let use_end = uses.len() as u32;
        pairs.push(VecPair {
            a_buf,
            a_seg,
            a_seg_off: a_seg as isize * inputs[a_buf as usize].strides[1],
            a_packed,
            b_buf,
            b_seg,
            b_seg_off: b_seg as isize * inputs[b_buf as usize].strides[1],
            b_packed,
            use_start,
            use_end,
        });
    }

    // Flatten output-indexed CSR: `out_seg -> [(pair_id, triple_id)]`.
    let mut out_use_starts = Vec::with_capacity(out_segs);
    let mut out_use_ends = Vec::with_capacity(out_segs);
    let mut out_uses = Vec::with_capacity(num_triples);
    for uses_o in per_out_uses.iter().take(out_segs) {
        out_use_starts.push(out_uses.len() as u32);
        out_uses.extend_from_slice(uses_o);
        out_use_ends.push(out_uses.len() as u32);
    }

    let mut active_outputs: Vec<u32> = Vec::new();
    let mut inactive_outputs: Vec<u32> = Vec::new();
    for (o, sigs) in out_pair_sigs.iter().enumerate().take(out_segs) {
        if sigs.is_empty() {
            inactive_outputs.push(o as u32);
        } else {
            active_outputs.push(o as u32);
        }
    }
    active_outputs.sort_by_key(|&o| {
        let sig = &out_pair_sigs[o as usize];
        (sig[0].0, sig[0].1, sig[0].2, sig[0].3, o)
    });

    let mut reg_tiles: Vec<RegTile> = Vec::new();
    let mut max_tile_packed = 0usize;
    let mut tile_pair_evals = 0usize;
    for chunk in active_outputs.chunks(config.out_tile) {
        let mut out_segs_arr = [0u32; 4];
        for (i, &o) in chunk.iter().enumerate() {
            out_segs_arr[i] = o;
        }
        let mut tile_packed_map: HashMap<(u16, u32), u16> = HashMap::new();
        let mut tile_packed: Vec<PackedSeg> = Vec::new();
        let mut intern_tile_packed = |buf: u16, seg: u32| -> u16 {
            if !in_classes[buf as usize].is_packed() {
                return u16::MAX;
            }
            if let Some(&slot) = tile_packed_map.get(&(buf, seg)) {
                return slot;
            }
            let slot = tile_packed.len() as u16;
            tile_packed.push(PackedSeg {
                buf,
                seg,
                seg_off: seg as isize * inputs[buf as usize].strides[1],
                lane_stride: inputs[buf as usize].strides[2],
            });
            tile_packed_map.insert((buf, seg), slot);
            slot
        };

        let mut tile_pairs: Vec<TilePair> = Vec::new();
        let mut tile_uses: Vec<TileUse> = Vec::new();
        for pair in &pairs {
            let u_start = tile_uses.len() as u32;
            for u_entry in &uses[pair.use_start as usize..pair.use_end as usize] {
                if let Some(slot) = chunk.iter().position(|&o| o == u_entry.out_seg) {
                    tile_uses.push(TileUse {
                        out_slot: slot as u8,
                        term_start: u_entry.term_start,
                        term_end: u_entry.term_end,
                    });
                }
            }
            let u_end = tile_uses.len() as u32;
            if u_end > u_start {
                let a_packed = intern_tile_packed(pair.a_buf, pair.a_seg);
                let b_packed = intern_tile_packed(pair.b_buf, pair.b_seg);
                tile_pairs.push(TilePair {
                    a_buf: pair.a_buf,
                    a_seg_off: pair.a_seg_off,
                    a_packed,
                    b_buf: pair.b_buf,
                    b_seg_off: pair.b_seg_off,
                    b_packed,
                    use_start: u_start,
                    use_end: u_end,
                });
            }
        }
        max_tile_packed = max_tile_packed.max(tile_packed.len());
        tile_pair_evals += tile_pairs.len();
        reg_tiles.push(RegTile {
            out_segs: out_segs_arr,
            len: chunk.len(),
            packed_segs: tile_packed,
            pairs: tile_pairs,
            uses: tile_uses,
        });
    }

    let counts = GroupCounts {
        raw_paths,
        triples: num_triples,
        pairs: num_pairs,
        tile_pair_evals,
        active_outputs: active_outputs.len(),
    };

    (
        Some(FastReassoc {
            u,
            num_inputs,
            out_segs,
            out_s0: out_layout.strides[0],
            out_s1: out_layout.strides[1],
            out_s2: out_layout.strides[2],
            out_lane_unit: out_layout.strides[2] == 1,
            in_batch_strides,
            terms,
            uses,
            pairs,
            out_use_starts,
            out_use_ends,
            out_uses,
            global_packed,
            reg_tiles,
            inactive_outputs,
            max_tile_packed,
        }),
        counts,
    )
}

#[inline(always)]
unsafe fn resolve_input_rows(
    num_inputs: usize,
    in_idx: &[RowIdx<'_>; MAX_INPUTS],
    in_batch_strides: &[isize; MAX_INPUTS],
    point: usize,
) -> [isize; MAX_INPUTS] {
    let mut rows = [0isize; MAX_INPUTS];
    for b in 0..num_inputs {
        let row = match in_idx[b] {
            RowIdx::Batched => point as isize,
            RowIdx::Shared => 0,
            RowIdx::I32(idx) => (unsafe { *idx.get_unchecked(point) }) as isize,
            RowIdx::I64(idx) => (unsafe { *idx.get_unchecked(point) }) as isize,
        };
        rows[b] = row * in_batch_strides[b];
    }
    rows
}

#[inline(always)]
fn same_row_mask(
    num_inputs: usize,
    rows0: &[isize; MAX_INPUTS],
    rows1: &[isize; MAX_INPUTS],
) -> u16 {
    let mut mask = 0u16;
    for b in 0..num_inputs {
        if rows0[b] == rows1[b] {
            mask |= 1u16 << b;
        }
    }
    mask
}

/// Sealed dispatch trait for `f32` and `f64` runtime SIMD kernels.
#[allow(private_interfaces)]
pub trait ReassocDispatch: ScalarElem {
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch_reassoc(
        fast: &FastReassoc<Self>,
        config: ReassocConfig,
        in_ptrs: &[SyncConstPtr<Self>; MAX_INPUTS],
        in_idx: &[RowIdx<'_>; MAX_INPUTS],
        out_ptr: SyncPtr<Self>,
        run_ptr: &[usize],
        perm: Option<&[usize]>,
        run_range: core::ops::Range<usize>,
        worker_scratch: SyncPtr<Self>,
        worker_scratch_len: usize,
        into: bool,
    );
}

macro_rules! impl_reassoc_simd {
    (
        $elem:ty,
        $args:ident,
        $bnd_worker:ident,
        $reg_worker:ident,
        $eval_scalar:ident,
        $reg_chunk:ident,
        $vec_ty:ident,
        $lanes_const:ident,
        $splat:ident,
        $mul:ident,
        $mul_add:ident,
        $as_simd:ident,
        $as_mut_simd:ident
    ) => {
        struct $args<'a> {
            fast: &'a FastReassoc<$elem>,
            in_ptrs: &'a [SyncConstPtr<$elem>; MAX_INPUTS],
            in_idx: &'a [RowIdx<'a>; MAX_INPUTS],
            out_ptr: SyncPtr<$elem>,
            run_ptr: &'a [usize],
            perm: Option<&'a [usize]>,
            run_range: core::ops::Range<usize>,
            worker_scratch: SyncPtr<$elem>,
            worker_scratch_len: usize,
            into: bool,
        }

        #[inline(always)]
        unsafe fn $eval_scalar(
            terms: &[AngularTerm<$elem>],
            in_ptrs: &[SyncConstPtr<$elem>; MAX_INPUTS],
            rows: &[isize; MAX_INPUTS],
            start: u32,
            end: u32,
        ) -> $elem {
            let s = start as usize;
            let e = end as usize;
            let first = unsafe { terms.get_unchecked(s) };
            let mut sum = if first.y_count == 1 {
                let b0 = first.y_bufs[0] as usize;
                first.coeff * unsafe { *in_ptrs[b0].0.offset(rows[b0] + first.y_seg_offs[0]) }
            } else if first.y_count == 0 {
                first.coeff
            } else {
                let b0 = first.y_bufs[0] as usize;
                let b1 = first.y_bufs[1] as usize;
                first.coeff
                    * unsafe { *in_ptrs[b0].0.offset(rows[b0] + first.y_seg_offs[0]) }
                    * unsafe { *in_ptrs[b1].0.offset(rows[b1] + first.y_seg_offs[1]) }
            };
            let mut i = s + 1;
            while i < e {
                let t = unsafe { terms.get_unchecked(i) };
                let val = if t.y_count == 1 {
                    let b0 = t.y_bufs[0] as usize;
                    t.coeff * unsafe { *in_ptrs[b0].0.offset(rows[b0] + t.y_seg_offs[0]) }
                } else if t.y_count == 0 {
                    t.coeff
                } else {
                    let b0 = t.y_bufs[0] as usize;
                    let b1 = t.y_bufs[1] as usize;
                    t.coeff
                        * unsafe { *in_ptrs[b0].0.offset(rows[b0] + t.y_seg_offs[0]) }
                        * unsafe { *in_ptrs[b1].0.offset(rows[b1] + t.y_seg_offs[1]) }
                };
                sum += val;
                i += 1;
            }
            sum
        }

        // ---- Single-pass BoundedScratchTile kernel (`edge_tile -> ch_chunk -> output`) ----
        // Streams `W`, `X`, `Y`, `senders` strictly ONCE per receiver, computes scalar
        // factors ONCE per edge, computes unique `(i, k)` products ONCE per `(edge, ch_chunk)`
        // into a tiny L1-hot buffer, and keeps 8 SIMD vectors of each output in registers!
        struct $bnd_worker<'a, const E: usize> {
            w: $args<'a>,
        }

        impl<const E: usize> WithSimd for $bnd_worker<'_, E> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                let w = &self.w;
                let fast = w.fast;
                let u = fast.u;
                let out_segs = fast.out_segs;
                let num_pairs = fast.pairs.len();
                let num_triples = fast.uses.len();
                let lanes = S::$lanes_const;
                let n_vecs = u / lanes;
                let full_chunks = n_vecs / CHUNK_VECS;
                let chunk_elems = CHUNK_VECS * lanes;

                let scratch_slice = unsafe {
                    core::slice::from_raw_parts_mut(w.worker_scratch.0, w.worker_scratch_len)
                };
                let acc_elems = if fast.out_lane_unit { 0 } else { out_segs * u };
                let pair_row = chunk_elems.max(1);
                let pair_stride = num_pairs * pair_row;
                let pair_elems = E * pair_stride;
                let pack_stride = fast.global_packed.len() * u;
                let pack_elems = E * pack_stride;
                let (acc_tile, rest) = scratch_slice.split_at_mut(acc_elems);
                let (pair_buf, rest) = rest.split_at_mut(pair_elems);
                let (pack_buf, rest) = rest.split_at_mut(pack_elems);
                let scalars = &mut rest[..E * num_triples];

                // Helper to pack all referenced strided segments ONCE for one edge.
                macro_rules! pack_edge {
                    ($rows:expr, $dst_pack:expr) => {{
                        for (ps_idx, ps) in fast.global_packed.iter().enumerate() {
                            let b = ps.buf as usize;
                            let ls = ps.lane_stride;
                            let mut src = unsafe { w.in_ptrs[b].0.offset($rows[b] + ps.seg_off) };
                            let dst = &mut $dst_pack[ps_idx * u..(ps_idx + 1) * u];
                            for l in 0..u {
                                unsafe {
                                    *dst.get_unchecked_mut(l) = *src;
                                    src = src.offset(ls);
                                }
                            }
                        }
                    }};
                }

                // Helper to compute all `num_triples` scalar factors ONCE for one edge.
                macro_rules! eval_edge_scalars {
                    ($rows:expr, $dst_sc:expr) => {{
                        for (tid, u_entry) in fast.uses.iter().enumerate() {
                            unsafe {
                                *$dst_sc.get_unchecked_mut(tid) = $eval_scalar(
                                    &fast.terms,
                                    w.in_ptrs,
                                    &$rows,
                                    u_entry.term_start,
                                    u_entry.term_end,
                                );
                            }
                        }
                    }};
                }

                // Helper to compute `num_pairs` products for `CHUNK_VECS` SIMD vectors.
                macro_rules! compute_pairs_chunk {
                    ($rows:expr, $pack_sl:expr, $ch_start:expr, $dst_pairs:expr) => {{
                        for (pid, pair) in fast.pairs.iter().enumerate() {
                            let a_ptr: *const $elem = if pair.a_packed != u16::MAX {
                                unsafe {
                                    $pack_sl
                                        .as_ptr()
                                        .add(pair.a_packed as usize * u + $ch_start)
                                }
                            } else {
                                let ab = pair.a_buf as usize;
                                unsafe {
                                    w.in_ptrs[ab]
                                        .0
                                        .offset($rows[ab] + pair.a_seg_off)
                                        .add($ch_start)
                                }
                            };
                            let b_ptr: *const $elem = if pair.b_packed != u16::MAX {
                                unsafe {
                                    $pack_sl
                                        .as_ptr()
                                        .add(pair.b_packed as usize * u + $ch_start)
                                }
                            } else {
                                let bb = pair.b_buf as usize;
                                unsafe {
                                    w.in_ptrs[bb]
                                        .0
                                        .offset($rows[bb] + pair.b_seg_off)
                                        .add($ch_start)
                                }
                            };
                            let ah = S::$as_simd(unsafe {
                                core::slice::from_raw_parts(a_ptr, chunk_elems)
                            })
                            .0;
                            let bh = S::$as_simd(unsafe {
                                core::slice::from_raw_parts(b_ptr, chunk_elems)
                            })
                            .0;
                            let dh = S::$as_mut_simd(
                                &mut $dst_pairs[pid * pair_row..pid * pair_row + chunk_elems],
                            )
                            .0;
                            for k in 0..CHUNK_VECS {
                                unsafe {
                                    *dh.get_unchecked_mut(k) =
                                        simd.$mul(*ah.get_unchecked(k), *bh.get_unchecked(k));
                                }
                            }
                        }
                    }};
                }

                // Helper to compute `num_pairs` products for `1` SIMD vector.
                macro_rules! compute_pairs_one_vec {
                    ($rows:expr, $pack_sl:expr, $ch_start:expr, $dst_pairs:expr) => {{
                        for (pid, pair) in fast.pairs.iter().enumerate() {
                            let a_ptr: *const $elem = if pair.a_packed != u16::MAX {
                                unsafe {
                                    $pack_sl
                                        .as_ptr()
                                        .add(pair.a_packed as usize * u + $ch_start)
                                }
                            } else {
                                let ab = pair.a_buf as usize;
                                unsafe {
                                    w.in_ptrs[ab]
                                        .0
                                        .offset($rows[ab] + pair.a_seg_off)
                                        .add($ch_start)
                                }
                            };
                            let b_ptr: *const $elem = if pair.b_packed != u16::MAX {
                                unsafe {
                                    $pack_sl
                                        .as_ptr()
                                        .add(pair.b_packed as usize * u + $ch_start)
                                }
                            } else {
                                let bb = pair.b_buf as usize;
                                unsafe {
                                    w.in_ptrs[bb]
                                        .0
                                        .offset($rows[bb] + pair.b_seg_off)
                                        .add($ch_start)
                                }
                            };
                            let av =
                                S::$as_simd(unsafe { core::slice::from_raw_parts(a_ptr, lanes) }).0
                                    [0];
                            let bv =
                                S::$as_simd(unsafe { core::slice::from_raw_parts(b_ptr, lanes) }).0
                                    [0];
                            let dv = S::$as_mut_simd(
                                &mut $dst_pairs[pid * pair_row..pid * pair_row + lanes],
                            )
                            .0;
                            dv[0] = simd.$mul(av, bv);
                        }
                    }};
                }

                for run in w.run_range.clone() {
                    let run_start = w.run_ptr[run];
                    let run_end = w.run_ptr[run + 1];
                    let count = run_end - run_start;
                    let dest_row_base = unsafe { w.out_ptr.0.offset(run as isize * fast.out_s0) };

                    // Output base and segment stride for the hot accumulation:
                    // directly in `M[receiver]` when output lanes are contiguous!
                    let (acc_base, acc_s1): (*mut $elem, isize) = if fast.out_lane_unit {
                        if w.into {
                            for seg in 0..out_segs {
                                let sp =
                                    unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                                unsafe { core::slice::from_raw_parts_mut(sp, u) }.fill(0.0);
                            }
                        }
                        (dest_row_base, fast.out_s1)
                    } else {
                        if w.into {
                            acc_tile.fill(0.0);
                        } else {
                            for seg in 0..out_segs {
                                let sp =
                                    unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                                for l in 0..u {
                                    acc_tile[seg * u + l] =
                                        unsafe { *sp.offset(l as isize * fast.out_s2) };
                                }
                            }
                        }
                        (acc_tile.as_mut_ptr(), u as isize)
                    };

                    if count == 0 {
                        if !fast.out_lane_unit && w.into {
                            for seg in 0..out_segs {
                                let sp =
                                    unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                                for l in 0..u {
                                    unsafe { *sp.offset(l as isize * fast.out_s2) = 0.0 };
                                }
                            }
                        }
                        continue;
                    }

                    let mut pos = 0usize;
                    if E == 2 {
                        while pos + 1 < count {
                            let s0 = run_start + pos;
                            let s1 = s0 + 1;
                            let p0 = match w.perm {
                                Some(p) => unsafe { *p.get_unchecked(s0) },
                                None => s0,
                            };
                            let p1 = match w.perm {
                                Some(p) => unsafe { *p.get_unchecked(s1) },
                                None => s1,
                            };
                            let rows0 = unsafe {
                                resolve_input_rows(
                                    fast.num_inputs,
                                    w.in_idx,
                                    &fast.in_batch_strides,
                                    p0,
                                )
                            };
                            let rows1 = unsafe {
                                resolve_input_rows(
                                    fast.num_inputs,
                                    w.in_idx,
                                    &fast.in_batch_strides,
                                    p1,
                                )
                            };
                            let same_mask = same_row_mask(fast.num_inputs, &rows0, &rows1);

                            let (pack0, pack1) = pack_buf.split_at_mut(pack_stride);
                            pack_edge!(rows0, pack0);
                            if !fast.global_packed.is_empty() {
                                for (ps_idx, ps) in fast.global_packed.iter().enumerate() {
                                    let b = ps.buf as usize;
                                    let dst1 = &mut pack1[ps_idx * u..(ps_idx + 1) * u];
                                    if (same_mask & (1u16 << b)) != 0 {
                                        dst1.copy_from_slice(&pack0[ps_idx * u..(ps_idx + 1) * u]);
                                    } else {
                                        let ls = ps.lane_stride;
                                        let mut src1 =
                                            unsafe { w.in_ptrs[b].0.offset(rows1[b] + ps.seg_off) };
                                        for l in 0..u {
                                            unsafe {
                                                *dst1.get_unchecked_mut(l) = *src1;
                                                src1 = src1.offset(ls);
                                            }
                                        }
                                    }
                                }
                            }

                            let (sc0, sc1) = scalars.split_at_mut(num_triples);
                            eval_edge_scalars!(rows0, sc0);
                            eval_edge_scalars!(rows1, sc1);

                            let (pbuf0, pbuf1) = pair_buf.split_at_mut(pair_stride);

                            // 1) Main `CHUNK_VECS` (8 SIMD vectors) chunks:
                            //    compute `v0[0..22]` and `v1[0..22]` once, then keep
                            //    `acc[o]` in 8 SIMD registers across ALL pairs and BOTH edges!
                            for chunk in 0..full_chunks {
                                let ch_start = chunk * chunk_elems;
                                compute_pairs_chunk!(rows0, pack0, ch_start, pbuf0);
                                compute_pairs_chunk!(rows1, pack1, ch_start, pbuf1);

                                for o in 0..out_segs {
                                    let us = fast.out_use_starts[o] as usize;
                                    let ue = fast.out_use_ends[o] as usize;
                                    if us == ue {
                                        continue;
                                    }
                                    let dst_ptr = unsafe {
                                        acc_base.offset(o as isize * acc_s1).add(ch_start)
                                    };
                                    let dh = S::$as_mut_simd(unsafe {
                                        core::slice::from_raw_parts_mut(dst_ptr, chunk_elems)
                                    })
                                    .0;
                                    let mut acc: [S::$vec_ty; CHUNK_VECS] =
                                        core::array::from_fn(|k| unsafe { *dh.get_unchecked(k) });
                                    for u_item in &fast.out_uses[us..ue] {
                                        let pid = u_item.pair_id as usize;
                                        let tid = u_item.triple_id as usize;
                                        let sv0 = simd.$splat(unsafe { *sc0.get_unchecked(tid) });
                                        let sv1 = simd.$splat(unsafe { *sc1.get_unchecked(tid) });
                                        let v0h = S::$as_simd(
                                            &pbuf0[pid * pair_row..pid * pair_row + chunk_elems],
                                        )
                                        .0;
                                        let v1h = S::$as_simd(
                                            &pbuf1[pid * pair_row..pid * pair_row + chunk_elems],
                                        )
                                        .0;
                                        for k in 0..CHUNK_VECS {
                                            let t = simd.$mul_add(
                                                sv0,
                                                unsafe { *v0h.get_unchecked(k) },
                                                acc[k],
                                            );
                                            acc[k] = simd.$mul_add(
                                                sv1,
                                                unsafe { *v1h.get_unchecked(k) },
                                                t,
                                            );
                                        }
                                    }
                                    for k in 0..CHUNK_VECS {
                                        unsafe { *dh.get_unchecked_mut(k) = acc[k] };
                                    }
                                }
                            }

                            // 2) Remaining single SIMD vectors.
                            for v_idx in (full_chunks * CHUNK_VECS)..n_vecs {
                                let ch_start = v_idx * lanes;
                                compute_pairs_one_vec!(rows0, pack0, ch_start, pbuf0);
                                compute_pairs_one_vec!(rows1, pack1, ch_start, pbuf1);

                                for o in 0..out_segs {
                                    let us = fast.out_use_starts[o] as usize;
                                    let ue = fast.out_use_ends[o] as usize;
                                    if us == ue {
                                        continue;
                                    }
                                    let dst_ptr = unsafe {
                                        acc_base.offset(o as isize * acc_s1).add(ch_start)
                                    };
                                    let dh = S::$as_mut_simd(unsafe {
                                        core::slice::from_raw_parts_mut(dst_ptr, lanes)
                                    })
                                    .0;
                                    let mut acc = dh[0];
                                    for u_item in &fast.out_uses[us..ue] {
                                        let pid = u_item.pair_id as usize;
                                        let tid = u_item.triple_id as usize;
                                        let sv0 = simd.$splat(unsafe { *sc0.get_unchecked(tid) });
                                        let sv1 = simd.$splat(unsafe { *sc1.get_unchecked(tid) });
                                        let v0 = S::$as_simd(
                                            &pbuf0[pid * pair_row..pid * pair_row + lanes],
                                        )
                                        .0[0];
                                        let v1 = S::$as_simd(
                                            &pbuf1[pid * pair_row..pid * pair_row + lanes],
                                        )
                                        .0[0];
                                        acc = simd.$mul_add(sv0, v0, acc);
                                        acc = simd.$mul_add(sv1, v1, acc);
                                    }
                                    dh[0] = acc;
                                }
                            }

                            // 3) Scalar tail (`n_vecs * lanes .. u`).
                            let tail_start = n_vecs * lanes;
                            if tail_start < u {
                                for lane in tail_start..u {
                                    for (pid, pair) in fast.pairs.iter().enumerate() {
                                        let a0 = if pair.a_packed != u16::MAX {
                                            pack0[pair.a_packed as usize * u + lane]
                                        } else {
                                            let ab = pair.a_buf as usize;
                                            unsafe {
                                                *w.in_ptrs[ab].0.offset(
                                                    rows0[ab] + pair.a_seg_off + lane as isize,
                                                )
                                            }
                                        };
                                        let b0 = if pair.b_packed != u16::MAX {
                                            pack0[pair.b_packed as usize * u + lane]
                                        } else {
                                            let bb = pair.b_buf as usize;
                                            unsafe {
                                                *w.in_ptrs[bb].0.offset(
                                                    rows0[bb] + pair.b_seg_off + lane as isize,
                                                )
                                            }
                                        };
                                        pbuf0[pid] = a0 * b0;

                                        let a1 = if pair.a_packed != u16::MAX {
                                            pack1[pair.a_packed as usize * u + lane]
                                        } else {
                                            let ab = pair.a_buf as usize;
                                            unsafe {
                                                *w.in_ptrs[ab].0.offset(
                                                    rows1[ab] + pair.a_seg_off + lane as isize,
                                                )
                                            }
                                        };
                                        let b1 = if pair.b_packed != u16::MAX {
                                            pack1[pair.b_packed as usize * u + lane]
                                        } else {
                                            let bb = pair.b_buf as usize;
                                            unsafe {
                                                *w.in_ptrs[bb].0.offset(
                                                    rows1[bb] + pair.b_seg_off + lane as isize,
                                                )
                                            }
                                        };
                                        pbuf1[pid] = a1 * b1;
                                    }
                                    for o in 0..out_segs {
                                        let us = fast.out_use_starts[o] as usize;
                                        let ue = fast.out_use_ends[o] as usize;
                                        if us == ue {
                                            continue;
                                        }
                                        let dst_ptr = unsafe {
                                            acc_base.offset(o as isize * acc_s1).add(lane)
                                        };
                                        let mut acc = unsafe { *dst_ptr };
                                        for u_item in &fast.out_uses[us..ue] {
                                            let pid = u_item.pair_id as usize;
                                            let tid = u_item.triple_id as usize;
                                            acc = sc0[tid].mul_add(pbuf0[pid], acc);
                                            acc = sc1[tid].mul_add(pbuf1[pid], acc);
                                        }
                                        unsafe { *dst_ptr = acc };
                                    }
                                }
                            }

                            pos += 2;
                        }
                    }

                    // 1-edge loop (either `E == 1` or odd-edge remainder for `E == 2`).
                    while pos < count {
                        let space = run_start + pos;
                        let point = match w.perm {
                            Some(p) => unsafe { *p.get_unchecked(space) },
                            None => space,
                        };
                        let rows0 = unsafe {
                            resolve_input_rows(
                                fast.num_inputs,
                                w.in_idx,
                                &fast.in_batch_strides,
                                point,
                            )
                        };
                        let pack0 = &mut pack_buf[..pack_stride];
                        pack_edge!(rows0, pack0);
                        let sc0 = &mut scalars[..num_triples];
                        eval_edge_scalars!(rows0, sc0);
                        let pbuf0 = &mut pair_buf[..pair_stride];

                        for chunk in 0..full_chunks {
                            let ch_start = chunk * chunk_elems;
                            compute_pairs_chunk!(rows0, pack0, ch_start, pbuf0);
                            for o in 0..out_segs {
                                let us = fast.out_use_starts[o] as usize;
                                let ue = fast.out_use_ends[o] as usize;
                                if us == ue {
                                    continue;
                                }
                                let dst_ptr =
                                    unsafe { acc_base.offset(o as isize * acc_s1).add(ch_start) };
                                let dh = S::$as_mut_simd(unsafe {
                                    core::slice::from_raw_parts_mut(dst_ptr, chunk_elems)
                                })
                                .0;
                                let mut acc: [S::$vec_ty; CHUNK_VECS] =
                                    core::array::from_fn(|k| unsafe { *dh.get_unchecked(k) });
                                for u_item in &fast.out_uses[us..ue] {
                                    let pid = u_item.pair_id as usize;
                                    let tid = u_item.triple_id as usize;
                                    let sv0 = simd.$splat(unsafe { *sc0.get_unchecked(tid) });
                                    let v0h = S::$as_simd(
                                        &pbuf0[pid * pair_row..pid * pair_row + chunk_elems],
                                    )
                                    .0;
                                    for k in 0..CHUNK_VECS {
                                        acc[k] = simd.$mul_add(
                                            sv0,
                                            unsafe { *v0h.get_unchecked(k) },
                                            acc[k],
                                        );
                                    }
                                }
                                for k in 0..CHUNK_VECS {
                                    unsafe { *dh.get_unchecked_mut(k) = acc[k] };
                                }
                            }
                        }

                        for v_idx in (full_chunks * CHUNK_VECS)..n_vecs {
                            let ch_start = v_idx * lanes;
                            compute_pairs_one_vec!(rows0, pack0, ch_start, pbuf0);
                            for o in 0..out_segs {
                                let us = fast.out_use_starts[o] as usize;
                                let ue = fast.out_use_ends[o] as usize;
                                if us == ue {
                                    continue;
                                }
                                let dst_ptr =
                                    unsafe { acc_base.offset(o as isize * acc_s1).add(ch_start) };
                                let dh = S::$as_mut_simd(unsafe {
                                    core::slice::from_raw_parts_mut(dst_ptr, lanes)
                                })
                                .0;
                                let mut acc = dh[0];
                                for u_item in &fast.out_uses[us..ue] {
                                    let pid = u_item.pair_id as usize;
                                    let tid = u_item.triple_id as usize;
                                    let sv0 = simd.$splat(unsafe { *sc0.get_unchecked(tid) });
                                    let v0 =
                                        S::$as_simd(&pbuf0[pid * pair_row..pid * pair_row + lanes])
                                            .0[0];
                                    acc = simd.$mul_add(sv0, v0, acc);
                                }
                                dh[0] = acc;
                            }
                        }

                        let tail_start = n_vecs * lanes;
                        if tail_start < u {
                            for lane in tail_start..u {
                                for (pid, pair) in fast.pairs.iter().enumerate() {
                                    let a0 = if pair.a_packed != u16::MAX {
                                        pack0[pair.a_packed as usize * u + lane]
                                    } else {
                                        let ab = pair.a_buf as usize;
                                        unsafe {
                                            *w.in_ptrs[ab]
                                                .0
                                                .offset(rows0[ab] + pair.a_seg_off + lane as isize)
                                        }
                                    };
                                    let b0 = if pair.b_packed != u16::MAX {
                                        pack0[pair.b_packed as usize * u + lane]
                                    } else {
                                        let bb = pair.b_buf as usize;
                                        unsafe {
                                            *w.in_ptrs[bb]
                                                .0
                                                .offset(rows0[bb] + pair.b_seg_off + lane as isize)
                                        }
                                    };
                                    pbuf0[pid] = a0 * b0;
                                }
                                for o in 0..out_segs {
                                    let us = fast.out_use_starts[o] as usize;
                                    let ue = fast.out_use_ends[o] as usize;
                                    if us == ue {
                                        continue;
                                    }
                                    let dst_ptr =
                                        unsafe { acc_base.offset(o as isize * acc_s1).add(lane) };
                                    let mut acc = unsafe { *dst_ptr };
                                    for u_item in &fast.out_uses[us..ue] {
                                        let pid = u_item.pair_id as usize;
                                        let tid = u_item.triple_id as usize;
                                        acc = sc0[tid].mul_add(pbuf0[pid], acc);
                                    }
                                    unsafe { *dst_ptr = acc };
                                }
                            }
                        }

                        pos += 1;
                    }

                    // Write strided output back once at the end of the receiver run.
                    if !fast.out_lane_unit {
                        for seg in 0..out_segs {
                            let sp = unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                            for l in 0..u {
                                unsafe {
                                    *sp.offset(l as isize * fast.out_s2) = acc_tile[seg * u + l];
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Focused RegisterReuse / ScalarGroupOnly WithSimd struct ----
        struct $reg_worker<'a, const O: usize, const V: usize, const E: usize, const REUSE: bool> {
            w: $args<'a>,
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $reg_chunk<
            S: Simd,
            const O: usize,
            const V: usize,
            const E: usize,
            const REUSE: bool,
        >(
            simd: S,
            w: &$args<'_>,
            tile: &RegTile,
            run_start: usize,
            count: usize,
            ch_start: usize,
            acc: &mut [[S::$vec_ty; V]; O],
            pack_buf: &mut [$elem],
        ) {
            let fast = w.fast;
            let lanes = S::$lanes_const;
            let ch_len = V * lanes;
            let stride_edge_pack = tile.packed_segs.len() * ch_len;

            macro_rules! load_op {
                ($buf:expr, $seg_off:expr, $packed:expr, $rows:expr, $edge_slot:expr) => {{
                    let ptr: *const $elem = if $packed != u16::MAX {
                        unsafe {
                            pack_buf
                                .as_ptr()
                                .add($edge_slot * stride_edge_pack + ($packed as usize) * ch_len)
                        }
                    } else {
                        let b = $buf as usize;
                        unsafe { w.in_ptrs[b].0.offset($rows[b] + $seg_off).add(ch_start) }
                    };
                    let sv = S::$as_simd(unsafe { core::slice::from_raw_parts(ptr, ch_len) }).0;
                    core::array::from_fn::<S::$vec_ty, V, _>(|k| unsafe { *sv.get_unchecked(k) })
                }};
            }

            let mut pos = 0usize;
            if E == 2 {
                while pos + 1 < count {
                    let s0 = run_start + pos;
                    let s1 = s0 + 1;
                    let p0 = match w.perm {
                        Some(p) => unsafe { *p.get_unchecked(s0) },
                        None => s0,
                    };
                    let p1 = match w.perm {
                        Some(p) => unsafe { *p.get_unchecked(s1) },
                        None => s1,
                    };
                    let rows0 = unsafe {
                        resolve_input_rows(fast.num_inputs, w.in_idx, &fast.in_batch_strides, p0)
                    };
                    let rows1 = unsafe {
                        resolve_input_rows(fast.num_inputs, w.in_idx, &fast.in_batch_strides, p1)
                    };
                    let same_mask = same_row_mask(fast.num_inputs, &rows0, &rows1);

                    for (ps_idx, ps) in tile.packed_segs.iter().enumerate() {
                        let b = ps.buf as usize;
                        let ls = ps.lane_stride;
                        let mut src0 = unsafe {
                            w.in_ptrs[b]
                                .0
                                .offset(rows0[b] + ps.seg_off + ch_start as isize * ls)
                        };
                        let dst0 = &mut pack_buf[ps_idx * ch_len..(ps_idx + 1) * ch_len];
                        for l in 0..ch_len {
                            unsafe {
                                *dst0.get_unchecked_mut(l) = *src0;
                                src0 = src0.offset(ls);
                            }
                        }
                        if (same_mask & (1u16 << b)) != 0 {
                            let (first, second) = pack_buf.split_at_mut(stride_edge_pack);
                            second[ps_idx * ch_len..(ps_idx + 1) * ch_len]
                                .copy_from_slice(&first[ps_idx * ch_len..(ps_idx + 1) * ch_len]);
                        } else {
                            let mut src1 = unsafe {
                                w.in_ptrs[b]
                                    .0
                                    .offset(rows1[b] + ps.seg_off + ch_start as isize * ls)
                            };
                            let off1 = stride_edge_pack + ps_idx * ch_len;
                            let dst1 = &mut pack_buf[off1..off1 + ch_len];
                            for l in 0..ch_len {
                                unsafe {
                                    *dst1.get_unchecked_mut(l) = *src1;
                                    src1 = src1.offset(ls);
                                }
                            }
                        }
                    }

                    for pair in &tile.pairs {
                        if REUSE {
                            let a0 = load_op!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows0, 0);
                            let b0 = load_op!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows0, 0);
                            let v0: [S::$vec_ty; V] =
                                core::array::from_fn(|k| simd.$mul(a0[k], b0[k]));

                            let a1 = if (same_mask & (1u16 << pair.a_buf)) != 0 {
                                a0
                            } else {
                                load_op!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows1, 1)
                            };
                            let b1 = if (same_mask & (1u16 << pair.b_buf)) != 0 {
                                b0
                            } else {
                                load_op!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows1, 1)
                            };
                            let v1: [S::$vec_ty; V] =
                                core::array::from_fn(|k| simd.$mul(a1[k], b1[k]));

                            for u_entry in
                                &tile.uses[pair.use_start as usize..pair.use_end as usize]
                            {
                                let sv0 = simd.$splat(unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows0,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                });
                                let sv1 = simd.$splat(unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows1,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                });
                                let slot = u_entry.out_slot as usize;
                                for k in 0..V {
                                    acc[slot][k] = simd.$mul_add(sv0, v0[k], acc[slot][k]);
                                    acc[slot][k] = simd.$mul_add(sv1, v1[k], acc[slot][k]);
                                }
                            }
                        } else {
                            for u_entry in
                                &tile.uses[pair.use_start as usize..pair.use_end as usize]
                            {
                                let a0 =
                                    load_op!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows0, 0);
                                let b0 =
                                    load_op!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows0, 0);
                                let sv0 = simd.$splat(unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows0,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                });
                                let a1 =
                                    load_op!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows1, 1);
                                let b1 =
                                    load_op!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows1, 1);
                                let sv1 = simd.$splat(unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows1,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                });
                                let slot = u_entry.out_slot as usize;
                                for k in 0..V {
                                    let v0 = simd.$mul(a0[k], b0[k]);
                                    acc[slot][k] = simd.$mul_add(sv0, v0, acc[slot][k]);
                                    let v1 = simd.$mul(a1[k], b1[k]);
                                    acc[slot][k] = simd.$mul_add(sv1, v1, acc[slot][k]);
                                }
                            }
                        }
                    }
                    pos += 2;
                }
            }

            while pos < count {
                let space = run_start + pos;
                let point = match w.perm {
                    Some(p) => unsafe { *p.get_unchecked(space) },
                    None => space,
                };
                let rows = unsafe {
                    resolve_input_rows(fast.num_inputs, w.in_idx, &fast.in_batch_strides, point)
                };
                for (ps_idx, ps) in tile.packed_segs.iter().enumerate() {
                    let b = ps.buf as usize;
                    let ls = ps.lane_stride;
                    let mut src = unsafe {
                        w.in_ptrs[b]
                            .0
                            .offset(rows[b] + ps.seg_off + ch_start as isize * ls)
                    };
                    let dst = &mut pack_buf[ps_idx * ch_len..(ps_idx + 1) * ch_len];
                    for l in 0..ch_len {
                        unsafe {
                            *dst.get_unchecked_mut(l) = *src;
                            src = src.offset(ls);
                        }
                    }
                }
                for pair in &tile.pairs {
                    if REUSE {
                        let a = load_op!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows, 0);
                        let b = load_op!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows, 0);
                        let v: [S::$vec_ty; V] = core::array::from_fn(|k| simd.$mul(a[k], b[k]));
                        for u_entry in &tile.uses[pair.use_start as usize..pair.use_end as usize] {
                            let sv = simd.$splat(unsafe {
                                $eval_scalar(
                                    &fast.terms,
                                    w.in_ptrs,
                                    &rows,
                                    u_entry.term_start,
                                    u_entry.term_end,
                                )
                            });
                            let slot = u_entry.out_slot as usize;
                            for k in 0..V {
                                acc[slot][k] = simd.$mul_add(sv, v[k], acc[slot][k]);
                            }
                        }
                    } else {
                        for u_entry in &tile.uses[pair.use_start as usize..pair.use_end as usize] {
                            let a = load_op!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows, 0);
                            let b = load_op!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows, 0);
                            let sv = simd.$splat(unsafe {
                                $eval_scalar(
                                    &fast.terms,
                                    w.in_ptrs,
                                    &rows,
                                    u_entry.term_start,
                                    u_entry.term_end,
                                )
                            });
                            let slot = u_entry.out_slot as usize;
                            for k in 0..V {
                                let v = simd.$mul(a[k], b[k]);
                                acc[slot][k] = simd.$mul_add(sv, v, acc[slot][k]);
                            }
                        }
                    }
                }
                pos += 1;
            }
        }

        impl<const O: usize, const V: usize, const E: usize, const REUSE: bool> WithSimd
            for $reg_worker<'_, O, V, E, REUSE>
        {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                let w = &self.w;
                let fast = w.fast;
                let u = fast.u;
                let lanes = S::$lanes_const;
                let n_vecs = u / lanes;
                let full_chunks = n_vecs / V;
                let zero = simd.$splat(0.0);

                let pack_buf = unsafe {
                    core::slice::from_raw_parts_mut(w.worker_scratch.0, w.worker_scratch_len)
                };

                for run in w.run_range.clone() {
                    let run_start = w.run_ptr[run];
                    let run_end = w.run_ptr[run + 1];
                    let count = run_end - run_start;
                    let dest_row_base = unsafe { w.out_ptr.0.offset(run as isize * fast.out_s0) };

                    if count == 0 {
                        if w.into {
                            for seg in 0..fast.out_segs {
                                let seg_ptr =
                                    unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                                if fast.out_lane_unit {
                                    unsafe { core::slice::from_raw_parts_mut(seg_ptr, u) }
                                        .fill(0.0);
                                } else {
                                    for l in 0..u {
                                        unsafe { *seg_ptr.offset(l as isize * fast.out_s2) = 0.0 };
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    if w.into {
                        for &seg in &fast.inactive_outputs {
                            let seg_ptr =
                                unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                            if fast.out_lane_unit {
                                unsafe { core::slice::from_raw_parts_mut(seg_ptr, u) }.fill(0.0);
                            } else {
                                for l in 0..u {
                                    unsafe { *seg_ptr.offset(l as isize * fast.out_s2) = 0.0 };
                                }
                            }
                        }
                    }

                    for tile in &fast.reg_tiles {
                        let tlen = tile.len;

                        for chunk in 0..full_chunks {
                            let ch_start = chunk * V * lanes;
                            let mut acc = [[zero; V]; O];
                            if !w.into {
                                for oi in 0..tlen {
                                    let seg_ptr = unsafe {
                                        dest_row_base
                                            .offset(tile.out_segs[oi] as isize * fast.out_s1)
                                    };
                                    if fast.out_lane_unit {
                                        let sl = unsafe {
                                            core::slice::from_raw_parts(
                                                seg_ptr.add(ch_start),
                                                V * lanes,
                                            )
                                        };
                                        let sv = S::$as_simd(sl).0;
                                        for k in 0..V {
                                            acc[oi][k] = sv[k];
                                        }
                                    } else {
                                        let mut tmp = [0.0 as $elem; MAX_CH_VECS * MAX_SIMD_LANES];
                                        for l in 0..(V * lanes) {
                                            tmp[l] = unsafe {
                                                *seg_ptr
                                                    .offset((ch_start + l) as isize * fast.out_s2)
                                            };
                                        }
                                        let sv = S::$as_simd(&tmp[..V * lanes]).0;
                                        for k in 0..V {
                                            acc[oi][k] = sv[k];
                                        }
                                    }
                                }
                            }

                            unsafe {
                                $reg_chunk::<S, O, V, E, REUSE>(
                                    simd, w, tile, run_start, count, ch_start, &mut acc, pack_buf,
                                );
                            }

                            for oi in 0..tlen {
                                let seg_ptr = unsafe {
                                    dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                                };
                                if fast.out_lane_unit {
                                    let sl = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            seg_ptr.add(ch_start),
                                            V * lanes,
                                        )
                                    };
                                    let sv = S::$as_mut_simd(sl).0;
                                    for k in 0..V {
                                        sv[k] = acc[oi][k];
                                    }
                                } else {
                                    let mut tmp = [0.0 as $elem; MAX_CH_VECS * MAX_SIMD_LANES];
                                    let sv = S::$as_mut_simd(&mut tmp[..V * lanes]).0;
                                    for k in 0..V {
                                        sv[k] = acc[oi][k];
                                    }
                                    for l in 0..(V * lanes) {
                                        unsafe {
                                            *seg_ptr
                                                .offset((ch_start + l) as isize * fast.out_s2) =
                                                tmp[l];
                                        }
                                    }
                                }
                            }
                        }

                        for v_idx in (full_chunks * V)..n_vecs {
                            let ch_start = v_idx * lanes;
                            let mut acc = [[zero; 1]; O];
                            if !w.into {
                                for oi in 0..tlen {
                                    let seg_ptr = unsafe {
                                        dest_row_base
                                            .offset(tile.out_segs[oi] as isize * fast.out_s1)
                                    };
                                    if fast.out_lane_unit {
                                        let sl = unsafe {
                                            core::slice::from_raw_parts(
                                                seg_ptr.add(ch_start),
                                                lanes,
                                            )
                                        };
                                        acc[oi][0] = S::$as_simd(sl).0[0];
                                    } else {
                                        let mut tmp = [0.0 as $elem; MAX_SIMD_LANES];
                                        for l in 0..lanes {
                                            tmp[l] = unsafe {
                                                *seg_ptr
                                                    .offset((ch_start + l) as isize * fast.out_s2)
                                            };
                                        }
                                        acc[oi][0] = S::$as_simd(&tmp[..lanes]).0[0];
                                    }
                                }
                            }

                            unsafe {
                                $reg_chunk::<S, O, 1, E, REUSE>(
                                    simd, w, tile, run_start, count, ch_start, &mut acc, pack_buf,
                                );
                            }

                            for oi in 0..tlen {
                                let seg_ptr = unsafe {
                                    dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                                };
                                if fast.out_lane_unit {
                                    let sl = unsafe {
                                        core::slice::from_raw_parts_mut(
                                            seg_ptr.add(ch_start),
                                            lanes,
                                        )
                                    };
                                    S::$as_mut_simd(sl).0[0] = acc[oi][0];
                                } else {
                                    let mut tmp = [0.0 as $elem; MAX_SIMD_LANES];
                                    S::$as_mut_simd(&mut tmp[..lanes]).0[0] = acc[oi][0];
                                    for l in 0..lanes {
                                        unsafe {
                                            *seg_ptr
                                                .offset((ch_start + l) as isize * fast.out_s2) =
                                                tmp[l];
                                        }
                                    }
                                }
                            }
                        }

                        let tail_start = n_vecs * lanes;
                        let tail_len = u - tail_start;
                        if tail_len > 0 {
                            for lane_off in 0..tail_len {
                                let lane = tail_start + lane_off;
                                let mut acc = [0.0 as $elem; O];
                                if !w.into {
                                    for oi in 0..tlen {
                                        let seg_ptr = unsafe {
                                            dest_row_base
                                                .offset(tile.out_segs[oi] as isize * fast.out_s1)
                                        };
                                        acc[oi] =
                                            unsafe { *seg_ptr.offset(lane as isize * fast.out_s2) };
                                    }
                                }
                                for pos in 0..count {
                                    let space = run_start + pos;
                                    let point = match w.perm {
                                        Some(p) => unsafe { *p.get_unchecked(space) },
                                        None => space,
                                    };
                                    let rows = unsafe {
                                        resolve_input_rows(
                                            fast.num_inputs,
                                            w.in_idx,
                                            &fast.in_batch_strides,
                                            point,
                                        )
                                    };
                                    for (ps_idx, ps) in tile.packed_segs.iter().enumerate() {
                                        let b = ps.buf as usize;
                                        let src =
                                            unsafe { w.in_ptrs[b].0.offset(rows[b] + ps.seg_off) };
                                        pack_buf[ps_idx] =
                                            unsafe { *src.offset(lane as isize * ps.lane_stride) };
                                    }
                                    for pair in &tile.pairs {
                                        let a = if pair.a_packed != u16::MAX {
                                            pack_buf[pair.a_packed as usize]
                                        } else {
                                            let ab = pair.a_buf as usize;
                                            unsafe {
                                                *w.in_ptrs[ab].0.offset(
                                                    rows[ab] + pair.a_seg_off + lane as isize,
                                                )
                                            }
                                        };
                                        let b = if pair.b_packed != u16::MAX {
                                            pack_buf[pair.b_packed as usize]
                                        } else {
                                            let bb = pair.b_buf as usize;
                                            unsafe {
                                                *w.in_ptrs[bb].0.offset(
                                                    rows[bb] + pair.b_seg_off + lane as isize,
                                                )
                                            }
                                        };
                                        let v = a * b;
                                        for u_entry in &tile.uses
                                            [pair.use_start as usize..pair.use_end as usize]
                                        {
                                            let sc = unsafe {
                                                $eval_scalar(
                                                    &fast.terms,
                                                    w.in_ptrs,
                                                    &rows,
                                                    u_entry.term_start,
                                                    u_entry.term_end,
                                                )
                                            };
                                            let slot = u_entry.out_slot as usize;
                                            acc[slot] = sc.mul_add(v, acc[slot]);
                                        }
                                    }
                                }
                                for oi in 0..tlen {
                                    let seg_ptr = unsafe {
                                        dest_row_base
                                            .offset(tile.out_segs[oi] as isize * fast.out_s1)
                                    };
                                    unsafe {
                                        *seg_ptr.offset(lane as isize * fast.out_s2) = acc[oi];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        #[allow(private_interfaces)]
        impl ReassocDispatch for $elem {
            #[allow(clippy::too_many_arguments)]
            unsafe fn dispatch_reassoc(
                fast: &FastReassoc<Self>,
                config: ReassocConfig,
                in_ptrs: &[SyncConstPtr<Self>; MAX_INPUTS],
                in_idx: &[RowIdx<'_>; MAX_INPUTS],
                out_ptr: SyncPtr<Self>,
                run_ptr: &[usize],
                perm: Option<&[usize]>,
                run_range: core::ops::Range<usize>,
                worker_scratch: SyncPtr<Self>,
                worker_scratch_len: usize,
                into: bool,
            ) {
                let arch = pulp::Arch::new();
                let w = $args {
                    fast,
                    in_ptrs,
                    in_idx,
                    out_ptr,
                    run_ptr,
                    perm,
                    run_range,
                    worker_scratch,
                    worker_scratch_len,
                    into,
                };
                match config.strategy {
                    ReassocStrategy::BoundedScratchTile => match config.edge_tile {
                        1 => arch.dispatch($bnd_worker::<1> { w }),
                        2 => arch.dispatch($bnd_worker::<2> { w }),
                        _ => unreachable!(),
                    },
                    ReassocStrategy::RegisterReuse => match (config.out_tile, config.edge_tile) {
                        (1, 1) => arch.dispatch($reg_worker::<1, 8, 1, true> { w }),
                        (1, 2) => arch.dispatch($reg_worker::<1, 8, 2, true> { w }),
                        (2, 1) => arch.dispatch($reg_worker::<2, 4, 1, true> { w }),
                        (2, 2) => arch.dispatch($reg_worker::<2, 4, 2, true> { w }),
                        (4, 1) => arch.dispatch($reg_worker::<4, 2, 1, true> { w }),
                        (4, 2) => arch.dispatch($reg_worker::<4, 2, 2, true> { w }),
                        _ => unreachable!(),
                    },
                    ReassocStrategy::ScalarGroupOnly => match (config.out_tile, config.edge_tile) {
                        (1, 1) => arch.dispatch($reg_worker::<1, 8, 1, false> { w }),
                        (1, 2) => arch.dispatch($reg_worker::<1, 8, 2, false> { w }),
                        (2, 1) => arch.dispatch($reg_worker::<2, 4, 1, false> { w }),
                        (2, 2) => arch.dispatch($reg_worker::<2, 4, 2, false> { w }),
                        (4, 1) => arch.dispatch($reg_worker::<4, 2, 1, false> { w }),
                        (4, 2) => arch.dispatch($reg_worker::<4, 2, 2, false> { w }),
                        _ => unreachable!(),
                    },
                }
            }
        }
    };
}

impl_reassoc_simd!(
    f32,
    ReassocArgsF32,
    ReassocBndF32,
    ReassocRegF32,
    eval_scalar_f32,
    reassoc_reg_chunk_f32,
    f32s,
    F32_LANES,
    splat_f32s,
    mul_f32s,
    mul_add_f32s,
    as_simd_f32s,
    as_mut_simd_f32s
);

impl_reassoc_simd!(
    f64,
    ReassocArgsF64,
    ReassocBndF64,
    ReassocRegF64,
    eval_scalar_f64,
    reassoc_reg_chunk_f64,
    f64s,
    F64_LANES,
    splat_f64s,
    mul_f64s,
    mul_add_f64s,
    as_simd_f64s,
    as_mut_simd_f64s
);
