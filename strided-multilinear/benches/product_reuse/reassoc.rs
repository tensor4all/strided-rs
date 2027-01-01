//! Reassociated product-reuse treatment (tensor4all/strided-rs#667).
//!
//! Caller-side alternative expression for finite gathered/scattered bilinear
//! polynomials (kept completely out of default `SegPolyPlan` evaluation).
//!
//! Given any descriptor (`Spec` + `Layout`s) whose paths have two vector operands
//! and zero to two scalar/broadcast operands writing a scattered output:
//! 1. Groups paths into stable, contiguous CSR ranges:
//!    `(vec_a, vec_b)` -> contiguous `PairUse` slice `(out_seg, term_range)`
//!    -> contiguous `AngularTerm` slice `(scalar_operands, coeff)`.
//! 2. Processes ONLY present terms (never turns missing terms into `0 * x`).
//! 3. Never materializes `[edges, num_pairs, C]` or a global dense coefficient cube.
//! 4. Supports three grouped strategies (plus Control raw-paths baseline):
//!    - `ScalarGroupOnly`: sums `b = Σ a * Y[e, j]` per `(i, k, o)` triple,
//!      no `(i, k)` product reuse across outputs.
//!    - `BoundedScratchTile`: computes each unique `(i, k)` product ONCE per
//!      `(edge, ch_tile)` into a tiny L1-resident per-worker scratch
//!      `[num_pairs, CH_TILE]` (e.g. `22 * 32 * 4B = 2.8 KiB`), then updates
//!      L1-resident `[num_out_segs, CH_TILE]` accumulators.
//!    - `RegisterReuse`: groups co-occurring outputs into tiles of `O_TILE`
//!      (`1, 2, 4`) kept in SIMD registers; computes each needed `(i, k)` product
//!      once in registers and immediately updates all `O_TILE` outputs using it.
//! 5. Keeps a scalar channel tail (`C % lanes != 0`) and a 1-edge remainder
//!    (`edges % 2 != 0`).
//! 6. Falls back to [`ControlPlan`] whenever the grouped shape is unsuitable.

use std::collections::HashMap;
use std::mem::size_of;

use pulp::{Simd, WithSimd};
use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{IndexMode, Layout, SegPolyError, Spec, MAX_INPUTS};

use super::control::ControlPlan;
use super::key::{DType, LogicalIndexMode, MapId, PlanCache, PlanKey, StrideClass};
use super::oracle::ScalarElem;

/// Evaluation strategy for the reassociated grouped expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReassocStrategy {
    /// Sum scalar angular factors per `(i, k, o)` triple; do NOT reuse `(i, k)`
    /// lane-vector products across outputs.
    ScalarGroupOnly,
    /// Compute each unique `(i, k)` lane-vector product ONCE per `(edge, ch_tile)`
    /// into a bounded L1-resident per-worker scratch `[num_pairs, CH_TILE]`.
    BoundedScratchTile,
    /// Keep `O_TILE` output accumulators in SIMD registers; compute each needed
    /// `(i, k)` product in registers and immediately accumulate into all outputs
    /// in the tile that use it.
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
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 4,
            allow_no_reuse: false,
        }
    }
}

/// Bounded channel tile width (elements) for `BoundedScratchTile` (128 B/row).
const SCRATCH_CH_F32: usize = 32;
const SCRATCH_CH_F64: usize = 16;
const MAX_SIMD_LANES: usize = 16;
const MAX_CH_VECS: usize = 4;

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
        assert!(matches!(config.edge_tile, 1 | 2), "edge_tile must be 1 or 2");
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
                // Up to 2 edges * max_tile_packed * max_chunk_lanes.
                let chunk_lanes = MAX_CH_VECS * MAX_SIMD_LANES;
                self.config
                    .edge_tile
                    .saturating_mul(f.max_tile_packed)
                    .saturating_mul(chunk_lanes)
            }
            ReassocStrategy::BoundedScratchTile => {
                let ch_tile = match T::DTYPE {
                    DType::F32 => SCRATCH_CH_F32,
                    DType::F64 => SCRATCH_CH_F64,
                };
                // `[out_segs, ch_tile]` + `[num_pairs, ch_tile]` + `[global_packed, ch_tile]`
                // (never `[edges, num_pairs, C]`!).
                (f.out_segs + f.pairs.len() + f.global_packed.len()).saturating_mul(ch_tile)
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

        // Validate live gather indices (always read fresh at replay).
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
        let max_workers = if per_worker == 0 {
            exec.budget().get()
        } else {
            let fit = scratch.len() / per_worker;
            if fit == 0 {
                return Err(SegPolyError::ScratchTooSmall {
                    need: per_worker,
                    got: scratch.len(),
                });
            }
            fit.min(exec.budget().get())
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
        self.inner
            .get_or_compile(key, || ReassocPlan::compile(spec, inputs, outputs, map_ids, config))
    }

    pub fn stats(&self) -> super::key::CacheStats {
        self.inner.stats()
    }
}

/// Analyze `spec` and construct stable contiguous CSR ranges
/// `(vec_a, vec_b) -> output -> angular terms` if suitable.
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

    // Group paths by `(pair_key, out_seg)` -> list of `AngularTerm`.
    // Suitability: every operation must have exactly 2 non-splat (vector) inputs
    // and 0..=2 splat (scalar) inputs.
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
        for t in 0..nin {
            let buf = op.buffers[t] as usize;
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
            // Canonicalize commutative pair only when both operands come from the
            // same buffer and logical index mode (e.g. `x[i] * x[j]`).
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

    // Build stable contiguous global CSR tables: `pairs -> uses -> terms`.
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

    // Sort `pair_order` deterministically by `(a_buf, b_buf, b_seg, a_seg)` so
    // contiguous ranges are stable across HashMap iteration order.
    let mut sorted_pair_indices: Vec<usize> = (0..num_pairs).collect();
    sorted_pair_indices.sort_by_key(|&i| {
        let (ab, asg, bb, bsg) = pair_order[i];
        (ab, bb, bsg, asg)
    });

    let mut terms: Vec<AngularTerm<T>> = Vec::with_capacity(raw_paths);
    let mut uses: Vec<PairUse> = Vec::with_capacity(num_triples);
    let mut pairs: Vec<VecPair> = Vec::with_capacity(num_pairs);
    let mut out_pair_sigs: Vec<Vec<(u16, u16, u32, usize)>> = vec![Vec::new(); out_segs];

    for orig_pid in sorted_pair_indices {
        let (a_buf, a_seg, b_buf, b_seg) = pair_order[orig_pid];
        let a_packed = intern_global_packed(a_buf, a_seg);
        let b_packed = intern_global_packed(b_buf, b_seg);
        let new_pid = pairs.len();
        let use_start = uses.len() as u32;

        // Sort output uses deterministically by `out_seg`.
        let mut triples = core::mem::take(&mut per_pair_triples[orig_pid]);
        triples.sort_by_key(|(o, _)| *o);
        for (out_seg, tlist) in triples {
            let term_start = terms.len() as u32;
            terms.extend(tlist);
            let term_end = terms.len() as u32;
            uses.push(PairUse {
                out_seg,
                term_start,
                term_end,
            });
            out_pair_sigs[out_seg as usize].push((a_buf, b_buf, b_seg, new_pid));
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

    // Partition active outputs into tiles of `config.out_tile`, deterministically
    // ordering outputs by their primary `(a_buf, b_buf, b_seg)` affinity so
    // co-occurring outputs land in the same tile and share `(vec_a * vec_b)`.
    let mut active_outputs: Vec<u32> = Vec::new();
    let mut inactive_outputs: Vec<u32> = Vec::new();
    for o in 0..out_segs {
        if out_pair_sigs[o].is_empty() {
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

    Some((
        FastReassoc {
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
            global_packed,
            reg_tiles,
            inactive_outputs,
            max_tile_packed,
        },
        counts,
    ))
    .map(|(f, c)| (Some(f), c))
    .unwrap()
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
        $worker:ident,
        $reg_fn:ident,
        $reg_chunk:ident,
        $bnd_fn:ident,
        $eval_scalar:ident,
        $vec_ty:ident,
        $lanes_const:ident,
        $splat:ident,
        $mul:ident,
        $mul_add:ident,
        $as_simd:ident,
        $as_mut_simd:ident,
        $scratch_ch:expr
    ) => {
        /// Compute the grouped scalar factor `b = Σ_term coeff * Π y[e, j]` over
        /// present terms only (never multiplying missing terms by zero).
        #[inline(always)]
        unsafe fn $eval_scalar(
            terms: &[AngularTerm<$elem>],
            in_ptrs: &[SyncConstPtr<$elem>; MAX_INPUTS],
            rows: &[isize; MAX_INPUTS],
            start: u32,
            end: u32,
        ) -> $elem {
            let mut sum: $elem = 0.0;
            for t in &terms[start as usize..end as usize] {
                let mut val = t.coeff;
                if t.y_count >= 1 {
                    let b0 = t.y_bufs[0] as usize;
                    val *= unsafe { *in_ptrs[b0].0.offset(rows[b0] + t.y_seg_offs[0]) };
                }
                if t.y_count >= 2 {
                    let b1 = t.y_bufs[1] as usize;
                    val *= unsafe { *in_ptrs[b1].0.offset(rows[b1] + t.y_seg_offs[1]) };
                }
                sum += val;
            }
            sum
        }

        struct $worker<'a> {
            fast: &'a FastReassoc<$elem>,
            config: ReassocConfig,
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

        impl WithSimd for $worker<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                match self.config.strategy {
                    ReassocStrategy::RegisterReuse => {
                        match (self.config.out_tile, self.config.edge_tile) {
                            (1, 1) => unsafe { $reg_fn::<S, 1, 4, 1, true>(simd, &self) },
                            (1, 2) => unsafe { $reg_fn::<S, 1, 4, 2, true>(simd, &self) },
                            (2, 1) => unsafe { $reg_fn::<S, 2, 2, 1, true>(simd, &self) },
                            (2, 2) => unsafe { $reg_fn::<S, 2, 2, 2, true>(simd, &self) },
                            (4, 1) => unsafe { $reg_fn::<S, 4, 2, 1, true>(simd, &self) },
                            (4, 2) => unsafe { $reg_fn::<S, 4, 2, 2, true>(simd, &self) },
                            _ => unreachable!(),
                        }
                    }
                    ReassocStrategy::ScalarGroupOnly => {
                        match (self.config.out_tile, self.config.edge_tile) {
                            (1, 1) => unsafe { $reg_fn::<S, 1, 4, 1, false>(simd, &self) },
                            (1, 2) => unsafe { $reg_fn::<S, 1, 4, 2, false>(simd, &self) },
                            (2, 1) => unsafe { $reg_fn::<S, 2, 2, 1, false>(simd, &self) },
                            (2, 2) => unsafe { $reg_fn::<S, 2, 2, 2, false>(simd, &self) },
                            (4, 1) => unsafe { $reg_fn::<S, 4, 2, 1, false>(simd, &self) },
                            (4, 2) => unsafe { $reg_fn::<S, 4, 2, 2, false>(simd, &self) },
                            _ => unreachable!(),
                        }
                    }
                    ReassocStrategy::BoundedScratchTile => match self.config.edge_tile {
                        1 => unsafe { $bnd_fn::<S, 1>(simd, &self) },
                        2 => unsafe { $bnd_fn::<S, 2>(simd, &self) },
                        _ => unreachable!(),
                    },
                }
            }
        }

        /// Inner edge loop for `RegisterReuse` (`REUSE_PAIR = true`) and
        /// `ScalarGroupOnly` (`REUSE_PAIR = false`) over `V` SIMD vectors and
        /// `O` register-resident output accumulators, tiling `E` (`1` or `2`)
        /// edges per step with a 1-edge remainder.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $reg_chunk<
            S: Simd,
            const O: usize,
            const V: usize,
            const E: usize,
            const REUSE_PAIR: bool,
        >(
            simd: S,
            w: &$worker<'_>,
            tile: &RegTile,
            run_start: usize,
            count: usize,
            ch_start: usize,
            ch_vecs_idx: usize,
            acc: &mut [[S::$vec_ty; V]; O],
            pack_buf: &mut [$elem],
        ) {
            let fast = w.fast;
            let u = fast.u;
            let lanes = S::$lanes_const;
            let ch_len = V * lanes;
            let n_packed = tile.packed_segs.len();
            let stride_edge_pack = n_packed * ch_len;

            // Helper closure-style macro to load `V` SIMD vectors for one operand.
            macro_rules! load_operand {
                ($buf:expr, $seg_off:expr, $packed:expr, $rows:expr, $edge_slot:expr) => {{
                    if $packed != u16::MAX {
                        let base = $edge_slot * stride_edge_pack + ($packed as usize) * ch_len;
                        let pvecs = S::$as_simd(&pack_buf[base..base + ch_len]).0;
                        core::array::from_fn::<S::$vec_ty, V, _>(|k| pvecs[k])
                    } else {
                        let b = $buf as usize;
                        let ptr = unsafe { w.in_ptrs[b].0.offset($rows[b] + $seg_off) };
                        let sl = unsafe { core::slice::from_raw_parts(ptr, u) };
                        let sv = &S::$as_simd(sl).0[ch_vecs_idx..ch_vecs_idx + V];
                        core::array::from_fn::<S::$vec_ty, V, _>(|k| sv[k])
                    }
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

                    // Pack strided segments for edge 0, and for edge 1 (copying from edge 0
                    // if the source row matches!).
                    for (ps_idx, ps) in tile.packed_segs.iter().enumerate() {
                        let b = ps.buf as usize;
                        let src0 = unsafe { w.in_ptrs[b].0.offset(rows0[b] + ps.seg_off) };
                        let dst0 = &mut pack_buf[ps_idx * ch_len..(ps_idx + 1) * ch_len];
                        for l in 0..ch_len {
                            dst0[l] =
                                unsafe { *src0.offset((ch_start + l) as isize * ps.lane_stride) };
                        }
                        let off1 = stride_edge_pack + ps_idx * ch_len;
                        if (same_mask & (1u16 << b)) != 0 {
                            let (first, second) = pack_buf.split_at_mut(stride_edge_pack);
                            second[ps_idx * ch_len..(ps_idx + 1) * ch_len]
                                .copy_from_slice(&first[ps_idx * ch_len..(ps_idx + 1) * ch_len]);
                        } else {
                            let src1 = unsafe { w.in_ptrs[b].0.offset(rows1[b] + ps.seg_off) };
                            let dst1 = &mut pack_buf[off1..off1 + ch_len];
                            for l in 0..ch_len {
                                dst1[l] = unsafe {
                                    *src1.offset((ch_start + l) as isize * ps.lane_stride)
                                };
                            }
                        }
                    }

                    for pair in &tile.pairs {
                        if REUSE_PAIR {
                            let a0 =
                                load_operand!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows0, 0);
                            let b0 =
                                load_operand!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows0, 0);
                            let v0: [S::$vec_ty; V] =
                                core::array::from_fn(|k| simd.$mul(a0[k], b0[k]));

                            let a1 = if (same_mask & (1u16 << pair.a_buf)) != 0 {
                                a0
                            } else {
                                load_operand!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows1, 1)
                            };
                            let b1 = if (same_mask & (1u16 << pair.b_buf)) != 0 {
                                b0
                            } else {
                                load_operand!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows1, 1)
                            };
                            let v1: [S::$vec_ty; V] =
                                core::array::from_fn(|k| simd.$mul(a1[k], b1[k]));

                            for u_entry in
                                &tile.uses[pair.use_start as usize..pair.use_end as usize]
                            {
                                let sc0 = unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows0,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                };
                                let sc1 = unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows1,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                };
                                let sv0 = simd.$splat(sc0);
                                let sv1 = simd.$splat(sc1);
                                let slot = u_entry.out_slot as usize;
                                for k in 0..V {
                                    acc[slot][k] = simd.$mul_add(sv0, v0[k], acc[slot][k]);
                                    acc[slot][k] = simd.$mul_add(sv1, v1[k], acc[slot][k]);
                                }
                            }
                        } else {
                            // `ScalarGroupOnly`: recompute `a * b` per output triple (no pair reuse).
                            for u_entry in
                                &tile.uses[pair.use_start as usize..pair.use_end as usize]
                            {
                                let a0 = load_operand!(
                                    pair.a_buf,
                                    pair.a_seg_off,
                                    pair.a_packed,
                                    rows0,
                                    0
                                );
                                let b0 = load_operand!(
                                    pair.b_buf,
                                    pair.b_seg_off,
                                    pair.b_packed,
                                    rows0,
                                    0
                                );
                                let sc0 = unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows0,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                };
                                let sv0 = simd.$splat(sc0);
                                let a1 = load_operand!(
                                    pair.a_buf,
                                    pair.a_seg_off,
                                    pair.a_packed,
                                    rows1,
                                    1
                                );
                                let b1 = load_operand!(
                                    pair.b_buf,
                                    pair.b_seg_off,
                                    pair.b_packed,
                                    rows1,
                                    1
                                );
                                let sc1 = unsafe {
                                    $eval_scalar(
                                        &fast.terms,
                                        w.in_ptrs,
                                        &rows1,
                                        u_entry.term_start,
                                        u_entry.term_end,
                                    )
                                };
                                let sv1 = simd.$splat(sc1);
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

            // 1-edge loop (either `E == 1` or odd-edge remainder for `E == 2`).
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
                    let src = unsafe { w.in_ptrs[b].0.offset(rows[b] + ps.seg_off) };
                    let dst = &mut pack_buf[ps_idx * ch_len..(ps_idx + 1) * ch_len];
                    for l in 0..ch_len {
                        dst[l] = unsafe { *src.offset((ch_start + l) as isize * ps.lane_stride) };
                    }
                }
                for pair in &tile.pairs {
                    if REUSE_PAIR {
                        let a = load_operand!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows, 0);
                        let b = load_operand!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows, 0);
                        let v: [S::$vec_ty; V] = core::array::from_fn(|k| simd.$mul(a[k], b[k]));
                        for u_entry in &tile.uses[pair.use_start as usize..pair.use_end as usize] {
                            let sc = unsafe {
                                $eval_scalar(
                                    &fast.terms,
                                    w.in_ptrs,
                                    &rows,
                                    u_entry.term_start,
                                    u_entry.term_end,
                                )
                            };
                            let sv = simd.$splat(sc);
                            let slot = u_entry.out_slot as usize;
                            for k in 0..V {
                                acc[slot][k] = simd.$mul_add(sv, v[k], acc[slot][k]);
                            }
                        }
                    } else {
                        for u_entry in &tile.uses[pair.use_start as usize..pair.use_end as usize] {
                            let a =
                                load_operand!(pair.a_buf, pair.a_seg_off, pair.a_packed, rows, 0);
                            let b =
                                load_operand!(pair.b_buf, pair.b_seg_off, pair.b_packed, rows, 0);
                            let sc = unsafe {
                                $eval_scalar(
                                    &fast.terms,
                                    w.in_ptrs,
                                    &rows,
                                    u_entry.term_start,
                                    u_entry.term_end,
                                )
                            };
                            let sv = simd.$splat(sc);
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

        #[inline(always)]
        unsafe fn $reg_fn<
            S: Simd,
            const O: usize,
            const V: usize,
            const E: usize,
            const REUSE_PAIR: bool,
        >(
            simd: S,
            w: &$worker<'_>,
        ) {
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
                            let seg_ptr = unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                            if fast.out_lane_unit {
                                unsafe { core::slice::from_raw_parts_mut(seg_ptr, u) }.fill(0.0);
                            } else {
                                for l in 0..u {
                                    unsafe { *seg_ptr.offset(l as isize * fast.out_s2) = 0.0 };
                                }
                            }
                        }
                    }
                    continue;
                }

                // Zero any inactive output segments for `into` (`acc` leaves them untouched).
                if w.into {
                    for &seg in &fast.inactive_outputs {
                        let seg_ptr = unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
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

                    // 1) Main `V`-vector channel chunks.
                    for chunk in 0..full_chunks {
                        let ch_vecs_idx = chunk * V;
                        let ch_start = ch_vecs_idx * lanes;
                        let mut acc = [[zero; V]; O];
                        if !w.into {
                            for oi in 0..tlen {
                                let seg_ptr = unsafe {
                                    dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                                };
                                if fast.out_lane_unit {
                                    let sl = unsafe { core::slice::from_raw_parts(seg_ptr, u) };
                                    let sv = &S::$as_simd(sl).0[ch_vecs_idx..ch_vecs_idx + V];
                                    for k in 0..V {
                                        acc[oi][k] = sv[k];
                                    }
                                } else {
                                    let mut tmp = [0.0 as $elem; MAX_CH_VECS * MAX_SIMD_LANES];
                                    for l in 0..(V * lanes) {
                                        tmp[l] = unsafe {
                                            *seg_ptr.offset((ch_start + l) as isize * fast.out_s2)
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
                            $reg_chunk::<S, O, V, E, REUSE_PAIR>(
                                simd, w, tile, run_start, count, ch_start, ch_vecs_idx, &mut acc,
                                pack_buf,
                            );
                        }

                        for oi in 0..tlen {
                            let seg_ptr = unsafe {
                                dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                            };
                            if fast.out_lane_unit {
                                let sl = unsafe { core::slice::from_raw_parts_mut(seg_ptr, u) };
                                let sv = &mut S::$as_mut_simd(sl).0[ch_vecs_idx..ch_vecs_idx + V];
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
                                        *seg_ptr.offset((ch_start + l) as isize * fast.out_s2) =
                                            tmp[l];
                                    }
                                }
                            }
                        }
                    }

                    // 2) Remaining single SIMD vectors.
                    for v_idx in (full_chunks * V)..n_vecs {
                        let ch_start = v_idx * lanes;
                        let mut acc = [[zero; 1]; O];
                        if !w.into {
                            for oi in 0..tlen {
                                let seg_ptr = unsafe {
                                    dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                                };
                                if fast.out_lane_unit {
                                    let sl = unsafe { core::slice::from_raw_parts(seg_ptr, u) };
                                    acc[oi][0] = S::$as_simd(sl).0[v_idx];
                                } else {
                                    let mut tmp = [0.0 as $elem; MAX_SIMD_LANES];
                                    for l in 0..lanes {
                                        tmp[l] = unsafe {
                                            *seg_ptr.offset((ch_start + l) as isize * fast.out_s2)
                                        };
                                    }
                                    acc[oi][0] = S::$as_simd(&tmp[..lanes]).0[0];
                                }
                            }
                        }

                        unsafe {
                            $reg_chunk::<S, O, 1, E, REUSE_PAIR>(
                                simd, w, tile, run_start, count, ch_start, v_idx, &mut acc,
                                pack_buf,
                            );
                        }

                        for oi in 0..tlen {
                            let seg_ptr = unsafe {
                                dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                            };
                            if fast.out_lane_unit {
                                let sl = unsafe { core::slice::from_raw_parts_mut(seg_ptr, u) };
                                S::$as_mut_simd(sl).0[v_idx] = acc[oi][0];
                            } else {
                                let mut tmp = [0.0 as $elem; MAX_SIMD_LANES];
                                S::$as_mut_simd(&mut tmp[..lanes]).0[0] = acc[oi][0];
                                for l in 0..lanes {
                                    unsafe {
                                        *seg_ptr.offset((ch_start + l) as isize * fast.out_s2) =
                                            tmp[l];
                                    }
                                }
                            }
                        }
                    }

                    // 3) Scalar channel tail (`n_vecs * lanes .. u`).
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
                                    acc[oi] = unsafe { *seg_ptr.offset(lane as isize * fast.out_s2) };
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
                                    let src = unsafe { w.in_ptrs[b].0.offset(rows[b] + ps.seg_off) };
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
                                    for u_entry in
                                        &tile.uses[pair.use_start as usize..pair.use_end as usize]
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
                                    dest_row_base.offset(tile.out_segs[oi] as isize * fast.out_s1)
                                };
                                unsafe { *seg_ptr.offset(lane as isize * fast.out_s2) = acc[oi] };
                            }
                        }
                    }
                }
            }
        }

        /// `BoundedScratchTile` kernel: computes each unique `(vec_a, vec_b)`
        /// product strictly ONCE per `(edge, ch_tile)` into a bounded L1-resident
        /// scratch `[num_pairs, ch_tile]` (NEVER `[edges, num_pairs, C]`).
        #[inline(always)]
        unsafe fn $bnd_fn<S: Simd, const E: usize>(simd: S, w: &$worker<'_>) {
            let fast = w.fast;
            let u = fast.u;
            let out_segs = fast.out_segs;
            let num_pairs = fast.pairs.len();
            let ch_tile: usize = $scratch_ch;

            let scratch_slice = unsafe {
                core::slice::from_raw_parts_mut(w.worker_scratch.0, w.worker_scratch_len)
            };
            let acc_len = out_segs * ch_tile;
            let pair_len = num_pairs * ch_tile;
            let pack_len = fast.global_packed.len() * ch_tile;
            let (acc_buf, rest) = scratch_slice.split_at_mut(acc_len);
            let (pair_buf, rest) = rest.split_at_mut(pair_len);
            let pack_buf = &mut rest[..pack_len];

            for run in w.run_range.clone() {
                let run_start = w.run_ptr[run];
                let run_end = w.run_ptr[run + 1];
                let count = run_end - run_start;
                let dest_row_base = unsafe { w.out_ptr.0.offset(run as isize * fast.out_s0) };

                if count == 0 {
                    if w.into {
                        for seg in 0..out_segs {
                            let seg_ptr = unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                            if fast.out_lane_unit {
                                unsafe { core::slice::from_raw_parts_mut(seg_ptr, u) }.fill(0.0);
                            } else {
                                for l in 0..u {
                                    unsafe { *seg_ptr.offset(l as isize * fast.out_s2) = 0.0 };
                                }
                            }
                        }
                    }
                    continue;
                }

                let mut ch_start = 0usize;
                while ch_start < u {
                    let ch_len = (u - ch_start).min(ch_tile);

                    if w.into {
                        for seg in 0..out_segs {
                            acc_buf[seg * ch_tile..seg * ch_tile + ch_len].fill(0.0);
                        }
                    } else {
                        for seg in 0..out_segs {
                            let seg_ptr = unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                            let dst = &mut acc_buf[seg * ch_tile..seg * ch_tile + ch_len];
                            if fast.out_lane_unit {
                                let src = unsafe {
                                    core::slice::from_raw_parts(seg_ptr.add(ch_start), ch_len)
                                };
                                dst.copy_from_slice(src);
                            } else {
                                for l in 0..ch_len {
                                    dst[l] = unsafe {
                                        *seg_ptr.offset((ch_start + l) as isize * fast.out_s2)
                                    };
                                }
                            }
                        }
                    }

                    let mut prev_rows = [0isize; MAX_INPUTS];
                    let mut has_prev = false;
                    let mut pos = 0usize;
                    while pos < count {
                        let batch_edges = if E == 2 && pos + 1 < count { 2 } else { 1 };
                        let mut edge_rows = [[0isize; MAX_INPUTS]; 2];
                        for ei in 0..batch_edges {
                            let space = run_start + pos + ei;
                            let point = match w.perm {
                                Some(p) => unsafe { *p.get_unchecked(space) },
                                None => space,
                            };
                            edge_rows[ei] = unsafe {
                                resolve_input_rows(
                                    fast.num_inputs,
                                    w.in_idx,
                                    &fast.in_batch_strides,
                                    point,
                                )
                            };
                        }

                        for ei in 0..batch_edges {
                            let rows = &edge_rows[ei];
                            let same_mask = if has_prev {
                                same_row_mask(fast.num_inputs, &prev_rows, rows)
                            } else {
                                0u16
                            };

                            for (ps_idx, ps) in fast.global_packed.iter().enumerate() {
                                if has_prev && (same_mask & (1u16 << ps.buf)) != 0 {
                                    continue;
                                }
                                let b = ps.buf as usize;
                                let src = unsafe { w.in_ptrs[b].0.offset(rows[b] + ps.seg_off) };
                                let dst = &mut pack_buf[ps_idx * ch_tile..ps_idx * ch_tile + ch_len];
                                for l in 0..ch_len {
                                    dst[l] = unsafe {
                                        *src.offset((ch_start + l) as isize * ps.lane_stride)
                                    };
                                }
                            }

                            // 1) Materialize ONLY the bounded `[num_pairs, ch_len]` tile for this edge.
                            for (pid, pair) in fast.pairs.iter().enumerate() {
                                let pair_mask = (1u16 << pair.a_buf) | (1u16 << pair.b_buf);
                                if has_prev && (same_mask & pair_mask) == pair_mask {
                                    continue;
                                }
                                let a_slice = if pair.a_packed != u16::MAX {
                                    let ps = pair.a_packed as usize;
                                    &pack_buf[ps * ch_tile..ps * ch_tile + ch_len]
                                } else {
                                    let ab = pair.a_buf as usize;
                                    let base = unsafe {
                                        w.in_ptrs[ab]
                                            .0
                                            .offset(rows[ab] + pair.a_seg_off)
                                            .add(ch_start)
                                    };
                                    unsafe { core::slice::from_raw_parts(base, ch_len) }
                                };
                                let b_slice = if pair.b_packed != u16::MAX {
                                    let ps = pair.b_packed as usize;
                                    &pack_buf[ps * ch_tile..ps * ch_tile + ch_len]
                                } else {
                                    let bb = pair.b_buf as usize;
                                    let base = unsafe {
                                        w.in_ptrs[bb]
                                            .0
                                            .offset(rows[bb] + pair.b_seg_off)
                                            .add(ch_start)
                                    };
                                    unsafe { core::slice::from_raw_parts(base, ch_len) }
                                };
                                let dst = &mut pair_buf[pid * ch_tile..pid * ch_tile + ch_len];
                                let (dh, dt) = S::$as_mut_simd(dst);
                                let (ah, at) = S::$as_simd(a_slice);
                                let (bh, bt) = S::$as_simd(b_slice);
                                for ((d, &a), &b) in dh.iter_mut().zip(ah.iter()).zip(bh.iter()) {
                                    *d = simd.$mul(a, b);
                                }
                                for ((d, &a), &b) in dt.iter_mut().zip(at.iter()).zip(bt.iter()) {
                                    *d = a * b;
                                }
                            }

                            // 2) Scatter-accumulate from the bounded `[num_pairs, ch_len]` tile into L1 `acc_buf`.
                            for (pid, pair) in fast.pairs.iter().enumerate() {
                                let v_slice = &pair_buf[pid * ch_tile..pid * ch_tile + ch_len];
                                let (vh, vt) = S::$as_simd(v_slice);
                                for u_entry in
                                    &fast.uses[pair.use_start as usize..pair.use_end as usize]
                                {
                                    let sc = unsafe {
                                        $eval_scalar(
                                            &fast.terms,
                                            w.in_ptrs,
                                            rows,
                                            u_entry.term_start,
                                            u_entry.term_end,
                                        )
                                    };
                                    let sv = simd.$splat(sc);
                                    let o = u_entry.out_seg as usize;
                                    let dst = &mut acc_buf[o * ch_tile..o * ch_tile + ch_len];
                                    let (dh, dt) = S::$as_mut_simd(dst);
                                    for (d, &v) in dh.iter_mut().zip(vh.iter()) {
                                        *d = simd.$mul_add(sv, v, *d);
                                    }
                                    for (d, &v) in dt.iter_mut().zip(vt.iter()) {
                                        *d = sc.mul_add(v, *d);
                                    }
                                }
                            }

                            prev_rows = *rows;
                            has_prev = true;
                        }
                        pos += batch_edges;
                    }

                    // Store L1 accumulator tile out ONCE per receiver.
                    for seg in 0..out_segs {
                        let seg_ptr = unsafe { dest_row_base.offset(seg as isize * fast.out_s1) };
                        let src = &acc_buf[seg * ch_tile..seg * ch_tile + ch_len];
                        if fast.out_lane_unit {
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(seg_ptr.add(ch_start), ch_len)
                            };
                            dst.copy_from_slice(src);
                        } else {
                            for l in 0..ch_len {
                                unsafe {
                                    *seg_ptr.offset((ch_start + l) as isize * fast.out_s2) = src[l];
                                }
                            }
                        }
                    }

                    ch_start += ch_len;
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
                pulp::Arch::new().dispatch($worker {
                    fast,
                    config,
                    in_ptrs,
                    in_idx,
                    out_ptr,
                    run_ptr,
                    perm,
                    run_range,
                    worker_scratch,
                    worker_scratch_len,
                    into,
                });
            }
        }
    };
}

impl_reassoc_simd!(
    f32,
    ReassocWorkerF32,
    reassoc_reg_f32,
    reassoc_reg_chunk_f32,
    reassoc_bnd_f32,
    eval_scalar_f32,
    f32s,
    F32_LANES,
    splat_f32s,
    mul_f32s,
    mul_add_f32s,
    as_simd_f32s,
    as_mut_simd_f32s,
    SCRATCH_CH_F32
);

impl_reassoc_simd!(
    f64,
    ReassocWorkerF64,
    reassoc_reg_f64,
    reassoc_reg_chunk_f64,
    reassoc_bnd_f64,
    eval_scalar_f64,
    f64s,
    F64_LANES,
    splat_f64s,
    mul_f64s,
    mul_add_f64s,
    as_simd_f64s,
    as_mut_simd_f64s,
    SCRATCH_CH_F64
);
