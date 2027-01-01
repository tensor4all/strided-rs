//! Ordered product-reuse treatment (tensor4all/strided-rs#667).
//!
//! Preserves exact `SegPolyPlan` semantics bit-for-bit:
//! - independent output accumulators,
//! - exact operation descriptor order and stable `sort_paths(-1)` path order,
//! - exact `BLOCK_ROWS = 256` fixed reduction blocks combined left-to-right,
//! - exact left-to-right multiplication `((c * a_0) * a_1) * ...` without FMA,
//! - strict ordered prefix sharing ONLY when dtype, compiled coefficient bits,
//!   ordered operand prefix, logical indexing (`MapId`), broadcast status, and
//!   runtime source row all match.
//!
//! `ReuseMode::BoundedScratch` runs a single pass over incoming edges per
//! receiver (`edge_tile` in `{1, 2}` with 1-edge remainder):
//! - streams `W`, `X`, `Y`, `senders` strictly ONCE per receiver,
//! - packs only referenced strided segments once per edge (reusing across
//!   consecutive edges with matching source row),
//! - computes shared ordered prefixes once per `(edge, ch_chunk)` into a tiny
//!   L1-hot scratch buffer (reusing across `e0 -> e1` when all buffers in the
//!   prefix share the same source row),
//! - keeps 8 SIMD vectors of each output segment in registers across all ops,
//!   paths, and both edges of an `E=2` edge tile!
//!
//! `ReuseMode::Immediate` keeps `O_TILE` (`1, 2, 4`) output accumulators in
//! SIMD registers across the entire edge block for direct comparison in the
//! candidate matrix.
//!
//! Falls back to [`ControlPlan`] for any unsupported shape.

use std::collections::HashMap;
use std::mem::size_of;

use pulp::{Simd, WithSimd};
use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{lane_width, IndexMode, Layout, SegPolyError, Spec, BLOCK_ROWS, MAX_INPUTS};

use super::control::ControlPlan;
use super::key::{DType, LogicalIndexMode, MapId, PlanCache, PlanKey, StrideClass};
use super::oracle::ScalarElem;

/// How intermediates and accumulators are managed across a receiver run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReuseMode {
    /// Keep `O_TILE` output accumulators in SIMD registers across the edge loop;
    /// compute any shared ordered prefixes for the tile into a tiny per-chunk
    /// buffer and reuse them immediately.
    Immediate,
    /// Single pass over incoming edges; keep shared ordered prefixes in a tiny
    /// bounded L1 scratch `[E, num_prefixes, CHUNK]` and accumulate each output
    /// segment in 8 SIMD registers across all ops, paths, and `E` edges.
    BoundedScratch,
}

/// Candidate tiling configuration for [`OrderedPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OrderedConfig {
    /// Edges per tile: `1` or `2` (with 1-edge remainder).
    pub edge_tile: usize,
    /// Output accumulators per tile: `1`, `2`, or `4` (with incomplete-tile handling).
    pub out_tile: usize,
    /// Immediate register reuse vs single-pass bounded L1 scratch tile.
    pub reuse_mode: ReuseMode,
}

impl Default for OrderedConfig {
    fn default() -> Self {
        Self {
            edge_tile: 2,
            out_tile: 1,
            reuse_mode: ReuseMode::BoundedScratch,
        }
    }
}

const CHUNK_VECS: usize = 8;
const MAX_SIMD_LANES: usize = 16;
const MAX_CH_VECS: usize = 8;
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

/// Strict compile-time key for an ordered prefix `((c * a_0) * ...) * a_{len-1}`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct OrderedPrefixKey {
    dtype: DType,
    coeff_bits: u64,
    operands: Vec<(u16, u32, LogicalIndexMode, bool)>,
}

/// One packed input segment `(buf, seg)` that must be de-interleaved for SIMD access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PackedSeg {
    buf: u16,
    seg: u32,
    seg_off: isize,
    lane_stride: isize,
    slot: u16,
}

/// Flat specialized path evaluation kind (eliminates per-operand inner branches
/// while keeping identical left-to-right IEEE-754 `mul` + `add` rounding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum PathKind {
    Pfx0,
    Pfx1Vec,
    Pfx1Splat,
    Direct3VecSplatVec,
    Direct3VecVecSplat,
    Direct3SplatVecVec,
    Generic,
}

/// One shared ordered prefix evaluated once per `(edge, ch_chunk)` (or reused
/// across edges `e0, e1` when all input buffers in `buf_mask` read the same row).
#[derive(Clone, Copy, Debug)]
struct SharedPrefix {
    parent_prefix: u16,
    start_operand: u8,
    len: u8,
    coeff_id: u32,
    in_bufs: [u16; 4],
    in_offs: [isize; 4],
    in_packed_mask: u8,
    splat_mask: u8,
    buf_mask: u16,
}

/// One compiled path inside an ordered tile or per-output CSR.
#[derive(Clone, Copy, Debug)]
struct OrderedPath {
    kind: PathKind,
    out_slot: u16,
    prefix_id: u16,
    prefix_len: u8,
    arity: u8,
    coeff_id: u32,
    in_bufs: [u16; 4],
    in_offs: [isize; 4],
    in_packed_mask: u8,
    splat_mask: u8,
}

/// One output tile (`1..=4` output segments) for [`ReuseMode::Immediate`].
#[derive(Clone, Debug)]
struct ImmediateTile {
    out_segs: [u32; 4],
    len: usize,
    packed_segs: Vec<PackedSeg>,
    prefixes: Vec<SharedPrefix>,
    paths: Vec<OrderedPath>,
}

/// Fast-path homogeneous tag per output segment in [`BoundedSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum OutFastKind {
    /// Every path for this output has `prefix_id == u16::MAX`, `arity == 3`, `splat_mask == 0b010`.
    Direct3VSV,
    /// Every path for this output has `prefix_id == u16::MAX`, `arity == 3`, `splat_mask == 0b100`.
    Direct3VVS,
    /// General (shared prefixes, other arities, or mixed masks).
    General,
}

/// Output-indexed schedule for single-pass [`ReuseMode::BoundedScratch`]:
/// for each output segment `o`, `out_starts[o]..out_ends[o]` slices `out_paths`
/// in exact `(op_idx, sort_paths(-1))` order!
#[derive(Clone, Debug)]
struct BoundedSchedule {
    packed_segs: Vec<PackedSeg>,
    /// Per input buffer: whether it is packed into `pack_buf`.
    in_is_packed: [bool; MAX_INPUTS],
    prefixes: Vec<SharedPrefix>,
    out_starts: Vec<u32>,
    out_ends: Vec<u32>,
    out_kinds: Vec<OutFastKind>,
    out_paths: Vec<OrderedPath>,
}

#[derive(Clone, Debug)]
struct FastOrdered<T> {
    u: usize,
    num_inputs: usize,
    out_segs: usize,
    out_s0: isize,
    out_s1: isize,
    out_s2: isize,
    out_lane_unit: bool,
    in_batch_strides: [isize; MAX_INPUTS],
    unique_coeffs: Vec<T>,
    immediate_tiles: Vec<ImmediateTile>,
    bounded: BoundedSchedule,
    max_tile_packed_segs: usize,
    max_tile_prefixes: usize,
    num_prefix_reuses: usize,
}

/// Compiled ordered-reuse plan with [`ControlPlan`] fallback.
#[derive(Clone, Debug)]
pub struct OrderedPlan<T> {
    pub config: OrderedConfig,
    pub fallback: ControlPlan<T>,
    fast: Option<FastOrdered<T>>,
    pub plan_bytes: usize,
    pub num_unique_coeffs: usize,
    pub num_shared_prefixes: usize,
    pub num_prefix_reuses: usize,
    pub num_packed_segs: usize,
}

impl<T: ScalarElem + OrderedDispatch> OrderedPlan<T> {
    pub fn compile(
        spec: &Spec<'_>,
        inputs: &[Layout<'_>],
        outputs: &[Layout<'_>],
        map_ids: &[Option<MapId>],
        config: OrderedConfig,
    ) -> Result<Self, SegPolyError> {
        assert!(matches!(config.edge_tile, 1 | 2), "edge_tile must be 1 or 2");
        assert!(
            matches!(config.out_tile, 1 | 2 | 4),
            "out_tile must be 1, 2, or 4"
        );
        let fallback = ControlPlan::compile(spec, inputs, outputs)?;
        let fast = try_build_fast::<T>(spec, inputs, outputs, map_ids, config);

        let (plan_bytes, num_unique_coeffs, num_shared_prefixes, num_prefix_reuses, num_packed_segs) =
            if let Some(ref f) = fast {
                let imm_bytes: usize = f
                    .immediate_tiles
                    .iter()
                    .map(|t| {
                        size_of::<ImmediateTile>()
                            + t.packed_segs.len() * size_of::<PackedSeg>()
                            + t.prefixes.len() * size_of::<SharedPrefix>()
                            + t.paths.len() * size_of::<OrderedPath>()
                    })
                    .sum();
                let bnd_bytes = size_of::<BoundedSchedule>()
                    + f.bounded.packed_segs.len() * size_of::<PackedSeg>()
                    + f.bounded.prefixes.len() * size_of::<SharedPrefix>()
                    + (f.bounded.out_starts.len() + f.bounded.out_ends.len()) * size_of::<u32>()
                    + f.bounded.out_paths.len() * size_of::<OrderedPath>();
                let bytes = size_of::<Self>()
                    + fallback.plan_bytes
                    + f.unique_coeffs.len() * size_of::<T>()
                    + match config.reuse_mode {
                        ReuseMode::Immediate => imm_bytes,
                        ReuseMode::BoundedScratch => bnd_bytes,
                    };
                let (shared, packed) = match config.reuse_mode {
                    ReuseMode::Immediate => (
                        f.immediate_tiles.iter().map(|t| t.prefixes.len()).sum(),
                        f.immediate_tiles.iter().map(|t| t.packed_segs.len()).sum(),
                    ),
                    ReuseMode::BoundedScratch => {
                        (f.bounded.prefixes.len(), f.bounded.packed_segs.len())
                    }
                };
                (
                    bytes,
                    f.unique_coeffs.len(),
                    shared,
                    f.num_prefix_reuses,
                    packed,
                )
            } else {
                (size_of::<Self>() + fallback.plan_bytes, 0, 0, 0, 0)
            };

        Ok(Self {
            config,
            fallback,
            fast,
            plan_bytes,
            num_unique_coeffs,
            num_shared_prefixes,
            num_prefix_reuses,
            num_packed_segs,
        })
    }

    pub fn uses_fast_path(&self) -> bool {
        self.fast.is_some()
    }

    fn worker_scratch_elems(&self, max_batch: usize) -> usize {
        let Some(ref f) = self.fast else {
            return 0;
        };
        match self.config.reuse_mode {
            ReuseMode::Immediate => {
                let chunk_lanes = MAX_CH_VECS * MAX_SIMD_LANES;
                (f.max_tile_packed_segs + f.max_tile_prefixes).saturating_mul(chunk_lanes)
            }
            ReuseMode::BoundedScratch => {
                // Single-pass bounded per-worker scratch:
                // - `acc_tile`: `[out_segs, u]` ONLY when `!out_lane_unit`
                // - `part_tile`: `[out_segs, u]` ONLY when `max_batch > BLOCK_ROWS`
                // - `pack_buf`: `[E, packed_segs, u]`
                // - `prefix_buf`: `[E, num_prefixes, MAX_CHUNK_ELEMS]`
                let acc_elems = if f.out_lane_unit { 0 } else { f.out_segs * f.u };
                let part_elems = if max_batch > BLOCK_ROWS {
                    f.out_segs * f.u
                } else {
                    0
                };
                let pack_elems = self.config.edge_tile * f.bounded.packed_segs.len() * f.u;
                let pref_row = (CHUNK_VECS * lane_width::<T>()).max(1);
                let pref_elems = self.config.edge_tile * f.bounded.prefixes.len() * pref_row;
                acc_elems + part_elems + pack_elems + pref_elems
            }
        }
    }

    pub fn scratch_len(&self, workers: usize, max_batch: usize) -> usize {
        let fast_need = workers
            .max(1)
            .saturating_mul(self.worker_scratch_elems(max_batch));
        let fb_need = self.fallback.scratch_len(workers, max_batch);
        fast_need.max(fb_need)
    }

    pub fn scratch_bytes_per_worker(&self, max_batch: usize) -> usize {
        if self.fast.is_some() {
            self.worker_scratch_elems(max_batch) * size_of::<T>()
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

        let per_worker = self.worker_scratch_elems(batch);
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
                T::dispatch_ordered(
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
                    T::dispatch_ordered(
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

/// Structural plan cache for [`OrderedPlan<T>`].
#[derive(Debug)]
pub struct OrderedCache<T> {
    inner: PlanCache<OrderedPlan<T>>,
    config: OrderedConfig,
}

impl<T: ScalarElem + OrderedDispatch> OrderedCache<T> {
    pub fn new(config: OrderedConfig) -> Self {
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
    ) -> Result<&OrderedPlan<T>, SegPolyError> {
        let key = PlanKey::from_spec::<T>(spec, inputs, outputs, map_ids);
        let config = self.config;
        self.inner
            .get_or_compile(key, || OrderedPlan::compile(spec, inputs, outputs, map_ids, config))
    }

    pub fn stats(&self) -> super::key::CacheStats {
        self.inner.stats()
    }
}

fn classify_path_kind(prefix_id: u16, prefix_len: u8, arity: u8, splat_mask: u8) -> PathKind {
    if prefix_id != u16::MAX {
        let rem = arity - prefix_len;
        if rem == 0 {
            PathKind::Pfx0
        } else if rem == 1 {
            if (splat_mask & (1 << prefix_len)) != 0 {
                PathKind::Pfx1Splat
            } else {
                PathKind::Pfx1Vec
            }
        } else {
            PathKind::Generic
        }
    } else if arity == 3 {
        match splat_mask & 0b111 {
            0b010 => PathKind::Direct3VecSplatVec,
            0b100 => PathKind::Direct3VecVecSplat,
            0b001 => PathKind::Direct3SplatVecVec,
            _ => PathKind::Generic,
        }
    } else {
        PathKind::Generic
    }
}

fn try_build_fast<T: ScalarElem>(
    spec: &Spec<'_>,
    inputs: &[Layout<'_>],
    outputs: &[Layout<'_>],
    map_ids: &[Option<MapId>],
    config: OrderedConfig,
) -> Option<FastOrdered<T>> {
    if outputs.len() != 1 || inputs.len() > MAX_INPUTS || spec.operations.is_empty() {
        return None;
    }
    let num_inputs = inputs.len();
    if !matches!(spec.indexes[num_inputs][0], IndexMode::Scatter(slot) if slot.0 == 0) {
        return None;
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
        return None;
    }
    for op in spec.operations {
        let nin = op.buffers.len().saturating_sub(1);
        if nin == 0 || nin > 4 {
            return None;
        }
    }

    let in_classes: Vec<StrideClass> = inputs.iter().map(StrideClass::classify).collect();
    let in_modes: Vec<LogicalIndexMode> = (0..num_inputs)
        .map(|b| LogicalIndexMode::from_index_mode(&spec.indexes[b][0], map_ids[b]))
        .collect();
    let mut in_batch_strides = [0isize; MAX_INPUTS];
    for (b, layout) in inputs.iter().enumerate() {
        in_batch_strides[b] = layout.strides[0];
    }

    let mut coeff_map: HashMap<u64, u32> = HashMap::new();
    let mut unique_coeffs: Vec<T> = Vec::new();
    let mut intern_coeff = |c: f64| -> (u32, u64) {
        let rounded = T::from_coefficient(c);
        let bits = rounded.to_bits_u64();
        if let Some(&id) = coeff_map.get(&bits) {
            return (id, bits);
        }
        let id = unique_coeffs.len() as u32;
        unique_coeffs.push(rounded);
        coeff_map.insert(bits, id);
        (id, bits)
    };

    #[derive(Clone)]
    struct RawPath {
        out_seg: u32,
        coeff_id: u32,
        coeff_bits: u64,
        arity: u8,
        in_bufs: [u16; 4],
        in_segs: [u32; 4],
        splat_mask: u8,
    }

    let mut per_op_paths: Vec<Vec<RawPath>> = Vec::with_capacity(spec.operations.len());
    for op in spec.operations {
        let nin = op.buffers.len() - 1;
        let start = op.path_start as usize;
        let end = start + op.num_paths as usize;
        let op_paths = &spec.paths[start..end];
        let mut order: Vec<usize> = (0..op_paths.len()).collect();
        order.sort_by_key(|&idx| op_paths[idx].segments[nin]);
        let mut list = Vec::with_capacity(op_paths.len());
        for idx in order {
            let p = &op_paths[idx];
            let out_seg = p.segments[nin];
            let (coeff_id, coeff_bits) = intern_coeff(p.coefficient);
            let mut in_bufs = [0u16; 4];
            let mut in_segs = [0u32; 4];
            let mut splat_mask = 0u8;
            for t in 0..nin {
                let buf = op.buffers[t] as usize;
                in_bufs[t] = buf as u16;
                in_segs[t] = p.segments[t];
                if in_classes[buf].is_splat() {
                    splat_mask |= 1 << t;
                }
            }
            list.push(RawPath {
                out_seg,
                coeff_id,
                coeff_bits,
                arity: nin as u8,
                in_bufs,
                in_segs,
                splat_mask,
            });
        }
        per_op_paths.push(list);
    }

    let compile_scope = |raws: &[RawPath],
                         map_out_slot: &dyn Fn(u32) -> u16|
     -> (Vec<PackedSeg>, Vec<SharedPrefix>, Vec<OrderedPath>, usize) {
        let mut packed_map: HashMap<(u16, u32), u16> = HashMap::new();
        let mut packed_segs: Vec<PackedSeg> = Vec::new();
        let mut get_packed = |buf: u16, seg: u32| -> Option<u16> {
            if !in_classes[buf as usize].is_packed() {
                return None;
            }
            if let Some(&slot) = packed_map.get(&(buf, seg)) {
                return Some(slot);
            }
            let slot = packed_segs.len() as u16;
            let layout = &inputs[buf as usize];
            packed_segs.push(PackedSeg {
                buf,
                seg,
                seg_off: seg as isize * layout.strides[1],
                lane_stride: layout.strides[2],
                slot,
            });
            packed_map.insert((buf, seg), slot);
            Some(slot)
        };

        let mut prefix_counts: HashMap<OrderedPrefixKey, usize> = HashMap::new();
        let prefix_key = |rp: &RawPath, len: usize| -> OrderedPrefixKey {
            let mut operands = Vec::with_capacity(len);
            for t in 0..len {
                let b = rp.in_bufs[t];
                let s = rp.in_segs[t];
                let is_splat = (rp.splat_mask & (1 << t)) != 0;
                operands.push((b, s, in_modes[b as usize], is_splat));
            }
            OrderedPrefixKey {
                dtype: T::DTYPE,
                coeff_bits: rp.coeff_bits,
                operands,
            }
        };
        for rp in raws {
            for len in 1..=rp.arity as usize {
                *prefix_counts.entry(prefix_key(rp, len)).or_insert(0) += 1;
            }
        }

        let mut shared_entries: Vec<(OrderedPrefixKey, &RawPath)> = Vec::new();
        let mut seen_keys: HashMap<OrderedPrefixKey, ()> = HashMap::new();
        for len in 1..=4usize {
            for rp in raws {
                if (rp.arity as usize) < len {
                    continue;
                }
                let k = prefix_key(rp, len);
                if prefix_counts.get(&k).copied().unwrap_or(0) >= 2 && !seen_keys.contains_key(&k) {
                    seen_keys.insert(k.clone(), ());
                    shared_entries.push((k, rp));
                }
            }
        }

        let mut prefix_id_map: HashMap<OrderedPrefixKey, u16> = HashMap::new();
        let mut prefixes: Vec<SharedPrefix> = Vec::with_capacity(shared_entries.len());
        for (k, rp) in shared_entries {
            let len = k.operands.len();
            let parent_prefix = if len > 1 {
                let parent_key = OrderedPrefixKey {
                    dtype: k.dtype,
                    coeff_bits: k.coeff_bits,
                    operands: k.operands[..len - 1].to_vec(),
                };
                prefix_id_map.get(&parent_key).copied().unwrap_or(u16::MAX)
            } else {
                u16::MAX
            };
            let start_operand = if parent_prefix == u16::MAX {
                0u8
            } else {
                (len - 1) as u8
            };
            let mut in_offs = [0isize; 4];
            let mut in_packed_mask = 0u8;
            let mut buf_mask = 0u16;
            for t in 0..len {
                let b = rp.in_bufs[t];
                let s = rp.in_segs[t];
                buf_mask |= 1u16 << b;
                if let Some(slot) = get_packed(b, s) {
                    in_packed_mask |= 1 << t;
                    in_offs[t] = slot as isize;
                } else {
                    in_offs[t] = s as isize * inputs[b as usize].strides[1];
                }
            }
            let pid = prefixes.len() as u16;
            prefixes.push(SharedPrefix {
                parent_prefix,
                start_operand,
                len: len as u8,
                coeff_id: rp.coeff_id,
                in_bufs: rp.in_bufs,
                in_offs,
                in_packed_mask,
                splat_mask: rp.splat_mask,
                buf_mask,
            });
            prefix_id_map.insert(k, pid);
        }

        let mut num_reuses = 0usize;
        let mut paths = Vec::with_capacity(raws.len());
        for rp in raws {
            let mut chosen_pid = u16::MAX;
            let mut chosen_len = 0u8;
            for len in (1..=rp.arity as usize).rev() {
                let k = prefix_key(rp, len);
                if let Some(&pid) = prefix_id_map.get(&k) {
                    chosen_pid = pid;
                    chosen_len = len as u8;
                    num_reuses += 1;
                    break;
                }
            }
            let mut in_offs = [0isize; 4];
            let mut in_packed_mask = 0u8;
            for t in 0..rp.arity as usize {
                let b = rp.in_bufs[t];
                let s = rp.in_segs[t];
                if let Some(slot) = get_packed(b, s) {
                    in_packed_mask |= 1 << t;
                    in_offs[t] = slot as isize;
                } else {
                    in_offs[t] = s as isize * inputs[b as usize].strides[1];
                }
            }
            let kind = classify_path_kind(chosen_pid, chosen_len, rp.arity, rp.splat_mask);
            paths.push(OrderedPath {
                kind,
                out_slot: map_out_slot(rp.out_seg),
                prefix_id: chosen_pid,
                prefix_len: chosen_len,
                arity: rp.arity,
                coeff_id: rp.coeff_id,
                in_bufs: rp.in_bufs,
                in_offs,
                in_packed_mask,
                splat_mask: rp.splat_mask,
            });
        }
        (packed_segs, prefixes, paths, num_reuses)
    };

    // Build Immediate tiles.
    let mut immediate_tiles = Vec::new();
    let mut max_tile_packed_segs = 0usize;
    let mut max_tile_prefixes = 0usize;
    let mut imm_reuses = 0usize;
    let mut seg_cursor = 0usize;
    while seg_cursor < out_segs {
        let len = (out_segs - seg_cursor).min(config.out_tile);
        let mut tile_segs = [0u32; 4];
        for (i, slot) in tile_segs.iter_mut().enumerate().take(len) {
            *slot = (seg_cursor + i) as u32;
        }
        let mut tile_raws = Vec::new();
        for op_list in &per_op_paths {
            for rp in op_list {
                let os = rp.out_seg as usize;
                if os >= seg_cursor && os < seg_cursor + len {
                    tile_raws.push(rp.clone());
                }
            }
        }
        let base = seg_cursor as u32;
        let (packed_segs, prefixes, paths, reuses) =
            compile_scope(&tile_raws, &|seg| (seg - base) as u16);
        max_tile_packed_segs = max_tile_packed_segs.max(packed_segs.len());
        max_tile_prefixes = max_tile_prefixes.max(prefixes.len());
        imm_reuses += reuses;
        immediate_tiles.push(ImmediateTile {
            out_segs: tile_segs,
            len,
            packed_segs,
            prefixes,
            paths,
        });
        seg_cursor += len;
    }

    // Build output-indexed CSR for single-pass `BoundedScratch`:
    // Each output segment `o` gets ALL paths writing `o`, strictly in `(op_idx, sort_paths(-1))` order!
    let all_raws: Vec<RawPath> = per_op_paths
        .iter()
        .flat_map(|v| v.iter().cloned())
        .collect();
    let (bnd_packed, bnd_prefixes, all_compiled_paths, bnd_reuses) =
        compile_scope(&all_raws, &|seg| seg as u16);

    let mut per_out_paths: Vec<Vec<OrderedPath>> = vec![Vec::new(); out_segs];
    for p in all_compiled_paths {
        per_out_paths[p.out_slot as usize].push(p);
    }
    let mut out_starts = Vec::with_capacity(out_segs);
    let mut out_ends = Vec::with_capacity(out_segs);
    let mut out_kinds = Vec::with_capacity(out_segs);
    let mut out_paths = Vec::with_capacity(all_raws.len());
    let mut in_is_packed = [false; MAX_INPUTS];
    for (b, cls) in in_classes.iter().enumerate() {
        in_is_packed[b] = cls.is_packed();
    }
    for list in per_out_paths.iter().take(out_segs) {
        out_starts.push(out_paths.len() as u32);
        let kind = if !list.is_empty()
            && list
                .iter()
                .all(|p| p.prefix_id == u16::MAX && p.arity == 3 && (p.splat_mask & 0b111) == 0b010)
        {
            OutFastKind::Direct3VSV
        } else if !list.is_empty()
            && list
                .iter()
                .all(|p| p.prefix_id == u16::MAX && p.arity == 3 && (p.splat_mask & 0b111) == 0b100)
        {
            OutFastKind::Direct3VVS
        } else {
            OutFastKind::General
        };
        out_kinds.push(kind);
        // For `BoundedSchedule`, pre-multiply packed segment slots by `u` so
        // `edge_bases[b]` points directly to `pack_buf` and `in_offs[t]` is
        // uniform (eliminating `in_packed_mask` checks in the inner loop!).
        for mut p in list.iter().copied() {
            for t in 0..p.arity as usize {
                if (p.in_packed_mask & (1 << t)) != 0 {
                    p.in_offs[t] *= u as isize;
                }
            }
            out_paths.push(p);
        }
        out_ends.push(out_paths.len() as u32);
    }
    let mut bnd_prefixes = bnd_prefixes;
    for pref in &mut bnd_prefixes {
        for t in 0..pref.len as usize {
            if (pref.in_packed_mask & (1 << t)) != 0 {
                pref.in_offs[t] *= u as isize;
            }
        }
    }

    let num_prefix_reuses = match config.reuse_mode {
        ReuseMode::Immediate => imm_reuses,
        ReuseMode::BoundedScratch => bnd_reuses,
    };

    Some(FastOrdered {
        u,
        num_inputs,
        out_segs,
        out_s0: out_layout.strides[0],
        out_s1: out_layout.strides[1],
        out_s2: out_layout.strides[2],
        out_lane_unit: out_layout.strides[2] == 1,
        in_batch_strides,
        unique_coeffs,
        immediate_tiles,
        bounded: BoundedSchedule {
            packed_segs: bnd_packed,
            in_is_packed,
            prefixes: bnd_prefixes,
            out_starts,
            out_ends,
            out_kinds,
            out_paths,
        },
        max_tile_packed_segs,
        max_tile_prefixes,
        num_prefix_reuses,
    })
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
pub trait OrderedDispatch: ScalarElem {
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch_ordered(
        fast: &FastOrdered<Self>,
        config: OrderedConfig,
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

macro_rules! impl_ordered_simd {
    (
        $elem:ty,
        $args:ident,
        $bnd_worker:ident,
        $bnd_block:ident,
        $imm_worker:ident,
        $imm_block:ident,
        $vec_ty:ident,
        $lanes_const:ident,
        $splat:ident,
        $mul:ident,
        $add:ident,
        $as_simd:ident,
        $as_mut_simd:ident
    ) => {
        struct $args<'a> {
            fast: &'a FastOrdered<$elem>,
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

        // ---- Single-pass BoundedScratch block evaluator (`edge_tile -> ch_chunk -> output`) ----
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $bnd_block<S: Simd, const E: usize>(
            simd: S,
            w: &$args<'_>,
            run_start: usize,
            block_start: usize,
            block_end: usize,
            acc_base: *mut $elem,
            acc_s1: isize,
            pack_buf: &mut [$elem],
            prefix_buf: &mut [$elem],
        ) {
            let fast = w.fast;
            let bnd = &fast.bounded;
            let u = fast.u;
            let out_segs = fast.out_segs;
            let lanes = S::$lanes_const;
            let n_vecs = u / lanes;
            let full_chunks = n_vecs / CHUNK_VECS;
            let chunk_elems = CHUNK_VECS * lanes;
            let pref_row = chunk_elems.max(1);
            let pack_stride = bnd.packed_segs.len() * u;
            let pref_stride = bnd.prefixes.len() * pref_row;

            // Pack all referenced strided segments once for one edge.
            macro_rules! pack_edge {
                ($rows:expr, $dst_pack:expr) => {{
                    for ps in &bnd.packed_segs {
                        let bb = ps.buf as usize;
                        let ls = ps.lane_stride;
                        let mut src = unsafe { w.in_ptrs[bb].0.offset($rows[bb] + ps.seg_off) };
                        let dst = &mut $dst_pack[ps.slot as usize * u..(ps.slot as usize + 1) * u];
                        for l in 0..u {
                            unsafe {
                                *dst.get_unchecked_mut(l) = *src;
                                src = src.offset(ls);
                            }
                        }
                    }
                }};
            }

            // Resolve per-edge base pointers ONCE per edge: packed inputs point
            // directly into `pack_sl`, non-packed inputs point to `in_ptrs[b] + rows[b]`.
            macro_rules! resolve_edge_bases {
                ($rows:expr, $pack_sl:expr) => {{
                    let mut bases = [core::ptr::null::<$elem>(); MAX_INPUTS];
                    for b in 0..fast.num_inputs {
                        bases[b] = if bnd.in_is_packed[b] {
                            $pack_sl.as_ptr()
                        } else {
                            unsafe { w.in_ptrs[b].0.offset($rows[b]) }
                        };
                    }
                    bases
                }};
            }

            // Compute shared ordered prefixes for `NV` SIMD vectors (`NV * lanes` elems).
            macro_rules! compute_prefixes {
                ($bases:expr, $ch_start:expr, $nv:expr, $dst_pref:expr, $prev_pref:expr, $reuse_mask:expr) => {{
                    let clen = $nv * lanes;
                    for (pid, pref) in bnd.prefixes.iter().enumerate() {
                        let p_off = pid * pref_row;
                        if $reuse_mask != 0 && ($reuse_mask & pref.buf_mask) == pref.buf_mask {
                            if let Some(prev) = $prev_pref {
                                $dst_pref[p_off..p_off + clen]
                                    .copy_from_slice(&prev[p_off..p_off + clen]);
                                continue;
                            }
                        }
                        let mut vals = [simd.$splat(0.0); CHUNK_VECS];
                        if pref.parent_prefix != u16::MAX {
                            let pp = pref.parent_prefix as usize * pref_row;
                            let pv = S::$as_simd(&$dst_pref[pp..pp + clen]).0;
                            for k in 0..$nv {
                                vals[k] = unsafe { *pv.get_unchecked(k) };
                            }
                        } else {
                            let co = simd.$splat(fast.unique_coeffs[pref.coeff_id as usize]);
                            for k in 0..$nv {
                                vals[k] = co;
                            }
                        }
                        for t in (pref.start_operand as usize)..(pref.len as usize) {
                            let bb = pref.in_bufs[t] as usize;
                            if (pref.splat_mask & (1 << t)) != 0 {
                                let s = simd.$splat(unsafe {
                                    *$bases[bb].offset(pref.in_offs[t])
                                });
                                for k in 0..$nv {
                                    vals[k] = simd.$mul(vals[k], s);
                                }
                            } else {
                                let ptr = unsafe { $bases[bb].offset(pref.in_offs[t]).add($ch_start) };
                                let ov = S::$as_simd(unsafe {
                                    core::slice::from_raw_parts(ptr, clen)
                                })
                                .0;
                                for k in 0..$nv {
                                    vals[k] = simd.$mul(vals[k], unsafe { *ov.get_unchecked(k) });
                                }
                            }
                        }
                        let dv = S::$as_mut_simd(&mut $dst_pref[p_off..p_off + clen]).0;
                        for k in 0..$nv {
                            unsafe { *dv.get_unchecked_mut(k) = vals[k] };
                        }
                    }
                }};
            }

            // Compact, zero-packed-branch path accumulator for ONE output segment and ONE edge.
            macro_rules! eval_out_paths {
                ($acc:expr, $nv:expr, $kind:expr, $ps:expr, $pe:expr, $bases:expr, $pref_sl:expr, $ch_start:expr) => {{
                    let clen = $nv * lanes;
                    let paths = &bnd.out_paths[$ps..$pe];
                    match $kind {
                        OutFastKind::Direct3VSV => {
                            for p in paths {
                                let co = simd.$splat(fast.unique_coeffs[p.coeff_id as usize]);
                                let s1 = simd.$splat(unsafe {
                                    *$bases[p.in_bufs[1] as usize].offset(p.in_offs[1])
                                });
                                let v0 = S::$as_simd(unsafe {
                                    core::slice::from_raw_parts(
                                        $bases[p.in_bufs[0] as usize]
                                            .offset(p.in_offs[0])
                                            .add($ch_start),
                                        clen,
                                    )
                                })
                                .0;
                                let v2 = S::$as_simd(unsafe {
                                    core::slice::from_raw_parts(
                                        $bases[p.in_bufs[2] as usize]
                                            .offset(p.in_offs[2])
                                            .add($ch_start),
                                        clen,
                                    )
                                })
                                .0;
                                for k in 0..$nv {
                                    let t0 = simd.$mul(co, unsafe { *v0.get_unchecked(k) });
                                    let t1 = simd.$mul(t0, s1);
                                    let t2 = simd.$mul(t1, unsafe { *v2.get_unchecked(k) });
                                    $acc[k] = simd.$add($acc[k], t2);
                                }
                            }
                        }
                        OutFastKind::Direct3VVS => {
                            for p in paths {
                                let co = simd.$splat(fast.unique_coeffs[p.coeff_id as usize]);
                                let s2 = simd.$splat(unsafe {
                                    *$bases[p.in_bufs[2] as usize].offset(p.in_offs[2])
                                });
                                let v0 = S::$as_simd(unsafe {
                                    core::slice::from_raw_parts(
                                        $bases[p.in_bufs[0] as usize]
                                            .offset(p.in_offs[0])
                                            .add($ch_start),
                                        clen,
                                    )
                                })
                                .0;
                                let v1 = S::$as_simd(unsafe {
                                    core::slice::from_raw_parts(
                                        $bases[p.in_bufs[1] as usize]
                                            .offset(p.in_offs[1])
                                            .add($ch_start),
                                        clen,
                                    )
                                })
                                .0;
                                for k in 0..$nv {
                                    let t0 = simd.$mul(co, unsafe { *v0.get_unchecked(k) });
                                    let t1 = simd.$mul(t0, unsafe { *v1.get_unchecked(k) });
                                    let t2 = simd.$mul(t1, s2);
                                    $acc[k] = simd.$add($acc[k], t2);
                                }
                            }
                        }
                        OutFastKind::General => {
                            for p in paths {
                                let mut vals = [simd.$splat(0.0); CHUNK_VECS];
                                if p.prefix_id != u16::MAX {
                                    let p_off = p.prefix_id as usize * pref_row;
                                    let pv = S::$as_simd(&$pref_sl[p_off..p_off + clen]).0;
                                    for k in 0..$nv {
                                        vals[k] = unsafe { *pv.get_unchecked(k) };
                                    }
                                } else {
                                    let co = simd.$splat(fast.unique_coeffs[p.coeff_id as usize]);
                                    for k in 0..$nv {
                                        vals[k] = co;
                                    }
                                }
                                for t in (p.prefix_len as usize)..(p.arity as usize) {
                                    let bb = p.in_bufs[t] as usize;
                                    if (p.splat_mask & (1 << t)) != 0 {
                                        let sc = simd.$splat(unsafe {
                                            *$bases[bb].offset(p.in_offs[t])
                                        });
                                        for k in 0..$nv {
                                            vals[k] = simd.$mul(vals[k], sc);
                                        }
                                    } else {
                                        let ov = S::$as_simd(unsafe {
                                            core::slice::from_raw_parts(
                                                $bases[bb].offset(p.in_offs[t]).add($ch_start),
                                                clen,
                                            )
                                        })
                                        .0;
                                        for k in 0..$nv {
                                            vals[k] = simd.$mul(vals[k], unsafe {
                                                *ov.get_unchecked(k)
                                            });
                                        }
                                    }
                                }
                                for k in 0..$nv {
                                    $acc[k] = simd.$add($acc[k], vals[k]);
                                }
                            }
                        }
                    }
                }};
            }

            let mut pos = block_start;
            if E == 2 {
                while pos + 1 < block_end {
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

                    let (pack0, pack1) = pack_buf.split_at_mut(pack_stride);
                    pack_edge!(rows0, pack0);
                    if !bnd.packed_segs.is_empty() {
                        for ps in &bnd.packed_segs {
                            let bb = ps.buf as usize;
                            let dst1 = &mut pack1[ps.slot as usize * u..(ps.slot as usize + 1) * u];
                            if (same_mask & (1u16 << bb)) != 0 {
                                dst1.copy_from_slice(
                                    &pack0[ps.slot as usize * u..(ps.slot as usize + 1) * u],
                                );
                            } else {
                                let ls = ps.lane_stride;
                                let mut src1 =
                                    unsafe { w.in_ptrs[bb].0.offset(rows1[bb] + ps.seg_off) };
                                for l in 0..u {
                                    unsafe {
                                        *dst1.get_unchecked_mut(l) = *src1;
                                        src1 = src1.offset(ls);
                                    }
                                }
                            }
                        }
                    }

                    let bases0 = resolve_edge_bases!(rows0, pack0);
                    let bases1 = resolve_edge_bases!(rows1, pack1);
                    let (pref0, pref1) = prefix_buf.split_at_mut(pref_stride);

                    // 1) Main `CHUNK_VECS` (8 SIMD vectors) chunks:
                    //    `acc[o]` loaded ONCE into 8 SIMD regs for BOTH edges `e0` then `e1`!
                    for chunk in 0..full_chunks {
                        let ch_start = chunk * chunk_elems;
                        if !bnd.prefixes.is_empty() {
                            compute_prefixes!(
                                bases0,
                                ch_start,
                                CHUNK_VECS,
                                pref0,
                                None::<&[$elem]>,
                                0u16
                            );
                            compute_prefixes!(
                                bases1,
                                ch_start,
                                CHUNK_VECS,
                                pref1,
                                Some(&*pref0),
                                same_mask
                            );
                        }
                        for o in 0..out_segs {
                            let ps = bnd.out_starts[o] as usize;
                            let pe = bnd.out_ends[o] as usize;
                            if ps == pe {
                                continue;
                            }
                            let kind = bnd.out_kinds[o];
                            let dst_ptr =
                                unsafe { acc_base.offset(o as isize * acc_s1).add(ch_start) };
                            let dh = S::$as_mut_simd(unsafe {
                                core::slice::from_raw_parts_mut(dst_ptr, chunk_elems)
                            })
                            .0;
                            let mut acc: [S::$vec_ty; CHUNK_VECS] =
                                core::array::from_fn(|k| unsafe { *dh.get_unchecked(k) });
                            eval_out_paths!(acc, CHUNK_VECS, kind, ps, pe, bases0, pref0, ch_start);
                            eval_out_paths!(acc, CHUNK_VECS, kind, ps, pe, bases1, pref1, ch_start);
                            for k in 0..CHUNK_VECS {
                                unsafe { *dh.get_unchecked_mut(k) = acc[k] };
                            }
                        }
                    }

                    // 2) Remaining single SIMD vectors.
                    for v_idx in (full_chunks * CHUNK_VECS)..n_vecs {
                        let ch_start = v_idx * lanes;
                        if !bnd.prefixes.is_empty() {
                            compute_prefixes!(bases0, ch_start, 1, pref0, None::<&[$elem]>, 0u16);
                            compute_prefixes!(bases1, ch_start, 1, pref1, Some(&*pref0), same_mask);
                        }
                        for o in 0..out_segs {
                            let ps = bnd.out_starts[o] as usize;
                            let pe = bnd.out_ends[o] as usize;
                            if ps == pe {
                                continue;
                            }
                            let kind = bnd.out_kinds[o];
                            let dst_ptr =
                                unsafe { acc_base.offset(o as isize * acc_s1).add(ch_start) };
                            let dh = S::$as_mut_simd(unsafe {
                                core::slice::from_raw_parts_mut(dst_ptr, lanes)
                            })
                            .0;
                            let mut acc = [dh[0]; 1];
                            eval_out_paths!(acc, 1, kind, ps, pe, bases0, pref0, ch_start);
                            eval_out_paths!(acc, 1, kind, ps, pe, bases1, pref1, ch_start);
                            dh[0] = acc[0];
                        }
                    }

                    // 3) Scalar tail (`n_vecs * lanes .. u`).
                    let tail_start = n_vecs * lanes;
                    if tail_start < u {
                        for lane in tail_start..u {
                            for (bases, pref_sl) in [(&bases0, &mut *pref0), (&bases1, &mut *pref1)]
                            {
                                for (pid, pref) in bnd.prefixes.iter().enumerate() {
                                    let mut val = if pref.parent_prefix != u16::MAX {
                                        pref_sl[pref.parent_prefix as usize]
                                    } else {
                                        fast.unique_coeffs[pref.coeff_id as usize]
                                    };
                                    for t in (pref.start_operand as usize)..(pref.len as usize) {
                                        let bb = pref.in_bufs[t] as usize;
                                        let ov = if (pref.splat_mask & (1 << t)) != 0 {
                                            unsafe { *bases[bb].offset(pref.in_offs[t]) }
                                        } else {
                                            unsafe { *bases[bb].offset(pref.in_offs[t]).add(lane) }
                                        };
                                        val *= ov;
                                    }
                                    pref_sl[pid] = val;
                                }
                                for o in 0..out_segs {
                                    let ps = bnd.out_starts[o] as usize;
                                    let pe = bnd.out_ends[o] as usize;
                                    if ps == pe {
                                        continue;
                                    }
                                    let dst_ptr =
                                        unsafe { acc_base.offset(o as isize * acc_s1).add(lane) };
                                    let mut acc = unsafe { *dst_ptr };
                                    for p in &bnd.out_paths[ps..pe] {
                                        let mut val = if p.prefix_id != u16::MAX {
                                            pref_sl[p.prefix_id as usize]
                                        } else {
                                            fast.unique_coeffs[p.coeff_id as usize]
                                        };
                                        for t in (p.prefix_len as usize)..(p.arity as usize) {
                                            let bb = p.in_bufs[t] as usize;
                                            let ov = if (p.splat_mask & (1 << t)) != 0 {
                                                unsafe { *bases[bb].offset(p.in_offs[t]) }
                                            } else {
                                                unsafe { *bases[bb].offset(p.in_offs[t]).add(lane) }
                                            };
                                            val *= ov;
                                        }
                                        acc += val;
                                    }
                                    unsafe { *dst_ptr = acc };
                                }
                            }
                        }
                    }

                    pos += 2;
                }
            }

            // 1-edge loop (either `E == 1` or odd-edge remainder for `E == 2`).
            while pos < block_end {
                let space = run_start + pos;
                let point = match w.perm {
                    Some(p) => unsafe { *p.get_unchecked(space) },
                    None => space,
                };
                let rows0 = unsafe {
                    resolve_input_rows(fast.num_inputs, w.in_idx, &fast.in_batch_strides, point)
                };
                let pack0 = &mut pack_buf[..pack_stride];
                pack_edge!(rows0, pack0);
                let bases0 = resolve_edge_bases!(rows0, pack0);
                let pref0 = &mut prefix_buf[..pref_stride];

                for chunk in 0..full_chunks {
                    let ch_start = chunk * chunk_elems;
                    if !bnd.prefixes.is_empty() {
                        compute_prefixes!(
                            bases0,
                            ch_start,
                            CHUNK_VECS,
                            pref0,
                            None::<&[$elem]>,
                            0u16
                        );
                    }
                    for o in 0..out_segs {
                        let ps = bnd.out_starts[o] as usize;
                        let pe = bnd.out_ends[o] as usize;
                        if ps == pe {
                            continue;
                        }
                        let kind = bnd.out_kinds[o];
                        let dst_ptr =
                            unsafe { acc_base.offset(o as isize * acc_s1).add(ch_start) };
                        let dh = S::$as_mut_simd(unsafe {
                            core::slice::from_raw_parts_mut(dst_ptr, chunk_elems)
                        })
                        .0;
                        let mut acc: [S::$vec_ty; CHUNK_VECS] =
                            core::array::from_fn(|k| unsafe { *dh.get_unchecked(k) });
                        eval_out_paths!(acc, CHUNK_VECS, kind, ps, pe, bases0, pref0, ch_start);
                        for k in 0..CHUNK_VECS {
                            unsafe { *dh.get_unchecked_mut(k) = acc[k] };
                        }
                    }
                }

                for v_idx in (full_chunks * CHUNK_VECS)..n_vecs {
                    let ch_start = v_idx * lanes;
                    if !bnd.prefixes.is_empty() {
                        compute_prefixes!(bases0, ch_start, 1, pref0, None::<&[$elem]>, 0u16);
                    }
                    for o in 0..out_segs {
                        let ps = bnd.out_starts[o] as usize;
                        let pe = bnd.out_ends[o] as usize;
                        if ps == pe {
                            continue;
                        }
                        let kind = bnd.out_kinds[o];
                        let dst_ptr =
                            unsafe { acc_base.offset(o as isize * acc_s1).add(ch_start) };
                        let dh = S::$as_mut_simd(unsafe {
                            core::slice::from_raw_parts_mut(dst_ptr, lanes)
                        })
                        .0;
                        let mut acc = [dh[0]; 1];
                        eval_out_paths!(acc, 1, kind, ps, pe, bases0, pref0, ch_start);
                        dh[0] = acc[0];
                    }
                }

                let tail_start = n_vecs * lanes;
                if tail_start < u {
                    for lane in tail_start..u {
                        for (pid, pref) in bnd.prefixes.iter().enumerate() {
                            let mut val = if pref.parent_prefix != u16::MAX {
                                pref0[pref.parent_prefix as usize]
                            } else {
                                fast.unique_coeffs[pref.coeff_id as usize]
                            };
                            for t in (pref.start_operand as usize)..(pref.len as usize) {
                                let bb = pref.in_bufs[t] as usize;
                                let ov = if (pref.splat_mask & (1 << t)) != 0 {
                                    unsafe { *bases0[bb].offset(pref.in_offs[t]) }
                                } else {
                                    unsafe { *bases0[bb].offset(pref.in_offs[t]).add(lane) }
                                };
                                val *= ov;
                            }
                            pref0[pid] = val;
                        }
                        for o in 0..out_segs {
                            let ps = bnd.out_starts[o] as usize;
                            let pe = bnd.out_ends[o] as usize;
                            if ps == pe {
                                continue;
                            }
                            let dst_ptr =
                                unsafe { acc_base.offset(o as isize * acc_s1).add(lane) };
                            let mut acc = unsafe { *dst_ptr };
                            for p in &bnd.out_paths[ps..pe] {
                                let mut val = if p.prefix_id != u16::MAX {
                                    pref0[p.prefix_id as usize]
                                } else {
                                    fast.unique_coeffs[p.coeff_id as usize]
                                };
                                for t in (p.prefix_len as usize)..(p.arity as usize) {
                                    let bb = p.in_bufs[t] as usize;
                                    let ov = if (p.splat_mask & (1 << t)) != 0 {
                                        unsafe { *bases0[bb].offset(p.in_offs[t]) }
                                    } else {
                                        unsafe { *bases0[bb].offset(p.in_offs[t]).add(lane) }
                                    };
                                    val *= ov;
                                }
                                acc += val;
                            }
                            unsafe { *dst_ptr = acc };
                        }
                    }
                }

                pos += 1;
            }
        }

        struct $bnd_worker<'a, const E: usize> {
            w: $args<'a>,
        }

        impl<const E: usize> WithSimd for $bnd_worker<'_, E> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                let w = &self.w;
                let fast = w.fast;
                let bnd = &fast.bounded;
                let u = fast.u;
                let out_segs = fast.out_segs;
                let row_elems = out_segs * u;

                let scratch_slice = unsafe {
                    core::slice::from_raw_parts_mut(w.worker_scratch.0, w.worker_scratch_len)
                };
                let acc_elems = if fast.out_lane_unit { 0 } else { row_elems };
                let pack_elems = E * bnd.packed_segs.len() * u;
                let pref_row = (CHUNK_VECS * S::$lanes_const).max(1);
                let pref_elems = E * bnd.prefixes.len() * pref_row;
                let (acc_tile, rest) = scratch_slice.split_at_mut(acc_elems);
                let has_part = rest.len() >= row_elems + pack_elems + pref_elems;
                let (part_tile, rest) = if has_part {
                    rest.split_at_mut(row_elems)
                } else {
                    (&mut [][..], rest)
                };
                let (pack_buf, rest) = rest.split_at_mut(pack_elems);
                let prefix_buf = &mut rest[..pref_elems];

                for run in w.run_range.clone() {
                    let run_start = w.run_ptr[run];
                    let run_end = w.run_ptr[run + 1];
                    let count = run_end - run_start;
                    let dest_row_base = unsafe { w.out_ptr.0.offset(run as isize * fast.out_s0) };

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

                    let blocks = if count <= BLOCK_ROWS {
                        1
                    } else {
                        count.div_ceil(BLOCK_ROWS)
                    };
                    for b in 0..blocks {
                        let bs = b * BLOCK_ROWS;
                        let be = (bs + BLOCK_ROWS).min(count);
                        if b == 0 {
                            unsafe {
                                $bnd_block::<S, E>(
                                    simd, w, run_start, bs, be, acc_base, acc_s1, pack_buf,
                                    prefix_buf,
                                );
                            }
                        } else {
                            part_tile.fill(0.0);
                            unsafe {
                                $bnd_block::<S, E>(
                                    simd,
                                    w,
                                    run_start,
                                    bs,
                                    be,
                                    part_tile.as_mut_ptr(),
                                    u as isize,
                                    pack_buf,
                                    prefix_buf,
                                );
                            }
                            for seg in 0..out_segs {
                                let dst_sl = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        acc_base.offset(seg as isize * acc_s1),
                                        u,
                                    )
                                };
                                let src_sl = &part_tile[seg * u..(seg + 1) * u];
                                let (dh, dt) = S::$as_mut_simd(dst_sl);
                                let (sh, st) = S::$as_simd(src_sl);
                                for (d, &s) in dh.iter_mut().zip(sh.iter()) {
                                    *d = simd.$add(*d, s);
                                }
                                for (d, &s) in dt.iter_mut().zip(st.iter()) {
                                    *d += s;
                                }
                            }
                        }
                    }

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

        // ---- Focused Immediate WithSimd struct ----
        struct $imm_worker<'a, const O: usize, const V: usize, const E: usize> {
            w: $args<'a>,
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $imm_block<S: Simd, const O: usize, const V: usize, const E: usize>(
            simd: S,
            w: &$args<'_>,
            tile: &ImmediateTile,
            run_start: usize,
            block_start: usize,
            block_end: usize,
            ch_start: usize,
            acc: &mut [[S::$vec_ty; V]; O],
            pack_buf: &mut [$elem],
            prefix_buf: &mut [$elem],
        ) {
            let fast = w.fast;
            let lanes = S::$lanes_const;
            let ch_len = V * lanes;

            macro_rules! load_op {
                ($p:expr, $t:expr, $rows:expr) => {{
                    let ptr: *const $elem = if ($p.in_packed_mask & (1 << $t)) != 0 {
                        unsafe { pack_buf.as_ptr().add($p.in_offs[$t] as usize * ch_len) }
                    } else {
                        let bb = $p.in_bufs[$t] as usize;
                        unsafe {
                            w.in_ptrs[bb]
                                .0
                                .offset($rows[bb] + $p.in_offs[$t])
                                .add(ch_start)
                        }
                    };
                    let sv = S::$as_simd(unsafe { core::slice::from_raw_parts(ptr, ch_len) }).0;
                    core::array::from_fn::<S::$vec_ty, V, _>(|k| unsafe { *sv.get_unchecked(k) })
                }};
            }

            let mut prev_rows = [0isize; MAX_INPUTS];
            let mut has_prev = false;

            let mut pos = block_start;
            while pos < block_end {
                let batch_edges = if E == 2 && pos + 1 < block_end { 2 } else { 1 };
                let mut edge_rows = [[0isize; MAX_INPUTS]; 2];
                for ei in 0..batch_edges {
                    let space = run_start + pos + ei;
                    let point = match w.perm {
                        Some(p) => unsafe { *p.get_unchecked(space) },
                        None => space,
                    };
                    edge_rows[ei] = unsafe {
                        resolve_input_rows(fast.num_inputs, w.in_idx, &fast.in_batch_strides, point)
                    };
                }

                for ei in 0..batch_edges {
                    let rows = &edge_rows[ei];
                    let same_mask = if has_prev {
                        same_row_mask(fast.num_inputs, &prev_rows, rows)
                    } else {
                        0u16
                    };

                    for ps in &tile.packed_segs {
                        if has_prev && (same_mask & (1u16 << ps.buf)) != 0 {
                            continue;
                        }
                        let bb = ps.buf as usize;
                        let ls = ps.lane_stride;
                        let mut src = unsafe {
                            w.in_ptrs[bb]
                                .0
                                .offset(rows[bb] + ps.seg_off + ch_start as isize * ls)
                        };
                        let dst = &mut pack_buf
                            [ps.slot as usize * ch_len..(ps.slot as usize + 1) * ch_len];
                        for l in 0..ch_len {
                            unsafe {
                                *dst.get_unchecked_mut(l) = *src;
                                src = src.offset(ls);
                            }
                        }
                    }

                    for (pid, pref) in tile.prefixes.iter().enumerate() {
                        if has_prev && (same_mask & pref.buf_mask) == pref.buf_mask {
                            continue;
                        }
                        let mut vals = if pref.parent_prefix != u16::MAX {
                            let pp = pref.parent_prefix as usize;
                            let pv = S::$as_simd(&prefix_buf[pp * ch_len..(pp + 1) * ch_len]).0;
                            core::array::from_fn(|k| unsafe { *pv.get_unchecked(k) })
                        } else {
                            [simd.$splat(fast.unique_coeffs[pref.coeff_id as usize]); V]
                        };
                        for t in (pref.start_operand as usize)..(pref.len as usize) {
                            if (pref.splat_mask & (1 << t)) != 0 {
                                let bb = pref.in_bufs[t] as usize;
                                let s = simd.$splat(unsafe {
                                    *w.in_ptrs[bb].0.offset(rows[bb] + pref.in_offs[t])
                                });
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], s);
                                }
                            } else {
                                let ov = load_op!(pref, t, rows);
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], ov[k]);
                                }
                            }
                        }
                        let dst_vecs =
                            S::$as_mut_simd(&mut prefix_buf[pid * ch_len..(pid + 1) * ch_len]).0;
                        for k in 0..V {
                            dst_vecs[k] = vals[k];
                        }
                    }

                    for p in &tile.paths {
                        let slot = p.out_slot as usize;
                        match p.kind {
                            PathKind::Direct3VecSplatVec => {
                                let co = simd.$splat(fast.unique_coeffs[p.coeff_id as usize]);
                                let s1 = simd.$splat(unsafe {
                                    *w.in_ptrs[p.in_bufs[1] as usize]
                                        .0
                                        .offset(rows[p.in_bufs[1] as usize] + p.in_offs[1])
                                });
                                let v0 = load_op!(p, 0, rows);
                                let v2 = load_op!(p, 2, rows);
                                for k in 0..V {
                                    let t0 = simd.$mul(co, v0[k]);
                                    let t1 = simd.$mul(t0, s1);
                                    let t2 = simd.$mul(t1, v2[k]);
                                    acc[slot][k] = simd.$add(acc[slot][k], t2);
                                }
                            }
                            PathKind::Direct3VecVecSplat => {
                                let co = simd.$splat(fast.unique_coeffs[p.coeff_id as usize]);
                                let s2 = simd.$splat(unsafe {
                                    *w.in_ptrs[p.in_bufs[2] as usize]
                                        .0
                                        .offset(rows[p.in_bufs[2] as usize] + p.in_offs[2])
                                });
                                let v0 = load_op!(p, 0, rows);
                                let v1 = load_op!(p, 1, rows);
                                for k in 0..V {
                                    let t0 = simd.$mul(co, v0[k]);
                                    let t1 = simd.$mul(t0, v1[k]);
                                    let t2 = simd.$mul(t1, s2);
                                    acc[slot][k] = simd.$add(acc[slot][k], t2);
                                }
                            }
                            PathKind::Direct3SplatVecVec => {
                                let co = simd.$splat(fast.unique_coeffs[p.coeff_id as usize]);
                                let s0 = simd.$splat(unsafe {
                                    *w.in_ptrs[p.in_bufs[0] as usize]
                                        .0
                                        .offset(rows[p.in_bufs[0] as usize] + p.in_offs[0])
                                });
                                let t0 = simd.$mul(co, s0);
                                let v1 = load_op!(p, 1, rows);
                                let v2 = load_op!(p, 2, rows);
                                for k in 0..V {
                                    let t1 = simd.$mul(t0, v1[k]);
                                    let t2 = simd.$mul(t1, v2[k]);
                                    acc[slot][k] = simd.$add(acc[slot][k], t2);
                                }
                            }
                            PathKind::Pfx0 => {
                                let pid = p.prefix_id as usize;
                                let pv =
                                    S::$as_simd(&prefix_buf[pid * ch_len..(pid + 1) * ch_len]).0;
                                for k in 0..V {
                                    acc[slot][k] =
                                        simd.$add(acc[slot][k], unsafe { *pv.get_unchecked(k) });
                                }
                            }
                            PathKind::Pfx1Vec => {
                                let pid = p.prefix_id as usize;
                                let t = p.prefix_len as usize;
                                let pv =
                                    S::$as_simd(&prefix_buf[pid * ch_len..(pid + 1) * ch_len]).0;
                                let ov = load_op!(p, t, rows);
                                for k in 0..V {
                                    let v = simd.$mul(unsafe { *pv.get_unchecked(k) }, ov[k]);
                                    acc[slot][k] = simd.$add(acc[slot][k], v);
                                }
                            }
                            PathKind::Pfx1Splat => {
                                let pid = p.prefix_id as usize;
                                let t = p.prefix_len as usize;
                                let pv =
                                    S::$as_simd(&prefix_buf[pid * ch_len..(pid + 1) * ch_len]).0;
                                let sc = simd.$splat(unsafe {
                                    *w.in_ptrs[p.in_bufs[t] as usize]
                                        .0
                                        .offset(rows[p.in_bufs[t] as usize] + p.in_offs[t])
                                });
                                for k in 0..V {
                                    let v = simd.$mul(unsafe { *pv.get_unchecked(k) }, sc);
                                    acc[slot][k] = simd.$add(acc[slot][k], v);
                                }
                            }
                            PathKind::Generic => {
                                let mut vals = if p.prefix_id != u16::MAX {
                                    let pid = p.prefix_id as usize;
                                    let pv =
                                        S::$as_simd(&prefix_buf[pid * ch_len..(pid + 1) * ch_len])
                                            .0;
                                    core::array::from_fn(|k| unsafe { *pv.get_unchecked(k) })
                                } else {
                                    [simd.$splat(fast.unique_coeffs[p.coeff_id as usize]); V]
                                };
                                for t in (p.prefix_len as usize)..(p.arity as usize) {
                                    if (p.splat_mask & (1 << t)) != 0 {
                                        let bb = p.in_bufs[t] as usize;
                                        let s = simd.$splat(unsafe {
                                            *w.in_ptrs[bb].0.offset(rows[bb] + p.in_offs[t])
                                        });
                                        for k in 0..V {
                                            vals[k] = simd.$mul(vals[k], s);
                                        }
                                    } else {
                                        let ov = load_op!(p, t, rows);
                                        for k in 0..V {
                                            vals[k] = simd.$mul(vals[k], ov[k]);
                                        }
                                    }
                                }
                                for k in 0..V {
                                    acc[slot][k] = simd.$add(acc[slot][k], vals[k]);
                                }
                            }
                        }
                    }

                    prev_rows = *rows;
                    has_prev = true;
                }
                pos += batch_edges;
            }
        }

        impl<const O: usize, const V: usize, const E: usize> WithSimd
            for $imm_worker<'_, O, V, E>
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

                let chunk_cap = MAX_CH_VECS * MAX_SIMD_LANES;
                let pack_len = fast.max_tile_packed_segs * chunk_cap;
                let pref_len = fast.max_tile_prefixes * chunk_cap;
                let scratch_slice = unsafe {
                    core::slice::from_raw_parts_mut(w.worker_scratch.0, w.worker_scratch_len)
                };
                let (pack_buf, rest_scratch) = scratch_slice.split_at_mut(pack_len);
                let prefix_buf = &mut rest_scratch[..pref_len];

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

                    let blocks = if count <= BLOCK_ROWS {
                        1
                    } else {
                        count.div_ceil(BLOCK_ROWS)
                    };

                    for tile in &fast.immediate_tiles {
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

                            for b in 0..blocks {
                                let bs = b * BLOCK_ROWS;
                                let be = (bs + BLOCK_ROWS).min(count);
                                if b == 0 {
                                    unsafe {
                                        $imm_block::<S, O, V, E>(
                                            simd, w, tile, run_start, bs, be, ch_start, &mut acc,
                                            pack_buf, prefix_buf,
                                        );
                                    }
                                } else {
                                    let mut part = [[zero; V]; O];
                                    unsafe {
                                        $imm_block::<S, O, V, E>(
                                            simd, w, tile, run_start, bs, be, ch_start, &mut part,
                                            pack_buf, prefix_buf,
                                        );
                                    }
                                    for oi in 0..tlen {
                                        for k in 0..V {
                                            acc[oi][k] = simd.$add(acc[oi][k], part[oi][k]);
                                        }
                                    }
                                }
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

                            for b in 0..blocks {
                                let bs = b * BLOCK_ROWS;
                                let be = (bs + BLOCK_ROWS).min(count);
                                if b == 0 {
                                    unsafe {
                                        $imm_block::<S, O, 1, E>(
                                            simd, w, tile, run_start, bs, be, ch_start, &mut acc,
                                            pack_buf, prefix_buf,
                                        );
                                    }
                                } else {
                                    let mut part = [[zero; 1]; O];
                                    unsafe {
                                        $imm_block::<S, O, 1, E>(
                                            simd, w, tile, run_start, bs, be, ch_start, &mut part,
                                            pack_buf, prefix_buf,
                                        );
                                    }
                                    for oi in 0..tlen {
                                        acc[oi][0] = simd.$add(acc[oi][0], part[oi][0]);
                                    }
                                }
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
                                for b in 0..blocks {
                                    let bs = b * BLOCK_ROWS;
                                    let be = (bs + BLOCK_ROWS).min(count);
                                    let mut block_acc =
                                        if b == 0 { acc } else { [0.0 as $elem; O] };
                                    let mut prev_rows = [0isize; MAX_INPUTS];
                                    let mut has_prev = false;
                                    for pos in bs..be {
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
                                        let same_mask = if has_prev {
                                            same_row_mask(fast.num_inputs, &prev_rows, &rows)
                                        } else {
                                            0u16
                                        };
                                        for ps in &tile.packed_segs {
                                            if has_prev && (same_mask & (1u16 << ps.buf)) != 0 {
                                                continue;
                                            }
                                            let bb = ps.buf as usize;
                                            let src = unsafe {
                                                w.in_ptrs[bb].0.offset(rows[bb] + ps.seg_off)
                                            };
                                            pack_buf[ps.slot as usize] = unsafe {
                                                *src.offset(lane as isize * ps.lane_stride)
                                            };
                                        }
                                        for (pid, pref) in tile.prefixes.iter().enumerate() {
                                            if has_prev
                                                && (same_mask & pref.buf_mask) == pref.buf_mask
                                            {
                                                continue;
                                            }
                                            let mut val = if pref.parent_prefix != u16::MAX {
                                                prefix_buf[pref.parent_prefix as usize]
                                            } else {
                                                fast.unique_coeffs[pref.coeff_id as usize]
                                            };
                                            for t in
                                                (pref.start_operand as usize)..(pref.len as usize)
                                            {
                                                let bb = pref.in_bufs[t] as usize;
                                                let op_val = if (pref.splat_mask & (1 << t)) != 0 {
                                                    unsafe {
                                                        *w.in_ptrs[bb]
                                                            .0
                                                            .offset(rows[bb] + pref.in_offs[t])
                                                    }
                                                } else if (pref.in_packed_mask & (1 << t)) != 0 {
                                                    pack_buf[pref.in_offs[t] as usize]
                                                } else {
                                                    unsafe {
                                                        *w.in_ptrs[bb].0.offset(
                                                            rows[bb]
                                                                + pref.in_offs[t]
                                                                + lane as isize,
                                                        )
                                                    }
                                                };
                                                val *= op_val;
                                            }
                                            prefix_buf[pid] = val;
                                        }
                                        for p in &tile.paths {
                                            let mut val = if p.prefix_id != u16::MAX {
                                                prefix_buf[p.prefix_id as usize]
                                            } else {
                                                fast.unique_coeffs[p.coeff_id as usize]
                                            };
                                            for t in (p.prefix_len as usize)..(p.arity as usize) {
                                                let bb = p.in_bufs[t] as usize;
                                                let op_val = if (p.splat_mask & (1 << t)) != 0 {
                                                    unsafe {
                                                        *w.in_ptrs[bb]
                                                            .0
                                                            .offset(rows[bb] + p.in_offs[t])
                                                    }
                                                } else if (p.in_packed_mask & (1 << t)) != 0 {
                                                    pack_buf[p.in_offs[t] as usize]
                                                } else {
                                                    unsafe {
                                                        *w.in_ptrs[bb].0.offset(
                                                            rows[bb] + p.in_offs[t] + lane as isize,
                                                        )
                                                    }
                                                };
                                                val *= op_val;
                                            }
                                            let slot = p.out_slot as usize;
                                            block_acc[slot] += val;
                                        }
                                        prev_rows = rows;
                                        has_prev = true;
                                    }
                                    if b == 0 {
                                        acc = block_acc;
                                    } else {
                                        for oi in 0..tlen {
                                            acc[oi] += block_acc[oi];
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
        impl OrderedDispatch for $elem {
            #[allow(clippy::too_many_arguments)]
            unsafe fn dispatch_ordered(
                fast: &FastOrdered<Self>,
                config: OrderedConfig,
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
                match config.reuse_mode {
                    ReuseMode::BoundedScratch => match config.edge_tile {
                        1 => arch.dispatch($bnd_worker::<1> { w }),
                        2 => arch.dispatch($bnd_worker::<2> { w }),
                        _ => unreachable!(),
                    },
                    ReuseMode::Immediate => match (config.out_tile, config.edge_tile) {
                        (1, 1) => arch.dispatch($imm_worker::<1, 8, 1> { w }),
                        (1, 2) => arch.dispatch($imm_worker::<1, 8, 2> { w }),
                        (2, 1) => arch.dispatch($imm_worker::<2, 4, 1> { w }),
                        (2, 2) => arch.dispatch($imm_worker::<2, 4, 2> { w }),
                        (4, 1) => arch.dispatch($imm_worker::<4, 2, 1> { w }),
                        (4, 2) => arch.dispatch($imm_worker::<4, 2, 2> { w }),
                        _ => unreachable!(),
                    },
                }
            }
        }
    };
}

impl_ordered_simd!(
    f32,
    OrderedArgsF32,
    OrderedBndF32,
    ordered_bnd_block_f32,
    OrderedImmF32,
    ordered_imm_block_f32,
    f32s,
    F32_LANES,
    splat_f32s,
    mul_f32s,
    add_f32s,
    as_simd_f32s,
    as_mut_simd_f32s
);

impl_ordered_simd!(
    f64,
    OrderedArgsF64,
    OrderedBndF64,
    ordered_bnd_block_f64,
    OrderedImmF64,
    ordered_imm_block_f64,
    f64s,
    F64_LANES,
    splat_f64s,
    mul_f64s,
    add_f64s,
    as_simd_f64s,
    as_mut_simd_f64s
);
