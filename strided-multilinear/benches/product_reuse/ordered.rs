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
//! Reuses decoded base addresses, segment offsets, gathered/packed input rows
//! (packing only referenced segments, and skipping re-pack across consecutive
//! edges with the same source row), coefficient broadcasts, and register-resident
//! or bounded L1-scratch accumulators across receiver runs.
//!
//! Falls back to [`ControlPlan`] for any unsupported shape.

use std::collections::HashMap;
use std::mem::size_of;

use pulp::{Simd, WithSimd};
use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{IndexMode, Layout, SegPolyError, Spec, BLOCK_ROWS, MAX_INPUTS};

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
    /// Keep `[num_out_segs, CH_TILE]` accumulators and `[num_prefixes, CH_TILE]`
    /// shared prefixes in a bounded L1-resident per-worker scratch tile; pack
    /// strided inputs strictly once per `(edge, ch_tile)` across all outputs.
    BoundedScratch,
}

/// Candidate tiling configuration for [`OrderedPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OrderedConfig {
    /// Edges per tile: `1` or `2` (with 1-edge remainder).
    pub edge_tile: usize,
    /// Output accumulators per tile: `1`, `2`, or `4` (with incomplete-tile handling).
    pub out_tile: usize,
    /// Immediate register reuse vs bounded L1 scratch tile.
    pub reuse_mode: ReuseMode,
}

impl Default for OrderedConfig {
    fn default() -> Self {
        Self {
            edge_tile: 2,
            out_tile: 4,
            reuse_mode: ReuseMode::Immediate,
        }
    }
}

/// Bounded channel tile width (in elements) for [`ReuseMode::BoundedScratch`].
/// 32 `f32` = 128 B; 16 `f64` = 128 B — always L1-resident.
const SCRATCH_CH_F32: usize = 32;
const SCRATCH_CH_F64: usize = 16;

/// Max SIMD vector lanes across supported x86-64/aarch64 targets (AVX-512 f32 = 16).
const MAX_SIMD_LANES: usize = 16;
/// Max chunk vectors per output accumulator in `Immediate` mode.
const MAX_CH_VECS: usize = 4;

/// Send/Sync raw pointer wrapper for worker fan-out over disjoint destination rows.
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
    in_seg_offs: [isize; 4],
    in_packed_slot: [u16; 4],
    splat_mask: u8,
    buf_mask: u16,
}

/// One compiled path inside an ordered tile or global schedule.
#[derive(Clone, Copy, Debug)]
struct OrderedPath {
    /// Local accumulator index (`0..tile_len` in `Immediate`, `out_seg` in `BoundedScratch`).
    out_slot: u16,
    prefix_id: u16,
    prefix_len: u8,
    arity: u8,
    coeff_id: u32,
    in_bufs: [u16; 4],
    in_seg_offs: [isize; 4],
    in_packed_slot: [u16; 4],
    splat_mask: u8,
}

/// One output tile (`1..=4` output segments) for [`ReuseMode::Immediate`].
#[derive(Clone, Debug)]
struct ImmediateTile {
    out_segs: [u32; 4],
    len: usize,
    packed_segs: Vec<PackedSeg>,
    prefixes: Vec<SharedPrefix>,
    /// Paths strictly ordered by `(op_idx, path_order)` so every `out_slot`
    /// receives all paths of `op 0` before `op 1`, in `sort_paths(-1)` order.
    paths: Vec<OrderedPath>,
}

/// Global schedule for [`ReuseMode::BoundedScratch`].
#[derive(Clone, Debug)]
struct BoundedSchedule {
    packed_segs: Vec<PackedSeg>,
    prefixes: Vec<SharedPrefix>,
    /// Paths grouped by output tile (`out_tile` segments per group) within each op,
    /// preserving exact `(op_idx, sort_paths(-1))` order for every output segment.
    paths: Vec<OrderedPath>,
}

/// Structural metadata compiled for the fast ordered path.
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
                    + f.bounded.paths.len() * size_of::<OrderedPath>();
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
                let ch_tile = match T::DTYPE {
                    DType::F32 => SCRATCH_CH_F32,
                    DType::F64 => SCRATCH_CH_F64,
                };
                let part_segs = if max_batch > BLOCK_ROWS {
                    f.out_segs
                } else {
                    0
                };
                let total_rows = f.out_segs
                    + part_segs
                    + f.bounded.packed_segs.len()
                    + f.bounded.prefixes.len();
                total_rows.saturating_mul(ch_tile)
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

        // Validate call contract on the fast path without allocating.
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

        // Validate live gather indices before touching raw pointers.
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
            // SAFETY: validated views, gather bounds, scratch, and disjoint runs.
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
                // SAFETY: each worker owns disjoint receiver runs and its own scratch slice.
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

/// Partition receiver runs `0..num_runs` into `width` contiguous ranges balanced
/// by edge count using binary search on `ptr`.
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

/// Structural plan cache for [`OrderedPlan<T>`] (keyed by `(PlanKey, OrderedConfig)`).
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

/// Attempt to compile the fast ordered schedule; returns `None` to trigger
/// fallback to [`ControlPlan`].
fn try_build_fast<T: ScalarElem>(
    spec: &Spec<'_>,
    inputs: &[Layout<'_>],
    outputs: &[Layout<'_>],
    map_ids: &[Option<MapId>],
    config: OrderedConfig,
) -> Option<FastOrdered<T>> {
    // Fast ordered path targets single scattered output, non-lane-reducing,
    // arity 1..=4 per op. Everything else falls back cleanly to ControlPlan.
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

    // Deduplicate compiled coefficients by exact IEEE-754 bit pattern.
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

    // Build sorted per-op, per-output-segment path lists matching `SegPolyPlan`'s
    // exact `sort_paths(-1)` order.
    #[derive(Clone)]
    struct RawPath {
        op_idx: usize,
        out_seg: u32,
        coeff_id: u32,
        coeff_bits: u64,
        arity: u8,
        in_bufs: [u16; 4],
        in_segs: [u32; 4],
        splat_mask: u8,
    }

    let mut per_op_paths: Vec<Vec<RawPath>> = Vec::with_capacity(spec.operations.len());
    let mut seg_active = vec![false; out_segs];
    for (op_idx, op) in spec.operations.iter().enumerate() {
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
            seg_active[out_seg as usize] = true;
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
                op_idx,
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

    // Helper: compile a scope of `RawPath`s (already in exact `(op_idx, sort_paths(-1))`
    // order) into packed segments, strict shared ordered prefixes, and `OrderedPath`s.
    let compile_scope = |raws: &[RawPath],
                         map_out_slot: &dyn Fn(u32) -> u16|
     -> (Vec<PackedSeg>, Vec<SharedPrefix>, Vec<OrderedPath>, usize) {
        let mut packed_map: HashMap<(u16, u32), u16> = HashMap::new();
        let mut packed_segs: Vec<PackedSeg> = Vec::new();
        let mut get_packed = |buf: u16, seg: u32| -> u16 {
            if !in_classes[buf as usize].is_packed() {
                return u16::MAX;
            }
            if let Some(&slot) = packed_map.get(&(buf, seg)) {
                return slot;
            }
            let slot = packed_segs.len() as u16;
            let layout = &inputs[buf as usize];
            packed_segs.push(PackedSeg {
                buf,
                seg,
                seg_off: seg as isize * layout.strides[1],
                lane_stride: layout.strides[2],
            });
            packed_map.insert((buf, seg), slot);
            slot
        };

        // Count every ordered prefix across paths in this scope.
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

        // Collect all prefixes used >= 2 times, ordered by increasing length so
        // parents precede children.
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
            let mut in_seg_offs = [0isize; 4];
            let mut in_packed_slot = [u16::MAX; 4];
            let mut buf_mask = 0u16;
            for t in 0..len {
                let b = rp.in_bufs[t];
                let s = rp.in_segs[t];
                buf_mask |= 1u16 << b;
                in_seg_offs[t] = s as isize * inputs[b as usize].strides[1];
                in_packed_slot[t] = get_packed(b, s);
            }
            let pid = prefixes.len() as u16;
            prefixes.push(SharedPrefix {
                parent_prefix,
                start_operand,
                len: len as u8,
                coeff_id: rp.coeff_id,
                in_bufs: rp.in_bufs,
                in_seg_offs,
                in_packed_slot,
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
            let mut in_seg_offs = [0isize; 4];
            let mut in_packed_slot = [u16::MAX; 4];
            for t in 0..rp.arity as usize {
                let b = rp.in_bufs[t];
                let s = rp.in_segs[t];
                in_seg_offs[t] = s as isize * inputs[b as usize].strides[1];
                in_packed_slot[t] = get_packed(b, s);
            }
            paths.push(OrderedPath {
                out_slot: map_out_slot(rp.out_seg),
                prefix_id: chosen_pid,
                prefix_len: chosen_len,
                arity: rp.arity,
                coeff_id: rp.coeff_id,
                in_bufs: rp.in_bufs,
                in_seg_offs,
                in_packed_slot,
                splat_mask: rp.splat_mask,
            });
        }
        (packed_segs, prefixes, paths, num_reuses)
    };

    // Build Immediate tiles: partition all output segments into tiles of
    // `config.out_tile` segments (including inactive ones so `into` zeroes them).
    let mut immediate_tiles = Vec::new();
    let mut max_tile_packed_segs = 0usize;
    let mut max_tile_prefixes = 0usize;
    let mut imm_reuses = 0usize;
    let mut seg_cursor = 0usize;
    while seg_cursor < out_segs {
        let len = (out_segs - seg_cursor).min(config.out_tile);
        let mut tile_segs = [0u32; 4];
        for i in 0..len {
            tile_segs[i] = (seg_cursor + i) as u32;
        }
        // Collect paths targeting this tile in exact `(op_idx, sort_paths(-1))` order.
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

    // Build BoundedScratch global schedule across all ops (exact `(op_idx, sort_paths(-1))`).
    let all_raws: Vec<RawPath> = per_op_paths
        .iter()
        .flat_map(|v| v.iter().cloned())
        .collect();
    let (bnd_packed, bnd_prefixes, bnd_paths, bnd_reuses) =
        compile_scope(&all_raws, &|seg| seg as u16);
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
            prefixes: bnd_prefixes,
            paths: bnd_paths,
        },
        max_tile_packed_segs,
        max_tile_prefixes,
        num_prefix_reuses,
    })
}

/// Helper: resolve live input row base offsets for one batch point.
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

/// Compute bitmask of inputs whose resolved row offset matches between two edges.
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

/// Sealed dispatch trait to enter `pulp::Arch::new().dispatch(...)` for `f32` and `f64`.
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
        $worker:ident,
        $imm_fn:ident,
        $imm_block:ident,
        $bnd_fn:ident,
        $vec_ty:ident,
        $lanes_const:ident,
        $splat:ident,
        $mul:ident,
        $add:ident,
        $as_simd:ident,
        $as_mut_simd:ident,
        $scratch_ch:expr
    ) => {
        struct $worker<'a> {
            fast: &'a FastOrdered<$elem>,
            config: OrderedConfig,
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
                match self.config.reuse_mode {
                    ReuseMode::Immediate => match (self.config.out_tile, self.config.edge_tile) {
                        (1, 1) => unsafe { $imm_fn::<S, 1, 4, 1>(simd, &self) },
                        (1, 2) => unsafe { $imm_fn::<S, 1, 4, 2>(simd, &self) },
                        (2, 1) => unsafe { $imm_fn::<S, 2, 2, 1>(simd, &self) },
                        (2, 2) => unsafe { $imm_fn::<S, 2, 2, 2>(simd, &self) },
                        (4, 1) => unsafe { $imm_fn::<S, 4, 2, 1>(simd, &self) },
                        (4, 2) => unsafe { $imm_fn::<S, 4, 2, 2>(simd, &self) },
                        _ => unreachable!(),
                    },
                    ReuseMode::BoundedScratch => match self.config.edge_tile {
                        1 => unsafe { $bnd_fn::<S, 1>(simd, &self) },
                        2 => unsafe { $bnd_fn::<S, 2>(simd, &self) },
                        _ => unreachable!(),
                    },
                }
            }
        }

        /// Evaluate one fixed block of edges (`block_start..block_end`) into
        /// `acc[0..O][0..V]` (in SIMD registers!) for `Immediate` mode.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $imm_block<S: Simd, const O: usize, const V: usize, const E: usize>(
            simd: S,
            w: &$worker<'_>,
            tile: &ImmediateTile,
            run_start: usize,
            block_start: usize,
            block_end: usize,
            ch_start: usize,
            ch_vecs_idx: usize,
            acc: &mut [[S::$vec_ty; V]; O],
            pack_buf: &mut [$elem],
            prefix_buf: &mut [$elem],
        ) {
            let fast = w.fast;
            let u = fast.u;
            let lanes = S::$lanes_const;
            let ch_len = V * lanes;
            let zero = simd.$splat(0.0);

            let mut prev_rows = [0isize; MAX_INPUTS];
            let mut has_prev = false;

            let mut pos = block_start;
            while pos < block_end {
                let batch_edges = if E == 2 && pos + 1 < block_end { 2 } else { 1 };
                // Decode up to 2 edges' row offsets together.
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

                    // Pack only referenced strided segments for this channel chunk,
                    // skipping any input whose source row matches the previous edge.
                    for (ps_idx, ps) in tile.packed_segs.iter().enumerate() {
                        if has_prev && (same_mask & (1u16 << ps.buf)) != 0 {
                            continue;
                        }
                        let src = unsafe {
                            w.in_ptrs[ps.buf as usize]
                                .0
                                .offset(rows[ps.buf as usize] + ps.seg_off)
                        };
                        let dst = &mut pack_buf[ps_idx * ch_len..(ps_idx + 1) * ch_len];
                        for l in 0..ch_len {
                            dst[l] = unsafe { *src.offset((ch_start + l) as isize * ps.lane_stride) };
                        }
                    }

                    // Compute shared ordered prefixes (skipped if all buffers in
                    // `buf_mask` read the exact same source row as previous edge).
                    for (pid, pref) in tile.prefixes.iter().enumerate() {
                        if has_prev && (same_mask & pref.buf_mask) == pref.buf_mask {
                            continue;
                        }
                        let mut vals = if pref.parent_prefix != u16::MAX {
                            let pp = pref.parent_prefix as usize;
                            let pslice = &prefix_buf[pp * ch_len..(pp + 1) * ch_len];
                            let pvecs = S::$as_simd(pslice).0;
                            core::array::from_fn(|k| pvecs[k])
                        } else {
                            [simd.$splat(fast.unique_coeffs[pref.coeff_id as usize]); V]
                        };
                        for t in (pref.start_operand as usize)..(pref.len as usize) {
                            let b = pref.in_bufs[t] as usize;
                            if (pref.splat_mask & (1 << t)) != 0 {
                                let s = simd.$splat(unsafe {
                                    *w.in_ptrs[b].0.offset(rows[b] + pref.in_seg_offs[t])
                                });
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], s);
                                }
                            } else if pref.in_packed_slot[t] != u16::MAX {
                                let ps = pref.in_packed_slot[t] as usize;
                                let pvecs = S::$as_simd(&pack_buf[ps * ch_len..(ps + 1) * ch_len]).0;
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], pvecs[k]);
                                }
                            } else {
                                let base = unsafe {
                                    w.in_ptrs[b].0.offset(rows[b] + pref.in_seg_offs[t])
                                };
                                let slice = unsafe { core::slice::from_raw_parts(base, u) };
                                let svecs = &S::$as_simd(slice).0[ch_vecs_idx..ch_vecs_idx + V];
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], svecs[k]);
                                }
                            }
                        }
                        let dst_vecs =
                            S::$as_mut_simd(&mut prefix_buf[pid * ch_len..(pid + 1) * ch_len]).0;
                        for k in 0..V {
                            dst_vecs[k] = vals[k];
                        }
                    }

                    // Accumulate all paths in exact `(op_idx, sort_paths(-1))` order.
                    for p in &tile.paths {
                        let mut vals = if p.prefix_id != u16::MAX {
                            let pid = p.prefix_id as usize;
                            let pvecs = S::$as_simd(&prefix_buf[pid * ch_len..(pid + 1) * ch_len]).0;
                            core::array::from_fn(|k| pvecs[k])
                        } else {
                            [simd.$splat(fast.unique_coeffs[p.coeff_id as usize]); V]
                        };
                        for t in (p.prefix_len as usize)..(p.arity as usize) {
                            let b = p.in_bufs[t] as usize;
                            if (p.splat_mask & (1 << t)) != 0 {
                                let s = simd.$splat(unsafe {
                                    *w.in_ptrs[b].0.offset(rows[b] + p.in_seg_offs[t])
                                });
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], s);
                                }
                            } else if p.in_packed_slot[t] != u16::MAX {
                                let ps = p.in_packed_slot[t] as usize;
                                let pvecs = S::$as_simd(&pack_buf[ps * ch_len..(ps + 1) * ch_len]).0;
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], pvecs[k]);
                                }
                            } else {
                                let base = unsafe {
                                    w.in_ptrs[b].0.offset(rows[b] + p.in_seg_offs[t])
                                };
                                let slice = unsafe { core::slice::from_raw_parts(base, u) };
                                let svecs = &S::$as_simd(slice).0[ch_vecs_idx..ch_vecs_idx + V];
                                for k in 0..V {
                                    vals[k] = simd.$mul(vals[k], svecs[k]);
                                }
                            }
                        }
                        let slot = p.out_slot as usize;
                        for k in 0..V {
                            acc[slot][k] = simd.$add(acc[slot][k], vals[k]);
                        }
                    }

                    prev_rows = *rows;
                    has_prev = true;
                }
                pos += batch_edges;
            }
            let _ = zero;
        }

        /// `Immediate` mode kernel: `receiver -> out_tile -> ch_chunk -> block -> edge_tile`.
        #[inline(always)]
        unsafe fn $imm_fn<S: Simd, const O: usize, const V: usize, const E: usize>(
            simd: S,
            w: &$worker<'_>,
        ) {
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

                // Empty run: zero for `into`, leave untouched for `acc`.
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

                let blocks = if count <= BLOCK_ROWS {
                    1
                } else {
                    count.div_ceil(BLOCK_ROWS)
                };

                for tile in &fast.immediate_tiles {
                    let tlen = tile.len;

                    // 1) Main chunks of `V` SIMD vectors (`V * lanes` channels).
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

                        for b in 0..blocks {
                            let bs = b * BLOCK_ROWS;
                            let be = (bs + BLOCK_ROWS).min(count);
                            if b == 0 {
                                unsafe {
                                    $imm_block::<S, O, V, E>(
                                        simd, w, tile, run_start, bs, be, ch_start, ch_vecs_idx,
                                        &mut acc, pack_buf, prefix_buf,
                                    );
                                }
                            } else {
                                let mut part = [[zero; V]; O];
                                unsafe {
                                    $imm_block::<S, O, V, E>(
                                        simd, w, tile, run_start, bs, be, ch_start, ch_vecs_idx,
                                        &mut part, pack_buf, prefix_buf,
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

                    // 2) Remaining single SIMD vectors (`1` vector at a time).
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

                        for b in 0..blocks {
                            let bs = b * BLOCK_ROWS;
                            let be = (bs + BLOCK_ROWS).min(count);
                            if b == 0 {
                                unsafe {
                                    $imm_block::<S, O, 1, E>(
                                        simd, w, tile, run_start, bs, be, ch_start, v_idx,
                                        &mut acc, pack_buf, prefix_buf,
                                    );
                                }
                            } else {
                                let mut part = [[zero; 1]; O];
                                unsafe {
                                    $imm_block::<S, O, 1, E>(
                                        simd, w, tile, run_start, bs, be, ch_start, v_idx,
                                        &mut part, pack_buf, prefix_buf,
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

                    // 3) Scalar tail (`n_vecs * lanes .. u`).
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
                            for b in 0..blocks {
                                let bs = b * BLOCK_ROWS;
                                let be = (bs + BLOCK_ROWS).min(count);
                                let mut block_acc = if b == 0 { acc } else { [0.0 as $elem; O] };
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
                                    for (ps_idx, ps) in tile.packed_segs.iter().enumerate() {
                                        if has_prev && (same_mask & (1u16 << ps.buf)) != 0 {
                                            continue;
                                        }
                                        let src = unsafe {
                                            w.in_ptrs[ps.buf as usize]
                                                .0
                                                .offset(rows[ps.buf as usize] + ps.seg_off)
                                        };
                                        pack_buf[ps_idx] =
                                            unsafe { *src.offset(lane as isize * ps.lane_stride) };
                                    }
                                    for (pid, pref) in tile.prefixes.iter().enumerate() {
                                        if has_prev && (same_mask & pref.buf_mask) == pref.buf_mask {
                                            continue;
                                        }
                                        let mut val = if pref.parent_prefix != u16::MAX {
                                            prefix_buf[pref.parent_prefix as usize]
                                        } else {
                                            fast.unique_coeffs[pref.coeff_id as usize]
                                        };
                                        for t in (pref.start_operand as usize)..(pref.len as usize) {
                                            let bb = pref.in_bufs[t] as usize;
                                            let op_val = if (pref.splat_mask & (1 << t)) != 0 {
                                                unsafe {
                                                    *w.in_ptrs[bb]
                                                        .0
                                                        .offset(rows[bb] + pref.in_seg_offs[t])
                                                }
                                            } else if pref.in_packed_slot[t] != u16::MAX {
                                                pack_buf[pref.in_packed_slot[t] as usize]
                                            } else {
                                                unsafe {
                                                    *w.in_ptrs[bb].0.offset(
                                                        rows[bb]
                                                            + pref.in_seg_offs[t]
                                                            + lane as isize,
                                                    )
                                                }
                                            };
                                            val = val * op_val;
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
                                                        .offset(rows[bb] + p.in_seg_offs[t])
                                                }
                                            } else if p.in_packed_slot[t] != u16::MAX {
                                                pack_buf[p.in_packed_slot[t] as usize]
                                            } else {
                                                unsafe {
                                                    *w.in_ptrs[bb].0.offset(
                                                        rows[bb]
                                                            + p.in_seg_offs[t]
                                                            + lane as isize,
                                                    )
                                                }
                                            };
                                            val = val * op_val;
                                        }
                                        let slot = p.out_slot as usize;
                                        block_acc[slot] = block_acc[slot] + val;
                                    }
                                    prev_rows = rows;
                                    has_prev = true;
                                }
                                if b == 0 {
                                    acc = block_acc;
                                } else {
                                    for oi in 0..tlen {
                                        acc[oi] = acc[oi] + block_acc[oi];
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

        /// `BoundedScratch` mode kernel: `receiver -> ch_tile -> block -> edge_tile -> all outputs`.
        /// Packs strided inputs and computes shared prefixes strictly ONCE per `(edge, ch_tile)`.
        #[inline(always)]
        unsafe fn $bnd_fn<S: Simd, const E: usize>(simd: S, w: &$worker<'_>) {
            let fast = w.fast;
            let bnd = &fast.bounded;
            let u = fast.u;
            let out_segs = fast.out_segs;
            let ch_tile: usize = $scratch_ch;

            let scratch_slice = unsafe {
                core::slice::from_raw_parts_mut(w.worker_scratch.0, w.worker_scratch_len)
            };
            let acc_len = out_segs * ch_tile;
            let pack_len = bnd.packed_segs.len() * ch_tile;
            let pref_len = bnd.prefixes.len() * ch_tile;
            let (acc_buf, rest) = scratch_slice.split_at_mut(acc_len);
            let has_part = rest.len() >= acc_len + pack_len + pref_len;
            let (part_buf, rest) = if has_part {
                rest.split_at_mut(acc_len)
            } else {
                (&mut [][..], rest)
            };
            let (pack_buf, rest) = rest.split_at_mut(pack_len);
            let prefix_buf = &mut rest[..pref_len];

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

                let blocks = if count <= BLOCK_ROWS {
                    1
                } else {
                    count.div_ceil(BLOCK_ROWS)
                };

                let mut ch_start = 0usize;
                while ch_start < u {
                    let ch_len = (u - ch_start).min(ch_tile);

                    // Seed L1-resident accumulator tile `[out_segs, ch_len]`.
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

                    for b in 0..blocks {
                        let bs = b * BLOCK_ROWS;
                        let be = (bs + BLOCK_ROWS).min(count);
                        let target: &mut [$elem] = if b == 0 {
                            acc_buf
                        } else {
                            for seg in 0..out_segs {
                                part_buf[seg * ch_tile..seg * ch_tile + ch_len].fill(0.0);
                            }
                            part_buf
                        };

                        let mut prev_rows = [0isize; MAX_INPUTS];
                        let mut has_prev = false;
                        let mut pos = bs;
                        while pos < be {
                            let batch_edges = if E == 2 && pos + 1 < be { 2 } else { 1 };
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

                                // Pack strided segments once for this `(edge, ch_tile)`.
                                for (ps_idx, ps) in bnd.packed_segs.iter().enumerate() {
                                    if has_prev && (same_mask & (1u16 << ps.buf)) != 0 {
                                        continue;
                                    }
                                    let src = unsafe {
                                        w.in_ptrs[ps.buf as usize]
                                            .0
                                            .offset(rows[ps.buf as usize] + ps.seg_off)
                                    };
                                    let dst = &mut pack_buf[ps_idx * ch_tile..ps_idx * ch_tile + ch_len];
                                    for l in 0..ch_len {
                                        dst[l] = unsafe {
                                            *src.offset((ch_start + l) as isize * ps.lane_stride)
                                        };
                                    }
                                }

                                // Compute shared ordered prefixes once into L1 scratch tile.
                                for (pid, pref) in bnd.prefixes.iter().enumerate() {
                                    if has_prev && (same_mask & pref.buf_mask) == pref.buf_mask {
                                        continue;
                                    }
                                    let (dst_before, dst_from) =
                                        prefix_buf.split_at_mut(pid * ch_tile);
                                    let dst_slice = &mut dst_from[..ch_len];
                                    if pref.parent_prefix != u16::MAX {
                                        let pp = pref.parent_prefix as usize;
                                        dst_slice.copy_from_slice(
                                            &dst_before[pp * ch_tile..pp * ch_tile + ch_len],
                                        );
                                    } else {
                                        dst_slice.fill(fast.unique_coeffs[pref.coeff_id as usize]);
                                    }
                                    let (dhead, dtail) = S::$as_mut_simd(dst_slice);
                                    let tail_off = ch_len - dtail.len();
                                    for t in (pref.start_operand as usize)..(pref.len as usize) {
                                        let bb = pref.in_bufs[t] as usize;
                                        if (pref.splat_mask & (1 << t)) != 0 {
                                            let sc = unsafe {
                                                *w.in_ptrs[bb]
                                                    .0
                                                    .offset(rows[bb] + pref.in_seg_offs[t])
                                            };
                                            let sv = simd.$splat(sc);
                                            for d in dhead.iter_mut() {
                                                *d = simd.$mul(*d, sv);
                                            }
                                            for d in dtail.iter_mut() {
                                                *d = *d * sc;
                                            }
                                        } else {
                                            let src_slice = if pref.in_packed_slot[t] != u16::MAX {
                                                let ps = pref.in_packed_slot[t] as usize;
                                                &pack_buf[ps * ch_tile..ps * ch_tile + ch_len]
                                            } else {
                                                let base = unsafe {
                                                    w.in_ptrs[bb]
                                                        .0
                                                        .offset(rows[bb] + pref.in_seg_offs[t])
                                                        .add(ch_start)
                                                };
                                                unsafe { core::slice::from_raw_parts(base, ch_len) }
                                            };
                                            let (shead, stail) = S::$as_simd(src_slice);
                                            for (d, &s) in dhead.iter_mut().zip(shead.iter()) {
                                                *d = simd.$mul(*d, s);
                                            }
                                            for (d, &s) in dtail.iter_mut().zip(stail.iter()) {
                                                *d = *d * s;
                                            }
                                        }
                                    }
                                    let _ = tail_off;
                                }

                                // Accumulate all paths in exact `(op_idx, sort_paths(-1))` order.
                                for p in &bnd.paths {
                                    let out_s = p.out_slot as usize;
                                    let acc_sl = &mut target[out_s * ch_tile..out_s * ch_tile + ch_len];
                                    let (ahead, atail) = S::$as_mut_simd(acc_sl);
                                    let nv = ahead.len();
                                    let nt = atail.len();

                                    // Compute vector head.
                                    for vi in 0..nv {
                                        let mut val = if p.prefix_id != u16::MAX {
                                            let pid = p.prefix_id as usize;
                                            S::$as_simd(&prefix_buf[pid * ch_tile..pid * ch_tile + ch_len]).0[vi]
                                        } else {
                                            simd.$splat(fast.unique_coeffs[p.coeff_id as usize])
                                        };
                                        for t in (p.prefix_len as usize)..(p.arity as usize) {
                                            let bb = p.in_bufs[t] as usize;
                                            let op_v = if (p.splat_mask & (1 << t)) != 0 {
                                                simd.$splat(unsafe {
                                                    *w.in_ptrs[bb]
                                                        .0
                                                        .offset(rows[bb] + p.in_seg_offs[t])
                                                })
                                            } else if p.in_packed_slot[t] != u16::MAX {
                                                let ps = p.in_packed_slot[t] as usize;
                                                S::$as_simd(&pack_buf[ps * ch_tile..ps * ch_tile + ch_len]).0[vi]
                                            } else {
                                                let base = unsafe {
                                                    w.in_ptrs[bb]
                                                        .0
                                                        .offset(rows[bb] + p.in_seg_offs[t])
                                                        .add(ch_start)
                                                };
                                                S::$as_simd(unsafe {
                                                    core::slice::from_raw_parts(base, ch_len)
                                                })
                                                .0[vi]
                                            };
                                            val = simd.$mul(val, op_v);
                                        }
                                        ahead[vi] = simd.$add(ahead[vi], val);
                                    }
                                    // Scalar tail of this `ch_tile`.
                                    let tail_base = ch_len - nt;
                                    for ti in 0..nt {
                                        let off = tail_base + ti;
                                        let mut val = if p.prefix_id != u16::MAX {
                                            let pid = p.prefix_id as usize;
                                            prefix_buf[pid * ch_tile + off]
                                        } else {
                                            fast.unique_coeffs[p.coeff_id as usize]
                                        };
                                        for t in (p.prefix_len as usize)..(p.arity as usize) {
                                            let bb = p.in_bufs[t] as usize;
                                            let op_s = if (p.splat_mask & (1 << t)) != 0 {
                                                unsafe {
                                                    *w.in_ptrs[bb]
                                                        .0
                                                        .offset(rows[bb] + p.in_seg_offs[t])
                                                }
                                            } else if p.in_packed_slot[t] != u16::MAX {
                                                let ps = p.in_packed_slot[t] as usize;
                                                pack_buf[ps * ch_tile + off]
                                            } else {
                                                unsafe {
                                                    *w.in_ptrs[bb].0.offset(
                                                        rows[bb]
                                                            + p.in_seg_offs[t]
                                                            + (ch_start + off) as isize,
                                                    )
                                                }
                                            };
                                            val = val * op_s;
                                        }
                                        atail[ti] = atail[ti] + val;
                                    }
                                }

                                prev_rows = *rows;
                                has_prev = true;
                            }
                            pos += batch_edges;
                        }

                        if b > 0 {
                            for seg in 0..out_segs {
                                let dst = &mut acc_buf[seg * ch_tile..seg * ch_tile + ch_len];
                                let src = &part_buf[seg * ch_tile..seg * ch_tile + ch_len];
                                let (dh, dt) = S::$as_mut_simd(dst);
                                let (sh, st) = S::$as_simd(src);
                                for (d, &s) in dh.iter_mut().zip(sh.iter()) {
                                    *d = simd.$add(*d, s);
                                }
                                for (d, &s) in dt.iter_mut().zip(st.iter()) {
                                    *d = *d + s;
                                }
                            }
                        }
                    }

                    // Store L1-resident accumulator tile out to destination ONCE per receiver.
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

impl_ordered_simd!(
    f32,
    OrderedWorkerF32,
    ordered_imm_f32,
    ordered_imm_block_f32,
    ordered_bnd_f32,
    f32s,
    F32_LANES,
    splat_f32s,
    mul_f32s,
    add_f32s,
    as_simd_f32s,
    as_mut_simd_f32s,
    SCRATCH_CH_F32
);

impl_ordered_simd!(
    f64,
    OrderedWorkerF64,
    ordered_imm_f64,
    ordered_imm_block_f64,
    ordered_bnd_f64,
    f64s,
    F64_LANES,
    splat_f64s,
    mul_f64s,
    add_f64s,
    as_simd_f64s,
    as_mut_simd_f64s,
    SCRATCH_CH_F64
);
