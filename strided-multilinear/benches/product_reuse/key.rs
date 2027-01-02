//! Structural plan key and plan cache for Control, Ordered, and Reassociated
//! treatments (tensor4all/strided-rs#667).
//!
//! The plan key captures structural layout and compiled descriptor metadata:
//! - element dtype (`f32` or `f64`),
//! - uniform channel width (`u`),
//! - per-buffer ID, segment count, lane extent, batch stride, stride class,
//!   and logical index mode (including logical gather `MapId` when relevant),
//! - per-operation operand buffer IDs and per-path segment IDs (including output
//!   segment) and compiled coefficient bits (`to_bits()` after rounding to `T`).
//!
//! Equality of numerical samples (`X`, `Y`, `W`, `M`) and live gather index
//! contents are deliberately NOT part of the key: changing features, weights,
//! or the graph topology reuses the structural plan without recompilation,
//! while changing any compiled coefficient, layout stride class, map identity,
//! or descriptor structure misses the cache and compiles a new plan.

use std::collections::HashMap;
use std::time::Instant;

use strided_multilinear::{IndexMode, Layout, Spec, TopologySlot};

use super::oracle::ScalarElem;

/// Element dtype tag included in [`PlanKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F64,
}

/// Logical identity of a gather index map (e.g. `senders` vs `receivers`).
///
/// Two inputs sharing the same `MapId` are guaranteed to index into the same
/// gather map at replay; two inputs with distinct `MapId`s are never assumed to
/// read the same source row at compile time. Live gather index values are always
/// read at replay, never cached inside a compiled plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MapId(pub u32);

/// Logical index mode of a buffer for structural plan keying.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogicalIndexMode {
    Batched,
    Shared,
    Gather(MapId),
    Scatter(TopologySlot),
}

impl LogicalIndexMode {
    /// Convert a runtime [`IndexMode`] plus optional caller-supplied [`MapId`]
    /// into a structural [`LogicalIndexMode`].
    pub fn from_index_mode(mode: &IndexMode<'_>, map_id: Option<MapId>) -> Self {
        match mode {
            IndexMode::Batched => Self::Batched,
            IndexMode::Shared => Self::Shared,
            IndexMode::Gather(_) | IndexMode::Gather64(_) => {
                Self::Gather(map_id.expect("gathered buffer must provide a MapId"))
            }
            IndexMode::Scatter(slot) => Self::Scatter(*slot),
        }
    }
}

/// Stride classification of a `[batch, segments, lanes]` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StrideClass {
    /// Unit-lane broadcast (`lanes == 1` or `lane_stride == 0`).
    Splat { seg_stride: isize },
    /// Contiguous `[segments, u]` block (`lane_stride == 1` and `seg_stride == u` or `segments <= 1`).
    Contiguous,
    /// Unit-stride lanes with non-contiguous segment stride (`lane_stride == 1`).
    UnitLane { seg_stride: isize },
    /// Non-unit lane stride (requires packing or strided gather).
    Strided {
        seg_stride: isize,
        lane_stride: isize,
    },
}

impl StrideClass {
    pub fn classify(layout: &Layout<'_>) -> Self {
        let segments = layout.dims[1];
        let lanes = layout.dims[2];
        let seg_stride = layout.strides[1];
        let lane_stride = layout.strides[2];
        if lanes == 1 || lane_stride == 0 {
            Self::Splat { seg_stride }
        } else if lane_stride == 1 {
            if segments <= 1 || seg_stride == lanes as isize {
                Self::Contiguous
            } else {
                Self::UnitLane { seg_stride }
            }
        } else {
            Self::Strided {
                seg_stride,
                lane_stride,
            }
        }
    }

    pub fn is_splat(self) -> bool {
        matches!(self, Self::Splat { .. })
    }

    pub fn is_packed(self) -> bool {
        matches!(self, Self::Strided { .. })
    }
}

/// Structural key of one buffer (inputs first, then outputs).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BufferKey {
    pub id: u32,
    pub segments: usize,
    pub lanes: usize,
    pub batch_stride: isize,
    pub stride_class: StrideClass,
    pub mode: LogicalIndexMode,
}

/// Structural key of one path: operand segment IDs (including output segment)
/// and exact compiled coefficient bits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PathKey {
    pub segments: Vec<u32>,
    pub coeff_bits: u64,
}

/// Structural key of one operation: operand buffer IDs and paths in descriptor
/// order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpKey {
    pub buffers: Vec<u32>,
    pub paths: Vec<PathKey>,
}

/// Structural plan key used to cache compiled plans across calls.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PlanKey {
    pub dtype: DType,
    pub channel_width: usize,
    pub buffers: Vec<BufferKey>,
    pub ops: Vec<OpKey>,
}

impl PlanKey {
    /// Build a structural [`PlanKey`] from a [`Spec`], layouts, and per-buffer
    /// gather map identities (`Some(MapId)` for gathered inputs, `None` otherwise).
    pub fn from_spec<T: ScalarElem>(
        spec: &Spec<'_>,
        inputs: &[Layout<'_>],
        outputs: &[Layout<'_>],
        map_ids: &[Option<MapId>],
    ) -> Self {
        let num_buffers = inputs.len() + outputs.len();
        assert_eq!(spec.indexes.len(), num_buffers);
        assert_eq!(map_ids.len(), num_buffers);

        let channel_width = inputs
            .iter()
            .chain(outputs.iter())
            .map(|l| l.dims[2])
            .max()
            .unwrap_or(1);

        let buffers: Vec<BufferKey> = inputs
            .iter()
            .chain(outputs.iter())
            .enumerate()
            .map(|(id, layout)| BufferKey {
                id: id as u32,
                segments: layout.dims[1],
                lanes: layout.dims[2],
                batch_stride: layout.strides[0],
                stride_class: StrideClass::classify(layout),
                mode: LogicalIndexMode::from_index_mode(&spec.indexes[id][0], map_ids[id]),
            })
            .collect();

        let ops: Vec<OpKey> = spec
            .operations
            .iter()
            .map(|op| {
                let start = op.path_start as usize;
                let end = start + op.num_paths as usize;
                let paths = spec.paths[start..end]
                    .iter()
                    .map(|p| PathKey {
                        segments: p.segments.to_vec(),
                        coeff_bits: T::coeff_bits(p.coefficient),
                    })
                    .collect();
                OpKey {
                    buffers: op.buffers.to_vec(),
                    paths,
                }
            })
            .collect();

        Self {
            dtype: T::DTYPE,
            channel_width,
            buffers,
            ops,
        }
    }
}

/// Statistics recorded by a [`PlanCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: usize,
    pub misses: usize,
    pub last_compile_ns: u64,
    pub total_compile_ns: u64,
}

/// Generic structural plan cache keyed by [`PlanKey`].
#[derive(Debug)]
pub struct PlanCache<P> {
    entries: HashMap<PlanKey, P>,
    stats: CacheStats,
}

impl<P> Default for PlanCache<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> PlanCache<P> {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            stats: CacheStats::default(),
        }
    }

    /// Look up `key`; on a miss, invoke `compile`, time it, insert it, and
    /// return a shared reference to the cached plan.
    pub fn get_or_compile<E>(
        &mut self,
        key: PlanKey,
        compile: impl FnOnce() -> Result<P, E>,
    ) -> Result<&P, E> {
        if self.entries.contains_key(&key) {
            self.stats.hits += 1;
            return Ok(self.entries.get(&key).expect("present"));
        }
        let start = Instant::now();
        let plan = compile()?;
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        self.stats.misses += 1;
        self.stats.last_compile_ns = elapsed_ns;
        self.stats.total_compile_ns = self.stats.total_compile_ns.saturating_add(elapsed_ns);
        self.entries.insert(key.clone(), plan);
        Ok(self.entries.get(&key).expect("inserted"))
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
