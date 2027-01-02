//! Control treatment: replay the existing compiled [`SegPolyPlan`], cached once
//! per structural [`PlanKey`], recording planning bytes, per-worker scratch,
//! cache hits/misses, and receiver layout conversion separately from replay time.

use std::mem::size_of;

use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{IndexMode, Layout, SegPolyError, SegPolyPlan, Spec};

use super::key::{MapId, PlanCache, PlanKey};
use super::oracle::ScalarElem;

/// Compiled control plan wrapping [`SegPolyPlan<T>`] plus structural byte
/// accounting.
#[derive(Clone, Debug)]
pub struct ControlPlan<T> {
    pub plan: SegPolyPlan<T>,
    pub plan_bytes: usize,
    pub num_ops: usize,
    pub num_paths: usize,
}

impl<T: ScalarElem> ControlPlan<T> {
    pub fn compile(
        spec: &Spec<'_>,
        inputs: &[Layout<'_>],
        outputs: &[Layout<'_>],
    ) -> Result<Self, SegPolyError> {
        let plan = SegPolyPlan::compile(spec, inputs, outputs)?;
        let num_buffers = inputs.len() + outputs.len();
        let num_paths = spec.paths.len();
        let total_offsets: usize = spec
            .operations
            .iter()
            .map(|op| op.num_paths as usize * op.buffers.len())
            .sum();
        let total_out_segs: usize = spec
            .operations
            .iter()
            .map(|op| {
                let out_buf = *op.buffers.last().unwrap_or(&0) as usize;
                if out_buf >= inputs.len() {
                    outputs[out_buf - inputs.len()].dims[1]
                } else {
                    0
                }
            })
            .sum();
        // Conservative structural byte accounting of `SegPolyPlan<T>`: struct
        // size + buffer metadata + op tables + path coefficients + path offsets.
        let plan_bytes = size_of::<SegPolyPlan<T>>()
            + num_buffers * (size_of::<[usize; 3]>() + size_of::<[isize; 3]>() + 8)
            + spec.operations.len() * 96
            + total_out_segs * 2 * size_of::<u32>()
            + num_paths * size_of::<T>()
            + total_offsets * size_of::<isize>();

        Ok(Self {
            plan,
            plan_bytes,
            num_ops: spec.operations.len(),
            num_paths,
        })
    }

    pub fn scratch_len(&self, workers: usize, max_batch: usize) -> usize {
        self.plan.scratch_len(workers, max_batch)
    }

    pub fn scratch_bytes_per_worker(&self, max_batch: usize) -> usize {
        // Per-worker slice: difference between 2 workers and 1 worker (which
        // isolates the per-child region from shared block partials).
        let one = self.plan.scratch_len(1, max_batch);
        let two = self.plan.scratch_len(2, max_batch);
        two.saturating_sub(one).max(one) * size_of::<T>()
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
        self.plan
            .execute_into(outputs, inputs, indexes, topologies, scratch, exec)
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
        self.plan
            .execute_acc(outputs, inputs, indexes, topologies, scratch, exec)
    }
}

/// Structural plan cache for [`ControlPlan<T>`].
pub type ControlCache<T> = PlanCache<ControlPlan<T>>;

/// Compile or retrieve a cached [`ControlPlan<T>`] for the structural key.
pub fn get_or_compile_control<'a, T: ScalarElem>(
    cache: &'a mut ControlCache<T>,
    spec: &Spec<'_>,
    inputs: &[Layout<'_>],
    outputs: &[Layout<'_>],
    map_ids: &[Option<MapId>],
) -> Result<&'a ControlPlan<T>, SegPolyError> {
    let key = PlanKey::from_spec::<T>(spec, inputs, outputs, map_ids);
    cache.get_or_compile(key, || ControlPlan::compile(spec, inputs, outputs))
}

/// Receiver layout conversion between major `[N, slot=(block, m), C]` and
/// interleaved block-feature-component `[N, block, C, m]` (reported separately
/// from replay time).
pub fn convert_major_to_interleaved<T: Copy>(
    major: &[T],
    interleaved: &mut [T],
    num_nodes: usize,
    channels: usize,
    block_out_dims: &[usize],
) {
    let total_slots: usize = block_out_dims.iter().sum();
    let row_elems = total_slots * channels;
    assert_eq!(major.len(), num_nodes * row_elems);
    assert_eq!(interleaved.len(), num_nodes * row_elems);
    for node in 0..num_nodes {
        let base = node * row_elems;
        let mut slot_base = 0usize;
        for &out_dim in block_out_dims {
            let block_base = base + slot_base * channels;
            for c in 0..channels {
                for m in 0..out_dim {
                    let src = base + (slot_base + m) * channels + c;
                    let dst = block_base + c * out_dim + m;
                    interleaved[dst] = major[src];
                }
            }
            slot_base += out_dim;
        }
    }
}

/// Inverse receiver layout conversion `[N, block, C, m]` -> `[N, slot=(block, m), C]`.
pub fn convert_interleaved_to_major<T: Copy>(
    interleaved: &[T],
    major: &mut [T],
    num_nodes: usize,
    channels: usize,
    block_out_dims: &[usize],
) {
    let total_slots: usize = block_out_dims.iter().sum();
    let row_elems = total_slots * channels;
    assert_eq!(interleaved.len(), num_nodes * row_elems);
    assert_eq!(major.len(), num_nodes * row_elems);
    for node in 0..num_nodes {
        let base = node * row_elems;
        let mut slot_base = 0usize;
        for &out_dim in block_out_dims {
            let block_base = base + slot_base * channels;
            for c in 0..channels {
                for m in 0..out_dim {
                    let src = block_base + c * out_dim + m;
                    let dst = base + (slot_base + m) * channels + c;
                    major[dst] = interleaved[src];
                }
            }
            slot_base += out_dim;
        }
    }
}
