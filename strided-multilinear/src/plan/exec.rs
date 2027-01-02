//! Replay of a compiled plan: the two entry points, the per-call schedule, the
//! task kernel and the block combine.
//!
//! One fork level, one task list, derived per call from the call's topology and
//! stored nowhere. A task owns a contiguous range of the row space of one unit,
//! and the children partition the task list by row count. A scattered group has
//! one task per run (its rows are `ptr[run]..ptr[run + 1]`, so the row prefix sum
//! a split needs *is* `ptr`); a run longer than [`BLOCK_ROWS`] sums its fixed
//! blocks left to right inside its task. A shared reduction has one task per
//! block and combines the partials after the fork. A unit carries one destination
//! row per accumulating output of its group (a scattered group may write several
//! in the one pass; a batched output is streamed row by row), and units keep
//! destination rows disjoint, so no task writes another's slots and nothing is
//! atomic.

use core::ops::Range;

use strided_basic::execution::{tree_width, KernelClass, SendPtr};
use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex, StridedError};

use crate::error::SegPolyError;
use crate::spec::IndexMode;

use super::{
    block_count, check_gather, check_gather_length, AccOut, SegPolyElem, SegPolyPlan, TaskSlot,
    Unit, MAX_INPUTS, MAX_OUTPUTS,
};

/// How one input buffer finds its row for a batch point.
#[derive(Clone, Copy)]
enum RowIdx<'a> {
    Batched,
    Shared,
    I32(&'a [i32]),
    I64(&'a [i64]),
}

/// One call's raw bases and topology, built once per call on the stack.
struct Call<'a, T> {
    nin: usize,
    in_base: [SendPtr<T>; MAX_INPUTS],
    in_batch: [isize; MAX_INPUTS],
    in_step: [isize; MAX_INPUTS],
    in_idx: [RowIdx<'a>; MAX_INPUTS],
    out_base: [SendPtr<T>; MAX_OUTPUTS],
    out_batch: [isize; MAX_OUTPUTS],
}

/// The part of the schedule a call fixes: its batch, each group's run index and
/// where each group's tasks start in the one task list. Plain stack arrays, so
/// deriving it allocates nothing.
struct Schedule<'t> {
    batch: usize,
    groups: usize,
    /// Per group: the call's run index when the group is scattered.
    runs: [Option<&'t RunIndex>; MAX_OUTPUTS],
    /// Per group: index of its first task; `task_off[groups]` is the task count.
    task_off: [usize; MAX_OUTPUTS + 1],
    /// Per shared group with more than one block: its first block slot.
    shared_base: [u32; MAX_OUTPUTS],
    /// Block-partial slots every shared reduction of this call needs.
    partial_slots: usize,
}

impl Schedule<'_> {
    fn tasks(&self) -> usize {
        self.task_off[self.groups]
    }

    /// The group owning task `index`.
    fn group_of(&self, index: usize) -> usize {
        let mut group = 0;
        while group + 1 < self.groups && index >= self.task_off[group + 1] {
            group += 1;
        }
        group
    }
}

impl<T: SegPolyElem> SegPolyPlan<T> {
    /// Execute the overwriting form: every destination block is zeroed, then the
    /// contributions are added in the plan's fixed order (D2). A run with no
    /// rows writes zeros (D7).
    ///
    /// `topologies` holds one [`RunIndex`] per scatter slot, slot `n` at position
    /// `n`; a plan without scattered outputs takes an empty slice. The batch is
    /// the row count the index modes and topologies agree on, and a call may
    /// change it, every run window and every permutation without recompiling.
    ///
    /// # Errors
    ///
    /// [`SegPolyError::Strided`] carrying
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled segment and lane extents and strides,
    /// [`SegPolyError::BatchExtentMismatch`] when the batch extents of the views,
    /// gather lists and topologies disagree, [`SegPolyError::IndexOutOfRange`]
    /// when a gather index is negative or past its buffer's row count (D3),
    /// [`SegPolyError::TopologyCount`], [`SegPolyError::TopologySlotMismatch`],
    /// [`SegPolyError::TopologyRows`], [`SegPolyError::TopologyRuns`] and
    /// [`SegPolyError::TopologyPerm`] when the topologies do not fit the plan or
    /// the views, and [`SegPolyError::ScratchTooSmall`] when the scratch cannot
    /// hold the block partials plus one child's accumulators, streamed row tile
    /// and pack area.
    ///
    /// Inputs may alias one another; an output must not overlap any input or
    /// another output, which is the caller's obligation as for every plan taking
    /// `RawStridedRef` / `RawStridedMut`.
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

    /// Execute the accumulating form: every destination block keeps its value,
    /// which is the first term of the sum, and the contributions are added in
    /// the plan's fixed order (D2). A run with no rows adds nothing (D7).
    ///
    /// # Errors
    ///
    /// As [`execute_into`](Self::execute_into).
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

    // The arguments are the call's own; a struct would only move the list.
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
        let sched = self.check_call(outputs, inputs, indexes, topologies)?;
        if sched.tasks() == 0 || self.tile_elems == 0 {
            return Ok(());
        }
        // The block partials must all exist at once; the child regions can be
        // capped by what the caller supplied.
        let partials = sched.partial_slots.saturating_mul(self.acc_stride);
        let child_elems = self.child_elems(sched.batch);
        let floor = partials.saturating_add(child_elems);
        if scratch.len() < floor {
            return Err(SegPolyError::ScratchTooSmall {
                need: floor,
                got: scratch.len(),
            });
        }
        let call = self.call(outputs, inputs, indexes);
        let child_tiles = (scratch.len() - partials) / child_elems;
        let width = tree_width(&exec, KernelClass::Map, self.macs(sched.batch))
            .get()
            .min(child_tiles)
            .min(sched.tasks())
            .max(1);
        let scratch_ptr = SendPtr(scratch.as_mut_ptr());
        if width <= 1 || exec.is_serial() {
            self.run_range(&call, &sched, 0..sched.tasks(), 0, scratch_ptr, into);
        } else {
            exec.fork(width, |child, _token| {
                let range = self.task_range(&sched, child, width);
                self.run_range(&call, &sched, range, child, scratch_ptr, into);
            });
        }
        self.combine(&call, &sched, scratch);
        Ok(())
    }

    /// One entry per buffer: its base pointer and how it finds its row.
    fn call<'c>(
        &self,
        outputs: &'c mut [RawStridedMut<'_, T>],
        inputs: &'c [RawStridedRef<'_, T>],
        indexes: &'c [&[IndexMode<'_>]],
    ) -> Call<'c, T> {
        let mut call = Call {
            nin: self.num_inputs,
            in_base: [SendPtr(core::ptr::null_mut()); MAX_INPUTS],
            in_batch: [0; MAX_INPUTS],
            in_step: [0; MAX_INPUTS],
            in_idx: [RowIdx::Batched; MAX_INPUTS],
            out_base: [SendPtr(core::ptr::null_mut()); MAX_OUTPUTS],
            out_batch: [0; MAX_OUTPUTS],
        };
        for (buffer, modes) in indexes.iter().enumerate().take(self.num_inputs) {
            call.in_base[buffer] = SendPtr(inputs[buffer].ptr() as *mut T);
            call.in_batch[buffer] = self.strides[buffer][0];
            call.in_step[buffer] = self.in_lane[buffer];
            call.in_idx[buffer] = match &modes[0] {
                IndexMode::Batched => RowIdx::Batched,
                IndexMode::Shared => RowIdx::Shared,
                IndexMode::Gather(index) => RowIdx::I32(index),
                IndexMode::Gather64(index) => RowIdx::I64(index),
                IndexMode::Scatter(_) => unreachable!("role checked at compile"),
            };
        }
        for (dense, _) in indexes.iter().enumerate().skip(self.num_inputs) {
            let dense = dense - self.num_inputs;
            call.out_base[dense] = SendPtr(outputs[dense].as_mut_ptr());
            call.out_batch[dense] = self.strides[self.num_inputs + dense][0];
        }
        call
    }

    /// Validate the call's views and topologies against the compiled plan and
    /// derive its schedule. O(buffers + slots) plus the O(batch) gather range
    /// check; nothing is allocated.
    fn check_call<'t>(
        &self,
        outputs: &[RawStridedMut<'_, T>],
        inputs: &[RawStridedRef<'_, T>],
        indexes: &[&[IndexMode<'_>]],
        topologies: &[&'t RunIndex],
    ) -> Result<Schedule<'t>, SegPolyError> {
        let buffers = self.dims.len();
        if inputs.len() != self.num_inputs || outputs.len() + inputs.len() != buffers {
            return Err(SegPolyError::BufferModeCount {
                buffer: inputs.len() + outputs.len(),
                modes: buffers,
                axes: 1,
            });
        }
        // Segment and lane extents and every stride are compiled; the batch
        // extent is checked against the modes below.
        for (buffer, (dims, strides)) in inputs
            .iter()
            .map(|view| (view.dims(), view.strides()))
            .chain(outputs.iter().map(|view| (view.dims(), view.strides())))
            .enumerate()
        {
            if dims.len() != 3
                || dims[1..] != self.dims[buffer][1..]
                || strides != self.strides[buffer].as_slice()
            {
                return Err(StridedError::PlanLayoutMismatch.into());
            }
        }
        // Destination rows are owned by one task each, so an aliasing output
        // layout is a data race. The batch extent changed since compile, and
        // injectivity depends on it.
        for view in outputs {
            if !strided_basic::execution::is_injective_layout(view.dims(), view.strides()) {
                return Err(StridedError::NonInjectiveOutputLayout.into());
            }
        }
        if indexes.len() != buffers {
            return Err(SegPolyError::BufferModeCount {
                buffer: indexes.len(),
                modes: buffers,
                axes: 1,
            });
        }
        if topologies.len() != self.num_slots {
            return Err(SegPolyError::TopologyCount {
                got: topologies.len(),
                slots: self.num_slots,
            });
        }
        let view_rows = |buffer: usize| {
            if buffer < self.num_inputs {
                inputs[buffer].dims()[0]
            } else {
                outputs[buffer - self.num_inputs].dims()[0]
            }
        };
        // The batch the modes imply: `Shared` and a length of one broadcast, every
        // other extent must agree.
        let mut batch = 1usize;
        for (buffer, modes) in indexes.iter().enumerate() {
            if modes.len() != 1 {
                return Err(SegPolyError::BufferModeCount {
                    buffer,
                    modes: modes.len(),
                    axes: 1,
                });
            }
            // The row mapping decides the result, so a call must index a buffer
            // the way the plan was compiled for.
            if modes[0].kind() != self.mode_kinds[buffer] {
                return Err(SegPolyError::IndexModeNotAllowed { buffer });
            }
            let extent = match &modes[0] {
                IndexMode::Batched => view_rows(buffer),
                IndexMode::Shared => 1,
                IndexMode::Gather(index) => index.len(),
                IndexMode::Gather64(index) => index.len(),
                IndexMode::Scatter(slot) => {
                    let compiled = self.groups[self.out_group[buffer - self.num_inputs]]
                        .slot
                        .unwrap_or(u32::MAX);
                    if slot.0 != compiled {
                        return Err(SegPolyError::TopologySlotMismatch {
                            buffer,
                            got: slot.0,
                            compiled,
                        });
                    }
                    topologies[slot.0 as usize]
                        .ptr()
                        .last()
                        .copied()
                        .unwrap_or(0)
                }
            };
            if extent != 1 && extent != batch {
                if batch != 1 {
                    return Err(SegPolyError::BatchExtentMismatch {
                        buffer,
                        extent,
                        batch,
                    });
                }
                batch = extent;
            }
        }
        for (buffer, modes) in indexes.iter().enumerate() {
            match &modes[0] {
                IndexMode::Shared => {
                    if view_rows(buffer) != 1 {
                        return Err(SegPolyError::BatchExtentMismatch {
                            buffer,
                            extent: view_rows(buffer),
                            batch: 1,
                        });
                    }
                }
                IndexMode::Batched => {
                    if view_rows(buffer) != batch {
                        return Err(SegPolyError::BatchExtentMismatch {
                            buffer,
                            extent: view_rows(buffer),
                            batch,
                        });
                    }
                }
                // A gather maps one batch point to one row, so its length is the
                // batch; its indices are bounded by the view's own row count.
                IndexMode::Gather(index) => {
                    check_gather_length(buffer, index.len(), batch)?;
                    check_gather(buffer, index, view_rows(buffer))?;
                }
                IndexMode::Gather64(index) => {
                    check_gather_length(buffer, index.len(), batch)?;
                    check_gather(buffer, index, view_rows(buffer))?;
                }
                IndexMode::Scatter(slot) => {
                    let runs = topologies[slot.0 as usize];
                    let rows = runs.ptr().last().copied().unwrap_or(0);
                    if rows != batch {
                        return Err(SegPolyError::TopologyRows {
                            slot: slot.0,
                            rows,
                            batch,
                        });
                    }
                    if let Some(perm) = runs.perm() {
                        if perm.len() != rows {
                            return Err(SegPolyError::TopologyPerm {
                                slot: slot.0,
                                len: perm.len(),
                                rows,
                            });
                        }
                    }
                    // The view's rows axis *is* the run axis: the executor writes
                    // row `run` of the view.
                    let count = runs.ptr().len().saturating_sub(1);
                    if view_rows(buffer) != count {
                        return Err(SegPolyError::TopologyRuns {
                            buffer,
                            slot: slot.0,
                            extent: view_rows(buffer),
                            runs: count,
                        });
                    }
                }
            }
        }

        // The schedule: where each group's tasks start, and which block slots the
        // shared reductions use.
        let mut sched = Schedule {
            batch,
            groups: self.groups.len(),
            runs: [None; MAX_OUTPUTS],
            task_off: [0; MAX_OUTPUTS + 1],
            shared_base: [0; MAX_OUTPUTS],
            partial_slots: 0,
        };
        let mut cursor = 0usize;
        for (index, group) in self.groups.iter().enumerate() {
            let tasks = match group.slot {
                Some(slot) => {
                    let runs = topologies[slot as usize];
                    sched.runs[index] = Some(runs);
                    runs.ptr().len().saturating_sub(1)
                }
                None if group.acc.is_empty() => batch,
                None => {
                    let blocks = block_count(batch, self.block_rows);
                    if blocks > 1 {
                        sched.shared_base[index] =
                            u32::try_from(cursor).map_err(|_| StridedError::OffsetOverflow)?;
                        cursor = cursor
                            .checked_add(blocks)
                            .ok_or(StridedError::OffsetOverflow)?;
                    }
                    blocks
                }
            };
            sched.task_off[index + 1] = sched.task_off[index]
                .checked_add(tasks)
                .ok_or(StridedError::OffsetOverflow)?;
        }
        u32::try_from(cursor).map_err(|_| StridedError::OffsetOverflow)?;
        sched.partial_slots = cursor;
        Ok(sched)
    }

    /// Rows before the start of task `local` of `group`, within the group: the
    /// run offsets for a scattered group (the row prefix sum is `ptr` itself), the
    /// task index for a batched-only group, the block start for a shared one.
    fn rows_before(&self, sched: &Schedule<'_>, group: usize, local: usize) -> usize {
        match (self.groups[group].slot, self.groups[group].acc.is_empty()) {
            (Some(_), _) => sched.runs[group].map_or(0, |runs| runs.ptr()[local]),
            (None, true) => local,
            (None, false) => local.saturating_mul(self.block_rows).min(sched.batch),
        }
    }

    /// Row prefix sum over the whole task list at virtual index `index` in
    /// `0..=tasks`: every group walks the same `batch` rows, so group `g`
    /// contributes `g * batch` before its own offsets.
    fn rows_at(&self, sched: &Schedule<'_>, index: usize) -> usize {
        let group = sched.group_of(index);
        group
            .saturating_mul(sched.batch)
            .saturating_add(self.rows_before(sched, group, index - sched.task_off[group]))
    }

    /// The tasks of one child: a contiguous range, balanced by row count.
    fn task_range(&self, sched: &Schedule<'_>, child: usize, width: usize) -> Range<usize> {
        let total = sched.tasks();
        let start = self.task_boundary(sched, child, width, total);
        let end = self.task_boundary(sched, child + 1, width, total);
        start..end
    }

    fn task_boundary(
        &self,
        sched: &Schedule<'_>,
        index: usize,
        width: usize,
        total: usize,
    ) -> usize {
        if index == 0 {
            return 0;
        }
        if index >= width {
            return total;
        }
        let rows = sched.groups.saturating_mul(sched.batch);
        let target = (rows as u128 * index as u128 / width as u128) as usize;
        // The first task starting at or after the target, strictly below: a task
        // that starts exactly at the target belongs to the next child, or a
        // balanced split would hand every task to the first. A binary search over
        // the virtual prefix sums (`partition_point` on `ptr` within a group), so
        // nothing is stored.
        let (mut low, mut high) = (0usize, total + 1);
        while low < high {
            let middle = low + (high - low) / 2;
            if self.rows_at(sched, middle) < target {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low.min(total)
    }

    /// Task `index` of the call: its unit, the rows of the unit it sums, and where
    /// it accumulates.
    fn task(&self, sched: &Schedule<'_>, index: usize) -> (Unit, Range<usize>, TaskSlot) {
        let group_index = sched.group_of(index);
        let local = index - sched.task_off[group_index];
        let group = &self.groups[group_index];
        let all_direct = group.acc.iter().all(|acc| self.out_direct[acc.out]);
        let single_slot = if all_direct {
            TaskSlot::Direct
        } else {
            TaskSlot::Child
        };
        match (group.slot, group.acc.is_empty()) {
            // One run: one task. A run longer than a block sums its blocks inside
            // the task (`run_task`), so the combine order is the one a split
            // across workers used to produce.
            (Some(_), _) => {
                let ptr = sched.runs[group_index].map_or(&[][..], |runs| runs.ptr());
                let rows = ptr[local]..ptr[local + 1];
                let count = rows.len();
                let blocks = block_count(count, self.block_rows);
                let slot = if blocks == 1 {
                    single_slot
                } else {
                    TaskSlot::Child
                };
                let unit = Unit {
                    group: group_index,
                    dest_row: local,
                    rows,
                    blocks,
                    slot_base: 0,
                };
                (unit, 0..count, slot)
            }
            // Batched outputs only: one row per task.
            (None, true) => {
                let unit = Unit {
                    group: group_index,
                    dest_row: local,
                    rows: local..local + 1,
                    blocks: 1,
                    slot_base: 0,
                };
                (unit, 0..1, single_slot)
            }
            // A shared reduction: one task per block, partials combined later.
            (None, false) => {
                let blocks = block_count(sched.batch, self.block_rows);
                let slot_base = sched.shared_base[group_index];
                let unit = Unit {
                    group: group_index,
                    dest_row: 0,
                    rows: 0..sched.batch,
                    blocks,
                    slot_base,
                };
                if blocks == 1 {
                    return (unit, 0..sched.batch, single_slot);
                }
                let start = local * self.block_rows;
                let end = (start + self.block_rows).min(sched.batch);
                // `local < blocks <= u32` was checked with the schedule.
                (unit, start..end, TaskSlot::Block(slot_base + local as u32))
            }
        }
    }

    fn run_range(
        &self,
        call: &Call<'_, T>,
        sched: &Schedule<'_>,
        tasks: Range<usize>,
        child: usize,
        scratch: SendPtr<T>,
        into: bool,
    ) {
        for index in tasks {
            // SAFETY: the child owns its own tile, and the task carries its slot.
            unsafe { self.run_task(call, sched, index, child, scratch, into) };
        }
    }

    /// Sum one task's rows into its group's accumulators.
    ///
    /// # Safety
    ///
    /// `check_call` matched every view and topology to the plan and derived
    /// `sched`; the scratch holds `partial_slots * acc_stride` block partials
    /// followed by at least one child region of `child_elems(batch)` elements --
    /// the floor `execute` checks and returns [`SegPolyError::ScratchTooSmall`]
    /// below -- and `child` is below the number of children; every destination row
    /// this task writes belongs to this task alone.
    unsafe fn run_task(
        &self,
        call: &Call<'_, T>,
        sched: &Schedule<'_>,
        index: usize,
        child: usize,
        scratch: SendPtr<T>,
        into: bool,
    ) {
        let (unit, rows, slot) = self.task(sched, index);
        let group = &self.groups[unit.group];
        let part_elems = self.part_elems(sched.batch);
        let child_base = unsafe {
            scratch
                .as_ptr()
                .add(sched.partial_slots * self.acc_stride + child * self.child_elems(sched.batch))
        };
        let part_base = unsafe { child_base.add(self.acc_stride) };
        let row_base = unsafe { part_base.add(part_elems) };
        let pack_base = unsafe { row_base.add(self.row_elems) };
        // Seed the accumulating outputs once per task: `into` starts every block
        // at zero, `acc` continues from the destination. Only block zero of a
        // multi-block unit continues from the destination value; the other
        // partials are contributions and start at zero.
        for acc_out in &group.acc {
            let Some((ptr, len)) =
                (unsafe { self.acc_slot(call, &unit, slot, acc_out, child_base, scratch) })
            else {
                continue;
            };
            // SAFETY: the slot holds `len` elements and belongs to this task.
            let acc = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
            unsafe {
                self.seed_block(
                    call,
                    acc,
                    acc_out.out,
                    unit.dest_row,
                    slot,
                    unit.slot_base,
                    into,
                )
            };
        }

        // A scattered run longer than a block: the same fixed blocks and the same
        // left-to-right combine the block partials of a split run had. Block zero
        // accumulates into the seeded tile; each later block accumulates into a
        // zeroed partial tile that is added afterwards.
        if group.slot.is_some() && unit.blocks > 1 {
            for block in 0..unit.blocks {
                let start = block * self.block_rows;
                let end = (start + self.block_rows).min(rows.end);
                if block == 0 {
                    unsafe {
                        self.sum_rows(
                            call,
                            sched,
                            &unit,
                            start..end,
                            slot,
                            child_base,
                            scratch,
                            row_base,
                            pack_base,
                            into,
                        )
                    };
                    continue;
                }
                for acc_out in &group.acc {
                    let Some((ptr, len)) = (unsafe {
                        self.acc_slot(call, &unit, TaskSlot::Child, acc_out, part_base, scratch)
                    }) else {
                        continue;
                    };
                    // SAFETY: the partial tile holds `len` elements for this output.
                    unsafe { core::slice::from_raw_parts_mut(ptr, len) }.fill(T::zero());
                }
                unsafe {
                    self.sum_rows(
                        call,
                        sched,
                        &unit,
                        start..end,
                        TaskSlot::Child,
                        part_base,
                        scratch,
                        row_base,
                        pack_base,
                        into,
                    )
                };
                for acc_out in &group.acc {
                    let (Some((acc_ptr, len)), Some((part_ptr, _))) = (
                        unsafe { self.acc_slot(call, &unit, slot, acc_out, child_base, scratch) },
                        unsafe {
                            self.acc_slot(call, &unit, TaskSlot::Child, acc_out, part_base, scratch)
                        },
                    ) else {
                        continue;
                    };
                    // SAFETY: two disjoint tiles of this child, `len` elements each.
                    let acc = unsafe { core::slice::from_raw_parts_mut(acc_ptr, len) };
                    let part = unsafe { core::slice::from_raw_parts(part_ptr, len) };
                    for (dst, &value) in acc.iter_mut().zip(part.iter()) {
                        *dst = *dst + value;
                    }
                }
            }
        } else {
            unsafe {
                self.sum_rows(
                    call, sched, &unit, rows, slot, child_base, scratch, row_base, pack_base, into,
                )
            };
        }

        if slot == TaskSlot::Child {
            for acc_out in &group.acc {
                let Some((ptr, len)) =
                    (unsafe { self.acc_slot(call, &unit, slot, acc_out, child_base, scratch) })
                else {
                    continue;
                };
                let dense = acc_out.out;
                let buffer = self.num_inputs + dense;
                let dest_base = unsafe {
                    call.out_base[dense]
                        .as_ptr()
                        .offset(unit.dest_row as isize * call.out_batch[dense])
                };
                // SAFETY: the destination block belongs to this task's unit.
                unsafe {
                    write_block(
                        dest_base,
                        self.strides[buffer][1],
                        self.strides[buffer][2],
                        self.dims[buffer][1],
                        self.u,
                        self.block_layout(dense),
                        core::slice::from_raw_parts(ptr, len),
                    )
                };
            }
        }
    }

    /// Add `rows` of the unit's row space into the accumulators at `base` (the
    /// slot `slot` names), and stream the group's batched outputs.
    ///
    /// # Safety
    ///
    /// As [`run_task`](Self::run_task); `base` is a tile of this child (or the
    /// call's block-partial region when `slot` is a block slot).
    // The parameters are the task's own live values; a struct would only move the
    // same list one line up the call.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sum_rows(
        &self,
        call: &Call<'_, T>,
        sched: &Schedule<'_>,
        unit: &Unit,
        rows: Range<usize>,
        slot: TaskSlot,
        base: *mut T,
        scratch: SendPtr<T>,
        row_base: *mut T,
        pack_base: *mut T,
        into: bool,
    ) {
        let group = &self.groups[unit.group];
        // The group's run permutation for this call: a scattered group's traversal
        // order. `RunIndex` guarantees it is a permutation of `0..rows`, and
        // `check_call` matched its length to the batch.
        let perm = sched.runs[unit.group].and_then(|runs| runs.perm());
        let mut input_rows = [0isize; MAX_INPUTS];
        for row in rows {
            let space = unit.rows.start + row;
            // SAFETY: `check_call` matched the run topology, so `space` is a row
            // of the group's run permutation when there is one.
            let point = match perm {
                Some(perm) => unsafe { *perm.get_unchecked(space) },
                None => space,
            };
            for (slot_row, (mode, stride)) in input_rows
                .iter_mut()
                .zip(call.in_idx.iter().zip(call.in_batch.iter()))
                .take(call.nin)
            {
                let row = match *mode {
                    RowIdx::Batched => point as isize,
                    RowIdx::Shared => 0,
                    // SAFETY: index ranges are validated before the fork, so
                    // every read below the index length is in bounds.
                    RowIdx::I32(index) => (unsafe { *index.get_unchecked(point) }) as isize,
                    RowIdx::I64(index) => (unsafe { *index.get_unchecked(point) }) as isize,
                };
                *slot_row = row * *stride;
            }
            for acc_out in &group.acc {
                let Some((ptr, len)) =
                    (unsafe { self.acc_slot(call, unit, slot, acc_out, base, scratch) })
                else {
                    continue;
                };
                // SAFETY: the slot belongs to this task; `input_rows` was resolved
                // for this batch point above.
                let acc = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
                unsafe { self.accumulate_output(call, acc_out.out, acc, &input_rows, pack_base) };
            }
            for &dense in &group.stream {
                let buffer = self.num_inputs + dense;
                let len = self.dims[buffer][1].saturating_mul(self.u);
                // An empty output has nothing to write, and its base pointer is a
                // dangling empty view's, so it must not be offset at all.
                if len == 0 {
                    continue;
                }
                let dest_base = unsafe {
                    call.out_base[dense]
                        .as_ptr()
                        .offset(point as isize * call.out_batch[dense])
                };
                // A contiguous row is its own accumulator; otherwise the child's
                // row tile carries it for this batch point and is written back.
                let direct = self.out_direct[dense];
                let acc_ptr = if direct { dest_base } else { row_base };
                // SAFETY: a direct row is `len` elements of the destination; the
                // row tile holds `row_elems >= len` and belongs to this child.
                let acc = unsafe { core::slice::from_raw_parts_mut(acc_ptr, len) };
                let stream_slot = if direct {
                    TaskSlot::Direct
                } else {
                    TaskSlot::Child
                };
                unsafe { self.seed_block(call, acc, dense, point, stream_slot, 0, into) };
                unsafe { self.accumulate_output(call, dense, acc, &input_rows, pack_base) };
                if !direct {
                    // SAFETY: the destination row is disjoint from every other
                    // task's; the accumulator was written above.
                    unsafe {
                        write_block(
                            dest_base,
                            self.strides[buffer][1],
                            self.strides[buffer][2],
                            self.dims[buffer][1],
                            self.u,
                            self.block_layout(dense),
                            acc,
                        )
                    };
                }
            }
        }
    }

    /// The accumulator of one accumulating output in a task: its own destination
    /// block for a direct slot, or `len` elements of the task's slot region.
    ///
    /// Returns `None` for an empty output: its view's pointer is a dangling empty
    /// view's and must not be offset.
    ///
    /// # Safety
    ///
    /// `slot` and `unit` come from the task; the slot region exists in `scratch`
    /// or `child_base`, and `child_base` is this child's region.
    unsafe fn acc_slot(
        &self,
        call: &Call<'_, T>,
        unit: &Unit,
        slot: TaskSlot,
        acc_out: &AccOut,
        child_base: *mut T,
        scratch: SendPtr<T>,
    ) -> Option<(*mut T, usize)> {
        let dense = acc_out.out;
        let len = self.dims[self.num_inputs + dense][1].saturating_mul(self.u);
        if len == 0 {
            return None;
        }
        let ptr = match slot {
            TaskSlot::Direct => unsafe {
                call.out_base[dense]
                    .as_ptr()
                    .offset(unit.dest_row as isize * call.out_batch[dense])
            },
            TaskSlot::Block(slot) => unsafe {
                scratch
                    .as_ptr()
                    .add(slot as usize * self.acc_stride + acc_out.offset)
            },
            TaskSlot::Child => unsafe { child_base.add(acc_out.offset) },
        };
        Some((ptr, len))
    }

    /// Seed one accumulator: zero it for `into`, continue from the destination
    /// for `acc`. A direct accumulator *is* the destination block, so it is never
    /// copied; only block zero of a multi-block unit continues from it.
    ///
    /// # Safety
    ///
    /// The destination row belongs to this task's unit; `acc` holds the output's
    /// `segments × u` elements.
    // The parameters are the task's own live values; a struct would only move the
    // same list one line up the call.
    #[allow(clippy::too_many_arguments)]
    unsafe fn seed_block(
        &self,
        call: &Call<'_, T>,
        acc: &mut [T],
        dense: usize,
        dest_row: usize,
        slot: TaskSlot,
        unit_slot_base: u32,
        into: bool,
    ) {
        if into {
            acc.fill(T::zero());
            return;
        }
        match slot {
            // A `Direct` accumulator *is* the destination block, so seeding it
            // with its own value would alias the copy.
            TaskSlot::Direct => {}
            // Only block zero of a unit continues from the destination value; the
            // other partials are contributions and start at zero.
            TaskSlot::Block(slot) if slot != unit_slot_base => acc.fill(T::zero()),
            TaskSlot::Block(_) | TaskSlot::Child => {
                let buffer = self.num_inputs + dense;
                let dest_base = unsafe {
                    call.out_base[dense]
                        .as_ptr()
                        .offset(dest_row as isize * call.out_batch[dense])
                };
                // SAFETY: the destination block belongs to this task's unit.
                unsafe {
                    read_block(
                        dest_base,
                        self.strides[buffer][1],
                        self.strides[buffer][2],
                        self.dims[buffer][1],
                        self.u,
                        self.block_layout(dense),
                        acc,
                    )
                };
            }
        }
    }

    /// Run the operations of one output for one batch point into `acc`.
    ///
    /// # Safety
    ///
    /// `rows` holds this batch point's base offset for every input, `acc` holds
    /// the output's `segments × u` elements, and `pack_base` is the child's pack
    /// region, large enough for the widest operation.
    unsafe fn accumulate_output(
        &self,
        call: &Call<'_, T>,
        dense: usize,
        acc: &mut [T],
        rows: &[isize; MAX_INPUTS],
        pack_base: *mut T,
    ) {
        // One resolution for the whole output row; the path loop runs inside the
        // dispatch below, one dispatch per operation row.
        let arch = pulp::Arch::new();
        let u = self.u;
        for &op_index in self.out_ops[dense].iter() {
            let op = &self.ops[op_index];
            // A pathless operation contributes nothing. Skipping it here also
            // keeps its inputs' bases unresolved: an empty input's pointer is
            // dangling, and offsetting it by a row base is undefined even when
            // no path would read it.
            if op.num_paths() == 0 {
                continue;
            }
            let arity = op.inputs.len() + 1;
            // Up to `MAX_LANE_INPUTS` inputs: the lanes of one path go through
            // the dispatched kernel as whole vectors. Operand bases are resolved
            // once per batch point -- a lane-contiguous buffer is read where it
            // lives, the segments the paths name in a lane-strided one are copied
            // into this child's pack tile (and the plan's offsets for it are already
            // in tile space), and a unit-lane one is read as the splat it is.
            if op.lanes {
                let paths = op.base..op.base + op.num_paths();
                let offsets = op.offsets_base..op.offsets_base + op.num_paths() * arity;
                let mut tile = pack_base;
                macro_rules! lanes {
                    ($n:literal) => {{
                        let bases: [*const T; $n] = core::array::from_fn(|t| {
                            let input = op.inputs[t] as usize;
                            let step = self.in_lane[input];
                            // SAFETY: `rows` holds this row's base for that
                            // buffer, and a packed tile is inside this child's
                            // own pack region.
                            let base =
                                unsafe { call.in_base[input].as_const().offset(rows[input]) };
                            if step == 0 || step == 1 {
                                return base;
                            }
                            let (packed, seg) = (tile, self.strides[input][1]);
                            if op.full_mask & (1 << t) != 0 {
                                let segments = self.dims[input][1];
                                unsafe { pack_all(base, seg, step, segments, u, packed) };
                                tile = unsafe { tile.add(segments * u) };
                                return packed;
                            }
                            let runs = &op.tiles
                                [op.tile_offsets[t] as usize..op.tile_offsets[t + 1] as usize];
                            tile = unsafe { pack_into(base, seg, step, runs, u, packed) };
                            packed
                        });
                        // SAFETY: every base reaches the segments this op's paths
                        // name, the accumulator holds `segments * u`, and the named
                        // segments of a lane-strided operand were packed above into
                        // the slots its offsets point at.
                        unsafe {
                            op_row_lanes::<T, $n>(
                                arch,
                                acc,
                                u,
                                &op.seg_starts,
                                &op.seg_ends,
                                &self.path_coeffs[paths],
                                &self.path_offsets[offsets],
                                &bases,
                                op.splat_mask,
                            )
                        }
                    }};
                }
                match op.inputs.len() {
                    1 => lanes!(1),
                    2 => lanes!(2),
                    3 => lanes!(3),
                    4 => lanes!(4),
                    inputs => unreachable!("a lane operation with {inputs} inputs"),
                }
                continue;
            }
            let mut steps = [0isize; MAX_INPUTS];
            for (slot, &input) in steps.iter_mut().zip(op.inputs.iter()) {
                *slot = self.in_lane[input as usize];
            }
            for segment in 0..op.seg_starts.len() {
                let lane_base = segment * u;
                for local in op.seg_starts[segment]..op.seg_ends[segment] {
                    let path = op.base + local as usize;
                    let coefficient = self.path_coeffs[path];
                    let offsets_base = op.offsets_base + local as usize * arity;
                    let offsets = &self.path_offsets[offsets_base..offsets_base + arity];
                    let mut pointers = [core::ptr::null::<T>(); MAX_INPUTS];
                    for (slot, (&input, &offset)) in pointers
                        .iter_mut()
                        .zip(op.inputs.iter().zip(offsets.iter()))
                    {
                        let input = input as usize;
                        // SAFETY: `rows` holds this row's base for that buffer,
                        // and the path's segment offset was validated at
                        // compile against the buffer's segment count.
                        *slot =
                            unsafe { call.in_base[input].as_const().offset(rows[input] + offset) };
                    }
                    // SAFETY: every pointer reaches this buffer's `u` lanes of
                    // the current row (or one lane, stepped by zero), the
                    // accumulator holds `segments * u` elements, and
                    // `lane_base + u <= segments * u`.
                    unsafe {
                        accumulate(
                            acc,
                            lane_base,
                            u,
                            coefficient,
                            &pointers,
                            op.inputs.len(),
                            &steps,
                        )
                    };
                }
            }
        }
    }

    /// How one output's destination block is laid out.
    fn block_layout(&self, dense: usize) -> BlockLayout {
        if self.reduce_lane[dense] {
            BlockLayout::ReduceLane
        } else if self.out_direct[dense] {
            BlockLayout::Direct
        } else {
            BlockLayout::Strided
        }
    }

    /// Combine the block partials of every shared reduction over more than one
    /// block, left to right, and write each accumulating output out.
    ///
    /// Sequential on the calling thread: it runs after the fork joins, and the
    /// work is one add per partial element, which no pool primitive indexes. A
    /// scattered run sums its own blocks inside its task and needs no combine.
    fn combine(&self, call: &Call<'_, T>, sched: &Schedule<'_>, scratch: &mut [T]) {
        for (group_index, group) in self.groups.iter().enumerate() {
            if group.slot.is_some() || group.acc.is_empty() {
                continue;
            }
            let blocks = block_count(sched.batch, self.block_rows);
            if blocks <= 1 {
                continue;
            }
            for acc_out in &group.acc {
                let dense = acc_out.out;
                let buffer = self.num_inputs + dense;
                let segments = self.dims[buffer][1];
                let len = segments * self.u;
                if len == 0 {
                    continue;
                }
                let slot_base = sched.shared_base[group_index] as usize * self.acc_stride;
                let (head, tail) = scratch.split_at_mut(slot_base + self.acc_stride);
                let acc = &mut head[slot_base + acc_out.offset..slot_base + acc_out.offset + len];
                for block in 1..blocks {
                    let other = (block - 1) * self.acc_stride + acc_out.offset;
                    for (slot, &value) in acc.iter_mut().zip(tail[other..other + len].iter()) {
                        *slot = *slot + value;
                    }
                }
                let dest_base = call.out_base[dense].as_ptr();
                // SAFETY: the destination block (row 0 of a shared output) belongs
                // to this reduction alone.
                unsafe {
                    write_block(
                        dest_base,
                        self.strides[buffer][1],
                        self.strides[buffer][2],
                        segments,
                        self.u,
                        self.block_layout(dense),
                        acc,
                    )
                };
            }
        }
    }
}

/// `acc[lane_base + l] += coefficient * Π_t pointers[t][l * steps[t]]`.
///
/// # Safety
///
/// `lane_base + u <= acc.len()`, and every pointer must reach `u` lanes of `T`
/// at stride `steps[t]` (a step of zero reads one lane `u` times, which is the
/// scalar broadcast).
#[inline]
unsafe fn accumulate<T: SegPolyElem>(
    acc: &mut [T],
    lane_base: usize,
    u: usize,
    coefficient: T,
    pointers: &[*const T; MAX_INPUTS],
    nin: usize,
    steps: &[isize; MAX_INPUTS],
) {
    /// Lanes materialised into a stack tile, so the read phase and the add phase
    /// are separate loops over `u`: the read phase writes only the local tile and
    /// the add phase reads only it, which is what lets the compiler vectorise
    /// both. Past this width the lane loop accumulates directly.
    ///
    /// `shortcut: this path runs only for an operation with more than
    /// `MAX_LANE_INPUTS` inputs, with none at all, or whose packing the plan expects
    /// to cost more than the lane kernel saves, so it still indexes lanes by a
    /// runtime step and vectorises poorly. Raise the limit, the arity match and the
    /// kernel's mask table together when a deeper arity is the measured bottleneck`
    /// (strided-rs#479; four inputs: strided-rs#666).
    const LANE_TILE: usize = 64;

    // Sliced to the operation's arity, so the inner loop is a zip over two slices
    // instead of two indexed reads against a fixed capacity (which costs a bounds
    // check per operand per lane).
    let pointers = &pointers[..nin];
    let steps = &steps[..nin];

    if u <= LANE_TILE {
        // Uninitialised, because the read loop writes every slot the add loop
        // reads: zero-filling the whole tile costs more than the arithmetic of a
        // narrow lane axis (measured on `chain-8k`/`small-128`, see the bench).
        let mut lanes = [core::mem::MaybeUninit::<T>::uninit(); LANE_TILE];
        let tile = lanes.as_mut_ptr().cast::<T>();
        for lane in 0..u {
            let mut product = coefficient;
            for (&pointer, &step) in pointers.iter().zip(steps.iter()) {
                // SAFETY: the caller's pointer contract.
                product = product * unsafe { *pointer.offset(lane as isize * step) };
            }
            // SAFETY: `lane < u <= LANE_TILE`.
            unsafe { tile.add(lane).write(product) };
        }
        for lane in 0..u {
            // SAFETY: written by the loop above.
            let value = unsafe { tile.add(lane).read() };
            let slot = lane_base + lane;
            acc[slot] = acc[slot] + value;
        }
        return;
    }
    for lane in 0..u {
        let mut product = coefficient;
        for (&pointer, &step) in pointers.iter().zip(steps.iter()) {
            // SAFETY: the caller's pointer contract.
            product = product * unsafe { *pointer.offset(lane as isize * step) };
        }
        let slot = lane_base + lane;
        acc[slot] = acc[slot] + product;
    }
}

/// One operation's paths for one batch point, through the dispatched lane kernel.
///
/// The same sum as calling [`accumulate`] once per path in plan order: for each
/// output segment, for each of its paths, `acc[lane] = acc[lane] + ((c · x_0) ·
/// x_1) · …` with the product associated left to right from the coefficient.
/// Only the bookkeeping moves: the row bases come in resolved, the arity is a
/// constant, a lane-strided operand was packed into contiguous lanes, and each
/// path's operand is either a slice of `u` lanes or one splatted scalar. The
/// whole row goes through one dispatch, not one per path.
///
/// # Safety
///
/// `acc` holds `seg_starts.len() * u` elements; for every path `p` of `coeffs`
/// and every operand `t < N`, `bases[t].offset(offsets[p * (N + 1) + t])` reaches
/// either `u` contiguous, initialised elements (bit `t` of `!splat_mask`) or one
/// initialised element (bit `t` of `splat_mask`).
// The parameters are the loop's own live values; a struct would only move the
// same list one line up the call.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn op_row_lanes<T: SegPolyElem, const N: usize>(
    arch: pulp::Arch,
    acc: &mut [T],
    u: usize,
    seg_starts: &[u32],
    seg_ends: &[u32],
    coeffs: &[T],
    offsets: &[isize],
    bases: &[*const T; N],
    splat_mask: u32,
) {
    let mut row_bases = [core::ptr::null::<T>(); MAX_INPUTS];
    row_bases[..N].copy_from_slice(bases);
    let row = crate::simd::OpRow {
        acc,
        u,
        seg_starts,
        seg_ends,
        coeffs,
        offsets,
        bases: row_bases,
        arity: N,
        splat_mask,
    };
    // SAFETY: the caller's contract, handed through unchanged.
    unsafe { T::op_row_lanes(arch, row) };
}

/// Most lanes [`pack_runs`] copies by stepping the pointers; above, it indexes.
const STEPPED_COPY_LANES: usize = 64;

/// Copy one input's whole `[segments, u]` block into a contiguous tile, in buffer
/// order, so its lanes can be read as whole vectors. This is the copy for an operand
/// whose paths name every segment (strided-rs#672): its named tile is the whole block,
/// so it takes the same loop as before the named-segment tiles.
///
/// # Safety
///
/// `src.offset(segment * seg).offset(lane * lane_step)` must reach an initialised
/// element for every `segment < segments` and `lane < u`, and `tile` must hold
/// `segments * u` elements.
#[inline]
unsafe fn pack_all<T: Copy>(
    src: *const T,
    seg: isize,
    lane: isize,
    segments: usize,
    u: usize,
    tile: *mut T,
) {
    for segment in 0..segments {
        // SAFETY: the caller's contract.
        let from = unsafe { src.offset(segment as isize * seg) };
        let to = unsafe { tile.add(segment * u) };
        for index in 0..u {
            // SAFETY: the caller's contract.
            unsafe { *to.add(index) = *from.offset(index as isize * lane) };
        }
    }
}

/// Copy the named segments of one input row into a contiguous tile, one slot of `u`
/// lanes each, so its lanes can be read as whole vectors. `runs` holds the segments as
/// ranges of consecutive ids. Returns the end of the tile.
///
/// One run of consecutive segments of many lanes is copied here, in the caller: the
/// call to [`pack_runs`] would be 3 to 5 % of a row with one path, and 4 % of a row
/// that copies four segments of 128 lanes (`gate-4x4x128`). Several runs, or lanes up
/// to [`STEPPED_COPY_LANES`], stay in [`pack_runs`].
///
/// # Safety
///
/// `src.offset(segment * seg).offset(lane * lane_step)` must reach an initialised
/// element for every `segment` in `runs` and `lane < u`, and `tile` must hold `u`
/// elements per segment and not overlap them.
#[inline]
unsafe fn pack_into<T: Copy>(
    src: *const T,
    seg: isize,
    lane: isize,
    runs: &[Range<u64>],
    u: usize,
    tile: *mut T,
) -> *mut T {
    match runs {
        [run] if u > STEPPED_COPY_LANES => {
            let mut to = tile;
            for segment in run.clone() {
                // SAFETY: the caller's contract; every segment is below the
                // validated dimension, so it fits in `isize`.
                let from = unsafe { src.offset(segment as isize * seg) };
                for index in 0..u {
                    // SAFETY: the caller's contract.
                    unsafe { *to.add(index) = *from.offset(index as isize * lane) };
                }
                to = to.wrapping_add(u);
            }
            to
        }
        // SAFETY: the caller's contract.
        _ => unsafe { pack_runs(src, seg, lane, runs, u, tile) },
    }
}

/// The general copy of [`pack_into`].
///
/// # Safety
///
/// As [`pack_into`].
// Out of line: the caller expands this once per operand of every arity, and there the
// per-segment state of the loop was reloaded from the stack (5 to 10 % of an `f32` row
// whose segments are all named).
#[inline(never)]
unsafe fn pack_runs<T: Copy>(
    src: *const T,
    seg: isize,
    lane: isize,
    runs: &[Range<u64>],
    u: usize,
    tile: *mut T,
) -> *mut T {
    let mut to = tile;
    for run in runs {
        // SAFETY: the caller's contract.
        let mut from = unsafe { src.offset(run.start as isize * seg) };
        // The compiler vectorises the indexed loop behind an overlap check per
        // segment, which only long lanes repay. Stepping the pointers stays scalar
        // and has next to no cost per segment.
        if u <= STEPPED_COPY_LANES {
            for _ in run.clone() {
                let mut source = from;
                for index in 0..u {
                    // SAFETY: the caller's contract.
                    unsafe { *to.add(index) = *source };
                    source = source.wrapping_offset(lane);
                }
                from = from.wrapping_offset(seg);
                to = to.wrapping_add(u);
            }
        } else {
            for _ in run.clone() {
                for index in 0..u {
                    // SAFETY: the caller's contract.
                    unsafe { *to.add(index) = *from.offset(index as isize * lane) };
                }
                from = from.wrapping_offset(seg);
                to = to.wrapping_add(u);
            }
        }
    }
    to
}

/// How a destination block is laid out, which decides how an accumulator tile is
/// seeded from it and written back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockLayout {
    /// One contiguous run of `segments * u` elements, the accumulator itself.
    Direct,
    /// `segments` runs of `u` elements at the compiled strides.
    Strided,
    /// `segments` scalars: the accumulator holds `u` lanes per segment and the
    /// destination sums them.
    ReduceLane,
}

/// Copy a destination block into a packed accumulator.
///
/// # Safety
///
/// `dest` must reach the whole `segments x u` block (or, for
/// [`BlockLayout::ReduceLane`], `segments` scalars at stride `seg`), and `out`
/// must hold `segments * u` elements.
unsafe fn read_block<T: SegPolyElem>(
    dest: *const T,
    seg: isize,
    lane: isize,
    segments: usize,
    u: usize,
    layout: BlockLayout,
    out: &mut [T],
) {
    let len = segments * u;
    match layout {
        BlockLayout::Direct => {
            // SAFETY: a contiguous block is one run of `len` slots.
            let block = unsafe { core::slice::from_raw_parts(dest, len) };
            out[..len].copy_from_slice(block);
        }
        BlockLayout::Strided => {
            for segment in 0..segments {
                for lane_index in 0..u {
                    // SAFETY: the block's own layout, per the caller's contract.
                    out[segment * u + lane_index] = unsafe {
                        *dest.offset(segment as isize * seg + lane_index as isize * lane)
                    };
                }
            }
        }
        BlockLayout::ReduceLane => {
            // The destination value is the accumulator's first term, so it seeds
            // lane 0 -- the first lane the reduction reads -- and the remaining
            // lanes start from zero rather than repeating it once per lane.
            out[..len].fill(T::zero());
            for segment in 0..segments {
                // SAFETY: the block's own layout, per the caller's contract.
                out[segment * u] = unsafe { *dest.offset(segment as isize * seg) };
            }
        }
    }
}

/// Write a packed accumulator out to a destination block.
///
/// # Safety
///
/// As [`read_block`], in the other direction.
unsafe fn write_block<T: SegPolyElem>(
    dest: *mut T,
    seg: isize,
    lane: isize,
    segments: usize,
    u: usize,
    layout: BlockLayout,
    values: &[T],
) {
    let len = segments * u;
    match layout {
        BlockLayout::Direct => {
            // SAFETY: a contiguous block is one run of `len` slots.
            let block = unsafe { core::slice::from_raw_parts_mut(dest, len) };
            block.copy_from_slice(&values[..len]);
        }
        BlockLayout::Strided => {
            for segment in 0..segments {
                for lane_index in 0..u {
                    // SAFETY: the block's own layout, per the caller's contract.
                    unsafe {
                        *dest.offset(segment as isize * seg + lane_index as isize * lane) =
                            values[segment * u + lane_index];
                    }
                }
            }
        }
        BlockLayout::ReduceLane => {
            // The lane reduction: one sum per destination segment, in increasing
            // lane order, so the bits do not depend on the `Exec` budget.
            for segment in 0..segments {
                let row = &values[segment * u..segment * u + u];
                let mut sum = row[0];
                for &value in &row[1..] {
                    sum = sum + value;
                }
                // SAFETY: the block's own layout, per the caller's contract.
                unsafe { *dest.offset(segment as isize * seg) = sum };
            }
        }
    }
}
