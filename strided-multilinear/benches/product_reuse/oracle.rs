//! Independent scalar oracle (exact `T` ordered semantics and independent `f64`
//! reference sum) and A2 numerical error statistics.

use strided_basic::{RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{IndexMode, Layout, SegPolyElem, Spec, BLOCK_ROWS};

use super::key::DType;

/// Element trait for the private experiments (`f32` and `f64`).
pub trait ScalarElem: SegPolyElem + PartialEq + 'static {
    const DTYPE: DType;
    const NAME: &'static str;

    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn to_bits_u64(self) -> u64;
    fn coeff_bits(value: f64) -> u64 {
        Self::from_coefficient(value).to_bits_u64()
    }
    fn is_finite_elem(self) -> bool;
}

impl ScalarElem for f32 {
    const DTYPE: DType = DType::F32;
    const NAME: &'static str = "f32";

    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn to_bits_u64(self) -> u64 {
        u64::from(self.to_bits())
    }

    #[inline]
    fn is_finite_elem(self) -> bool {
        self.is_finite()
    }
}

impl ScalarElem for f64 {
    const DTYPE: DType = DType::F64;
    const NAME: &'static str = "f64";

    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn to_bits_u64(self) -> u64 {
        self.to_bits()
    }

    #[inline]
    fn is_finite_elem(self) -> bool {
        self.is_finite()
    }
}

/// Numerical error summary against an independent `f64` reference sum.
#[derive(Clone, Copy, Debug)]
pub struct ErrorReport {
    pub max_abs: f64,
    pub max_rel: f64,
    pub rel_l2: f64,
    pub abs_term_sum: f64,
    pub worst_index: usize,
    pub all_finite: bool,
    pub gate_passed: bool,
}

/// Compare `candidate` (in `T`) against an independent `f64` reference slice
/// using the A2 finite kernel fixture limits from
/// `tensor4all/strided-rs-benchmark-suite#90`:
/// - `f64`: `|c - r| <= 1e-11 + 1e-10 * |r|`
/// - `f32`: `|c - r| <= 1e-5  + 1e-4  * |r|`
pub fn check_against_f64_ref<T: ScalarElem>(
    candidate: &[T],
    reference: &[f64],
    abs_term_sum: f64,
) -> ErrorReport {
    assert_eq!(candidate.len(), reference.len());
    let (atol, rtol) = match T::DTYPE {
        DType::F64 => (1e-11, 1e-10),
        DType::F32 => (1e-5, 1e-4),
    };
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut worst_index = 0usize;
    let mut all_finite = true;
    let mut gate_passed = true;

    for (idx, (&c, &r)) in candidate.iter().zip(reference.iter()).enumerate() {
        let cf = c.to_f64();
        if !cf.is_finite() || !r.is_finite() {
            all_finite = false;
            gate_passed = false;
            continue;
        }
        let err = (cf - r).abs();
        let limit = atol + rtol * r.abs();
        if err > limit {
            gate_passed = false;
        }
        let rel = err / r.abs().max(1.0);
        if err > max_abs {
            max_abs = err;
            worst_index = idx;
        }
        if rel > max_rel {
            max_rel = rel;
        }
        diff_sq += err * err;
        ref_sq += r * r;
    }
    let rel_l2 = if ref_sq > 0.0 {
        (diff_sq / ref_sq).sqrt()
    } else {
        diff_sq.sqrt()
    };
    ErrorReport {
        max_abs,
        max_rel,
        rel_l2,
        abs_term_sum,
        worst_index,
        all_finite,
        gate_passed,
    }
}

/// Assert bitwise equality of two `T` slices (every element has identical IEEE-754
/// bits, including NaN payload/sign check or exact bit match).
pub fn assert_bitwise_eq<T: ScalarElem>(label: &str, actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let ab = a.to_bits_u64();
        let eb = e.to_bits_u64();
        // Both NaN: architectures/operations may canonicalise quiet-NaN payload
        // identically on one host, so check exact bits first, and only report clearly.
        assert_eq!(
            ab, eb,
            "{label}[{idx}]: bits {ab:#018x} ({a:?}) != {eb:#018x} ({e:?})"
        );
    }
}

fn input_row(mode: &IndexMode<'_>, point: usize) -> usize {
    match mode {
        IndexMode::Batched => point,
        IndexMode::Shared => 0,
        IndexMode::Gather(idx) => idx[point] as usize,
        IndexMode::Gather64(idx) => idx[point] as usize,
        IndexMode::Scatter(_) => panic!("input cannot have Scatter mode"),
    }
}

/// Pure-scalar reference implementing `SegPolyPlan`'s exact documented contract
/// in type `T`:
/// - `sort_paths(-1)` stable sort per operation,
/// - operations in descriptor order,
/// - runs in `RunIndex` permutation order,
/// - fixed `BLOCK_ROWS` (256) blocks combined left-to-right (block 0 seeded,
///   later blocks zero-seeded),
/// - left-to-right product `((c * a_0) * a_1) * ...` without FMA,
/// - lane reduction in increasing lane order when an output has `lanes == 1` and `u > 1`.
pub fn eval_exact_oracle<T: ScalarElem>(
    spec: &Spec<'_>,
    input_layouts: &[Layout<'_>],
    output_layouts: &[Layout<'_>],
    inputs: &[RawStridedRef<'_, T>],
    outputs: &mut [RawStridedMut<'_, T>],
    topologies: &[&RunIndex],
    into: bool,
) {
    let num_inputs = inputs.len();
    let u = input_layouts
        .iter()
        .chain(output_layouts.iter())
        .map(|l| l.dims[2])
        .max()
        .unwrap_or(1);

    // Pre-sort paths per operation by output segment (stable), matching `SegPolyPlan`.
    let mut sorted_ops: Vec<(usize, Vec<(T, Vec<u32>)>)> =
        Vec::with_capacity(spec.operations.len());
    for op in spec.operations {
        let arity = op.buffers.len();
        let out_buf = op.buffers[arity - 1] as usize;
        let out_dense = out_buf - num_inputs;
        let start = op.path_start as usize;
        let end = start + op.num_paths as usize;
        let op_paths = &spec.paths[start..end];
        let mut order: Vec<usize> = (0..op_paths.len()).collect();
        order.sort_by_key(|&idx| op_paths[idx].segments[arity - 1]);
        let sorted = order
            .into_iter()
            .map(|idx| {
                let p = &op_paths[idx];
                (T::from_coefficient(p.coefficient), p.segments.to_vec())
            })
            .collect();
        sorted_ops.push((out_dense, sorted));
    }

    // Determine batch extent from modes.
    let mut batch = 1usize;
    for (buf, modes) in spec.indexes.iter().enumerate() {
        let ext = match &modes[0] {
            IndexMode::Batched => {
                if buf < num_inputs {
                    inputs[buf].dims()[0]
                } else {
                    outputs[buf - num_inputs].dims()[0]
                }
            }
            IndexMode::Shared => 1,
            IndexMode::Gather(idx) => idx.len(),
            IndexMode::Gather64(idx) => idx.len(),
            IndexMode::Scatter(slot) => topologies[slot.0 as usize]
                .ptr()
                .last()
                .copied()
                .unwrap_or(0),
        };
        if ext != 1 {
            batch = ext;
        }
    }

    for out_dense in 0..outputs.len() {
        let out_buf = num_inputs + out_dense;
        let out_segs = outputs[out_dense].dims()[1];
        let out_lanes = outputs[out_dense].dims()[2];
        let reduce_lane = out_lanes == 1 && u > 1;
        let out_s0 = outputs[out_dense].strides()[0];
        let out_s1 = outputs[out_dense].strides()[1];
        let out_s2 = outputs[out_dense].strides()[2];
        let out_mode = &spec.indexes[out_buf][0];

        let eval_row_into_acc = |point: usize, acc: &mut [T]| {
            for (op_idx, (op_out, paths)) in sorted_ops.iter().enumerate() {
                if *op_out != out_dense {
                    continue;
                }
                let op = &spec.operations[op_idx];
                let nin = op.buffers.len() - 1;
                for (coeff, segs) in paths {
                    let out_seg = segs[nin] as usize;
                    for lane in 0..u {
                        let mut val = *coeff;
                        for t in 0..nin {
                            let in_buf = op.buffers[t] as usize;
                            let row = input_row(&spec.indexes[in_buf][0], point);
                            let in_view = &inputs[in_buf];
                            let in_s = in_view.strides();
                            let in_l = if in_view.dims()[2] == 1 { 0 } else { lane };
                            let off = row as isize * in_s[0]
                                + segs[t] as isize * in_s[1]
                                + in_l as isize * in_s[2];
                            let elem = unsafe { *in_view.ptr().offset(off) };
                            val = val * elem;
                        }
                        let slot = out_seg * u + lane;
                        acc[slot] = acc[slot] + val;
                    }
                }
            }
        };

        let read_dest = |dest_row: usize, out_view: &RawStridedMut<'_, T>, acc: &mut [T]| {
            if into {
                acc.fill(T::zero());
                return;
            }
            if reduce_lane {
                acc.fill(T::zero());
                for s in 0..out_segs {
                    let off = dest_row as isize * out_s0 + s as isize * out_s1;
                    acc[s * u] = unsafe { *out_view.ptr().offset(off) };
                }
            } else {
                for s in 0..out_segs {
                    for l in 0..u {
                        let off = dest_row as isize * out_s0
                            + s as isize * out_s1
                            + l as isize * out_s2;
                        acc[s * u + l] = unsafe { *out_view.ptr().offset(off) };
                    }
                }
            }
        };

        let write_dest = |dest_row: usize, out_view: &mut RawStridedMut<'_, T>, acc: &[T]| {
            if reduce_lane {
                for s in 0..out_segs {
                    let mut sum = acc[s * u];
                    for l in 1..u {
                        sum = sum + acc[s * u + l];
                    }
                    let off = dest_row as isize * out_s0 + s as isize * out_s1;
                    unsafe { *out_view.as_mut_ptr().offset(off) = sum };
                }
            } else {
                for s in 0..out_segs {
                    for l in 0..u {
                        let off = dest_row as isize * out_s0
                            + s as isize * out_s1
                            + l as isize * out_s2;
                        unsafe { *out_view.as_mut_ptr().offset(off) = acc[s * u + l] };
                    }
                }
            }
        };

        let mut acc = vec![T::zero(); out_segs * u];
        let mut part = vec![T::zero(); out_segs * u];

        match out_mode {
            IndexMode::Scatter(slot) => {
                let runs = topologies[slot.0 as usize];
                let ptr = runs.ptr();
                let perm = runs.perm();
                let num_runs = ptr.len().saturating_sub(1);
                for r in 0..num_runs {
                    let start = ptr[r];
                    let end = ptr[r + 1];
                    let count = end - start;
                    read_dest(r, &outputs[out_dense], &mut acc);
                    let blocks = if count <= BLOCK_ROWS {
                        1
                    } else {
                        count.div_ceil(BLOCK_ROWS)
                    };
                    for b in 0..blocks {
                        let bs = b * BLOCK_ROWS;
                        let be = (bs + BLOCK_ROWS).min(count);
                        if b == 0 {
                            for local in bs..be {
                                let space = start + local;
                                let point = perm.map_or(space, |p| p[space]);
                                eval_row_into_acc(point, &mut acc);
                            }
                        } else {
                            part.fill(T::zero());
                            for local in bs..be {
                                let space = start + local;
                                let point = perm.map_or(space, |p| p[space]);
                                eval_row_into_acc(point, &mut part);
                            }
                            for (a, &p) in acc.iter_mut().zip(part.iter()) {
                                *a = *a + p;
                            }
                        }
                    }
                    write_dest(r, &mut outputs[out_dense], &acc);
                }
            }
            IndexMode::Batched => {
                for point in 0..batch {
                    read_dest(point, &outputs[out_dense], &mut acc);
                    eval_row_into_acc(point, &mut acc);
                    write_dest(point, &mut outputs[out_dense], &acc);
                }
            }
            IndexMode::Shared => {
                read_dest(0, &outputs[out_dense], &mut acc);
                let blocks = if batch <= BLOCK_ROWS {
                    1
                } else {
                    batch.div_ceil(BLOCK_ROWS)
                };
                for b in 0..blocks {
                    let bs = b * BLOCK_ROWS;
                    let be = (bs + BLOCK_ROWS).min(batch);
                    if b == 0 {
                        for point in bs..be {
                            eval_row_into_acc(point, &mut acc);
                        }
                    } else {
                        part.fill(T::zero());
                        for point in bs..be {
                            eval_row_into_acc(point, &mut part);
                        }
                        for (a, &p) in acc.iter_mut().zip(part.iter()) {
                            *a = *a + p;
                        }
                    }
                }
                write_dest(0, &mut outputs[out_dense], &acc);
            }
            IndexMode::Gather(_) | IndexMode::Gather64(_) => {
                panic!("output cannot have Gather mode");
            }
        }
    }
}

/// Independent `f64` direct reference sum for finite-input accuracy checks.
///
/// Promotes every input element and path coefficient to `f64` and returns
/// `(flat_out_f64, abs_term_sum)` for output 0 (in logical `[rows, segments, lanes]`
/// row-major order, seeded from `seed` if `!into`).
pub fn eval_f64_reference<T: ScalarElem>(
    spec: &Spec<'_>,
    inputs: &[RawStridedRef<'_, T>],
    out_dims: [usize; 3],
    topologies: &[&RunIndex],
    seed: Option<&[T]>,
) -> (Vec<f64>, f64) {
    let num_inputs = inputs.len();
    let out_buf = num_inputs;
    let out_rows = out_dims[0];
    let out_segs = out_dims[1];
    let out_lanes = out_dims[2];
    let u = inputs
        .iter()
        .map(|v| v.dims()[2])
        .chain([out_lanes])
        .max()
        .unwrap_or(1);
    let reduce_lane = out_lanes == 1 && u > 1;

    let mut out = vec![0.0f64; out_rows * out_segs * out_lanes];
    if let Some(seed_vals) = seed {
        assert_eq!(seed_vals.len(), out.len());
        for (dst, &src) in out.iter_mut().zip(seed_vals.iter()) {
            *dst = src.to_f64();
        }
    }

    let mut abs_term_sum = 0.0f64;

    let mut eval_point = |point: usize, dest_row: usize| {
        for op in spec.operations {
            let arity = op.buffers.len();
            if op.buffers[arity - 1] as usize != out_buf {
                continue;
            }
            let nin = arity - 1;
            let start = op.path_start as usize;
            let end = start + op.num_paths as usize;
            for path in &spec.paths[start..end] {
                let out_seg = path.segments[nin] as usize;
                for lane in 0..u {
                    let mut val = path.coefficient;
                    for t in 0..nin {
                        let in_buf = op.buffers[t] as usize;
                        let row = input_row(&spec.indexes[in_buf][0], point);
                        let in_view = &inputs[in_buf];
                        let in_s = in_view.strides();
                        let in_l = if in_view.dims()[2] == 1 { 0 } else { lane };
                        let off = row as isize * in_s[0]
                            + path.segments[t] as isize * in_s[1]
                            + in_l as isize * in_s[2];
                        let elem = unsafe { *in_view.ptr().offset(off) }.to_f64();
                        val *= elem;
                    }
                    abs_term_sum += val.abs();
                    let dst_lane = if reduce_lane { 0 } else { lane };
                    let dst_idx = (dest_row * out_segs + out_seg) * out_lanes + dst_lane;
                    out[dst_idx] += val;
                }
            }
        }
    };

    match &spec.indexes[out_buf][0] {
        IndexMode::Scatter(slot) => {
            let runs = topologies[slot.0 as usize];
            let ptr = runs.ptr();
            let perm = runs.perm();
            for r in 0..ptr.len().saturating_sub(1) {
                for space in ptr[r]..ptr[r + 1] {
                    let point = perm.map_or(space, |p| p[space]);
                    eval_point(point, r);
                }
            }
        }
        IndexMode::Batched => {
            for point in 0..out_rows {
                eval_point(point, point);
            }
        }
        IndexMode::Shared => {
            let mut batch = 1usize;
            for (buf, modes) in spec.indexes.iter().enumerate() {
                let ext = match &modes[0] {
                    IndexMode::Batched => inputs[buf].dims()[0],
                    IndexMode::Gather(idx) => idx.len(),
                    IndexMode::Gather64(idx) => idx.len(),
                    _ => 1,
                };
                if ext != 1 {
                    batch = ext;
                }
            }
            for point in 0..batch {
                eval_point(point, 0);
            }
        }
        IndexMode::Gather(_) | IndexMode::Gather64(_) => {
            panic!("output cannot have Gather mode");
        }
    }

    (out, abs_term_sum)
}
