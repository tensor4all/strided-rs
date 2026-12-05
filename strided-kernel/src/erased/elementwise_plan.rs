//! Compiled plans for the dtype-erased uninit elementwise entries.
//!
//! [`ErasedZipPlan`] and [`ErasedMapPlan`] do once, at compile time, the
//! destination-injectivity check that [`erased_zip_into_uninit`] and
//! [`erased_map_into_uninit`] repeat on every call. A repeated identical call
//! then only compares layouts, checks dtype and overlap, and replays. Outputs
//! are bitwise identical to the one-shot entries, which share the replay code.

use super::uninit::{map_into_uninit_prepared, zip_into_uninit_prepared, PreparedDestination};
use super::{map_output_dtype, ErasedMapOp, ErasedZipOp};
use crate::*;
use strided_basic::execution::{check_dtype, validate_destination_layout_without_alloc};

fn same_layout(
    dims: &[usize],
    strides: &[isize],
    view_dims: &[usize],
    view_strides: &[isize],
) -> Result<()> {
    if dims == view_dims && strides == view_strides {
        Ok(())
    } else {
        Err(StridedError::PlanLayoutMismatch)
    }
}

fn compile_prepared(dims: &[usize], dst_strides: &[isize]) -> Result<PreparedDestination> {
    if dims.len() != dst_strides.len() {
        return Err(StridedError::StrideLengthMismatch);
    }
    let validated = validate_destination_layout_without_alloc(dims, dst_strides)?;
    Ok(Some(if dims.contains(&0) {
        None
    } else {
        Some(validated)
    }))
}

/// Compiled binary elementwise plan: `dest = lhs <op> rhs` into uninitialized
/// storage, for one dtype, op and layout triple.
///
/// Build once with [`compile`](Self::compile), then call
/// [`execute_uninit`](Self::execute_uninit) repeatedly. The one-shot
/// [`erased_zip_into_uninit`] stays and is unchanged.
#[derive(Clone, Debug)]
pub struct ErasedZipPlan {
    dtype: KernelDType,
    op: ErasedZipOp,
    dims: Vec<usize>,
    dst_strides: Vec<isize>,
    lhs_strides: Vec<isize>,
    rhs_strides: Vec<isize>,
    prepared: PreparedDestination,
}

impl ErasedZipPlan {
    /// Compile a plan for `dims` with the three stride lists.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::StrideLengthMismatch`] when a stride list does
    /// not match the rank, and [`StridedError::NonInjectiveOutputLayout`] when
    /// the destination layout cannot be proven injective. Dtype/op support is
    /// checked by [`execute_uninit`](Self::execute_uninit).
    pub fn compile(
        dtype: KernelDType,
        op: ErasedZipOp,
        dims: &[usize],
        dst_strides: &[isize],
        lhs_strides: &[isize],
        rhs_strides: &[isize],
    ) -> Result<Self> {
        if lhs_strides.len() != dims.len() || rhs_strides.len() != dims.len() {
            return Err(StridedError::StrideLengthMismatch);
        }
        Ok(Self {
            dtype,
            op,
            dims: dims.to_vec(),
            dst_strides: dst_strides.to_vec(),
            lhs_strides: lhs_strides.to_vec(),
            rhs_strides: rhs_strides.to_vec(),
            prepared: compile_prepared(dims, dst_strides)?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn op(&self) -> ErasedZipOp {
        self.op
    }

    /// Execute into uninitialized storage; same contract as
    /// [`erased_zip_into_uninit`], with shape and injectivity fixed at compile
    /// time.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::PlanLayoutMismatch`] when a view does not carry
    /// the compiled extents and strides, plus every error of
    /// [`erased_zip_into_uninit`] other than the shape and injectivity ones.
    /// Nothing is written unless validation succeeds.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        lhs: &ErasedRawStridedPtr<'_>,
        rhs: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, lhs.dtype())?;
        check_dtype(self.dtype, rhs.dtype())?;
        same_layout(&self.dims, &self.dst_strides, dest.dims(), dest.strides())?;
        same_layout(&self.dims, &self.lhs_strides, lhs.dims(), lhs.strides())?;
        same_layout(&self.dims, &self.rhs_strides, rhs.dims(), rhs.strides())?;
        zip_into_uninit_prepared(self.dtype, self.op, dest, lhs, rhs, self.prepared, exec)
    }
}

/// Compiled unary elementwise plan: `dest = <op>(input)` into uninitialized
/// storage, for one input dtype, op and layout pair.
///
/// The one-shot [`erased_map_into_uninit`] stays and is unchanged.
#[derive(Clone, Debug)]
pub struct ErasedMapPlan {
    input_dtype: KernelDType,
    op: ErasedMapOp,
    output_dtype: KernelDType,
    dims: Vec<usize>,
    dst_strides: Vec<isize>,
    src_strides: Vec<isize>,
    prepared: PreparedDestination,
}

impl ErasedMapPlan {
    /// Compile a plan for `dims` with the destination and source strides.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::UnsupportedOp`] for a `bool` input with an op
    /// other than conj, [`StridedError::StrideLengthMismatch`] when a stride
    /// list does not match the rank, and
    /// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
    /// cannot be proven injective.
    pub fn compile(
        input_dtype: KernelDType,
        op: ErasedMapOp,
        dims: &[usize],
        dst_strides: &[isize],
        src_strides: &[isize],
    ) -> Result<Self> {
        let output_dtype = map_output_dtype(input_dtype, op)?;
        if src_strides.len() != dims.len() {
            return Err(StridedError::StrideLengthMismatch);
        }
        Ok(Self {
            input_dtype,
            op,
            output_dtype,
            dims: dims.to_vec(),
            dst_strides: dst_strides.to_vec(),
            src_strides: src_strides.to_vec(),
            prepared: compile_prepared(dims, dst_strides)?,
        })
    }

    #[inline]
    pub fn input_dtype(&self) -> KernelDType {
        self.input_dtype
    }

    #[inline]
    pub fn output_dtype(&self) -> KernelDType {
        self.output_dtype
    }

    #[inline]
    pub fn op(&self) -> ErasedMapOp {
        self.op
    }

    /// Execute into uninitialized storage; same contract as
    /// [`erased_map_into_uninit`], with shape and injectivity fixed at compile
    /// time.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::PlanLayoutMismatch`] when a view does not carry
    /// the compiled extents and strides, plus every error of
    /// [`erased_map_into_uninit`] other than the shape and injectivity ones.
    /// Nothing is written unless validation succeeds.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        input: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.input_dtype, input.dtype())?;
        check_dtype(self.output_dtype, dest.dtype())?;
        same_layout(&self.dims, &self.dst_strides, dest.dims(), dest.strides())?;
        same_layout(&self.dims, &self.src_strides, input.dims(), input.strides())?;
        map_into_uninit_prepared(self.input_dtype, self.op, dest, input, self.prepared, exec)
    }
}
