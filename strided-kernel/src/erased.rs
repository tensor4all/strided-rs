// In the overlap safety proofs below, whole-byte-range exclusion applies to
// nonempty layouts. Empty inputs convert to zero-byte references, and empty
// destinations retain zero-byte storage, so neither aliases backing bytes.
use crate::*;
use num_complex::{Complex32, Complex64};
use strided_basic::execution::check_static_indexing_dtype;
use strided_basic::execution::{check_dtype, erased_view, validate_uninit_no_overlap};

mod uninit;
pub use uninit::{
    erased_broadcast_mul_into_uninit, erased_clamp_into_uninit, erased_compare_into_uninit,
    erased_map_into_uninit, erased_select_into_uninit, erased_zip_into_uninit,
};
/// Runtime unary operation for [`erased_map_into`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErasedMapOp {
    Negate,
    Conj,
    Abs,
    Sign,
}

impl ErasedMapOp {
    const fn label(self) -> &'static str {
        match self {
            Self::Negate => "negate",
            Self::Conj => "conj",
            Self::Abs => "abs",
            Self::Sign => "sign",
        }
    }
}

/// Runtime binary operation for [`erased_zip_into`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ErasedZipOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    Maximum,
    Minimum,
}

impl ErasedZipOp {
    const fn label(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::Divide => "divide",
            Self::Remainder => "remainder",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
        }
    }
}

/// Cast one dtype-erased source view into an initialized destination view.
///
/// The source and destination descriptors carry their own dtypes; every pair
/// of enabled preset dtypes is covered by the shared explicit-cast table
/// ([`CastFrom`]). Real and complex values cast to `i32` or `i64` are checked
/// for finiteness and range before any write, an `i64` cast to `i32` is
/// checked for range, complex -> real drops the imaginary part, and
/// `f64 -> f32` may overflow to infinity. Both descriptors may be strided,
/// reversed, offset or padded; only the logical destination elements are
/// written, and the token's budget controls fan-out.
///
/// # Errors
///
/// Returns [`CastError::RefusedValue`] for a float or complex source value and
/// [`CastError::RefusedInt`] for an integer source value that cannot be
/// represented in the destination integer dtype, and [`CastError::Strided`]
/// wrapping [`StridedError::UnsupportedDType`] when either dtype is not
/// compiled in, [`StridedError::InvalidBoolByte`] when a `bool` source holds
/// an invalid byte, [`StridedError::OverlappingInputOutput`] when the source
/// allocation overlaps the destination, [`StridedError::RankMismatch`] or
/// [`StridedError::ShapeMismatch`] when the descriptors have different
/// shapes, [`StridedError::NonInjectiveOutputLayout`] when the destination
/// layout cannot be proven injective, or [`StridedError::OffsetOverflow`]
/// when the layout or element count cannot be represented. A refusal writes
/// nothing.
///
/// # Examples
///
/// ```
/// use strided_kernel::{
///     erased_cast_into, ErasedRawStridedMut, ErasedRawStridedPtr, ErasedRawStridedRef, Exec,
/// };
///
/// let src = [1.5_f64, -2.0];
/// let dims = [2usize];
/// let strides = [1isize];
/// let raw_src = ErasedRawStridedRef::from_slice(&src, &dims, &strides, 0).unwrap();
/// let ptr = ErasedRawStridedPtr::from_ref(&raw_src);
/// let mut out = [0_i32; 2];
/// let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &dims, &strides, 0).unwrap();
/// erased_cast_into(&mut dest, &ptr, Exec::serial()).unwrap();
/// assert_eq!(out, [1, -2]);
/// ```
pub fn erased_cast_into(
    dest: &mut ErasedRawStridedMut<'_>,
    src: &ErasedRawStridedPtr<'_>,
    exec: Exec<'_>,
) -> core::result::Result<(), CastError> {
    validate_no_overlap(dest, src, 0)?;
    // SAFETY: `validate_no_overlap` proved `dest`, the only mutable allocation
    // in this call, does not overlap `src`'s byte extent; the pointer's
    // construction contract guarantees its allocation is readable and not
    // concurrently mutated while the result is used.
    let src = unsafe { src.try_as_ref_after_no_overlap() }?;
    match src.dtype() {
        #[cfg(feature = "dtype-f32")]
        KernelDType::F32 => <f32 as CastFrom>::cast_from(dest, &erased_view::<f32>(&src)?, exec),
        #[cfg(feature = "dtype-f64")]
        KernelDType::F64 => <f64 as CastFrom>::cast_from(dest, &erased_view::<f64>(&src)?, exec),
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => <i32 as CastFrom>::cast_from(dest, &erased_view::<i32>(&src)?, exec),
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => <i64 as CastFrom>::cast_from(dest, &erased_view::<i64>(&src)?, exec),
        #[cfg(feature = "dtype-bool")]
        KernelDType::Bool => <bool as CastFrom>::cast_from(dest, &erased_view::<bool>(&src)?, exec),
        #[cfg(feature = "dtype-c32")]
        KernelDType::C32 => {
            <Complex32 as CastFrom>::cast_from(dest, &erased_view::<Complex32>(&src)?, exec)
        }
        #[cfg(feature = "dtype-c64")]
        KernelDType::C64 => {
            <Complex64 as CastFrom>::cast_from(dest, &erased_view::<Complex64>(&src)?, exec)
        }
        _ => Err(CastError::Strided(StridedError::UnsupportedDType {
            dtype: src.dtype().label(),
        })),
    }
}

/// Cast one dtype-erased source view into an uninitialized destination view.
///
/// On success every logical destination element is initialized and holes are
/// untouched. Semantics, strided-view handling, threading and refusals match
/// [`erased_cast_into`].
///
/// # Errors
///
/// See [`erased_cast_into`]. The destination is not modified when this returns
/// an error.
///
/// # Examples
///
/// ```
/// use strided_kernel::{
///     erased_cast_into_uninit, ErasedRawStridedPtr, ErasedRawStridedRef,
///     ErasedRawStridedUninitMut, Exec,
/// };
///
/// let src = [1.5_f64, -2.0];
/// let dims = [2usize];
/// let strides = [1isize];
/// let raw_src = ErasedRawStridedRef::from_slice(&src, &dims, &strides, 0).unwrap();
/// let ptr = ErasedRawStridedPtr::from_ref(&raw_src);
/// let mut out = [core::mem::MaybeUninit::<i32>::uninit(); 2];
/// let mut dest =
///     ErasedRawStridedUninitMut::from_uninit_slice(&mut out, &dims, &strides, 0).unwrap();
/// erased_cast_into_uninit(&mut dest, &ptr, Exec::serial()).unwrap();
/// // SAFETY: the successful cast initialized both logical elements.
/// assert_eq!(
///     [unsafe { out[0].assume_init() }, unsafe { out[1].assume_init() }],
///     [1, -2]
/// );
/// ```
pub fn erased_cast_into_uninit(
    dest: &mut ErasedRawStridedUninitMut<'_>,
    src: &ErasedRawStridedPtr<'_>,
    exec: Exec<'_>,
) -> core::result::Result<(), CastError> {
    validate_uninit_no_overlap(dest, src, 0)?;
    // SAFETY: `validate_uninit_no_overlap` proved `dest`, the only mutable
    // allocation in this call, does not overlap `src`'s byte extent; the
    // pointer's construction contract guarantees its allocation is readable
    // and not concurrently mutated while the result is used.
    let src = unsafe { src.try_as_ref_after_no_overlap() }?;
    match src.dtype() {
        #[cfg(feature = "dtype-f32")]
        KernelDType::F32 => {
            <f32 as CastFrom>::cast_from_uninit(dest, &erased_view::<f32>(&src)?, exec)
        }
        #[cfg(feature = "dtype-f64")]
        KernelDType::F64 => {
            <f64 as CastFrom>::cast_from_uninit(dest, &erased_view::<f64>(&src)?, exec)
        }
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            <i32 as CastFrom>::cast_from_uninit(dest, &erased_view::<i32>(&src)?, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            <i64 as CastFrom>::cast_from_uninit(dest, &erased_view::<i64>(&src)?, exec)
        }
        #[cfg(feature = "dtype-bool")]
        KernelDType::Bool => {
            <bool as CastFrom>::cast_from_uninit(dest, &erased_view::<bool>(&src)?, exec)
        }
        #[cfg(feature = "dtype-c32")]
        KernelDType::C32 => {
            <Complex32 as CastFrom>::cast_from_uninit(dest, &erased_view::<Complex32>(&src)?, exec)
        }
        #[cfg(feature = "dtype-c64")]
        KernelDType::C64 => {
            <Complex64 as CastFrom>::cast_from_uninit(dest, &erased_view::<Complex64>(&src)?, exec)
        }
        _ => Err(CastError::Strided(StridedError::UnsupportedDType {
            dtype: src.dtype().label(),
        })),
    }
}

/// Apply one runtime-selected unary operation without compiling a plan.
///
/// The destination must not overlap the input. Real and complex dtypes support
/// every [`ErasedMapOp`], signed integers use wrapping negate/abs semantics,
/// and `bool` supports only [`ErasedMapOp::Conj`]. Complex absolute value has
/// the real output contract `c32 -> f32` and `c64 -> f64`; all other supported
/// unary operations preserve dtype.
///
/// # Errors
///
/// Returns [`StridedError::DTypeMismatch`] when `input` or `dest` does not
/// carry the dtype that `input_dtype` and `op` imply,
/// [`StridedError::UnsupportedOp`] for a `bool` input with any op other than
/// [`ErasedMapOp::Conj`], [`StridedError::OverlappingInputOutput`] when the
/// input allocation overlaps the destination,
/// [`StridedError::InvalidBoolByte`] when a `bool` input holds a byte other
/// than 0 or 1, [`StridedError::NonInjectiveOutputLayout`] when the
/// destination layout cannot be proven to place logical elements on distinct
/// offsets, and [`StridedError::RankMismatch`] or
/// [`StridedError::ShapeMismatch`] when the destination dims differ from the
/// input dims. Validation completes before any write.
pub fn erased_map_into(
    input_dtype: KernelDType,
    op: ErasedMapOp,
    dest: &mut ErasedRawStridedMut<'_>,
    input: &ErasedRawStridedPtr<'_>,
    exec: Exec<'_>,
) -> Result<()> {
    check_dtype(input_dtype, input.dtype())?;
    check_dtype(map_output_dtype(input_dtype, op)?, dest.dtype())?;
    validate_no_overlap(dest, input, 0)?;
    // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things. No
    // mutable allocation may overlap `input`'s byte extent: `dest` is the only one in this call,
    // and `validate_no_overlap` (erased.rs:1916) checked `input` against it at erased.rs:89 by
    // comparing whole byte ranges (`overlaps_mut`, strided-view/src/raw.rs:338). The allocation
    // contract `input` was built under (strided-view/src/raw.rs:204) must still hold; that is the
    // obligation of whoever built `input`. No conflicting access may happen while the result is
    // used: within this call the only writer is `dest`, which does not overlap, and the `input`
    // contract (strided-view/src/raw.rs:212) rules out concurrent mutation from outside.
    let input = unsafe { input.try_as_ref_after_no_overlap() }?;

    match (input_dtype, op) {
        #[cfg(feature = "dtype-c32")]
        (KernelDType::C32, ErasedMapOp::Abs) => {
            execute_one_shot_map_with::<f32, Complex32>(dest, &input, |value| value.norm(), exec)
        }
        #[cfg(feature = "dtype-c64")]
        (KernelDType::C64, ErasedMapOp::Abs) => {
            execute_one_shot_map_with::<f64, Complex64>(dest, &input, |value| value.norm(), exec)
        }
        #[cfg(feature = "dtype-f32")]
        (KernelDType::F32, _) => execute_one_shot_map::<f32>(op, dest, &input, exec),
        #[cfg(feature = "dtype-f64")]
        (KernelDType::F64, _) => execute_one_shot_map::<f64>(op, dest, &input, exec),
        #[cfg(feature = "dtype-i32")]
        (KernelDType::I32, _) => execute_one_shot_map::<i32>(op, dest, &input, exec),
        #[cfg(feature = "dtype-i64")]
        (KernelDType::I64, _) => execute_one_shot_map::<i64>(op, dest, &input, exec),
        #[cfg(feature = "dtype-bool")]
        (KernelDType::Bool, _) => execute_one_shot_map::<bool>(op, dest, &input, exec),
        #[cfg(feature = "dtype-c32")]
        (KernelDType::C32, _) => execute_one_shot_map::<Complex32>(op, dest, &input, exec),
        #[cfg(feature = "dtype-c64")]
        (KernelDType::C64, _) => execute_one_shot_map::<Complex64>(op, dest, &input, exec),
        _ => Err(StridedError::UnsupportedDType {
            dtype: input_dtype.label(),
        }),
    }
}

/// Apply one runtime-selected binary operation without compiling a plan.
///
/// The destination must not overlap either input. Real dtypes support every
/// [`ErasedZipOp`]. Signed integers support every operation with wrapping
/// arithmetic and a pre-write zero-divisor check. Complex dtypes support
/// add/subtract/multiply/divide. `bool` has no binary one-shot operations.
///
/// # Errors
///
/// Returns [`StridedError::DTypeMismatch`] when `dest`, `lhs`, or `rhs` does
/// not carry `dtype`, [`StridedError::UnsupportedOp`] for `bool` operands or
/// for a complex remainder/maximum/minimum,
/// [`StridedError::OverlappingInputOutput`] when either input allocation
/// overlaps the destination, [`StridedError::InvalidBoolByte`] when an input
/// holds a `bool` byte other than 0 or 1,
/// [`StridedError::IntegerDivisionByZero`] when an integer divide or
/// remainder finds a zero divisor, [`StridedError::NonInjectiveOutputLayout`]
/// when the destination layout cannot be proven to place logical elements on
/// distinct offsets, and [`StridedError::RankMismatch`] or
/// [`StridedError::ShapeMismatch`] when the destination dims differ from
/// either input's dims. Validation completes before any write.
pub fn erased_zip_into(
    dtype: KernelDType,
    op: ErasedZipOp,
    dest: &mut ErasedRawStridedMut<'_>,
    lhs: &ErasedRawStridedPtr<'_>,
    rhs: &ErasedRawStridedPtr<'_>,
    exec: Exec<'_>,
) -> Result<()> {
    check_dtype(dtype, dest.dtype())?;
    check_dtype(dtype, lhs.dtype())?;
    check_dtype(dtype, rhs.dtype())?;
    validate_no_overlap(dest, lhs, 0)?;
    validate_no_overlap(dest, rhs, 1)?;
    // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things. No
    // mutable allocation may overlap `lhs`'s byte extent: `dest` is the only one in this call,
    // and `validate_no_overlap` (erased.rs:1916) checked `lhs` against it at erased.rs:152 by
    // comparing whole byte ranges (`overlaps_mut`, strided-view/src/raw.rs:338). The allocation
    // contract `lhs` was built under (strided-view/src/raw.rs:204) must still hold; that is the
    // obligation of whoever built `lhs`. No conflicting access may happen while the result is
    // used: within this call the only writer is `dest`, which does not overlap, and the `lhs`
    // contract (strided-view/src/raw.rs:212) rules out concurrent mutation from outside.
    let lhs = unsafe { lhs.try_as_ref_after_no_overlap() }?;
    // SAFETY: as for `lhs` above: `validate_no_overlap` checked `rhs` against `dest` at
    // erased.rs:153, and the same allocation contract and exclusive `dest` borrow apply.
    let rhs = unsafe { rhs.try_as_ref_after_no_overlap() }?;

    match dtype {
        #[cfg(feature = "dtype-f32")]
        KernelDType::F32 => execute_one_shot_zip::<f32>(op, dest, &lhs, &rhs, exec),
        #[cfg(feature = "dtype-f64")]
        KernelDType::F64 => execute_one_shot_zip::<f64>(op, dest, &lhs, &rhs, exec),
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => execute_one_shot_zip::<i32>(op, dest, &lhs, &rhs, exec),
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => execute_one_shot_zip::<i64>(op, dest, &lhs, &rhs, exec),
        #[cfg(feature = "dtype-bool")]
        KernelDType::Bool => execute_one_shot_zip::<bool>(op, dest, &lhs, &rhs, exec),
        #[cfg(feature = "dtype-c32")]
        KernelDType::C32 => execute_one_shot_zip::<Complex32>(op, dest, &lhs, &rhs, exec),
        #[cfg(feature = "dtype-c64")]
        KernelDType::C64 => execute_one_shot_zip::<Complex64>(op, dest, &lhs, &rhs, exec),
        _ => Err(StridedError::UnsupportedDType {
            dtype: dtype.label(),
        }),
    }
}

/// Dtype-erased static-slice wrapper.
#[derive(Clone, Debug)]
pub struct ErasedSlicePlan {
    dtype: KernelDType,
    plan: SlicePlan,
}

/// Dtype-erased reverse wrapper.
#[derive(Clone, Debug)]
pub struct ErasedReversePlan {
    dtype: KernelDType,
    plan: ReversePlan,
}

/// Dtype-erased pad wrapper.
#[derive(Clone, Debug)]
pub struct ErasedPadPlan {
    dtype: KernelDType,
    plan: PadPlan,
}

impl ErasedSlicePlan {
    /// Validate and store a static slice plan for one dtype and fixed layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::StrideLengthMismatch`] when the operand or
    /// destination layout lengths differ from the operand rank,
    /// [`StridedError::RankMismatch`] when `starts`, `limits`, or
    /// `slice_strides` differ from it, [`StridedError::InvalidAxis`] for a
    /// window with `start > limit`, a `limit` beyond the operand extent, or a
    /// zero slice stride, [`StridedError::ShapeMismatch`] when `dest_dims` is
    /// not the sliced extents, [`StridedError::NonInjectiveOutputLayout`]
    /// when the destination layout cannot be proven injective, and
    /// [`StridedError::OffsetOverflow`] when an element count, a scaled
    /// source stride, or the source offset delta overflows.
    // Dtype plus operand/destination layouts and the three slice vectors: the plan key.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        dest_dims: &[usize],
        dest_strides: &[isize],
        starts: &[usize],
        limits: &[usize],
        slice_strides: &[usize],
    ) -> Result<Self> {
        check_static_indexing_dtype(dtype)?;
        Ok(Self {
            dtype,
            plan: SlicePlan::compile(
                operand_dims,
                operand_strides,
                dest_dims,
                dest_strides,
                starts,
                limits,
                slice_strides,
            )?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn plan(&self) -> &SlicePlan {
        &self.plan
    }

    /// Execute a static slice into an erased output descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest` or `operand`
    /// carries a different dtype than the plan,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry the
    /// compiled extents and strides, and [`StridedError::OffsetOverflow`]
    /// when the operand offset plus the compiled source offset delta
    /// overflows, which an empty operand view whose offset the descriptor
    /// contract does not bound can reach. Nothing is written unless every
    /// check succeeds.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_slice::<f32>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_slice::<f64>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_slice::<i32>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_slice::<i64>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_slice::<bool>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_slice::<Complex32>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_slice::<Complex64>(&self.plan, dest, operand, exec),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// Execute a static slice as a full overwrite of uninitialized output storage.
    /// On success, every reachable destination slot is fully overwritten;
    /// unreachable holes are neither read nor initialized. Validation errors
    /// are returned before any destination write. A panic during execution
    /// may leave a partially initialized `MaybeUninit` destination, which is
    /// still safely droppable; no readable value is promised for unwritten
    /// reachable slots.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest` or `operand`
    /// carries a different dtype than the plan,
    /// [`StridedError::OverlappingInputOutput`] when the input allocation
    /// overlaps the destination, [`StridedError::InvalidBoolByte`] when a
    /// `bool` input holds a byte other than 0 or 1,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry the
    /// compiled extents and strides, and [`StridedError::OffsetOverflow`]
    /// when the operand offset plus the compiled source offset delta
    /// overflows. Every rejection above is returned before any destination
    /// write.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:317 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = unsafe { operand.try_as_ref_after_no_overlap() }?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_slice_uninit::<f32>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_slice_uninit::<f64>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_slice_uninit::<i32>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_slice_uninit::<i64>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_slice_uninit::<bool>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_slice_uninit::<Complex32>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_slice_uninit::<Complex64>(&self.plan, dest, &operand, exec),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

impl ErasedReversePlan {
    /// Validate and store a reverse plan for one dtype and fixed layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::StrideLengthMismatch`] when the operand or
    /// destination stride list does not match the operand rank,
    /// [`StridedError::InvalidAxis`] when a listed axis is out of range,
    /// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
    /// cannot be proven injective, and [`StridedError::OffsetOverflow`] when
    /// an element count, a negated source stride, or the source offset delta
    /// overflows.
    pub fn compile(
        dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        dest_strides: &[isize],
        axes: &[usize],
    ) -> Result<Self> {
        check_static_indexing_dtype(dtype)?;
        Ok(Self {
            dtype,
            plan: ReversePlan::compile(operand_dims, operand_strides, dest_strides, axes)?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn plan(&self) -> &ReversePlan {
        &self.plan
    }

    /// Execute a reverse into an erased output descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest` or `operand`
    /// carries a different dtype than the plan,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry the
    /// compiled extents and strides, and [`StridedError::OffsetOverflow`]
    /// when the operand offset plus the compiled source offset delta
    /// overflows, which an empty operand view whose offset the descriptor
    /// contract does not bound can reach. Nothing is written unless every
    /// check succeeds.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_reverse::<f32>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_reverse::<f64>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_reverse::<i32>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_reverse::<i64>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_reverse::<bool>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_reverse::<Complex32>(&self.plan, dest, operand, exec),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_reverse::<Complex64>(&self.plan, dest, operand, exec),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// Execute reverse as a full overwrite of uninitialized output storage.
    /// On success, every reachable destination slot is fully overwritten;
    /// unreachable holes are neither read nor initialized. Validation errors
    /// are returned before any destination write. A panic during execution
    /// may leave a partially initialized `MaybeUninit` destination, which is
    /// still safely droppable; no readable value is promised for unwritten
    /// reachable slots.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest` or `operand`
    /// carries a different dtype than the plan,
    /// [`StridedError::OverlappingInputOutput`] when the input allocation
    /// overlaps the destination, [`StridedError::InvalidBoolByte`] when a
    /// `bool` input holds a byte other than 0 or 1,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry the
    /// compiled extents and strides, and [`StridedError::OffsetOverflow`]
    /// when the operand offset plus the compiled source offset delta
    /// overflows. Every rejection above is returned before any destination
    /// write.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:444 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = unsafe { operand.try_as_ref_after_no_overlap() }?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_reverse_uninit::<f32>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_reverse_uninit::<f64>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_reverse_uninit::<i32>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_reverse_uninit::<i64>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_reverse_uninit::<bool>(&self.plan, dest, &operand, exec),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => {
                execute_reverse_uninit::<Complex32>(&self.plan, dest, &operand, exec)
            }
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => {
                execute_reverse_uninit::<Complex64>(&self.plan, dest, &operand, exec)
            }
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

impl ErasedPadPlan {
    /// Validate and store a pad plan for one dtype and fixed layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::StrideLengthMismatch`] when the operand or
    /// destination layout lengths differ from the operand rank,
    /// [`StridedError::RankMismatch`] when the edge or interior padding
    /// lengths differ from it, [`StridedError::InvalidAxis`] for a negative
    /// interior padding or a padded extent that does not fit `usize`,
    /// [`StridedError::ShapeMismatch`] when `dest_dims` is not the padded
    /// extents, [`StridedError::NonInjectiveOutputLayout`] when the
    /// destination layout cannot be proven injective, and
    /// [`StridedError::OffsetOverflow`] when an element count, a padded
    /// extent, or a cursor stride computation overflows.
    // Dtype plus both layouts and the three padding vectors: the compile key.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        dest_dims: &[usize],
        dest_strides: &[isize],
        edge_padding_low: &[i64],
        edge_padding_high: &[i64],
        interior_padding: &[i64],
    ) -> Result<Self> {
        check_static_indexing_dtype(dtype)?;
        Ok(Self {
            dtype,
            plan: PadPlan::compile(
                operand_dims,
                operand_strides,
                dest_dims,
                dest_strides,
                edge_padding_low,
                edge_padding_high,
                interior_padding,
            )?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn plan(&self) -> &PadPlan {
        &self.plan
    }

    /// Execute pad into an erased output descriptor using one dtype scalar as fill.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest` or `operand`
    /// carries a different dtype than the plan,
    /// [`StridedError::ByteLengthMismatch`] when `fill` is not exactly one
    /// element wide, [`StridedError::InvalidBoolByte`] when a `bool` fill
    /// holds a byte other than 0 or 1, and
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry the
    /// compiled extents and strides. Nothing is written unless every check
    /// succeeds.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        fill: &[u8],
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        validate_scalar_bytes(self.dtype, fill)?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_pad::<f32>(&self.plan, dest, operand, fill, exec),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_pad::<f64>(&self.plan, dest, operand, fill, exec),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_pad::<i32>(&self.plan, dest, operand, fill, exec),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_pad::<i64>(&self.plan, dest, operand, fill, exec),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_pad::<bool>(&self.plan, dest, operand, fill, exec),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_pad::<Complex32>(&self.plan, dest, operand, fill, exec),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_pad::<Complex64>(&self.plan, dest, operand, fill, exec),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// Execute pad as a full overwrite of uninitialized output storage.
    /// On success, every reachable destination slot is fully overwritten;
    /// unreachable holes are neither read nor initialized. Validation errors
    /// are returned before any destination write. A panic during execution
    /// may leave a partially initialized `MaybeUninit` destination, which is
    /// still safely droppable; no readable value is promised for unwritten
    /// reachable slots.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest` or `operand`
    /// carries a different dtype than the plan,
    /// [`StridedError::ByteLengthMismatch`] when `fill` is not exactly one
    /// element wide, [`StridedError::InvalidBoolByte`] when a `bool` fill or
    /// a `bool` operand holds a byte other than 0 or 1,
    /// [`StridedError::OverlappingInputOutput`] when the input allocation
    /// overlaps the destination, and
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry the
    /// compiled extents and strides. Every rejection above is returned before
    /// any destination write.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        fill: &[u8],
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        validate_scalar_bytes(self.dtype, fill)?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:595 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = unsafe { operand.try_as_ref_after_no_overlap() }?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_pad_uninit::<f32>(&self.plan, dest, &operand, fill, exec),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_pad_uninit::<f64>(&self.plan, dest, &operand, fill, exec),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_pad_uninit::<i32>(&self.plan, dest, &operand, fill, exec),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_pad_uninit::<i64>(&self.plan, dest, &operand, fill, exec),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_pad_uninit::<bool>(&self.plan, dest, &operand, fill, exec),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => {
                execute_pad_uninit::<Complex32>(&self.plan, dest, &operand, fill, exec)
            }
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => {
                execute_pad_uninit::<Complex64>(&self.plan, dest, &operand, fill, exec)
            }
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

/// Dtype-erased gather wrapper.
///
/// This is the erased replay boundary for indexed reads. Value buffers use the
/// configured value dtype, while the index descriptor must use `i32` or `i64`.
#[derive(Clone, Debug)]
pub struct ErasedGatherPlan {
    dtype: KernelDType,
    index_dtype: KernelDType,
    plan: GatherPlan,
}

/// Dtype-erased fixed-window dynamic-slice wrapper.
#[derive(Clone, Debug)]
pub struct ErasedDynamicSlicePlan {
    dtype: KernelDType,
    index_dtype: KernelDType,
    plan: DynamicSlicePlan,
}

/// Dtype-erased dynamic-update-slice wrapper.
#[derive(Clone, Debug)]
pub struct ErasedDynamicUpdateSlicePlan {
    dtype: KernelDType,
    index_dtype: KernelDType,
    plan: DynamicUpdateSlicePlan,
}

/// Dtype-erased additive scatter wrapper.
#[derive(Clone, Debug)]
pub struct ErasedScatterPlan {
    dtype: KernelDType,
    index_dtype: KernelDType,
    plan: ScatterPlan,
}

impl ErasedGatherPlan {
    /// Validate and store a gather plan for one value dtype, index dtype, and layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::UnsupportedDType`] when `index_dtype` is not
    /// `i32`/`i64`, [`StridedError::StrideLengthMismatch`] when a stride list
    /// does not match its dimension list, [`StridedError::OffsetOverflow`]
    /// when an element count or a layout span does not fit `usize`/`isize`,
    /// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
    /// cannot be proven injective, [`StridedError::RankMismatch`] when
    /// `spec.slice_sizes` or `spec.offset_dims` has the wrong length or an
    /// index vector does not match `spec.start_index_map`,
    /// [`StridedError::InvalidAxis`] for a listed axis outside its rank, a
    /// repeating axis, an `index_vector_dim` beyond the index rank, a slice
    /// size beyond its operand extent, or a collapsed axis whose slice size
    /// is not one, and [`StridedError::ShapeMismatch`] when `dest_dims` is
    /// not the gathered window/batch shape.
    // Dtype pair plus the operand, index and destination layouts and the gather
    // spec: the compile key.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        dtype: KernelDType,
        index_dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        index_dims: &[usize],
        index_strides: &[isize],
        dest_dims: &[usize],
        dest_strides: &[isize],
        spec: GatherSpec,
    ) -> Result<Self> {
        check_index_dtype(index_dtype)?;
        check_gather_value_dtype(dtype)?;
        Ok(Self {
            dtype,
            index_dtype,
            plan: GatherPlan::compile(
                operand_dims,
                operand_strides,
                index_dims,
                index_strides,
                dest_dims,
                dest_strides,
                spec,
            )?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn index_dtype(&self) -> KernelDType {
        self.index_dtype
    }

    #[inline]
    pub fn plan(&self) -> &GatherPlan {
        &self.plan
    }

    /// Execute an indexed read into an erased output descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`, or
    /// `start_indices` does not carry its compiled dtype,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides, and [`StridedError::OffsetOverflow`]
    /// when a replayed chunk's offset arithmetic cannot be represented. Start
    /// indices are clamped into the operand window, so an out-of-range index
    /// is not an error. The dtype and layout checks precede every write, but
    /// the offset arithmetic runs per worker, so a destination split across
    /// workers may be partially written when that error surfaces.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        start_indices: &ErasedRawStridedRef<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.index_dtype, start_indices.dtype())?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => dispatch_gather_index::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => dispatch_gather_index::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => dispatch_gather_index::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => dispatch_gather_index::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => dispatch_gather_index::<bool>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => dispatch_gather_index::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => dispatch_gather_index::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// Execute gather into a destination whose reachable slots may be
    /// uninitialized. On success, every reachable destination slot is fully
    /// overwritten; unreachable holes are neither read nor initialized. The
    /// dtype, overlap and layout checks are returned before any destination
    /// write. A panic during execution may leave a partially initialized
    /// `MaybeUninit` destination, which is still safely droppable; no
    /// readable value is promised for unwritten reachable slots.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`, or
    /// `start_indices` does not carry its compiled dtype,
    /// [`StridedError::OverlappingInputOutput`] when an input allocation
    /// overlaps the destination, [`StridedError::InvalidBoolByte`] when a
    /// `bool` operand holds a byte other than 0 or 1,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides, and [`StridedError::OffsetOverflow`]
    /// when a replayed chunk's offset arithmetic cannot be represented. Every
    /// rejection except the last is returned before any destination write;
    /// the offset arithmetic runs per worker, so a destination split across
    /// workers may be partially initialized when that error surfaces.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        start_indices: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.index_dtype, start_indices.dtype())?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        validate_uninit_no_overlap(dest, start_indices, 1)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:844 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = &unsafe { operand.try_as_ref_after_no_overlap() }?;
        // SAFETY: as for `operand` above: `validate_uninit_no_overlap` checked `start_indices`
        // against `dest` at erased.rs:845, and the same allocation contract and exclusive `dest`
        // borrow apply.
        let start_indices = &unsafe { start_indices.try_as_ref_after_no_overlap() }?;
        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_gather_uninit_dispatch::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_gather_uninit_dispatch::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_gather_uninit_dispatch::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_gather_uninit_dispatch::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_gather_uninit_dispatch::<bool>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_gather_uninit_dispatch::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_gather_uninit_dispatch::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                start_indices,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

impl ErasedDynamicSlicePlan {
    /// Validate and store a dynamic-slice plan for one value dtype, index dtype, and layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::UnsupportedDType`] when `index_dtype` is not
    /// `i32`/`i64`, [`StridedError::StrideLengthMismatch`] when a stride list
    /// does not match its dimension list, [`StridedError::RankMismatch`] when
    /// `slice_sizes` differs from the operand rank, or the start layout is
    /// not a rank-1 vector of that same length,
    /// [`StridedError::OffsetOverflow`] when an element count or a layout
    /// span does not fit `usize`/`isize`, [`StridedError::ShapeMismatch`]
    /// when `dest_dims` differs from `slice_sizes`,
    /// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
    /// cannot be proven injective, and [`StridedError::InvalidAxis`] when a
    /// slice size exceeds its operand extent.
    // Dtype pair plus the operand, start and destination layouts and the slice sizes: the plan key.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        dtype: KernelDType,
        index_dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        start_dims: &[usize],
        start_strides: &[isize],
        dest_dims: &[usize],
        dest_strides: &[isize],
        slice_sizes: &[usize],
    ) -> Result<Self> {
        check_index_dtype(index_dtype)?;
        check_gather_value_dtype(dtype)?;
        Ok(Self {
            dtype,
            index_dtype,
            plan: DynamicSlicePlan::compile(
                operand_dims,
                operand_strides,
                start_dims,
                start_strides,
                dest_dims,
                dest_strides,
                slice_sizes,
            )?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn index_dtype(&self) -> KernelDType {
        self.index_dtype
    }

    #[inline]
    pub fn plan(&self) -> &DynamicSlicePlan {
        &self.plan
    }

    /// Execute a fixed-window dynamic slice into an erased output descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`, or
    /// `starts` does not carry its compiled dtype, and
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides. Starts are clamped to `operand_dims -
    /// slice_sizes`, so an out-of-range start is not an error, and nothing is
    /// written unless every check succeeds.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        starts: &ErasedRawStridedRef<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.index_dtype, starts.dtype())?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => dispatch_dynamic_slice_index::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => dispatch_dynamic_slice_index::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => dispatch_dynamic_slice_index::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => dispatch_dynamic_slice_index::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => dispatch_dynamic_slice_index::<bool>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => dispatch_dynamic_slice_index::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => dispatch_dynamic_slice_index::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// Execute dynamic slice into a destination whose reachable slots may be
    /// uninitialized.
    /// On success, every reachable destination slot is fully overwritten;
    /// unreachable holes are neither read nor initialized. Validation errors
    /// are returned before any destination write. A panic during execution may
    /// leave reachable slots partially initialized, but the `MaybeUninit`
    /// destination remains safely droppable.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`, or
    /// `starts` does not carry its compiled dtype,
    /// [`StridedError::OverlappingInputOutput`] when an input allocation
    /// overlaps the destination, [`StridedError::InvalidBoolByte`] when a
    /// `bool` operand holds a byte other than 0 or 1,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides. Every rejection above is returned before
    /// any destination write.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        starts: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.index_dtype, starts.dtype())?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        validate_uninit_no_overlap(dest, starts, 1)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:1098 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = &unsafe { operand.try_as_ref_after_no_overlap() }?;
        // SAFETY: as for `operand` above: `validate_uninit_no_overlap` checked `starts` against
        // `dest` at erased.rs:1099, and the same allocation contract and exclusive `dest` borrow
        // apply.
        let starts = &unsafe { starts.try_as_ref_after_no_overlap() }?;
        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_dynamic_slice_uninit_dispatch::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_dynamic_slice_uninit_dispatch::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_dynamic_slice_uninit_dispatch::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_dynamic_slice_uninit_dispatch::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_dynamic_slice_uninit_dispatch::<bool>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_dynamic_slice_uninit_dispatch::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_dynamic_slice_uninit_dispatch::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                starts,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

impl ErasedDynamicUpdateSlicePlan {
    /// Validate and store a dynamic-update-slice plan for one value dtype, index dtype, and layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::UnsupportedDType`] when `index_dtype` is not
    /// `i32`/`i64`, [`StridedError::StrideLengthMismatch`] when a stride list
    /// does not match its dimension list, [`StridedError::RankMismatch`]
    /// when `update_dims` differs from the operand rank, or the start layout
    /// is not a rank-1 vector of that same length,
    /// [`StridedError::OffsetOverflow`] when an element count or a layout
    /// span does not fit `usize`/`isize`, [`StridedError::ShapeMismatch`]
    /// when `dest_dims` differs from `operand_dims`,
    /// [`StridedError::NonInjectiveOutputLayout`] when the destination layout
    /// cannot be proven injective, and [`StridedError::InvalidAxis`] when
    /// an update extent exceeds its operand extent.
    // Dtype pair plus the operand, start, update and destination layouts: the plan key.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        dtype: KernelDType,
        index_dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        start_dims: &[usize],
        start_strides: &[isize],
        update_dims: &[usize],
        update_strides: &[isize],
        dest_dims: &[usize],
        dest_strides: &[isize],
    ) -> Result<Self> {
        check_index_dtype(index_dtype)?;
        check_gather_value_dtype(dtype)?;
        Ok(Self {
            dtype,
            index_dtype,
            plan: DynamicUpdateSlicePlan::compile(
                operand_dims,
                operand_strides,
                start_dims,
                start_strides,
                update_dims,
                update_strides,
                dest_dims,
                dest_strides,
            )?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn index_dtype(&self) -> KernelDType {
        self.index_dtype
    }

    #[inline]
    pub fn plan(&self) -> &DynamicUpdateSlicePlan {
        &self.plan
    }

    /// Execute a dynamic update slice into an erased output descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`,
    /// `update`, or `starts` does not carry its compiled dtype, and
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides. Starts are clamped to
    /// `operand_dims - update_dims`, so an out-of-range start is not an
    /// error, and the operand copy rejects everything above before it runs.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        update: &ErasedRawStridedRef<'_>,
        starts: &ErasedRawStridedRef<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.dtype, update.dtype())?;
        check_dtype(self.index_dtype, starts.dtype())?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => dispatch_dynamic_update_slice_index::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => dispatch_dynamic_update_slice_index::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => dispatch_dynamic_update_slice_index::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => dispatch_dynamic_update_slice_index::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => dispatch_dynamic_update_slice_index::<bool>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => dispatch_dynamic_update_slice_index::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => dispatch_dynamic_update_slice_index::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// On success, the copy phase initializes every reachable destination
    /// slot before the read-modify-write phase. Unreachable holes are neither
    /// read nor initialized. Validation errors before the copy leave the
    /// destination untouched; an error or panic after the copy may leave a
    /// mixture of old and new reachable values, all initialized and safely
    /// droppable.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`,
    /// `update`, or `starts` does not carry its compiled dtype,
    /// [`StridedError::OverlappingInputOutput`] when an input allocation
    /// overlaps the destination, [`StridedError::InvalidBoolByte`] when a
    /// `bool` operand or update holds a byte other than 0 or 1,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides. Every rejection above is returned before
    /// the operand copy runs.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        update: &ErasedRawStridedPtr<'_>,
        starts: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.dtype, update.dtype())?;
        check_dtype(self.index_dtype, starts.dtype())?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        validate_uninit_no_overlap(dest, update, 1)?;
        validate_uninit_no_overlap(dest, starts, 2)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:1364 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = &unsafe { operand.try_as_ref_after_no_overlap() }?;
        // SAFETY: as for `operand` above: `validate_uninit_no_overlap` checked `update` against
        // `dest` at erased.rs:1365, and the same allocation contract and exclusive `dest` borrow
        // apply.
        let update = &unsafe { update.try_as_ref_after_no_overlap() }?;
        // SAFETY: as for `operand` above: `validate_uninit_no_overlap` checked `starts` against
        // `dest` at erased.rs:1366, and the same allocation contract and exclusive `dest` borrow
        // apply.
        let starts = &unsafe { starts.try_as_ref_after_no_overlap() }?;
        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_dynamic_update_uninit_dispatch::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_dynamic_update_uninit_dispatch::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_dynamic_update_uninit_dispatch::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_dynamic_update_uninit_dispatch::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-bool")]
            KernelDType::Bool => execute_dynamic_update_uninit_dispatch::<bool>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_dynamic_update_uninit_dispatch::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_dynamic_update_uninit_dispatch::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                update,
                starts,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

impl ErasedScatterPlan {
    /// Validate and store an additive scatter plan for one value dtype, index dtype, and layout set.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::UnsupportedDType`] when `index_dtype` is not
    /// `i32`/`i64`, or `dtype` is `bool`,
    /// [`StridedError::StrideLengthMismatch`] when a stride list does not
    /// match its dimension list, [`StridedError::OffsetOverflow`] when an
    /// element count or a layout span does not fit `usize`/`isize`,
    /// [`StridedError::ShapeMismatch`] when `dest_dims` differs from
    /// `operand_dims` or an update batch extent differs from the index batch
    /// shape, [`StridedError::NonInjectiveOutputLayout`] when the destination
    /// layout cannot be proven injective, [`StridedError::InvalidAxis`] for a
    /// listed axis outside its rank, a repeating axis, an `index_vector_dim`
    /// beyond the index rank, or an update window extent exceeding its
    /// operand extent, and [`StridedError::RankMismatch`] for an index vector
    /// that does not match `spec.scatter_dims_to_operand_dims`, a
    /// wrong-length `spec.update_window_dims`, or an update batch rank that
    /// disagrees with the index batch shape.
    // Dtype pair plus the operand, index, update and destination layouts and the
    // scatter spec: the plan key.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        dtype: KernelDType,
        index_dtype: KernelDType,
        operand_dims: &[usize],
        operand_strides: &[isize],
        index_dims: &[usize],
        index_strides: &[isize],
        update_dims: &[usize],
        update_strides: &[isize],
        dest_dims: &[usize],
        dest_strides: &[isize],
        spec: ScatterSpec,
    ) -> Result<Self> {
        check_index_dtype(index_dtype)?;
        check_scatter_value_dtype(dtype)?;
        Ok(Self {
            dtype,
            index_dtype,
            plan: ScatterPlan::compile(
                operand_dims,
                operand_strides,
                index_dims,
                index_strides,
                update_dims,
                update_strides,
                dest_dims,
                dest_strides,
                spec,
            )?,
        })
    }

    #[inline]
    pub fn dtype(&self) -> KernelDType {
        self.dtype
    }

    #[inline]
    pub fn index_dtype(&self) -> KernelDType {
        self.index_dtype
    }

    #[inline]
    pub fn plan(&self) -> &ScatterPlan {
        &self.plan
    }

    /// Execute additive scatter into an erased output descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`,
    /// `scatter_indices`, or `updates` does not carry its compiled dtype,
    /// [`StridedError::PlanLayoutMismatch`] when a view does not carry its
    /// compiled extents and strides. Scatter indices are clamped into the
    /// operand window, so an out-of-range index is not an error, and the
    /// operand copy rejects everything above before it runs.
    pub fn execute(
        &self,
        dest: &mut ErasedRawStridedMut<'_>,
        operand: &ErasedRawStridedRef<'_>,
        scatter_indices: &ErasedRawStridedRef<'_>,
        updates: &ErasedRawStridedRef<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.dtype, updates.dtype())?;
        check_dtype(self.index_dtype, scatter_indices.dtype())?;

        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => dispatch_scatter_index::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => dispatch_scatter_index::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => dispatch_scatter_index::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => dispatch_scatter_index::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => dispatch_scatter_index::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => dispatch_scatter_index::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }

    /// On success, the copy phase initializes every reachable destination
    /// slot before the read-modify-write phase. Unreachable holes are neither
    /// read nor initialized. Validation errors before the copy leave the
    /// destination untouched; an error or panic after the copy may leave a
    /// mixture of old and new reachable values, all initialized and safely
    /// droppable.
    ///
    /// # Errors
    ///
    /// Returns [`StridedError::DTypeMismatch`] when `dest`, `operand`,
    /// `scatter_indices`, or `updates` does not carry its compiled dtype,
    /// [`StridedError::OverlappingInputOutput`] when an input allocation
    /// overlaps the destination, and [`StridedError::PlanLayoutMismatch`]
    /// when a view does not carry its compiled extents and strides. Every
    /// rejection above is returned before the operand copy runs.
    pub fn execute_uninit(
        &self,
        dest: &mut ErasedRawStridedUninitMut<'_>,
        operand: &ErasedRawStridedPtr<'_>,
        scatter_indices: &ErasedRawStridedPtr<'_>,
        updates: &ErasedRawStridedPtr<'_>,
        exec: Exec<'_>,
    ) -> Result<()> {
        check_dtype(self.dtype, dest.dtype())?;
        check_dtype(self.dtype, operand.dtype())?;
        check_dtype(self.dtype, updates.dtype())?;
        check_dtype(self.index_dtype, scatter_indices.dtype())?;
        validate_uninit_no_overlap(dest, operand, 0)?;
        validate_uninit_no_overlap(dest, scatter_indices, 1)?;
        validate_uninit_no_overlap(dest, updates, 2)?;
        // SAFETY: `try_as_ref_after_no_overlap` (strided-view/src/raw.rs:288) needs three things.
        // No mutable allocation may overlap `operand`'s byte extent: `dest` is the only one in
        // this call, and `validate_uninit_no_overlap` (strided-basic/src/erased_common.rs:18)
        // checked `operand` against it at erased.rs:1638 by comparing whole byte ranges
        // (`overlaps_uninit_mut`, strided-view/src/raw.rs:355). The allocation contract
        // `operand` was built under (strided-view/src/raw.rs:204) must still hold; that is the
        // obligation of whoever built `operand`. No conflicting access may happen while the
        // result is used: within this call the only writer is `dest`, which does not overlap, and
        // the `operand` contract (strided-view/src/raw.rs:212) rules out concurrent mutation from
        // outside.
        let operand = &unsafe { operand.try_as_ref_after_no_overlap() }?;
        // SAFETY: as for `operand` above: `validate_uninit_no_overlap` checked `scatter_indices`
        // against `dest` at erased.rs:1639, and the same allocation contract and exclusive `dest`
        // borrow apply.
        let scatter_indices = &unsafe { scatter_indices.try_as_ref_after_no_overlap() }?;
        // SAFETY: as for `operand` above: `validate_uninit_no_overlap` checked `updates` against
        // `dest` at erased.rs:1640, and the same allocation contract and exclusive `dest` borrow
        // apply.
        let updates = &unsafe { updates.try_as_ref_after_no_overlap() }?;
        match self.dtype {
            #[cfg(feature = "dtype-f32")]
            KernelDType::F32 => execute_scatter_uninit_dispatch::<f32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-f64")]
            KernelDType::F64 => execute_scatter_uninit_dispatch::<f64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-i32")]
            KernelDType::I32 => execute_scatter_uninit_dispatch::<i32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-i64")]
            KernelDType::I64 => execute_scatter_uninit_dispatch::<i64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-c32")]
            KernelDType::C32 => execute_scatter_uninit_dispatch::<Complex32>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            #[cfg(feature = "dtype-c64")]
            KernelDType::C64 => execute_scatter_uninit_dispatch::<Complex64>(
                &self.plan,
                self.index_dtype,
                dest,
                operand,
                scatter_indices,
                updates,
                exec,
            ),
            _ => Err(StridedError::UnsupportedDType {
                dtype: self.dtype.label(),
            }),
        }
    }
}

fn execute_one_shot_map<T: OneShotScalar>(
    op: ErasedMapOp,
    dest: &mut ErasedRawStridedMut<'_>,
    input: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()> {
    if !T::supports_map(op) {
        return Err(StridedError::UnsupportedOp {
            op: op.label(),
            dtype: T::one_shot_dtype_label(),
        });
    }
    let validated = strided_basic::execution::validate_destination_layout_without_alloc(
        dest.dims(),
        dest.strides(),
    )?;
    strided_basic::execution::ensure_same_shape(dest.dims(), input.dims())?;
    if dest.dims().contains(&0) {
        return Ok(());
    }

    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: `RawStridedMut::new_unchecked` (strided-view/src/raw.rs:1121) needs every index
    // reachable from `dest_offset` through `dest_dims`/`dest_strides` inside `dest_data`, and no
    // alias that breaks mutable access. When `dest` was built (`from_slice_mut`,
    // strided-view/src/raw.rs:591, or `from_raw_parts`, strided-view/src/raw.rs:646),
    // `validate_bounds` (strided-view/src/view.rs:187) checked exactly these dims, strides and
    // offset against its element count, `byte_len / size_of::<T>()`, which is the length
    // `data_as_mut` (strided-view/src/raw.rs:710) returns after checking the dtype. `data_as_mut`
    // reborrows the descriptor through `&mut self`, so `dest_data` is the only access to that
    // storage while `dest` lives.
    let mut dest =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    let input = erased_raw_ref::<T>(input)?;

    // The op is matched once here so each arm replays a loop whose closure
    // names a constant op. After inlining, `T::map` folds to one arithmetic
    // expression and the contiguous and threaded leaf loops can vectorize.
    macro_rules! replay {
        ($op:ident) => {
            // SAFETY: `map_raw_into_validated` (strided-basic/src/execution.rs:365) requires
            // three things. Every input shape matches the destination: `ensure_same_shape`
            // checked it at erased.rs:1738. `validated` belongs to this destination's geometry:
            // `validate_destination_layout_without_alloc` produced it at erased.rs:1734 from the
            // same `dest.dims()` and `dest.strides()` that `dest` was rebuilt with. Bounds and
            // aliasing hold throughout the replay: each descriptor is bounded as argued where it
            // is built above, `dest` is an exclusive reborrow, and the public entry rejected
            // input/output overlap before converting the inputs (erased.rs:89).
            unsafe {
                strided_basic::execution::map_raw_into_validated::<T, T, Identity>(
                    &mut dest,
                    &input,
                    |value| T::map(ErasedMapOp::$op, value),
                    validated,
                    exec,
                )
            }
        };
    }
    match op {
        ErasedMapOp::Negate => replay!(Negate),
        ErasedMapOp::Conj => replay!(Conj),
        ErasedMapOp::Abs => replay!(Abs),
        ErasedMapOp::Sign => replay!(Sign),
    }
}

fn execute_one_shot_map_with<D, A>(
    dest: &mut ErasedRawStridedMut<'_>,
    input: &ErasedRawStridedRef<'_>,
    map: impl Fn(A) -> D + Sync,
    exec: Exec<'_>,
) -> Result<()>
where
    D: Copy + Send + Sync + KernelStorageElement,
    A: Copy + Send + Sync + KernelStorageElement,
{
    let validated = strided_basic::execution::validate_destination_layout_without_alloc(
        dest.dims(),
        dest.strides(),
    )?;
    strided_basic::execution::ensure_same_shape(dest.dims(), input.dims())?;
    if dest.dims().contains(&0) {
        return Ok(());
    }
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<D>()?;
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    let input = erased_raw_ref::<A>(input)?;
    // SAFETY: `map_raw_into_validated` (strided-basic/src/execution.rs:365) requires three
    // things. Every input shape matches the destination: `ensure_same_shape` checked it at
    // erased.rs:1806. `validated` belongs to this destination's geometry:
    // `validate_destination_layout_without_alloc` produced it at erased.rs:1802 from the same
    // `dest.dims()` and `dest.strides()` that `dest` was rebuilt with. Bounds and aliasing hold
    // throughout the replay: each descriptor is bounded as argued where it is built above, `dest`
    // is an exclusive reborrow, and the public entry rejected input/output overlap before
    // converting the inputs (erased.rs:89).
    unsafe {
        strided_basic::execution::map_raw_into_validated::<D, A, Identity>(
            &mut dest, &input, map, validated, exec,
        )
    }
}

fn execute_one_shot_zip<T: OneShotScalar>(
    op: ErasedZipOp,
    dest: &mut ErasedRawStridedMut<'_>,
    lhs: &ErasedRawStridedRef<'_>,
    rhs: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()> {
    if !T::supports_zip(op) {
        return Err(StridedError::UnsupportedOp {
            op: op.label(),
            dtype: T::one_shot_dtype_label(),
        });
    }
    let validated = strided_basic::execution::validate_destination_layout_without_alloc(
        dest.dims(),
        dest.strides(),
    )?;
    strided_basic::execution::ensure_same_shape(dest.dims(), lhs.dims())?;
    strided_basic::execution::ensure_same_shape(dest.dims(), rhs.dims())?;
    if dest.dims().contains(&0) {
        return Ok(());
    }

    let lhs = erased_raw_ref::<T>(lhs)?;
    let rhs = erased_raw_ref::<T>(rhs)?;
    if matches!(op, ErasedZipOp::Divide | ErasedZipOp::Remainder)
        && T::INTEGER
        && raw_any(&rhs, T::is_zero)?
    {
        return Err(StridedError::IntegerDivisionByZero { op: op.label() });
    }
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    // The op is matched once here so each arm replays a loop whose closure
    // names a constant op; see `execute_one_shot_map`.
    macro_rules! replay {
        ($op:ident) => {
            // SAFETY: `zip_map2_raw_into_validated` (strided-basic/src/execution.rs:413) requires
            // three things. Every input shape matches the destination: `ensure_same_shape`
            // checked it at erased.rs:1852 and erased.rs:1853. `validated` belongs to this
            // destination's geometry: `validate_destination_layout_without_alloc` produced it at
            // erased.rs:1848 from the same `dest.dims()` and `dest.strides()` that `dest` was
            // rebuilt with. Bounds and aliasing hold throughout the replay: each descriptor is
            // bounded as argued where it is built above, `dest` is an exclusive reborrow, and the
            // public entry rejected input/output overlap before converting the inputs
            // (erased.rs:152, erased.rs:153).
            unsafe {
                strided_basic::execution::zip_map2_raw_into_validated::<
                    T,
                    T,
                    T,
                    Identity,
                    Identity,
                >(
                    &mut dest,
                    &lhs,
                    &rhs,
                    |lhs, rhs| T::zip(ErasedZipOp::$op, lhs, rhs),
                    validated, exec,
)
            }
        };
    }
    match op {
        ErasedZipOp::Add => replay!(Add),
        ErasedZipOp::Subtract => replay!(Subtract),
        ErasedZipOp::Multiply => replay!(Multiply),
        ErasedZipOp::Divide => replay!(Divide),
        ErasedZipOp::Remainder => replay!(Remainder),
        ErasedZipOp::Maximum => replay!(Maximum),
        ErasedZipOp::Minimum => replay!(Minimum),
    }
}

fn validate_no_overlap(
    dest: &ErasedRawStridedMut<'_>,
    input: &ErasedRawStridedPtr<'_>,
    input_index: usize,
) -> Result<()> {
    if input.overlaps_mut(dest)? {
        Err(StridedError::OverlappingInputOutput { input: input_index })
    } else {
        Ok(())
    }
}

trait OneShotScalar: Copy + Send + Sync + KernelStorageElement + 'static {
    const INTEGER: bool = false;
    fn is_zero(_value: Self) -> bool {
        false
    }
    fn one_shot_dtype_label() -> &'static str;
    fn supports_map(op: ErasedMapOp) -> bool;
    fn supports_zip(op: ErasedZipOp) -> bool;
    fn map(op: ErasedMapOp, value: Self) -> Self;
    fn zip(op: ErasedZipOp, lhs: Self, rhs: Self) -> Self;
    /// `minimum(hi, maximum(lo, x))`, the composition clamp promises.
    #[inline(always)]
    fn clamp(x: Self, lo: Self, hi: Self) -> Self {
        let raised = Self::zip(ErasedZipOp::Maximum, lo, x);
        Self::zip(ErasedZipOp::Minimum, hi, raised)
    }
}

macro_rules! impl_real_one_shot_scalar {
    ($ty:ty, $label:literal) => {
        impl OneShotScalar for $ty {
            fn one_shot_dtype_label() -> &'static str {
                $label
            }

            fn supports_map(_op: ErasedMapOp) -> bool {
                true
            }

            fn supports_zip(_op: ErasedZipOp) -> bool {
                true
            }

            #[inline(always)]
            fn map(op: ErasedMapOp, value: Self) -> Self {
                match op {
                    ErasedMapOp::Negate => -value,
                    ErasedMapOp::Conj => value,
                    ErasedMapOp::Abs => value.abs(),
                    ErasedMapOp::Sign => {
                        if value == 0.0 {
                            0.0
                        } else {
                            value.signum()
                        }
                    }
                }
            }

            #[inline(always)]
            fn zip(op: ErasedZipOp, lhs: Self, rhs: Self) -> Self {
                match op {
                    ErasedZipOp::Add => lhs + rhs,
                    ErasedZipOp::Subtract => lhs - rhs,
                    ErasedZipOp::Multiply => lhs * rhs,
                    ErasedZipOp::Divide => lhs / rhs,
                    ErasedZipOp::Remainder => lhs % rhs,
                    // Shared NaN-propagating selects, so the fused path
                    // cannot drift from the ordinary binary kernel.
                    ErasedZipOp::Maximum => strided_basic::nan_propagating_maximum(lhs, rhs),
                    ErasedZipOp::Minimum => strided_basic::nan_propagating_minimum(lhs, rhs),
                }
            }

            // Same result as the default composition: any NaN operand gives
            // the canonical NaN and ties return the bound. Testing NaN once
            // over the three operands, instead of once per step, keeps the
            // loop at memory bandwidth.
            #[inline(always)]
            fn clamp(x: Self, lo: Self, hi: Self) -> Self {
                let raised = if lo >= x { lo } else { x };
                let lowered = if hi <= raised { hi } else { raised };
                if x.is_nan() | lo.is_nan() | hi.is_nan() {
                    <$ty>::NAN
                } else {
                    lowered
                }
            }
        }
    };
}

macro_rules! impl_integer_one_shot_scalar {
    ($ty:ty, $label:literal) => {
        impl OneShotScalar for $ty {
            const INTEGER: bool = true;

            fn is_zero(value: Self) -> bool {
                value == 0
            }
            fn one_shot_dtype_label() -> &'static str {
                $label
            }

            fn supports_map(_op: ErasedMapOp) -> bool {
                true
            }

            fn supports_zip(_op: ErasedZipOp) -> bool {
                true
            }

            #[inline(always)]
            fn map(op: ErasedMapOp, value: Self) -> Self {
                match op {
                    ErasedMapOp::Negate => value.wrapping_neg(),
                    ErasedMapOp::Conj => value,
                    ErasedMapOp::Abs => value.wrapping_abs(),
                    ErasedMapOp::Sign => value.signum(),
                }
            }

            #[inline(always)]
            fn zip(op: ErasedZipOp, lhs: Self, rhs: Self) -> Self {
                match op {
                    ErasedZipOp::Add => lhs.wrapping_add(rhs),
                    ErasedZipOp::Subtract => lhs.wrapping_sub(rhs),
                    ErasedZipOp::Multiply => lhs.wrapping_mul(rhs),
                    ErasedZipOp::Maximum => lhs.max(rhs),
                    ErasedZipOp::Minimum => lhs.min(rhs),
                    ErasedZipOp::Divide => lhs.wrapping_div(rhs),
                    ErasedZipOp::Remainder => lhs.wrapping_rem(rhs),
                }
            }
        }
    };
}

macro_rules! impl_complex_one_shot_scalar {
    ($ty:ty, $label:literal, $div:path) => {
        impl OneShotScalar for $ty {
            fn one_shot_dtype_label() -> &'static str {
                $label
            }

            fn supports_map(_op: ErasedMapOp) -> bool {
                true
            }

            fn supports_zip(op: ErasedZipOp) -> bool {
                !matches!(
                    op,
                    ErasedZipOp::Remainder | ErasedZipOp::Maximum | ErasedZipOp::Minimum
                )
            }

            #[inline(always)]
            fn map(op: ErasedMapOp, value: Self) -> Self {
                match op {
                    ErasedMapOp::Negate => -value,
                    ErasedMapOp::Conj => value.conj(),
                    ErasedMapOp::Abs => Self::new(value.norm(), 0.0),
                    ErasedMapOp::Sign => {
                        if value.re == 0.0 && value.im == 0.0 {
                            Self::new(0.0, 0.0)
                        } else {
                            // Divide the components by the real modulus: complex
                            // division squares the divisor's components, which
                            // underflows for tiny magnitudes such as 1e-200 in
                            // f64 and yields NaN instead of the unit phase.
                            let norm = value.norm();
                            Self::new(value.re / norm, value.im / norm)
                        }
                    }
                }
            }

            #[inline(always)]
            fn zip(op: ErasedZipOp, lhs: Self, rhs: Self) -> Self {
                match op {
                    ErasedZipOp::Add => lhs + rhs,
                    ErasedZipOp::Subtract => lhs - rhs,
                    ErasedZipOp::Multiply => lhs * rhs,
                    ErasedZipOp::Divide => $div(lhs, rhs),
                    ErasedZipOp::Remainder | ErasedZipOp::Maximum | ErasedZipOp::Minimum => {
                        unreachable!("unsupported complex one-shot op")
                    }
                }
            }
        }
    };
}

impl_real_one_shot_scalar!(f32, "f32");

impl_real_one_shot_scalar!(f64, "f64");

impl_integer_one_shot_scalar!(i32, "i32");

impl_integer_one_shot_scalar!(i64, "i64");

impl_complex_one_shot_scalar!(Complex32, "c32", strided_basic::robust_complex_divide_f32);

impl_complex_one_shot_scalar!(Complex64, "c64", strided_basic::robust_complex_divide_f64);

impl OneShotScalar for bool {
    fn one_shot_dtype_label() -> &'static str {
        "bool"
    }

    fn supports_map(op: ErasedMapOp) -> bool {
        matches!(op, ErasedMapOp::Conj)
    }

    fn supports_zip(_op: ErasedZipOp) -> bool {
        false
    }

    fn map(op: ErasedMapOp, value: Self) -> Self {
        match op {
            ErasedMapOp::Conj => value,
            _ => unreachable!("unsupported bool one-shot op"),
        }
    }

    fn zip(_op: ErasedZipOp, _lhs: Self, _rhs: Self) -> Self {
        unreachable!("unsupported bool one-shot op")
    }
}

fn erased_raw_ref<'a, T: KernelStorageElement>(
    src: &'a ErasedRawStridedRef<'a>,
) -> Result<RawStridedRef<'a, T>> {
    let data = src.data_as::<T>()?;
    // SAFETY: `RawStridedRef::new_unchecked` (strided-view/src/raw.rs:1002) needs every index
    // reachable from `src.offset()` through `src.dims()`/`src.strides()` inside `data`. When
    // `src` was built (`from_slice`, strided-view/src/raw.rs:420, or `from_raw_parts`,
    // strided-view/src/raw.rs:473, which `try_as_ref_after_no_overlap` also uses),
    // `validate_bounds` (strided-view/src/view.rs:187) checked exactly these dims, strides and
    // offset against its element count, `byte_len / size_of::<T>()`. `data_as::<T>`
    // (strided-view/src/raw.rs:503) checked that the descriptor's dtype is `T` and returns
    // exactly that many elements.
    Ok(unsafe { RawStridedRef::new_unchecked(data, src.dims(), src.strides(), src.offset()) })
}

fn map_output_dtype(dtype: KernelDType, op: ErasedMapOp) -> Result<KernelDType> {
    match (dtype, op) {
        (KernelDType::C32, ErasedMapOp::Abs) => Ok(KernelDType::F32),
        (KernelDType::C64, ErasedMapOp::Abs) => Ok(KernelDType::F64),
        (KernelDType::Bool, ErasedMapOp::Conj) => Ok(KernelDType::Bool),
        (KernelDType::Bool, _) => Err(StridedError::UnsupportedOp {
            op: op.label(),
            dtype: dtype.label(),
        }),
        _ => Ok(dtype),
    }
}

fn is_contiguous_layout(dims: &[usize], strides: &[isize]) -> bool {
    if dims.len() != strides.len() {
        return false;
    }
    let col_major = dims
        .iter()
        .zip(strides)
        .try_fold(1isize, |expected, (&dim, &stride)| {
            if dim <= 1 {
                Some(expected)
            } else if stride == expected {
                Some(expected.saturating_mul(dim as isize))
            } else {
                None
            }
        })
        .is_some();
    if col_major {
        return true;
    }
    dims.iter()
        .rev()
        .zip(strides.iter().rev())
        .try_fold(1isize, |expected, (&dim, &stride)| {
            if dim <= 1 {
                Some(expected)
            } else if stride == expected {
                Some(expected.saturating_mul(dim as isize))
            } else {
                None
            }
        })
        .is_some()
}

/// Fold `predicate` over a contiguous run without an early exit so LLVM can
/// vectorize it; returns whether any element matched.
#[inline]
fn raw_any_slice<T: Copy>(slice: &[T], predicate: impl Fn(T) -> bool) -> bool {
    slice
        .iter()
        .fold(false, |any, &value| any | predicate(value))
}

fn raw_any<T: Copy>(
    src: &RawStridedRef<'_, T>,
    predicate: impl Fn(T) -> bool + Copy,
) -> Result<bool> {
    let total = src
        .dims()
        .iter()
        .try_fold(1usize, |total, &dim| total.checked_mul(dim))
        .ok_or(StridedError::OffsetOverflow)?;
    if total == 0 {
        return Ok(false);
    }

    if is_contiguous_layout(src.dims(), src.strides()) {
        let start = usize::try_from(src.offset()).map_err(|_| StridedError::OffsetOverflow)?;
        let end = start
            .checked_add(total)
            .ok_or(StridedError::OffsetOverflow)?;
        let slice = src
            .data()
            .get(start..end)
            .ok_or(StridedError::OffsetOverflow)?;
        return Ok(raw_any_slice(slice, predicate));
    }

    let rank = src.dims().len();
    if rank <= RAW_FUSED_RANK_LIMIT {
        let mut coordinates = [0usize; RAW_FUSED_RANK_LIMIT];
        let mut resets = [0isize; RAW_FUSED_RANK_LIMIT];
        raw_any_odometer(
            src,
            predicate,
            &mut coordinates[..rank],
            &mut resets[..rank],
        )
    } else {
        // Ranks above the fused limit keep the same incremental-offset
        // odometer; only the cursor storage moves to the heap.
        let mut coordinates = vec![0usize; rank];
        let mut resets = vec![0isize; rank];
        raw_any_odometer(src, predicate, &mut coordinates, &mut resets)
    }
}

fn raw_any_odometer<T: Copy>(
    src: &RawStridedRef<'_, T>,
    predicate: impl Fn(T) -> bool + Copy,
    coordinates: &mut [usize],
    resets: &mut [isize],
) -> Result<bool> {
    let dims = src.dims();
    let strides = src.strides();
    // INVARIANT: the caller rejected empty extents, so every `dim - 1` is valid.
    // (`raw_any` returns early for a zero element count.)
    for axis in 0..dims.len() {
        let last = isize::try_from(dims[axis] - 1).map_err(|_| StridedError::OffsetOverflow)?;
        resets[axis] = strides[axis]
            .checked_mul(last)
            .and_then(isize::checked_neg)
            .ok_or(StridedError::OffsetOverflow)?;
    }

    let mut offset = src.offset();
    let mut any = false;
    loop {
        // SAFETY: every `RawStridedRef` keeps its reachable offsets inside `data`:
        // `RawStridedRef::new` checks them and `new_unchecked` (strided-view/src/raw.rs:1002)
        // makes them the caller's contract. Here `src` comes from `erased_raw_ref` (the only
        // caller, `raw_any`, runs at erased.rs:1862), whose proof is at erased.rs:2148. The
        // odometer keeps `coordinates[axis] < dims[axis]` and moves `offset` by whole strides, so
        // `offset` is always `src.offset()` plus the offset of a reachable index.
        any |= predicate(unsafe { *src.data().as_ptr().offset(offset) });

        let mut axis = 0;
        while axis < dims.len() && coordinates[axis] == dims[axis] - 1 {
            axis += 1;
        }
        if axis == dims.len() {
            return Ok(any);
        }
        for reset_axis in 0..axis {
            coordinates[reset_axis] = 0;
            offset = offset
                .checked_add(resets[reset_axis])
                .ok_or(StridedError::OffsetOverflow)?;
        }
        coordinates[axis] = coordinates[axis]
            .checked_add(1)
            .ok_or(StridedError::OffsetOverflow)?;
        offset = offset
            .checked_add(strides[axis])
            .ok_or(StridedError::OffsetOverflow)?;
    }
}

fn check_index_dtype(dtype: KernelDType) -> Result<()> {
    match dtype {
        KernelDType::I32 | KernelDType::I64 => Ok(()),
        _ => Err(StridedError::UnsupportedDType {
            dtype: dtype.label(),
        }),
    }
}

fn check_gather_value_dtype(dtype: KernelDType) -> Result<()> {
    match dtype {
        KernelDType::F32
        | KernelDType::F64
        | KernelDType::I32
        | KernelDType::I64
        | KernelDType::Bool
        | KernelDType::C32
        | KernelDType::C64 => Ok(()),
        _ => Err(StridedError::UnsupportedDType {
            dtype: dtype.label(),
        }),
    }
}

fn check_scatter_value_dtype(dtype: KernelDType) -> Result<()> {
    match dtype {
        KernelDType::F32
        | KernelDType::F64
        | KernelDType::I32
        | KernelDType::I64
        | KernelDType::C32
        | KernelDType::C64 => Ok(()),
        _ => Err(StridedError::UnsupportedDType {
            dtype: dtype.label(),
        }),
    }
}

fn validate_scalar_bytes(dtype: KernelDType, bytes: &[u8]) -> Result<()> {
    let element_size = dtype.size_of();
    if bytes.len() != element_size {
        return Err(StridedError::ByteLengthMismatch {
            dtype: dtype.label(),
            byte_len: bytes.len(),
            element_size,
        });
    }
    if dtype.requires_valid_byte_values() {
        if let Some(&value) = bytes.iter().find(|&&value| value > 1) {
            return Err(StridedError::InvalidBoolByte { value });
        }
    }
    Ok(())
}

fn execute_slice<T>(
    plan: &SlicePlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute(&mut dest_ref, &operand_ref, exec)
}

fn execute_gather_uninit_dispatch<T>(
    plan: &GatherPlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    start_indices: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            execute_gather_uninit::<T, i32>(plan, index_dtype, dest, operand, start_indices, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            execute_gather_uninit::<T, i64>(plan, index_dtype, dest, operand, start_indices, exec)
        }
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_gather_uninit<T, I>(
    plan: &GatherPlan,
    _index_dtype: KernelDType,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    start_indices: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let index_data = start_indices.data_as::<I>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `start_indices` checked these dims,
    // strides and offset with `validate_bounds` when it was built, and `data_as` returned its
    // whole element count.
    let index_ref = unsafe {
        RawStridedRef::new_unchecked(
            index_data,
            start_indices.dims(),
            start_indices.strides(),
            start_indices.offset(),
        )
    };
    // SAFETY: `RawStridedMut::new_unchecked` (strided-view/src/raw.rs:1121) needs every index
    // reachable from `dest_offset` through `dest_dims`/`dest_strides` inside `dest_data`, and no
    // alias that breaks mutable access. When `dest` was built (`from_uninit_slice`,
    // strided-view/src/raw.rs:794, or `from_raw_parts`, strided-view/src/raw.rs:850),
    // `validate_bounds` (strided-view/src/view.rs:187) checked exactly these dims, strides and
    // offset against its slot count, `byte_len / size_of::<T>()`, which is the length
    // `data_as_uninit_mut` (strided-view/src/raw.rs:882) returns after checking the dtype.
    // `data_as_uninit_mut` reborrows the descriptor through `&mut self`, so `dest_data` is the
    // only access to those `MaybeUninit<T>` slots while `dest` lives.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    // SAFETY: `gather_into_uninit` (strided-basic/src/execution.rs:553) requires overlap rejected
    // before the input references existed, live descriptor contracts, and no initialized
    // reference to the output. This function is reached only from
    // `ErasedGatherPlan::execute_uninit` (through its dispatch helper), which rejected every
    // input/output overlap before converting the inputs (last check at erased.rs:845). The
    // descriptors stay borrowed for the call, and `dest_data` is `&mut [MaybeUninit<T>]`, so no
    // initialized reference to the output is formed.
    unsafe {
        strided_basic::execution::gather_into_uninit(
            plan,
            &mut dest_ref,
            &operand_ref,
            &index_ref,
            exec,
        )
    }
}

fn execute_dynamic_slice_uninit_dispatch<T>(
    plan: &DynamicSlicePlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            execute_dynamic_slice_uninit::<T, i32>(plan, dest, operand, starts, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            execute_dynamic_slice_uninit::<T, i64>(plan, dest, operand, starts, exec)
        }
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_dynamic_slice_uninit<T, I>(
    plan: &DynamicSlicePlan,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let starts_data = starts.data_as::<I>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `starts` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let starts_ref = unsafe {
        RawStridedRef::new_unchecked(
            starts_data,
            starts.dims(),
            starts.strides(),
            starts.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_gather_uninit` (erased.rs:2412): `dest`'s construction
    // ran `validate_bounds` over these dims, strides and offset, and `data_as_uninit_mut` hands
    // out the only access to its slots.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    // SAFETY: `dynamic_slice_into_uninit` (strided-basic/src/execution.rs:603) requires overlap
    // rejected before the input references existed, live descriptor contracts, and no initialized
    // reference to the output. This function is reached only from
    // `ErasedDynamicSlicePlan::execute_uninit` (through its dispatch helper), which rejected
    // every input/output overlap before converting the inputs (last check at erased.rs:1099). The
    // descriptors stay borrowed for the call, and `dest_data` is `&mut [MaybeUninit<T>]`, so no
    // initialized reference to the output is formed.
    unsafe {
        strided_basic::execution::dynamic_slice_into_uninit(
            plan,
            &mut dest_ref,
            &operand_ref,
            &starts_ref,
            exec,
        )
    }
}

fn execute_dynamic_update_uninit_dispatch<T>(
    plan: &DynamicUpdateSlicePlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    update: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            execute_dynamic_update_uninit::<T, i32>(plan, dest, operand, update, starts, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            execute_dynamic_update_uninit::<T, i64>(plan, dest, operand, update, starts, exec)
        }
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_dynamic_update_uninit<T, I>(
    plan: &DynamicUpdateSlicePlan,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    update: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let update_data = update.data_as::<T>()?;
    let starts_data = starts.data_as::<I>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `update` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let update_ref = unsafe {
        RawStridedRef::new_unchecked(
            update_data,
            update.dims(),
            update.strides(),
            update.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `starts` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let starts_ref = unsafe {
        RawStridedRef::new_unchecked(
            starts_data,
            starts.dims(),
            starts.strides(),
            starts.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_gather_uninit` (erased.rs:2412): `dest`'s construction
    // ran `validate_bounds` over these dims, strides and offset, and `data_as_uninit_mut` hands
    // out the only access to its slots.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    // SAFETY: `dynamic_update_into_uninit` (strided-basic/src/execution.rs:651) requires overlap
    // rejected before the input references existed, live descriptor contracts, and no initialized
    // reference to the output. This function is reached only from
    // `ErasedDynamicUpdateSlicePlan::execute_uninit` (through its dispatch helper), which
    // rejected every input/output overlap before converting the inputs (last check at
    // erased.rs:1366). The descriptors stay borrowed for the call, and `dest_data` is `&mut
    // [MaybeUninit<T>]`, so no initialized reference to the output is formed.
    unsafe {
        strided_basic::execution::dynamic_update_into_uninit(
            plan,
            &mut dest_ref,
            &operand_ref,
            &update_ref,
            &starts_ref,
            exec,
        )
    }
}

// Dtype plus the operand, index, update and destination layouts: the dispatch key. The
// combine is `ScatterScalar::wrapping_add`, the one `ScatterPlan::execute` uses.
#[allow(clippy::too_many_arguments)]
fn execute_scatter_uninit_dispatch<T>(
    plan: &ScatterPlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    scatter_indices: &ErasedRawStridedRef<'_>,
    updates: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: ScatterScalar + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            execute_scatter_uninit::<T, i32>(plan, dest, operand, scatter_indices, updates, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            execute_scatter_uninit::<T, i64>(plan, dest, operand, scatter_indices, updates, exec)
        }
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_scatter_uninit<T, I>(
    plan: &ScatterPlan,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    scatter_indices: &ErasedRawStridedRef<'_>,
    updates: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: ScatterScalar + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let indices = scatter_indices;
    let operand_data = operand.data_as::<T>()?;
    let index_data = indices.data_as::<I>()?;
    let update_data = updates.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `scatter_indices` checked these dims,
    // strides and offset with `validate_bounds` when it was built, and `data_as` returned its
    // whole element count.
    let index_ref = unsafe {
        RawStridedRef::new_unchecked(
            index_data,
            indices.dims(),
            indices.strides(),
            indices.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `updates` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let update_ref = unsafe {
        RawStridedRef::new_unchecked(
            update_data,
            updates.dims(),
            updates.strides(),
            updates.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_gather_uninit` (erased.rs:2412): `dest`'s construction
    // ran `validate_bounds` over these dims, strides and offset, and `data_as_uninit_mut` hands
    // out the only access to its slots.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    // SAFETY: `scatter_into_uninit` (strided-basic/src/execution.rs:705) requires overlap
    // rejected before the input references existed, live descriptor contracts, and no initialized
    // reference to the output. This function is reached only from
    // `ErasedScatterPlan::execute_uninit` (through its dispatch helper), which rejected every
    // input/output overlap before converting the inputs (last check at erased.rs:1640). The
    // descriptors stay borrowed for the call, and `dest_data` is `&mut [MaybeUninit<T>]`, so no
    // initialized reference to the output is formed.
    unsafe {
        strided_basic::execution::scatter_into_uninit(
            plan,
            &mut dest_ref,
            &operand_ref,
            &index_ref,
            &update_ref,
            <T as ScatterScalar>::wrapping_add,
            exec,
        )
    }
}

fn execute_slice_uninit<T>(
    plan: &SlicePlan,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_gather_uninit` (erased.rs:2412): `dest`'s construction
    // ran `validate_bounds` over these dims, strides and offset, and `data_as_uninit_mut` hands
    // out the only access to its slots.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute_uninit(&mut dest_ref, &operand_ref, exec)
}

fn execute_reverse<T>(
    plan: &ReversePlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute(&mut dest_ref, &operand_ref, exec)
}

fn execute_reverse_uninit<T>(
    plan: &ReversePlan,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_gather_uninit` (erased.rs:2412): `dest`'s construction
    // ran `validate_bounds` over these dims, strides and offset, and `data_as_uninit_mut` hands
    // out the only access to its slots.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute_uninit(&mut dest_ref, &operand_ref, exec)
}

fn execute_pad<T>(
    plan: &PadPlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    fill: &[u8],
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    let fill = read_unaligned_scalar::<T>(fill);
    let operand_data = operand.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute(&mut dest_ref, &operand_ref, fill, exec)
}

fn execute_pad_uninit<T>(
    plan: &PadPlan,
    dest: &mut ErasedRawStridedUninitMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    fill: &[u8],
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    let fill = read_unaligned_scalar::<T>(fill);
    let operand_data = operand.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_uninit_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_gather_uninit` (erased.rs:2412): `dest`'s construction
    // ran `validate_bounds` over these dims, strides and offset, and `data_as_uninit_mut` hands
    // out the only access to its slots.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute_uninit(&mut dest_ref, &operand_ref, fill, exec)
}

fn dispatch_gather_index<T>(
    plan: &GatherPlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    start_indices: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => execute_gather::<T, i32>(plan, dest, operand, start_indices, exec),
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => execute_gather::<T, i64>(plan, dest, operand, start_indices, exec),
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_gather<T, I>(
    plan: &GatherPlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    start_indices: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let index_data = start_indices.data_as::<I>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `start_indices` checked these dims,
    // strides and offset with `validate_bounds` when it was built, and `data_as` returned its
    // whole element count.
    let index_ref = unsafe {
        RawStridedRef::new_unchecked(
            index_data,
            start_indices.dims(),
            start_indices.strides(),
            start_indices.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute(&mut dest_ref, &operand_ref, &index_ref, exec)
}

fn dispatch_dynamic_slice_index<T>(
    plan: &DynamicSlicePlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => execute_dynamic_slice::<T, i32>(plan, dest, operand, starts, exec),
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => execute_dynamic_slice::<T, i64>(plan, dest, operand, starts, exec),
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_dynamic_slice<T, I>(
    plan: &DynamicSlicePlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let start_data = starts.data_as::<I>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `starts` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let start_ref = unsafe {
        RawStridedRef::new_unchecked(start_data, starts.dims(), starts.strides(), starts.offset())
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute(&mut dest_ref, &operand_ref, &start_ref, exec)
}

fn dispatch_dynamic_update_slice_index<T>(
    plan: &DynamicUpdateSlicePlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    update: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            execute_dynamic_update_slice::<T, i32>(plan, dest, operand, update, starts, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            execute_dynamic_update_slice::<T, i64>(plan, dest, operand, update, starts, exec)
        }
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_dynamic_update_slice<T, I>(
    plan: &DynamicUpdateSlicePlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    update: &ErasedRawStridedRef<'_>,
    starts: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: Copy + Send + Sync + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let update_data = update.data_as::<T>()?;
    let start_data = starts.data_as::<I>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `update` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let update_ref = unsafe {
        RawStridedRef::new_unchecked(
            update_data,
            update.dims(),
            update.strides(),
            update.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `starts` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let start_ref = unsafe {
        RawStridedRef::new_unchecked(start_data, starts.dims(), starts.strides(), starts.offset())
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    plan.execute(&mut dest_ref, &operand_ref, &update_ref, &start_ref, exec)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_scatter_index<T>(
    plan: &ScatterPlan,
    index_dtype: KernelDType,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    scatter_indices: &ErasedRawStridedRef<'_>,
    updates: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: ScatterScalar + KernelStorageElement,
{
    match index_dtype {
        #[cfg(feature = "dtype-i32")]
        KernelDType::I32 => {
            execute_scatter::<T, i32>(plan, dest, operand, scatter_indices, updates, exec)
        }
        #[cfg(feature = "dtype-i64")]
        KernelDType::I64 => {
            execute_scatter::<T, i64>(plan, dest, operand, scatter_indices, updates, exec)
        }
        _ => Err(StridedError::UnsupportedDType {
            dtype: index_dtype.label(),
        }),
    }
}

fn execute_scatter<T, I>(
    plan: &ScatterPlan,
    dest: &mut ErasedRawStridedMut<'_>,
    operand: &ErasedRawStridedRef<'_>,
    scatter_indices: &ErasedRawStridedRef<'_>,
    updates: &ErasedRawStridedRef<'_>,
    exec: Exec<'_>,
) -> Result<()>
where
    T: ScatterScalar + KernelStorageElement,
    I: GatherIndex + KernelStorageElement,
{
    let operand_data = operand.data_as::<T>()?;
    let index_data = scatter_indices.data_as::<I>()?;
    let update_data = updates.data_as::<T>()?;
    let dest_dims = dest.dims();
    let dest_strides = dest.strides();
    let dest_offset = dest.offset();
    let dest_data = dest.data_as_mut::<T>()?;
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `operand` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let operand_ref = unsafe {
        RawStridedRef::new_unchecked(
            operand_data,
            operand.dims(),
            operand.strides(),
            operand.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `scatter_indices` checked these dims,
    // strides and offset with `validate_bounds` when it was built, and `data_as` returned its
    // whole element count.
    let index_ref = unsafe {
        RawStridedRef::new_unchecked(
            index_data,
            scatter_indices.dims(),
            scatter_indices.strides(),
            scatter_indices.offset(),
        )
    };
    // SAFETY: as in `erased_raw_ref` (erased.rs:2148): `updates` checked these dims, strides and
    // offset with `validate_bounds` when it was built, and `data_as` returned its whole element
    // count.
    let update_ref = unsafe {
        RawStridedRef::new_unchecked(
            update_data,
            updates.dims(),
            updates.strides(),
            updates.offset(),
        )
    };
    // SAFETY: as for `dest` in `execute_one_shot_map` (erased.rs:1747): `dest`'s construction ran
    // `validate_bounds` over these dims, strides and offset, and `data_as_mut` hands out the only
    // access to its storage.
    let mut dest_ref =
        unsafe { RawStridedMut::new_unchecked(dest_data, dest_dims, dest_strides, dest_offset) };
    // The typed entry itself, so the erased and typed initialized scatter share one combine
    // (`ScatterScalar::wrapping_add`).
    plan.execute(&mut dest_ref, &operand_ref, &index_ref, &update_ref, exec)
}

fn read_unaligned_scalar<T>(bytes: &[u8]) -> T
where
    T: Copy,
{
    // SAFETY: `read_unaligned` needs `size_of::<T>()` readable bytes and, for the value, a valid
    // bit pattern of `T`; it accepts any alignment. Both callers, `execute_pad` and
    // `execute_pad_uninit`, run only after `ErasedPadPlan::execute`/`execute_uninit` called
    // `validate_scalar_bytes` (erased.rs:2298) at erased.rs:549 and erased.rs:594. It checks
    // that `fill.len()` is the dtype's size, which is `size_of::<T>()` for the `T` each match arm
    // picks, and rejects bool bytes other than 0 or 1; the other dtypes accept any bit pattern.
    // This safe helper depends on that validation: a shorter slice would be read out of bounds.
    unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    fn assert_visits_every_element(
        data: &[i32],
        dims: &[usize],
        strides: &[isize],
        offset: isize,
        total: usize,
        expected_any: bool,
    ) {
        let src = RawStridedRef::new(data, dims, strides, offset).unwrap();
        let visits = Cell::new(0usize);
        let predicate = |value: i32| {
            visits.set(visits.get() + 1);
            value == 0
        };
        assert_eq!(raw_any(&src, predicate).unwrap(), expected_any);
        assert_eq!(visits.get(), total);
    }

    #[test]
    fn raw_any_visits_every_element_without_early_exit() {
        // Contiguous col-major, zero at the first element.
        let col_major = [0i32, 2, 3, 4, 5, 6];
        assert_visits_every_element(&col_major, &[2, 3], &[1, 2], 0, 6, true);
        // Contiguous row-major, zero at the first element.
        assert_visits_every_element(&col_major, &[2, 3], &[3, 1], 0, 6, true);
        // Contiguous with a nonzero origin and zeros in storage outside the view.
        let padded = [0i32, 1, 2, 3, 4, 0];
        assert_visits_every_element(&padded, &[2, 2], &[1, 2], 1, 4, false);
        let padded_zero = [9i32, 0, 2, 3, 4, 9];
        assert_visits_every_element(&padded_zero, &[2, 2], &[1, 2], 1, 4, true);
        // Singleton axes ignore their stride in contiguity detection.
        assert_visits_every_element(&padded, &[2, 1, 2], &[1, 99, 2], 1, 4, false);
        // Non-contiguous with holes, zero at the first reachable element.
        let holed = [0i32, 9, 2, 9, 3, 9, 4, 9, 5, 9, 6];
        assert_visits_every_element(&holed, &[2, 3], &[2, 4], 0, 6, true);
        // Rank 9 non-contiguous uses the heap odometer.
        let high_rank = [0i32; 1024];
        let dims = [2usize; 9];
        let strides = [2isize, 4, 8, 16, 32, 64, 128, 256, 512];
        assert_visits_every_element(&high_rank, &dims, &strides, 0, 512, true);

        // A scan without zeros still visits every element and reports false.
        let nonzero = [1i32, 2, 3, 4, 5, 6];
        assert_visits_every_element(&nonzero, &[2, 3], &[1, 2], 0, 6, false);
        let holed_nonzero = [1i32, 9, 2, 9, 3, 9, 4, 9, 5, 9, 6];
        assert_visits_every_element(&holed_nonzero, &[2, 3], &[2, 4], 0, 6, false);
        let high_rank = [1i32; 1024];
        assert_visits_every_element(&high_rank, &dims, &strides, 0, 512, false);
    }
}
