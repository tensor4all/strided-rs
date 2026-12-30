//! Runtime-DAG fused elementwise kernels.

use core::mem::MaybeUninit;
use strided_basic::execution::validate_destination_layout;
#[cfg(test)]
use strided_basic::execution::{is_injective_layout, validate_destination_layout_without_alloc};

use crate::{Result, StridedError, StridedView, StridedViewMut};
use strided_basic::execution::{
    build_plan_fused, build_plan_fused_small, ensure_same_shape, for_each_inner_block_preordered,
    SMALL_TENSOR_THRESHOLD,
};
use strided_basic::execution::{compute_costs, mapreduce_threaded, parallel_width, KernelClass};
use strided_basic::execution::{
    map_into_validated, zip_map2_into_validated, zip_map3_into_validated, zip_map4_into_validated,
    ValidatedDestinationLayout,
};
use strided_basic::Exec;

mod chunk;

/// RAII owner of the initialized prefix of a stack buffer of destination
/// views.
///
/// Used by the erased multi-output entry points so their stack-buffer cast stays
/// out of the erased raw-boundary modules. Dropping the guard drops exactly the
/// initialized prefix, so a rank above `INLINE_RANK` does not leak every
/// destination's boxed metadata on success, error, or unwind.
pub(crate) struct InitializedViewsMut<'a, T> {
    storage: *mut MaybeUninit<StridedViewMut<'a, T>>,
    len: usize,
}

impl<'a, T> InitializedViewsMut<'a, T> {
    /// # Safety
    /// `storage` must point to at least `OPERAND_CAP` writable slots that stay
    /// valid until the guard is dropped.
    pub(crate) unsafe fn new(storage: *mut MaybeUninit<StridedViewMut<'a, T>>) -> Self {
        Self { storage, len: 0 }
    }

    /// Write the next initialized view into the prefix.
    pub(crate) fn push(&mut self, view: StridedViewMut<'a, T>) {
        debug_assert!(self.len < strided_basic::OPERAND_CAP);
        // SAFETY: `storage` holds `OPERAND_CAP` writable slots by `new`'s contract
        // (fused.rs:36), and `len < OPERAND_CAP`: both callers push at most `dests.len() <=
        // OPERAND_CAP` views (erased.rs:448, erased.rs:551). The `debug_assert!` above checks
        // that only in debug builds; this safe method relies on its two callers.
        unsafe { self.storage.add(self.len).write(MaybeUninit::new(view)) };
        self.len += 1;
    }

    /// Borrow the initialized prefix.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [StridedViewMut<'a, T>] {
        // SAFETY: `push` (fused.rs:43) initialized every slot below `len`,
        // `MaybeUninit<StridedViewMut>` has the layout of `StridedViewMut`, and `&mut self` makes
        // the slice the only access while it lives.
        unsafe {
            core::slice::from_raw_parts_mut(self.storage.cast::<StridedViewMut<'a, T>>(), self.len)
        }
    }
}

impl<T> Drop for InitializedViewsMut<'_, T> {
    fn drop(&mut self) {
        for index in 0..self.len {
            // SAFETY: `push` (fused.rs:43) initialized every slot below `len`; `MaybeUninit` has
            // the view's layout, and `&mut self` in `drop` drops each slot exactly once.
            unsafe { (*self.storage.add(index)).assume_init_drop() };
        }
    }
}

/// A raw operand pointer that is `Default` and `Send + Sync`, so pointer lists
/// can live in an inline operand vector and be captured by worker closures.
///
/// `repr(transparent)` over `*mut T`, so a slice of them can be viewed as a
/// slice of raw pointers without copying.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub(super) struct OperandPtr<T>(*mut T);

impl<T> Default for OperandPtr<T> {
    fn default() -> Self {
        Self(core::ptr::null_mut())
    }
}

// SAFETY: an `OperandPtr` only carries an address. Every dereference sits in an `unsafe` block
// whose contract proves liveness and exclusivity (`interpret_inner_loop`, fused.rs:1335;
// `replay_chunked`, chunk.rs:152), so sending or sharing the address is sound.
unsafe impl<T> Send for OperandPtr<T> {}
// SAFETY: as for `Send` above: sharing a reference only shares the address.
unsafe impl<T> Sync for OperandPtr<T> {}

impl<T> OperandPtr<T> {
    #[inline]
    fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }
}

/// View an inline operand vector as a `&[*mut T]` slice.
#[inline]
fn operand_ptrs<T>(ptrs: &[OperandPtr<T>]) -> &[*mut T] {
    // SAFETY: `OperandPtr<T>` is `#[repr(transparent)]` over `*mut T` (fused.rs:79), so the
    // slice reads as `ptrs.len()` raw pointers for the same borrow.
    unsafe { core::slice::from_raw_parts(ptrs.as_ptr().cast::<*mut T>(), ptrs.len()) }
}

/// View an inline operand vector as a `&[*const T]` slice.
#[inline]
fn operand_const_ptrs<T>(ptrs: &[OperandPtr<T>]) -> &[*const T] {
    // SAFETY: as in `operand_ptrs`: `OperandPtr<T>` is `#[repr(transparent)]` over `*mut T`
    // (fused.rs:79), and `*mut T` and `*const T` have the same layout.
    unsafe { core::slice::from_raw_parts(ptrs.as_ptr().cast::<*const T>(), ptrs.len()) }
}

/// Runtime scalar operation for a fused elementwise plan.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FusedOp {
    #[default]
    Add,
    /// `a - b` with the scalar type's own subtraction: IEEE for `f32`/`f64`,
    /// componentwise for complex, wrapping for signed integers. It is
    /// bit-identical to the per-element interpreter and to the unfused binary
    /// kernel. It is not `Negate` + `Add`: a NaN operand's sign bit is not
    /// flipped (with a NaN in both operands, which payload propagates is the
    /// hardware's choice, as for scalar `-`). `bool` rejects it.
    Subtract,
    Multiply,
    Negate,
    Conj,
    Divide,
    Abs,
    Maximum,
    Minimum,
    Clamp,
    Exp,
    Log,
    Sin,
    Cos,
    Tanh,
    Sqrt,
    Rsqrt,
    Pow,
    Expm1,
    Log1p,
}

impl FusedOp {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "subtract",
            Self::Multiply => "multiply",
            Self::Negate => "negate",
            Self::Conj => "conj",
            Self::Divide => "divide",
            Self::Abs => "abs",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::Clamp => "clamp",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Sqrt => "sqrt",
            Self::Rsqrt => "rsqrt",
            Self::Pow => "pow",
            Self::Expm1 => "expm1",
            Self::Log1p => "log1p",
        }
    }
}

/// One SSA instruction in a [`FusedPlan`].
///
/// `inputs` holds at most [`OPERAND_CAP`](strided_basic::OPERAND_CAP) value ids
/// inline and spills above that, so a bounded program builds without touching
/// the heap.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FusedInst {
    pub op: FusedOp,
    pub inputs: strided_basic::OperandVec<usize>,
}

impl FusedInst {
    /// Build an instruction from an operation and its input value ids.
    ///
    /// ```
    /// use strided_fused::{FusedInst, FusedOp};
    /// let inst = FusedInst::new(FusedOp::Add, [0, 1]);
    /// assert_eq!(inst.inputs.as_slice(), &[0, 1]);
    /// ```
    pub fn new(op: FusedOp, inputs: impl IntoIterator<Item = usize>) -> Self {
        Self {
            op,
            inputs: inputs.into_iter().collect(),
        }
    }
}

impl Default for FusedInst {
    fn default() -> Self {
        Self {
            op: FusedOp::default(),
            inputs: strided_basic::OperandVec::new(),
        }
    }
}

/// Topologically ordered fused elementwise SSA DAG.
///
/// Values are numbered in evaluation order. Input values occupy
/// `0..input_count`; each instruction appends one value after the previous
/// inputs/instructions. For example, with `input_count == 2`, the first
/// instruction writes value `2`, the second writes value `3`, and so on.
/// `outputs` contains the value ids to write to `dests` in order.
///
/// The program is stored inline: at most eight instructions, five outputs and
/// [`OPERAND_CAP`](strided_basic::OPERAND_CAP) inputs per instruction, spilling
/// to the heap only above those bounds. Build one with [`FusedPlan::new`] to
/// keep `vec!`-based construction ergonomic; the `pub` fields accept the inline
/// collection directly. (Changing the field type from `Vec` is a 0.6.0 breaking
/// change.)
///
/// All inputs and destinations passed to [`fused_elementwise_into`] must have
/// the same shape and scalar type. Broadcast inputs should be represented with
/// `StridedView::broadcast` before building the plan; the fused API does not
/// perform implicit broadcasting.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FusedPlan {
    pub input_count: usize,
    pub outputs: strided_basic::OperandVec<usize>,
    pub ops: strided_basic::InlineVec<FusedInst>,
}

impl FusedPlan {
    /// Build a plan from an input count, output value ids, and instructions.
    ///
    /// ```
    /// use strided_fused::{FusedInst, FusedOp, FusedPlan};
    /// let plan = FusedPlan::new(
    ///     2,
    ///     vec![3],
    ///     vec![
    ///         FusedInst::new(FusedOp::Add, vec![0, 1]),
    ///         FusedInst::new(FusedOp::Negate, vec![2]),
    ///     ],
    /// );
    /// assert_eq!(plan.ops.len(), 2);
    /// ```
    pub fn new(
        input_count: usize,
        outputs: impl IntoIterator<Item = usize>,
        ops: impl IntoIterator<Item = FusedInst>,
    ) -> Self {
        Self {
            input_count,
            outputs: outputs.into_iter().collect(),
            ops: ops.into_iter().collect(),
        }
    }
}

/// Scalar types supported by [`fused_elementwise_into`].
pub trait FusedScalar: Copy + Send + Sync + 'static {
    fn fused_dtype_label() -> &'static str {
        core::any::type_name::<Self>()
    }

    fn supports_fused_op(_op: FusedOp) -> bool {
        true
    }

    fn fused_add(self, rhs: Self) -> Self;
    fn fused_subtract(self, rhs: Self) -> Self;
    fn fused_multiply(self, rhs: Self) -> Self;
    fn fused_negate(self) -> Self;
    fn fused_conj(self) -> Self;
    fn fused_divide(self, rhs: Self) -> Self;
    fn fused_abs(self) -> Self;
    fn fused_maximum(self, rhs: Self) -> Self;
    fn fused_minimum(self, rhs: Self) -> Self;
    fn fused_clamp(self, min: Self, max: Self) -> Self;
    fn fused_exp(self) -> Self;
    fn fused_log(self) -> Self;
    fn fused_sin(self) -> Self;
    fn fused_cos(self) -> Self;
    fn fused_tanh(self) -> Self;
    fn fused_sqrt(self) -> Self;
    fn fused_rsqrt(self) -> Self;
    fn fused_pow(self, rhs: Self) -> Self;
    fn fused_expm1(self) -> Self;
    fn fused_log1p(self) -> Self;
}

macro_rules! unsupported_fused_op {
    ($op:literal, $ty:literal) => {
        unreachable!("unsupported fused op {} for dtype {}", $op, $ty)
    };
}

macro_rules! impl_real_fused_scalar {
    ($ty:ty) => {
        impl FusedScalar for $ty {
            #[inline(always)]
            fn fused_add(self, rhs: Self) -> Self {
                self + rhs
            }

            #[inline(always)]
            fn fused_subtract(self, rhs: Self) -> Self {
                self - rhs
            }

            #[inline(always)]
            fn fused_multiply(self, rhs: Self) -> Self {
                self * rhs
            }

            #[inline(always)]
            fn fused_negate(self) -> Self {
                -self
            }

            #[inline(always)]
            fn fused_conj(self) -> Self {
                self
            }

            #[inline(always)]
            fn fused_divide(self, rhs: Self) -> Self {
                self / rhs
            }

            #[inline(always)]
            fn fused_abs(self) -> Self {
                self.abs()
            }

            #[inline(always)]
            fn fused_maximum(self, rhs: Self) -> Self {
                // Same select as the ordinary binary kernel; see
                // `strided_basic::nan_propagating_maximum`.
                strided_basic::nan_propagating_maximum(self, rhs)
            }

            #[inline(always)]
            fn fused_minimum(self, rhs: Self) -> Self {
                strided_basic::nan_propagating_minimum(self, rhs)
            }

            #[inline(always)]
            fn fused_clamp(self, min: Self, max: Self) -> Self {
                // `minimum(hi, maximum(lo, x))`, the ordinary clamp
                // composition; the argument order keeps signed-zero ties on
                // the bounds and propagates NaN from any operand.
                max.fused_minimum(min.fused_maximum(self))
            }

            #[inline(always)]
            fn fused_exp(self) -> Self {
                self.exp()
            }

            #[inline(always)]
            fn fused_log(self) -> Self {
                self.ln()
            }

            #[inline(always)]
            fn fused_sin(self) -> Self {
                self.sin()
            }

            #[inline(always)]
            fn fused_cos(self) -> Self {
                self.cos()
            }

            #[inline(always)]
            fn fused_tanh(self) -> Self {
                self.tanh()
            }

            #[inline(always)]
            fn fused_sqrt(self) -> Self {
                self.sqrt()
            }

            #[inline(always)]
            fn fused_rsqrt(self) -> Self {
                1.0 / self.sqrt()
            }

            #[inline(always)]
            fn fused_pow(self, rhs: Self) -> Self {
                self.powf(rhs)
            }

            #[inline(always)]
            fn fused_expm1(self) -> Self {
                self.exp_m1()
            }

            #[inline(always)]
            fn fused_log1p(self) -> Self {
                self.ln_1p()
            }
        }
    };
}

macro_rules! impl_complex_fused_scalar {
    ($ty:ty, $div:path, $expm1:path, $log1p:path) => {
        impl FusedScalar for $ty {
            #[inline(always)]
            fn fused_add(self, rhs: Self) -> Self {
                self + rhs
            }

            #[inline(always)]
            fn fused_subtract(self, rhs: Self) -> Self {
                self - rhs
            }

            #[inline(always)]
            fn fused_multiply(self, rhs: Self) -> Self {
                self * rhs
            }

            #[inline(always)]
            fn fused_negate(self) -> Self {
                -self
            }

            #[inline(always)]
            fn fused_conj(self) -> Self {
                num_complex::Complex::conj(&self)
            }

            #[inline(always)]
            fn fused_divide(self, rhs: Self) -> Self {
                $div(self, rhs)
            }

            #[inline(always)]
            fn fused_abs(self) -> Self {
                Self::new(self.norm(), 0.0)
            }

            #[inline(always)]
            fn fused_maximum(self, rhs: Self) -> Self {
                if self.norm_sqr() >= rhs.norm_sqr() {
                    self
                } else {
                    rhs
                }
            }

            #[inline(always)]
            fn fused_minimum(self, rhs: Self) -> Self {
                if self.norm_sqr() <= rhs.norm_sqr() {
                    self
                } else {
                    rhs
                }
            }

            #[inline(always)]
            fn fused_clamp(self, min: Self, max: Self) -> Self {
                self.fused_maximum(min).fused_minimum(max)
            }

            #[inline(always)]
            fn fused_exp(self) -> Self {
                self.exp()
            }

            #[inline(always)]
            fn fused_log(self) -> Self {
                self.ln()
            }

            #[inline(always)]
            fn fused_sin(self) -> Self {
                self.sin()
            }

            #[inline(always)]
            fn fused_cos(self) -> Self {
                self.cos()
            }

            #[inline(always)]
            fn fused_tanh(self) -> Self {
                self.tanh()
            }

            #[inline(always)]
            fn fused_sqrt(self) -> Self {
                self.sqrt()
            }

            #[inline(always)]
            fn fused_rsqrt(self) -> Self {
                Self::new(1.0, 0.0) / self.sqrt()
            }

            #[inline(always)]
            fn fused_pow(self, rhs: Self) -> Self {
                self.powc(rhs)
            }

            #[inline(always)]
            fn fused_expm1(self) -> Self {
                $expm1(self)
            }

            #[inline(always)]
            fn fused_log1p(self) -> Self {
                $log1p(self)
            }
        }
    };
}

impl_real_fused_scalar!(f32);
impl_real_fused_scalar!(f64);
impl_complex_fused_scalar!(
    num_complex::Complex32,
    strided_basic::robust_complex_divide_f32,
    strided_basic::complex_expm1_f32,
    strided_basic::complex_log1p_f32
);
impl_complex_fused_scalar!(
    num_complex::Complex64,
    strided_basic::robust_complex_divide_f64,
    strided_basic::complex_expm1_f64,
    strided_basic::complex_log1p_f64
);

macro_rules! impl_signed_integer_fused_scalar {
    ($ty:ty, $label:literal) => {
        impl FusedScalar for $ty {
            #[inline]
            fn fused_dtype_label() -> &'static str {
                $label
            }

            #[inline]
            fn supports_fused_op(op: FusedOp) -> bool {
                matches!(
                    op,
                    FusedOp::Add
                        | FusedOp::Subtract
                        | FusedOp::Multiply
                        | FusedOp::Negate
                        | FusedOp::Conj
                        | FusedOp::Abs
                        | FusedOp::Maximum
                        | FusedOp::Minimum
                        | FusedOp::Clamp
                )
            }

            #[inline(always)]
            fn fused_add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }

            #[inline(always)]
            fn fused_subtract(self, rhs: Self) -> Self {
                self.wrapping_sub(rhs)
            }

            #[inline(always)]
            fn fused_multiply(self, rhs: Self) -> Self {
                self.wrapping_mul(rhs)
            }

            #[inline(always)]
            fn fused_negate(self) -> Self {
                self.wrapping_neg()
            }

            #[inline(always)]
            fn fused_conj(self) -> Self {
                self
            }

            #[inline(always)]
            fn fused_divide(self, _rhs: Self) -> Self {
                unsupported_fused_op!("divide", $label)
            }

            #[inline(always)]
            fn fused_abs(self) -> Self {
                self.wrapping_abs()
            }

            #[inline(always)]
            fn fused_maximum(self, rhs: Self) -> Self {
                self.max(rhs)
            }

            #[inline(always)]
            fn fused_minimum(self, rhs: Self) -> Self {
                self.min(rhs)
            }

            #[inline(always)]
            fn fused_clamp(self, min: Self, max: Self) -> Self {
                self.fused_maximum(min).fused_minimum(max)
            }

            #[inline(always)]
            fn fused_exp(self) -> Self {
                unsupported_fused_op!("exp", $label)
            }

            #[inline(always)]
            fn fused_log(self) -> Self {
                unsupported_fused_op!("log", $label)
            }

            #[inline(always)]
            fn fused_sin(self) -> Self {
                unsupported_fused_op!("sin", $label)
            }

            #[inline(always)]
            fn fused_cos(self) -> Self {
                unsupported_fused_op!("cos", $label)
            }

            #[inline(always)]
            fn fused_tanh(self) -> Self {
                unsupported_fused_op!("tanh", $label)
            }

            #[inline(always)]
            fn fused_sqrt(self) -> Self {
                unsupported_fused_op!("sqrt", $label)
            }

            #[inline(always)]
            fn fused_rsqrt(self) -> Self {
                unsupported_fused_op!("rsqrt", $label)
            }

            #[inline(always)]
            fn fused_pow(self, _rhs: Self) -> Self {
                unsupported_fused_op!("pow", $label)
            }

            #[inline(always)]
            fn fused_expm1(self) -> Self {
                unsupported_fused_op!("expm1", $label)
            }

            #[inline(always)]
            fn fused_log1p(self) -> Self {
                unsupported_fused_op!("log1p", $label)
            }
        }
    };
}

impl_signed_integer_fused_scalar!(i32, "i32");
impl_signed_integer_fused_scalar!(i64, "i64");

impl FusedScalar for bool {
    #[inline]
    fn fused_dtype_label() -> &'static str {
        "bool"
    }

    #[inline]
    fn supports_fused_op(op: FusedOp) -> bool {
        matches!(op, FusedOp::Conj)
    }

    #[inline(always)]
    fn fused_add(self, _rhs: Self) -> Self {
        unsupported_fused_op!("add", "bool")
    }

    #[inline(always)]
    fn fused_subtract(self, _rhs: Self) -> Self {
        unsupported_fused_op!("subtract", "bool")
    }

    #[inline(always)]
    fn fused_multiply(self, _rhs: Self) -> Self {
        unsupported_fused_op!("multiply", "bool")
    }

    #[inline(always)]
    fn fused_negate(self) -> Self {
        unsupported_fused_op!("negate", "bool")
    }

    #[inline(always)]
    fn fused_conj(self) -> Self {
        self
    }

    #[inline(always)]
    fn fused_divide(self, _rhs: Self) -> Self {
        unsupported_fused_op!("divide", "bool")
    }

    #[inline(always)]
    fn fused_abs(self) -> Self {
        unsupported_fused_op!("abs", "bool")
    }

    #[inline(always)]
    fn fused_maximum(self, _rhs: Self) -> Self {
        unsupported_fused_op!("maximum", "bool")
    }

    #[inline(always)]
    fn fused_minimum(self, _rhs: Self) -> Self {
        unsupported_fused_op!("minimum", "bool")
    }

    #[inline(always)]
    fn fused_clamp(self, _min: Self, _max: Self) -> Self {
        unsupported_fused_op!("clamp", "bool")
    }

    #[inline(always)]
    fn fused_exp(self) -> Self {
        unsupported_fused_op!("exp", "bool")
    }

    #[inline(always)]
    fn fused_log(self) -> Self {
        unsupported_fused_op!("log", "bool")
    }

    #[inline(always)]
    fn fused_sin(self) -> Self {
        unsupported_fused_op!("sin", "bool")
    }

    #[inline(always)]
    fn fused_cos(self) -> Self {
        unsupported_fused_op!("cos", "bool")
    }

    #[inline(always)]
    fn fused_tanh(self) -> Self {
        unsupported_fused_op!("tanh", "bool")
    }

    #[inline(always)]
    fn fused_sqrt(self) -> Self {
        unsupported_fused_op!("sqrt", "bool")
    }

    #[inline(always)]
    fn fused_rsqrt(self) -> Self {
        unsupported_fused_op!("rsqrt", "bool")
    }

    #[inline(always)]
    fn fused_pow(self, _rhs: Self) -> Self {
        unsupported_fused_op!("pow", "bool")
    }

    #[inline(always)]
    fn fused_expm1(self) -> Self {
        unsupported_fused_op!("expm1", "bool")
    }

    #[inline(always)]
    fn fused_log1p(self) -> Self {
        unsupported_fused_op!("log1p", "bool")
    }
}

#[inline]
fn op_arity(op: FusedOp) -> usize {
    match op {
        FusedOp::Negate
        | FusedOp::Conj
        | FusedOp::Abs
        | FusedOp::Exp
        | FusedOp::Log
        | FusedOp::Sin
        | FusedOp::Cos
        | FusedOp::Tanh
        | FusedOp::Sqrt
        | FusedOp::Rsqrt
        | FusedOp::Expm1
        | FusedOp::Log1p => 1,
        FusedOp::Add
        | FusedOp::Subtract
        | FusedOp::Multiply
        | FusedOp::Divide
        | FusedOp::Maximum
        | FusedOp::Minimum
        | FusedOp::Pow => 2,
        FusedOp::Clamp => 3,
    }
}

pub(crate) fn validate_plan(
    plan: &FusedPlan,
    input_count: usize,
    output_count: usize,
) -> Result<()> {
    if input_count != plan.input_count {
        return Err(StridedError::RankMismatch(input_count, plan.input_count));
    }
    if output_count != plan.outputs.len() {
        return Err(StridedError::RankMismatch(output_count, plan.outputs.len()));
    }
    if output_count == 0 {
        return Err(StridedError::RankMismatch(0, 1));
    }

    let mut value_count = plan.input_count;
    for inst in &plan.ops {
        let expected_arity = op_arity(inst.op);
        if inst.inputs.len() != expected_arity {
            return Err(StridedError::RankMismatch(
                inst.inputs.len(),
                expected_arity,
            ));
        }
        for &input in &inst.inputs {
            if input >= value_count {
                return Err(StridedError::InvalidAxis {
                    axis: input,
                    rank: value_count,
                });
            }
        }
        value_count += 1;
    }

    for &output in &plan.outputs {
        if output >= value_count {
            return Err(StridedError::InvalidAxis {
                axis: output,
                rank: value_count,
            });
        }
    }

    Ok(())
}

pub(crate) fn validate_plan_for_scalar<T: FusedScalar>(
    plan: &FusedPlan,
    input_count: usize,
    output_count: usize,
) -> Result<()> {
    validate_plan(plan, input_count, output_count)?;
    for inst in &plan.ops {
        if !T::supports_fused_op(inst.op) {
            return Err(StridedError::UnsupportedOp {
                op: inst.op.label(),
                dtype: T::fused_dtype_label(),
            });
        }
    }
    Ok(())
}

fn validate_shapes<T: FusedScalar>(
    dests: &[StridedViewMut<'_, T>],
    inputs: &[StridedView<'_, T>],
) -> Result<ValidatedDestinationLayout> {
    let dims = dests[0].dims();
    // Validate the layout once and hand the marker to the specialization, so
    // the injectivity check does not run twice on the hot single-output path.
    let first = validate_destination_layout(dests[0].dims(), dests[0].strides())?;
    for dest in &dests[1..] {
        validate_destination_layout(dest.dims(), dest.strides())?;
        ensure_same_shape(dims, dest.dims())?;
    }
    for input in inputs {
        ensure_same_shape(dims, input.dims())?;
    }
    Ok(first)
}

#[inline(always)]
fn eval_op<T: FusedScalar>(op: FusedOp, regs: &[T], inputs: &[usize]) -> T {
    match op {
        FusedOp::Negate
        | FusedOp::Conj
        | FusedOp::Abs
        | FusedOp::Exp
        | FusedOp::Log
        | FusedOp::Sin
        | FusedOp::Cos
        | FusedOp::Tanh
        | FusedOp::Sqrt
        | FusedOp::Rsqrt
        | FusedOp::Expm1
        | FusedOp::Log1p => eval_unary(op, regs[inputs[0]]),
        FusedOp::Add
        | FusedOp::Subtract
        | FusedOp::Multiply
        | FusedOp::Divide
        | FusedOp::Maximum
        | FusedOp::Minimum
        | FusedOp::Pow => eval_binary(op, regs[inputs[0]], regs[inputs[1]]),
        FusedOp::Clamp => eval_ternary(op, regs[inputs[0]], regs[inputs[1]], regs[inputs[2]]),
    }
}

#[inline(always)]
fn eval_unary<T: FusedScalar>(op: FusedOp, x: T) -> T {
    match op {
        FusedOp::Negate => x.fused_negate(),
        FusedOp::Conj => x.fused_conj(),
        FusedOp::Abs => x.fused_abs(),
        FusedOp::Exp => x.fused_exp(),
        FusedOp::Log => x.fused_log(),
        FusedOp::Sin => x.fused_sin(),
        FusedOp::Cos => x.fused_cos(),
        FusedOp::Tanh => x.fused_tanh(),
        FusedOp::Sqrt => x.fused_sqrt(),
        FusedOp::Rsqrt => x.fused_rsqrt(),
        FusedOp::Expm1 => x.fused_expm1(),
        FusedOp::Log1p => x.fused_log1p(),
        _ => unreachable!("not a unary fused op: {op:?}"),
    }
}

#[inline(always)]
fn eval_binary<T: FusedScalar>(op: FusedOp, a: T, b: T) -> T {
    match op {
        FusedOp::Add => a.fused_add(b),
        FusedOp::Subtract => a.fused_subtract(b),
        FusedOp::Multiply => a.fused_multiply(b),
        FusedOp::Divide => a.fused_divide(b),
        FusedOp::Maximum => a.fused_maximum(b),
        FusedOp::Minimum => a.fused_minimum(b),
        FusedOp::Pow => a.fused_pow(b),
        _ => unreachable!("not a binary fused op: {op:?}"),
    }
}

#[inline(always)]
fn eval_ternary<T: FusedScalar>(op: FusedOp, a: T, b: T, c: T) -> T {
    match op {
        FusedOp::Clamp => a.fused_clamp(b, c),
        _ => unreachable!("not a ternary fused op: {op:?}"),
    }
}

#[derive(Clone, Copy)]
enum StaticFusedKind {
    Unary(FusedOp, usize),
    Binary(FusedOp, usize, usize),
    Ternary(FusedOp, usize, usize, usize),
    AddMulLeft,
    AddMulRight,
    MulAddExp,
    DivClampSqrtRsqrt,
}

#[cfg(test)]
std::thread_local! {
    static UNINITIALIZED_STATIC_FAMILY_HITS: core::cell::Cell<[usize; 7]> =
        const { core::cell::Cell::new([0; 7]) };
}

#[cfg(test)]
impl StaticFusedKind {
    fn test_index(self) -> usize {
        match self {
            Self::Unary(..) => 0,
            Self::Binary(..) => 1,
            Self::Ternary(..) => 2,
            Self::AddMulLeft => 3,
            Self::AddMulRight => 4,
            Self::MulAddExp => 5,
            Self::DivClampSqrtRsqrt => 6,
        }
    }
}

#[cfg(test)]
fn reset_uninitialized_static_family_hits() {
    UNINITIALIZED_STATIC_FAMILY_HITS.set([0; 7]);
}

#[cfg(test)]
fn uninitialized_static_family_hits() -> [usize; 7] {
    UNINITIALIZED_STATIC_FAMILY_HITS.get()
}

#[cfg(test)]
fn record_uninitialized_static_family_hit(kind: StaticFusedKind) {
    UNINITIALIZED_STATIC_FAMILY_HITS.set({
        let mut hits = UNINITIALIZED_STATIC_FAMILY_HITS.get();
        hits[kind.test_index()] += 1;
        hits
    });
}

fn classify_static_specialization(plan: &FusedPlan) -> Option<StaticFusedKind> {
    if plan.outputs.len() != 1 {
        return None;
    }
    if let [inst] = plan.ops.as_slice() {
        if plan.outputs[0] != plan.input_count {
            return None;
        }
        return match (op_arity(inst.op), inst.inputs.as_slice()) {
            (1, [a]) => Some(StaticFusedKind::Unary(inst.op, *a)),
            (2, [a, b]) => Some(StaticFusedKind::Binary(inst.op, *a, *b)),
            (3, [a, b, c]) => Some(StaticFusedKind::Ternary(inst.op, *a, *b, *c)),
            _ => None,
        };
    }
    if plan.input_count == 2
        && plan.outputs.as_slice() == [3]
        && plan.ops.len() == 2
        && plan.ops[0].op == FusedOp::Add
        && plan.ops[0].inputs.as_slice() == [0, 1]
        && plan.ops[1].op == FusedOp::Multiply
    {
        return match plan.ops[1].inputs.as_slice() {
            [2, 0] => Some(StaticFusedKind::AddMulLeft),
            [0, 2] => Some(StaticFusedKind::AddMulRight),
            _ => None,
        };
    }
    if plan.input_count == 3
        && plan.outputs.as_slice() == [5]
        && plan.ops.len() == 3
        && plan.ops[0].op == FusedOp::Multiply
        && plan.ops[0].inputs.as_slice() == [0, 1]
        && plan.ops[1].op == FusedOp::Add
        && plan.ops[1].inputs.as_slice() == [3, 2]
        && plan.ops[2].op == FusedOp::Exp
        && plan.ops[2].inputs.as_slice() == [4]
    {
        return Some(StaticFusedKind::MulAddExp);
    }
    if plan.input_count == 4
        && plan.outputs.as_slice() == [8]
        && plan.ops.len() == 5
        && plan.ops[0].op == FusedOp::Divide
        && plan.ops[0].inputs.as_slice() == [0, 1]
        && plan.ops[1].op == FusedOp::Maximum
        && plan.ops[1].inputs.as_slice() == [4, 2]
        && plan.ops[2].op == FusedOp::Minimum
        && plan.ops[2].inputs.as_slice() == [5, 3]
        && plan.ops[3].op == FusedOp::Sqrt
        && plan.ops[3].inputs.as_slice() == [6]
        && plan.ops[4].op == FusedOp::Rsqrt
        && plan.ops[4].inputs.as_slice() == [7]
    {
        return Some(StaticFusedKind::DivClampSqrtRsqrt);
    }
    None
}

trait StaticOutput<T: FusedScalar> {
    type Value: Copy + Send + Sync;

    #[cfg(test)]
    const IS_UNINITIALIZED: bool;

    fn write(value: T) -> Self::Value;
}

struct InitializedStaticOutput;

impl<T: FusedScalar> StaticOutput<T> for InitializedStaticOutput {
    type Value = T;

    #[cfg(test)]
    const IS_UNINITIALIZED: bool = false;

    #[inline(always)]
    fn write(value: T) -> T {
        value
    }
}

struct UninitializedStaticOutput;

impl<T: FusedScalar> StaticOutput<T> for UninitializedStaticOutput {
    type Value = MaybeUninit<T>;

    #[cfg(test)]
    const IS_UNINITIALIZED: bool = true;

    #[inline(always)]
    fn write(value: T) -> MaybeUninit<T> {
        MaybeUninit::new(value)
    }
}

fn try_static_specialization_validated<T, O>(
    dest: &mut StridedViewMut<'_, O::Value>,
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    validated: ValidatedDestinationLayout,
    exec: Exec<'_>,
) -> Result<bool>
where
    T: FusedScalar,
    O: StaticOutput<T>,
{
    let Some(kind) = classify_static_specialization(plan) else {
        return Ok(false);
    };
    #[cfg(test)]
    if O::IS_UNINITIALIZED {
        record_uninitialized_static_family_hit(kind);
    }

    match kind {
        StaticFusedKind::Unary(op, a) => {
            // Dispatch on the op once, outside the element loop, so the
            // specialization is monomorphized per `FusedOp` and vectorizes
            // (tensor4all/strided-rs#305 item 2).
            macro_rules! unary {
                ($apply:expr) => {{
                    // SAFETY: `map_into_validated` (strided-basic/src/execution.rs:161) needs
                    // three things. Every input shape equals `dest`'s: `validate_shapes` checked
                    // it (fused.rs:888) on the initialized path, and
                    // `fused_elementwise_into_uninit_multi` did (fused.rs:1845) on the
                    // uninitialized one. `validated` belongs to this `dest`'s geometry: here
                    // `dest` is `dests[0]` of a single-destination call (fused.rs:1290,
                    // fused.rs:1848), and the marker was made for `dests[0]` (fused.rs:882;
                    // uninitialized entry: erased.rs:328). Bounds and aliasing hold for the
                    // replay: every view keeps its construction-time bounds, `dest` is borrowed
                    // `&mut`, and the inputs are shared views.
                    unsafe {
                        map_into_validated(
                            dest,
                            &inputs[a],
                            strided_basic::Classed::new(op_class(op), |x: T| O::write($apply(x))),
                            validated,
                            exec,
                        )
                    }?
                }};
            }
            match op {
                FusedOp::Negate => unary!(|x: T| x.fused_negate()),
                FusedOp::Conj => unary!(|x: T| x.fused_conj()),
                FusedOp::Abs => unary!(|x: T| x.fused_abs()),
                FusedOp::Exp => unary!(|x: T| x.fused_exp()),
                FusedOp::Log => unary!(|x: T| x.fused_log()),
                FusedOp::Sin => unary!(|x: T| x.fused_sin()),
                FusedOp::Cos => unary!(|x: T| x.fused_cos()),
                FusedOp::Tanh => unary!(|x: T| x.fused_tanh()),
                FusedOp::Sqrt => unary!(|x: T| x.fused_sqrt()),
                FusedOp::Rsqrt => unary!(|x: T| x.fused_rsqrt()),
                FusedOp::Expm1 => unary!(|x: T| x.fused_expm1()),
                FusedOp::Log1p => unary!(|x: T| x.fused_log1p()),
                _ => unreachable!("not a unary fused op: {op:?}"),
            }
        }
        StaticFusedKind::Binary(op, a, b) => {
            // As above: one monomorphized kernel per `FusedOp`.
            macro_rules! binary {
                ($apply:expr) => {{
                    // SAFETY: as for the unary arm (fused.rs:1144): `zip_map2_into_validated`
                    // (strided-basic/src/execution.rs:203) has the same contract, met the same
                    // way.
                    unsafe {
                        zip_map2_into_validated(
                            dest,
                            &inputs[a],
                            &inputs[b],
                            |x, y| O::write($apply(x, y)),
                            validated,
                            exec,
                        )
                    }?
                }};
            }
            match op {
                FusedOp::Add => binary!(|x: T, y: T| x.fused_add(y)),
                FusedOp::Subtract => binary!(|x: T, y: T| x.fused_subtract(y)),
                FusedOp::Multiply => binary!(|x: T, y: T| x.fused_multiply(y)),
                FusedOp::Divide => binary!(|x: T, y: T| x.fused_divide(y)),
                FusedOp::Maximum => binary!(|x: T, y: T| x.fused_maximum(y)),
                FusedOp::Minimum => binary!(|x: T, y: T| x.fused_minimum(y)),
                FusedOp::Pow => binary!(|x: T, y: T| x.fused_pow(y)),
                _ => unreachable!("not a binary fused op: {op:?}"),
            }
        }
        StaticFusedKind::Ternary(op, a, b, c) => match op {
            FusedOp::Clamp => {
                // SAFETY: as for the unary arm (fused.rs:1144): `zip_map3_into_validated`
                // (strided-basic/src/execution.rs:251) has the same contract, met the same way.
                unsafe {
                    zip_map3_into_validated(
                        dest,
                        &inputs[a],
                        &inputs[b],
                        &inputs[c],
                        |x, y, z| O::write(x.fused_clamp(y, z)),
                        validated,
                        exec,
                    )
                }?
            }
            _ => unreachable!("not a ternary fused op: {op:?}"),
        },
        // SAFETY: as for the unary arm (fused.rs:1144): `zip_map2_into_validated`
        // (strided-basic/src/execution.rs:203) has the same contract, met the same way.
        StaticFusedKind::AddMulLeft => unsafe {
            zip_map2_into_validated(
                dest,
                &inputs[0],
                &inputs[1],
                |a, b| O::write(a.fused_add(b).fused_multiply(a)),
                validated,
                exec,
            )
        }?,
        // SAFETY: as for the unary arm (fused.rs:1144): `zip_map2_into_validated`
        // (strided-basic/src/execution.rs:203) has the same contract, met the same way.
        StaticFusedKind::AddMulRight => unsafe {
            zip_map2_into_validated(
                dest,
                &inputs[0],
                &inputs[1],
                |a, b| O::write(a.fused_multiply(a.fused_add(b))),
                validated,
                exec,
            )
        }?,
        // SAFETY: as for the unary arm (fused.rs:1144): `zip_map3_into_validated`
        // (strided-basic/src/execution.rs:251) has the same contract, met the same way.
        StaticFusedKind::MulAddExp => unsafe {
            zip_map3_into_validated(
                dest,
                &inputs[0],
                &inputs[1],
                &inputs[2],
                |a, b, c| O::write(a.fused_multiply(b).fused_add(c).fused_exp()),
                validated,
                exec,
            )
        }?,
        // SAFETY: as for the unary arm (fused.rs:1144): `zip_map4_into_validated`
        // (strided-basic/src/execution.rs:305) has the same contract, met the same way.
        StaticFusedKind::DivClampSqrtRsqrt => unsafe {
            zip_map4_into_validated(
                dest,
                &inputs[0],
                &inputs[1],
                &inputs[2],
                &inputs[3],
                |a, b, lo, hi| {
                    O::write(
                        a.fused_divide(b)
                            .fused_maximum(lo)
                            .fused_minimum(hi)
                            .fused_sqrt()
                            .fused_rsqrt(),
                    )
                },
                validated,
                exec,
            )
        }?,
    }
    Ok(true)
}

/// Take the initialized specialization with an already validated destination
/// layout, so the caller does not run the injectivity check twice.
fn try_static_specialization_initialized<T: FusedScalar>(
    dests: &mut [StridedViewMut<'_, T>],
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    validated: ValidatedDestinationLayout,
    exec: Exec<'_>,
) -> Result<bool> {
    if dests.len() != 1 {
        return Ok(false);
    }
    try_static_specialization_validated::<T, InitializedStaticOutput>(
        &mut dests[0],
        inputs,
        plan,
        validated,
        exec,
    )
}

/// Test-only thin wrapper over `validate_destination_layout_without_alloc` plus
/// [`try_static_specialization_initialized`], matching the helper the
/// specialization tests used before the layout marker was threaded through.
#[cfg(test)]
fn try_static_specialization<T: FusedScalar>(
    dests: &mut [StridedViewMut<'_, T>],
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
) -> Result<bool> {
    if dests.len() != 1 {
        return Ok(false);
    }
    let validated = strided_basic::execution::validate_destination_layout_without_alloc(
        dests[0].dims(),
        dests[0].strides(),
    )?;
    try_static_specialization_initialized(dests, inputs, plan, validated, Exec::serial())
}

/// Registers the scalar interpreter keeps inline; a larger program spills to
/// the heap (#306 item 6).
const INLINE_REGS: usize = 12;

/// Run the per-element interpreter over one generated block.
///
/// # Safety
/// `offsets` and `strides` hold one entry per operand, outputs first and then
/// inputs, as `for_each_inner_block_preordered` hands them to its callback. With
/// `n = dst_ptrs.len()`, for every `k < len` the element
/// `dst_ptrs[i] + offsets[i] + k * strides[i]` must be writable and
/// `input_ptrs[j] + offsets[n + j] + k * strides[n + j]` readable; no other
/// thread may access those destination elements during the call; and `plan`
/// must have passed `validate_plan` for these operand counts.
unsafe fn interpret_inner_loop<T: FusedScalar>(
    dst_ptrs: &[*mut T],
    input_ptrs: &[*const T],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
) {
    let register_count = plan.input_count + plan.ops.len();
    if len == 0 || register_count == 0 {
        return;
    }
    // SAFETY: `len > 0` (checked above), and `validate_plan` admits no plan without inputs: every
    // output names a defined value (fused.rs:847) and instructions read only earlier values
    // (fused.rs:836), so with `input_count == 0` there is no value to name and the plan is
    // rejected. So `input_ptrs[0]` exists, and its element at `offsets[n]` (`k = 0`) is readable
    // under this function's contract (fused.rs:1325).
    let init = unsafe { *input_ptrs[0].offset(offsets[dst_ptrs.len()]) };
    if register_count <= INLINE_REGS {
        let mut inline = [init; INLINE_REGS];
        // SAFETY: `interpret_loop_body` has this function's contract (fused.rs:1325), passed on
        // unchanged, plus one clause: no operand element may lie inside `regs`. That holds
        // because `regs` is `inline`, a local array created just above, so no operand pointer
        // can point into it. `regs` holds `register_count` values, one per register
        // `validate_plan` admits.
        unsafe {
            interpret_loop_body(
                dst_ptrs,
                input_ptrs,
                plan,
                offsets,
                len,
                strides,
                &mut inline[..register_count],
            )
        };
    } else {
        let mut heap = vec![init; register_count];
        // SAFETY: as for the inline register file above (fused.rs:1355): `heap` is a fresh `Vec`,
        // so no operand element lies inside it either.
        unsafe {
            interpret_loop_body(dst_ptrs, input_ptrs, plan, offsets, len, strides, &mut heap)
        };
    }
}

/// One interpreter pass over a block, writing the register file by index so a
/// stack or heap file is used identically.
///
/// # Safety
/// As [`interpret_inner_loop`], and no input or destination element may lie
/// inside `regs`: the body holds `regs` as `&mut [T]` while it reads the
/// inputs and writes the destinations through raw pointers.
// Inert: `interpret_loop_body` takes 7 arguments and clippy's `too_many_arguments`
// fires only above 7, so this allow suppresses nothing; it is left in place.
#[allow(clippy::too_many_arguments)]
unsafe fn interpret_loop_body<T: FusedScalar>(
    dst_ptrs: &[*mut T],
    input_ptrs: &[*const T],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [T],
) {
    let output_count = dst_ptrs.len();
    for i in 0..len {
        let i = i as isize;
        for (input_index, &input_ptr) in input_ptrs.iter().enumerate() {
            let stride_index = output_count + input_index;
            let stride = inner_stride(strides, stride_index);
            // SAFETY: element `i < len` of input `input_index`, at its block offset and inner
            // stride, readable under the contract this body shares with `interpret_inner_loop`
            // (fused.rs:1325).
            regs[input_index] = unsafe { *input_ptr.offset(offsets[stride_index] + i * stride) };
        }
        for (instruction, inst) in plan.ops.iter().enumerate() {
            let output = plan.input_count + instruction;
            regs[output] = eval_op(inst.op, &regs[..output], &inst.inputs);
        }
        for (output_index, &dst_ptr) in dst_ptrs.iter().enumerate() {
            let stride = inner_stride(strides, output_index);
            // SAFETY: element `i < len` of output `output_index`, writable under this body's
            // contract with `interpret_inner_loop` (fused.rs:1325); no other thread touches it.
            unsafe {
                *dst_ptr.offset(offsets[output_index] + i * stride) =
                    regs[plan.outputs[output_index]];
            }
        }
    }
}

/// Seed for the chunk register file, or `None` when this scalar has no vector
/// kernels (or there is no input to seed from).
#[inline]
fn chunk_seed<T: FusedScalar>(inputs: &[StridedView<'_, T>]) -> Option<T> {
    if inputs.is_empty() || !chunk::is_chunk_scalar::<T>() {
        return None;
    }
    // SAFETY: both interpreters call this only after returning early for an empty `dests[0]`
    // (fused.rs:1500, fused.rs:1860) and after checking every input against its shape
    // (fused.rs:888, fused.rs:1845), so `inputs[0]` is non-empty and `ptr()` is its element at
    // the view offset (`base_ptr`, strided-view/src/view.rs:446). This safe helper relies on
    // those two callers.
    Some(unsafe { *inputs[0].ptr() })
}

/// Register file for `seed`, or an empty one when the chunked path is declined.
#[inline]
fn register_file<T: FusedScalar, R>(
    plan: &FusedPlan,
    seed: Option<T>,
    f: impl FnOnce(&mut [T]) -> R,
) -> R {
    chunk::with_register_file(plan, seed, f)
}

/// Inputs the chunked path reads straight from the operand, empty when it is
/// declined.
///
/// A stride-0 input is never direct: the register machine reads the broadcast
/// value from its pre-filled register chunk, not from `offset + done`. The
/// innermost stride of each operand (outputs first, then inputs) is read from
/// `ordered_strides[i].first()`.
#[inline]
fn direct_inputs<T: FusedScalar, S: AsRef<[isize]>>(
    plan: &FusedPlan,
    seed: Option<T>,
    ordered_strides: &[S],
    output_count: usize,
) -> strided_basic::OperandVec<bool> {
    match seed {
        Some(_) if chunk::is_real_chunk_scalar::<T>() => {
            let mut direct = chunk::single_use_inputs(plan);
            for (index, flag) in direct.iter_mut().enumerate() {
                let stride = ordered_strides
                    .get(output_count + index)
                    .and_then(|strides| strides.as_ref().first())
                    .copied()
                    .unwrap_or(0);
                if stride != 1 {
                    *flag = false;
                }
            }
            direct
        }
        _ => strided_basic::OperandVec::new(),
    }
}

/// Stride of `index` along the block's innermost axis.
///
/// A rank-zero block carries no strides: its single element sits at the block
/// offset, which is what a stride of 0 yields.
#[inline]
fn inner_stride(strides: &[isize], index: usize) -> isize {
    strides.get(index).copied().unwrap_or(0)
}

fn interpret_fused_elementwise_into<T: FusedScalar>(
    dests: &mut [StridedViewMut<'_, T>],
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    exec: Exec<'_>,
) -> Result<()> {
    if dests[0].is_empty() {
        return Ok(());
    }
    let dims: strided_basic::InlineVec<usize> = dests[0].dims().iter().copied().collect();

    let dst_ptrs: strided_basic::OperandVec<OperandPtr<T>> = dests
        .iter_mut()
        .map(|dest| OperandPtr::new(dest.as_mut_ptr()))
        .collect();
    let input_ptrs: strided_basic::OperandVec<OperandPtr<T>> = inputs
        .iter()
        .map(|input| OperandPtr::new(input.ptr() as *mut T))
        .collect();

    let mut strides_list: strided_basic::OperandVec<&[isize]> =
        strided_basic::OperandVec::with_capacity(dests.len() + inputs.len());
    for dest in dests.iter() {
        strides_list.push(dest.strides());
    }
    for input in inputs {
        strides_list.push(input.strides());
    }

    let elem_size = std::mem::size_of::<T>();
    let total = dests[0].len();
    let (fused_dims, ordered_strides, kernel_plan) = if total <= SMALL_TENSOR_THRESHOLD {
        // SAFETY: `build_plan_fused_small` (strided-basic/src/execution.rs:87) needs matching
        // rank-indexed lengths and representable shape, stride and offset arithmetic. The lengths
        // match: `dims` is `dests[0]`'s, and every entry of `strides_list` has that rank, because
        // each operand's shape was checked equal to it before this call. Construction-time
        // `validate_bounds` (strided-view/src/view.rs:187) establishes only that each operand's
        // reachable offsets lie inside its slice; it does not establish the planner's arithmetic.
        // This path skips the dimension ordering (strided-basic/src/kernel.rs:134), so the
        // importance weight never forms; the arithmetic left is `fuse_dims`'s, and it is checked
        // (strided-basic/src/fuse.rs:63-65, :76-79).
        unsafe { build_plan_fused_small(&dims, &strides_list) }
    } else {
        // SAFETY: `build_plan_fused` (strided-basic/src/execution.rs:53) needs matching
        // rank-indexed lengths, a valid destination index and representable shape, stride and
        // offset arithmetic. The lengths match: `dims` is `dests[0]`'s, and every entry of
        // `strides_list` has that rank, because each operand's shape was checked equal to it
        // before this call. Index `0` is `dests[0]`. Construction-time `validate_bounds`
        // (strided-view/src/view.rs:187) establishes only that each operand's reachable offsets
        // lie inside its slice; the planner's arithmetic is checked. The importance weight shifts
        // `1u64` by up to `g * rank` bits (#450), but `compute_importance` checks every shift
        // (strided-basic/src/fuse.rs:179-182), the weighted product (:196) and the sum (:200),
        // skips size-1 axes (:186-190) and narrows the width if the packing does not fit (:207-231).
        unsafe { build_plan_fused(&dims, &strides_list, Some(0), elem_size) }
    };

    let initial_offsets: strided_basic::OperandVec<isize> =
        ordered_strides.iter().map(|_| 0isize).collect();
    let seed = chunk_seed(inputs);
    let operands = dst_ptrs.len() + input_ptrs.len();
    let run_partition = |dims: &[usize],
                         blocks: &[usize],
                         strides_list: &[&[isize]],
                         offsets: &[isize]|
     -> Result<()> {
        let direct = direct_inputs(plan, seed, strides_list, dst_ptrs.len());
        register_file(plan, seed, |regs| {
            let run_block = |offsets: &[isize], len: usize, strides: &[isize]| -> Result<()> {
                if seed.is_some() && chunk::block_replay_eligible(strides, dst_ptrs.len(), operands)
                {
                    // SAFETY: `replay_chunked` (chunk.rs:152): `block_replay_eligible` just
                    // checked the strides (outputs 1, inputs 0 or 1). `offsets`, `len` and
                    // `strides` describe one block that `for_each_inner_block_preordered`
                    // generated over shapes checked equal, so each stride-1 operand's `offsets[i]
                    // .. + len` and each stride-0 input's `offsets[i]` are elements of that
                    // operand, inside its bounds. `regs` is this thread's private `SCRATCH`
                    // buffer (chunk.rs:103), handed out only to this closure, so no operand
                    // overlaps it, and it holds `register_file_len(plan)` values because `seed`
                    // is `Some` (chunk.rs:108). `direct` came from `direct_inputs`, which starts
                    // from `single_use_inputs` (fused.rs:1468), which never marks an input that
                    // `plan.outputs` names (chunk.rs:76), and then keeps only stride-1 inputs
                    // (fused.rs:1475). The plan passed `validate_plan_for_scalar`, and only this
                    // partition writes these destination elements (see `replay_partitions`,
                    // fused.rs:1668).
                    unsafe {
                        chunk::replay_chunked(
                            operand_ptrs(&dst_ptrs),
                            operand_const_ptrs(&input_ptrs),
                            plan,
                            offsets,
                            len,
                            strides,
                            &direct,
                            regs,
                        );
                    }
                    return Ok(());
                }
                // SAFETY: `interpret_inner_loop`'s contract (fused.rs:1325) holds: `offsets`,
                // `len` and `strides` describe one generated block over shapes checked equal, so
                // every element it reaches is inside each operand; only this partition writes
                // those destination elements (see `replay_partitions`); and the plan passed
                // `validate_plan_for_scalar`.
                unsafe {
                    interpret_inner_loop(
                        operand_ptrs(&dst_ptrs),
                        operand_const_ptrs(&input_ptrs),
                        plan,
                        offsets,
                        len,
                        strides,
                    );
                }
                Ok(())
            };
            // SAFETY: `for_each_inner_block_preordered` (strided-basic/src/execution.rs:115)
            // needs well-formed arrays, positive blocks, offsets that correspond to the layouts,
            // and valid callback accesses. `dims`, `blocks` and `strides_list` are one partition
            // of a `build_plan_fused*` result; `offsets` start at 0 relative to each operand's
            // base pointer (`initial_offsets`); and `run_block` only touches the elements of the
            // block it is handed (see the two calls inside it).
            unsafe {
                for_each_inner_block_preordered(dims, blocks, strides_list, offsets, run_block)
            }
        })
    };
    replay_partitions(
        &fused_dims,
        &kernel_plan.block,
        &ordered_strides,
        &initial_offsets,
        plan_class(plan),
        exec,
        &run_partition,
    )
}

/// Serial cost class of a fused program: `Transcendental` when any instruction is
/// a libm-like function, `Map` for arithmetic chains (see
/// `strided_basic::execution::KernelClass`).
fn plan_class(plan: &FusedPlan) -> KernelClass {
    if plan
        .ops
        .iter()
        .any(|inst| op_class(inst.op) == KernelClass::Transcendental)
    {
        KernelClass::Transcendental
    } else {
        KernelClass::Map
    }
}

/// Serial cost class of one fused instruction: `Transcendental` for a libm-like
/// function, `Map` otherwise.
fn op_class(op: FusedOp) -> KernelClass {
    if matches!(
        op,
        FusedOp::Exp
            | FusedOp::Log
            | FusedOp::Sin
            | FusedOp::Cos
            | FusedOp::Tanh
            | FusedOp::Pow
            | FusedOp::Expm1
            | FusedOp::Log1p
    ) {
        KernelClass::Transcendental
    } else {
        KernelClass::Map
    }
}

/// Run `run_partition` over the whole region on the calling thread, or split
/// the region across the budget of `exec` once a fork pays for it.
fn replay_partitions<S: AsRef<[isize]>, F>(
    dims: &[usize],
    blocks: &[usize],
    ordered_strides: &[S],
    initial_offsets: &[isize],
    class: KernelClass,
    exec: Exec<'_>,
    run_partition: &F,
) -> Result<()>
where
    F: Fn(&[usize], &[usize], &[&[isize]], &[isize]) -> Result<()> + Sync,
{
    let total: usize = dims.iter().product();
    if parallel_width(&exec, class, total).get() > 1 {
        // SAFETY: `compute_costs` (strided-basic/src/execution.rs:467) needs well-formed
        // rank-indexed `ordered_strides`, here one `build_plan_fused*` result, and representable
        // cost arithmetic. The views' bounds checks establish only slice validity, so this proof
        // does not establish the cost arithmetic.
        let costs = unsafe { compute_costs(ordered_strides) };
        // SAFETY: `mapreduce_threaded` (strided-basic/src/execution.rs:496). `dims`, `blocks`,
        // `ordered_strides` and `initial_offsets` come from one `build_plan_fused*` result, and
        // `costs` from `compute_costs` over it. Partitions run concurrently, so their mutable
        // regions must be disjoint. Every destination layout is injective: the initialized path
        // checks it with `validate_destination_layout` (fused.rs:882, fused.rs:884), and the
        // uninitialized entry with its per-destination markers (erased.rs:328). The partitions
        // cover disjoint index sets, so no two of them write one destination element, and
        // distinct destinations are distinct exclusive borrows.
        return unsafe {
            mapreduce_threaded(
                dims,
                blocks,
                ordered_strides,
                initial_offsets,
                &costs,
                class,
                exec,
                run_partition,
            )
        };
    }
    let strides_refs: strided_basic::OperandVec<&[isize]> =
        ordered_strides.iter().map(|s| s.as_ref()).collect();
    run_partition(dims, blocks, &strides_refs, initial_offsets)
}

/// Uninitialized-destination sibling of [`interpret_inner_loop`].
///
/// # Safety
/// As [`interpret_inner_loop`]; the destination elements may be uninitialized,
/// and each one is written, never read.
unsafe fn interpret_inner_loop_uninit<T: FusedScalar>(
    dst_ptrs: &[*mut MaybeUninit<T>],
    input_ptrs: &[*const T],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
) {
    let register_count = plan.input_count + plan.ops.len();
    if len == 0 || register_count == 0 {
        return;
    }
    // SAFETY: `len > 0` (checked above), and `validate_plan` admits no plan without inputs: every
    // output names a defined value (fused.rs:847) and instructions read only earlier values
    // (fused.rs:836), so with `input_count == 0` there is no value to name and the plan is
    // rejected. So `input_ptrs[0]` exists, and its element at `offsets[n]` (`k = 0`) is readable
    // under this function's contract (fused.rs:1713).
    let init = unsafe { *input_ptrs[0].offset(offsets[dst_ptrs.len()]) };
    if register_count <= INLINE_REGS {
        let mut inline = [init; INLINE_REGS];
        // SAFETY: `interpret_loop_body_uninit` has this function's contract (fused.rs:1713),
        // passed on unchanged, plus one clause: no operand element may lie inside `regs`. That
        // holds because `regs` is `inline`, a local array created just above. `regs` holds
        // `register_count` values.
        unsafe {
            interpret_loop_body_uninit(
                dst_ptrs,
                input_ptrs,
                plan,
                offsets,
                len,
                strides,
                &mut inline[..register_count],
            )
        };
    } else {
        let mut heap = vec![init; register_count];
        // SAFETY: as for the inline register file above (fused.rs:1738): `heap` is a fresh `Vec`,
        // so no operand element lies inside it either.
        unsafe {
            interpret_loop_body_uninit(dst_ptrs, input_ptrs, plan, offsets, len, strides, &mut heap)
        };
    }
}

/// Uninitialized-destination sibling of [`interpret_loop_body`].
///
/// # Safety
/// As [`interpret_inner_loop_uninit`], and no input or destination element may
/// lie inside `regs`: the body holds `regs` as `&mut [T]` while it reads the
/// inputs and writes the destinations through raw pointers.
// Inert: `interpret_loop_body_uninit` takes 7 arguments and clippy's
// `too_many_arguments` fires only above 7, so this allow suppresses nothing.
#[allow(clippy::too_many_arguments)]
unsafe fn interpret_loop_body_uninit<T: FusedScalar>(
    dst_ptrs: &[*mut MaybeUninit<T>],
    input_ptrs: &[*const T],
    plan: &FusedPlan,
    offsets: &[isize],
    len: usize,
    strides: &[isize],
    regs: &mut [T],
) {
    let output_count = dst_ptrs.len();
    for i in 0..len {
        let i = i as isize;
        for (input_index, &input_ptr) in input_ptrs.iter().enumerate() {
            let stride_index = output_count + input_index;
            let stride = inner_stride(strides, stride_index);
            // SAFETY: element `i < len` of input `input_index`, at its block offset and inner
            // stride, readable under the contract this body shares with
            // `interpret_inner_loop_uninit` (fused.rs:1713).
            regs[input_index] = unsafe { *input_ptr.offset(offsets[stride_index] + i * stride) };
        }
        for (instruction, inst) in plan.ops.iter().enumerate() {
            let output = plan.input_count + instruction;
            regs[output] = eval_op(inst.op, &regs[..output], &inst.inputs);
        }
        for (output_index, &dst_ptr) in dst_ptrs.iter().enumerate() {
            let stride = inner_stride(strides, output_index);
            // SAFETY: element `i < len` of output `output_index`, writable under this body's
            // contract with `interpret_inner_loop_uninit` (fused.rs:1713); it is never read.
            unsafe {
                *dst_ptr.offset(offsets[output_index] + i * stride) =
                    MaybeUninit::new(regs[plan.outputs[output_index]]);
            }
        }
    }
}

/// Single-destination front end for [`fused_elementwise_into_uninit_multi`].
#[cfg(test)]
pub(crate) fn fused_elementwise_into_uninit<T: FusedScalar>(
    dest: &mut StridedViewMut<'_, MaybeUninit<T>>,
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    validated: ValidatedDestinationLayout,
    exec: Exec<'_>,
) -> Result<()> {
    fused_elementwise_into_uninit_multi(
        std::slice::from_mut(dest),
        inputs,
        plan,
        std::slice::from_ref(&validated),
        exec,
    )
}

/// Evaluate a plan into one or more fully-overwritten uninitialized destinations.
///
/// `validated[i]` must come from `validate_destination_layout_without_alloc`
/// for `dests[i]`'s layout. A single destination keeps the static kernel
/// specialization; several destinations always take the interpreter or the
/// chunked register machine.
pub(crate) fn fused_elementwise_into_uninit_multi<T: FusedScalar>(
    dests: &mut [StridedViewMut<'_, MaybeUninit<T>>],
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    validated: &[ValidatedDestinationLayout],
    mut exec: Exec<'_>,
) -> Result<()> {
    validate_plan_for_scalar::<T>(plan, inputs.len(), dests.len())?;
    let dims = dests[0].dims();
    for dest in dests.iter() {
        ensure_same_shape(dims, dest.dims())?;
    }
    for input in inputs {
        ensure_same_shape(dims, input.dims())?;
    }

    if dests.len() == 1
        && try_static_specialization_validated::<T, UninitializedStaticOutput>(
            &mut dests[0],
            inputs,
            plan,
            validated[0],
            exec.reborrow(),
        )?
    {
        return Ok(());
    }

    if dests[0].is_empty() {
        return Ok(());
    }
    interpret_fused_elementwise_into_uninit(dests, inputs, plan, exec)
}

fn interpret_fused_elementwise_into_uninit<T: FusedScalar>(
    dests: &mut [StridedViewMut<'_, MaybeUninit<T>>],
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    exec: Exec<'_>,
) -> Result<()> {
    let dims: strided_basic::InlineVec<usize> = dests[0].dims().iter().copied().collect();
    let dst_ptrs: strided_basic::OperandVec<OperandPtr<MaybeUninit<T>>> = dests
        .iter_mut()
        .map(|dest| OperandPtr::new(dest.as_mut_ptr()))
        .collect();
    let input_ptrs: strided_basic::OperandVec<OperandPtr<T>> = inputs
        .iter()
        .map(|input| OperandPtr::new(input.ptr() as *mut T))
        .collect();
    let mut strides_list: strided_basic::OperandVec<&[isize]> =
        strided_basic::OperandVec::with_capacity(dests.len() + inputs.len());
    for dest in dests.iter() {
        strides_list.push(dest.strides());
    }
    for input in inputs {
        strides_list.push(input.strides());
    }
    let total = dests[0].len();
    let (fused_dims, ordered_strides, kernel_plan) = if total <= SMALL_TENSOR_THRESHOLD {
        // SAFETY: `build_plan_fused_small` (strided-basic/src/execution.rs:87) needs matching
        // rank-indexed lengths and representable shape, stride and offset arithmetic. The lengths
        // match: `dims` is `dests[0]`'s, and every entry of `strides_list` has that rank, because
        // each operand's shape was checked equal to it before this call. Construction-time
        // `validate_bounds` (strided-view/src/view.rs:187) establishes only that each operand's
        // reachable offsets lie inside its slice; it does not establish the planner's arithmetic.
        // This path skips the dimension ordering (strided-basic/src/kernel.rs:134), so the
        // importance weight never forms; the arithmetic left is `fuse_dims`'s, and it is checked
        // (strided-basic/src/fuse.rs:63-65, :76-79).
        unsafe { build_plan_fused_small(&dims, &strides_list) }
    } else {
        // SAFETY: `build_plan_fused` (strided-basic/src/execution.rs:53) needs matching
        // rank-indexed lengths, a valid destination index and representable shape, stride and
        // offset arithmetic. The lengths match: `dims` is `dests[0]`'s, and every entry of
        // `strides_list` has that rank, because each operand's shape was checked equal to it
        // before this call. Index `0` is `dests[0]`. Construction-time `validate_bounds`
        // (strided-view/src/view.rs:187) establishes only that each operand's reachable offsets
        // lie inside its slice; the planner's arithmetic is checked. The importance weight shifts
        // `1u64` by up to `g * rank` bits (#450), but `compute_importance` checks every shift
        // (strided-basic/src/fuse.rs:179-182), the weighted product (:196) and the sum (:200),
        // skips size-1 axes (:186-190) and narrows the width if the packing does not fit (:207-231).
        unsafe { build_plan_fused(&dims, &strides_list, Some(0), core::mem::size_of::<T>()) }
    };

    let initial_offsets: strided_basic::OperandVec<isize> =
        ordered_strides.iter().map(|_| 0isize).collect();
    let seed = chunk_seed(inputs);
    let operands = dst_ptrs.len() + input_ptrs.len();
    let run_partition = |dims: &[usize],
                         blocks: &[usize],
                         strides_list: &[&[isize]],
                         offsets: &[isize]|
     -> Result<()> {
        let direct = direct_inputs(plan, seed, strides_list, dst_ptrs.len());
        register_file(plan, seed, |regs| {
            let run_block = |offsets: &[isize], len: usize, strides: &[isize]| -> Result<()> {
                if seed.is_some() && chunk::block_replay_eligible(strides, dst_ptrs.len(), operands)
                {
                    // SAFETY: `replay_chunked_uninit` (chunk.rs:339): `block_replay_eligible`
                    // just checked the strides (outputs 1, inputs 0 or 1). `offsets`, `len` and
                    // `strides` describe one block that `for_each_inner_block_preordered`
                    // generated over shapes checked equal, so each stride-1 operand's `offsets[i]
                    // .. + len` and each stride-0 input's `offsets[i]` are elements of that
                    // operand, inside its bounds. `regs` is this thread's private `SCRATCH`
                    // buffer (chunk.rs:103), handed out only to this closure, so no operand
                    // overlaps it, and it holds `register_file_len(plan)` values because `seed`
                    // is `Some` (chunk.rs:108). `direct` came from `direct_inputs`, which starts
                    // from `single_use_inputs` (fused.rs:1468), which never marks an input that
                    // `plan.outputs` names (chunk.rs:76), and then keeps only stride-1 inputs
                    // (fused.rs:1475). The plan passed `validate_plan_for_scalar`, and only this
                    // partition writes these destination elements (see `replay_partitions`,
                    // fused.rs:1668).
                    unsafe {
                        chunk::replay_chunked_uninit(
                            operand_ptrs(&dst_ptrs),
                            operand_const_ptrs(&input_ptrs),
                            plan,
                            offsets,
                            len,
                            strides,
                            &direct,
                            regs,
                        );
                    }
                    return Ok(());
                }
                // SAFETY: `interpret_inner_loop_uninit`'s contract (fused.rs:1713) holds:
                // `offsets`, `len` and `strides` describe one generated block over shapes checked
                // equal, so every element it reaches is inside each operand; only this partition
                // writes those destination elements (see `replay_partitions`); and the plan
                // passed `validate_plan_for_scalar`.
                unsafe {
                    interpret_inner_loop_uninit(
                        operand_ptrs(&dst_ptrs),
                        operand_const_ptrs(&input_ptrs),
                        plan,
                        offsets,
                        len,
                        strides,
                    );
                }
                Ok(())
            };
            // SAFETY: `for_each_inner_block_preordered` (strided-basic/src/execution.rs:115)
            // needs well-formed arrays, positive blocks, offsets that correspond to the layouts,
            // and valid callback accesses. `dims`, `blocks` and `strides_list` are one partition
            // of a `build_plan_fused*` result; `offsets` start at 0 relative to each operand's
            // base pointer (`initial_offsets`); and `run_block` only touches the elements of the
            // block it is handed (see the two calls inside it).
            unsafe {
                for_each_inner_block_preordered(dims, blocks, strides_list, offsets, run_block)
            }
        })
    };
    replay_partitions(
        &fused_dims,
        &kernel_plan.block,
        &ordered_strides,
        &initial_offsets,
        plan_class(plan),
        exec,
        &run_partition,
    )
}

/// Returns whether `T` has the chunked vectorized replay for plans that reach
/// the interpreter.
///
/// Those are plans with more than one instruction or output that match no
/// static specialization; single-instruction plans use the ordinary unfused
/// kernels for every `T`. When this is `false`, such plans run element by
/// element and are not expected to be faster than unfused passes. When it is
/// `true`, a block is replayed vectorized only if every output is unit-stride
/// and every input is unit-stride or broadcast along the innermost axis.
///
/// This is a property of the scalar type, not a promise about one call:
/// contiguity is decided per block at run time.
///
/// ```
/// use strided_fused::has_vectorized_replay;
///
/// assert!(has_vectorized_replay::<f64>());
/// assert!(has_vectorized_replay::<num_complex::Complex64>());
/// assert!(!has_vectorized_replay::<i64>());
/// ```
#[inline]
pub fn has_vectorized_replay<T: FusedScalar>() -> bool {
    chunk::is_chunk_scalar::<T>()
}

/// Evaluate a runtime-DAG elementwise plan into one or more destinations.
///
/// The plan is validated before any destination is written:
///
/// - `inputs.len()` must equal `plan.input_count`;
/// - `dests.len()` must equal `plan.outputs.len()`;
/// - instruction operands must reference earlier SSA values with the right
///   arity for their [`FusedOp`];
/// - every input and destination must have exactly the destination shape;
/// - each mutable destination layout must be injective, so two logical output
///   elements never map to the same memory address.
///
/// The implementation dispatches known single-output plans to existing static
/// `map_into`/`zip_map*_into` kernels, replays a block that is contiguous for
/// every operand through a chunked register machine, and falls back to a
/// per-element interpreter for arbitrary validated DAGs. Overlapping
/// source/destination memory is not supported by the strided kernels generally.
///
/// # Performance
///
/// Plans that reach the interpreter (more than one instruction or output, and
/// no static specialization) are replayed vectorized for `f32`, `f64`,
/// `Complex32`, and `Complex64` (complex values travel through structure-of-arrays
/// `(re, im)` register pairs). For integer and `bool` scalars they run the
/// per-element interpreter, so such a plan is not expected to beat the same
/// ops run as separate `zip_map2_into` passes; callers that fuse for speed
/// should decline multi-instruction regions of those dtypes (#528).
/// [`has_vectorized_replay`] reports this per scalar type.
///
/// # Numerics
///
/// For real floats (`f32`/`f64`), the chunked replay evaluates `Exp`, `Log`, `Sin`, `Cos`,
/// `Tanh`, `Expm1` and `Log1p` with the `elem-simd-math` slice kernels — the same kernels a
/// per-instruction dispatch through [`strided_basic::map_into_uninit_with_kernel`] uses, so the
/// fused and the non-fused route agree with each other. Against `std`'s scalar
/// functions those seven instructions differ by at most one ULP of their own
/// output magnitude; a chain of them multiplies that difference by the output
/// magnitude, so an exponential chain is not bit-stable to `std`. Every other real
/// instruction (`Add`, `Subtract`, `Multiply`, `Negate`, `Conj`, `Divide`,
/// `Abs`, `Maximum`, `Minimum`, `Clamp`, `Sqrt`, `Rsqrt`, `Pow`) and every complex
/// instruction (`Complex32`/`Complex64`, with `Divide` keeping `robust_complex_divide_*`
/// and `Expm1`/`Log1p` using `complex_expm1_*`/`complex_log1p_*`)
/// keep the exact scalar formulas of [`FusedScalar`] and are bit-identical to the
/// per-element replay.
///
/// Real `Maximum`, `Minimum`, and `Clamp` share the NaN-propagating select and
/// signed-zero contract of `strided_basic::nan_propagating_maximum` /
/// `nan_propagating_minimum` (issue #315): a NaN in any operand makes the
/// result NaN, and a tie keeps the left operand, so `maximum(-0.0, 0.0)` and
/// `clamp` on equal bounds preserve the signed zero of the left/bound operand.
/// Complex `Abs` returns the norm in the real component; complex `Maximum`,
/// `Minimum`, and `Clamp` compare by squared norm. Signed integer `Add`,
/// `Subtract`, `Multiply`, `Negate`, and `Abs` use wrapping arithmetic. `bool` supports
/// only copy-like identity plans and `Conj`; ambiguous arithmetic and
/// transcendental op/dtype pairs are rejected before any destination is
/// written.
///
/// # Errors
///
/// [`StridedError::RankMismatch`] reports a disagreement about counts or ranks:
/// `inputs.len()` or `dests.len()` against the plan, the operand count of an
/// instruction against its op's arity, or the rank of an input or destination
/// against the destination rank. [`StridedError::ShapeMismatch`] reports an
/// operand or destination whose rank matches but whose extents differ.
/// [`StridedError::InvalidAxis`] reports an instruction
/// or output referencing a value the plan has not defined yet,
/// [`StridedError::UnsupportedOp`] reports an instruction `T` cannot evaluate,
/// and [`StridedError::NonInjectiveOutputLayout`] a destination layout that
/// cannot be proven injective (aliasing elements, or a span the check cannot
/// represent). Every check runs before the first destination store.
pub fn fused_elementwise_into<T: FusedScalar>(
    dests: &mut [StridedViewMut<'_, T>],
    inputs: &[StridedView<'_, T>],
    plan: &FusedPlan,
    mut exec: Exec<'_>,
) -> Result<()> {
    validate_plan_for_scalar::<T>(plan, inputs.len(), dests.len())?;
    let validated = validate_shapes(dests, inputs)?;
    if try_static_specialization_initialized(dests, inputs, plan, validated, exec.reborrow())? {
        return Ok(());
    }
    interpret_fused_elementwise_into(dests, inputs, plan, exec)
}

#[cfg(test)]
#[path = "fused/tests/tests.rs"]
mod tests;
