#![doc = include_str!("../README.md")]
// As in strided-basic: a build whose `dtype-*` set holds no numeric dtype (bool only,
// or none) compiles the numeric fused arms down to their `UnsupportedDType` arm,
// leaving their kernels without a caller. Every build with a numeric dtype is linted
// in full.
#![cfg_attr(
    not(any(
        feature = "dtype-f32",
        feature = "dtype-f64",
        feature = "dtype-i32",
        feature = "dtype-i64"
    )),
    allow(dead_code, unused_imports, unused_macros, unused_variables)
)]

//! Runtime-DAG fused elementwise execution taking a `threadteam::Exec` placement token.
use strided_basic::*;
pub use strided_basic::{Result, StridedError, StridedView, StridedViewMut};
mod erased;
mod fused;
pub use erased::ErasedFusedPlan;
pub use fused::{
    fused_elementwise_into, has_vectorized_replay, FusedInst, FusedOp, FusedPlan, FusedScalar,
};
