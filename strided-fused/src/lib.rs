// A reduced dtype set (tensor4all/strided-rs#553) compiles out the per-dtype
// dispatch arms, which leaves their generic helpers and imports unreferenced.
#![cfg_attr(
    not(all(
        feature = "dtype-f64",
        feature = "dtype-f32",
        feature = "dtype-c64",
        feature = "dtype-c32",
        feature = "dtype-i32",
        feature = "dtype-i64",
        feature = "dtype-bool"
    )),
    allow(dead_code, unused_imports, unused_variables, unused_macros)
)]
#![doc = include_str!("../README.md")]

//! Runtime-DAG fused elementwise execution taking a `threadteam::Exec` placement token.
use strided_basic::*;
pub use strided_basic::{Result, StridedError, StridedView, StridedViewMut};
mod erased;
mod fused;
pub use erased::ErasedFusedPlan;
pub use fused::{
    fused_elementwise_into, has_vectorized_replay, FusedInst, FusedOp, FusedPlan, FusedScalar,
};
