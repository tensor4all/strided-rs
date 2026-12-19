//! Cache-efficient tensor permutation / transpose.
//!
//! This crate provides optimized copy and permutation operations for strided
//! multidimensional arrays. It is designed as a single-responsibility crate
//! sitting between `strided-view` (data structures) and `strided-kernel`
//! (general map/reduce/broadcast operations).
//!
//! # Dependency graph
//!
//! ```text
//! strided-view -> strided-perm -> strided-kernel
//! ```
//!
//! # Threading
//!
//! Every copy takes an [`Exec`] placement token as its last
//! parameter and splits the permutation within that budget. The width is
//! decided by the token: the serial time of the copy against the dispatch cost
//! of one section (`Exec::width_for`). The serial estimate is layout- and
//! footprint-aware: a contiguous copy uses [`copy_ns_per_element`] times its
//! elements, while a strided or transposing walk (or one past the class's L2)
//! is priced by [`copy_ns_per_element_for_plan`] from the run length of the
//! permutation engine's own planned walk and the working set, so a copy too
//! small to repay a fan-out runs on the calling thread whatever the budget.
//! [`copy_walk_runs`] exposes the same run calculation for `CopyPlan`'s
//! destination-stride-ordered fused walk. The crate never reaches a global pool;
//! pass `Exec::serial()` for a copy on the calling thread.

mod copy;
mod cost;
mod fuse;
mod host;
mod hptt;

// Re-export primary API
pub use copy::{
    copy_conj_into, copy_conj_into_uninit, copy_into, copy_into_col_major, copy_into_uninit,
};
pub use cost::{copy_ns_per_element_for_plan, copy_walk_runs};
pub use fuse::{plan_bilateral_fusion, BilateralFusionPlan, FusionPlanError};
pub use host::{copy_ns_per_element, copy_ns_per_element_of, HostClass};
// Re-export the placement types that appear in the public signatures, so a
// caller names the same `threadteam` copy the crate was built against and
// needs no direct `threadteam` dependency of its own.
pub use threadteam::{Exec, Pool, PoolBuilder};

// Constants
pub const BLOCK_MEMORY_SIZE: usize = 32 * 1024;
pub const CACHE_LINE_SIZE: usize = 64;
