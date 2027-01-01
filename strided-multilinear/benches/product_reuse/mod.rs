//! Private experimental treatments and control for tensor4all/strided-rs#667.
//!
//! This module lives under `benches/` so it stays completely private to the
//! benchmark and integration tests without altering `strided-multilinear`'s
//! public API or default `SegPolyPlan` execution contract.

pub mod control;
pub mod fixtures;
pub mod key;
pub mod oracle;
pub mod ordered;
pub mod reassoc;
