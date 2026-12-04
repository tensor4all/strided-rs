//! A fused plan on a dtype whose `dtype-*` feature is off is rejected at
//! compile with `StridedError::UnsupportedDType`; the assertions follow the
//! features this test is built with, so they hold for every feature set.

use strided_basic::{KernelDType, StridedError};
use strided_fused::{ErasedFusedPlan, FusedInst, FusedOp, FusedPlan};

fn add_plan() -> FusedPlan {
    FusedPlan {
        input_count: 2,
        outputs: vec![2].into_iter().collect(),
        ops: vec![FusedInst {
            op: FusedOp::Add,
            inputs: vec![0, 1].into_iter().collect(),
        }]
        .into_iter()
        .collect(),
    }
}

#[test]
fn fused_compile_follows_the_compiled_dtype_set() {
    let cases = [
        (KernelDType::F32, cfg!(feature = "dtype-f32")),
        (KernelDType::F64, cfg!(feature = "dtype-f64")),
        (KernelDType::I32, cfg!(feature = "dtype-i32")),
        (KernelDType::I64, cfg!(feature = "dtype-i64")),
        (KernelDType::C32, cfg!(feature = "dtype-c32")),
        (KernelDType::C64, cfg!(feature = "dtype-c64")),
    ];
    for (dtype, compiled) in cases {
        let result = ErasedFusedPlan::compile(dtype, add_plan());
        if compiled {
            result.unwrap();
        } else {
            assert!(
                matches!(&result, Err(StridedError::UnsupportedDType { dtype: name }) if *name == dtype.label()),
                "{}: expected UnsupportedDType",
                dtype.label()
            );
        }
    }
}
