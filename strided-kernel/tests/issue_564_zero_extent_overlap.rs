//! Empty layouts touch no bytes even when the supplied backing extent is nonempty.
#![cfg(feature = "dtype-f64")]

use core::{mem::MaybeUninit, ptr::NonNull};
use strided_kernel::{
    erased_map_into, erased_map_into_uninit, ErasedMapOp, ErasedRawStridedMut, ErasedRawStridedPtr,
    ErasedRawStridedUninitMut, ErasedReducePlan, Exec, KernelDType, ReduceOp,
};

#[test]
fn empty_maps_with_shared_nonempty_backing_leave_storage_unchanged() {
    let mut values = [7.0f64; 8];
    let base = NonNull::new(values.as_mut_ptr().cast::<u8>()).unwrap();
    let inside = NonNull::new(base.as_ptr().wrapping_add(32)).unwrap();
    // SAFETY: both pointers address the same live, aligned, initialized allocation.
    // Empty descriptors form zero-byte references, and neither map accesses storage.
    unsafe {
        let input = ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 8, &[0], &[1], 0)
            .unwrap();
        let mut dest =
            ErasedRawStridedMut::from_raw_parts(KernelDType::F64, base, 64, &[0], &[1], 0).unwrap();
        erased_map_into(
            KernelDType::F64,
            ErasedMapOp::Negate,
            &mut dest,
            &input,
            Exec::serial(),
        )
        .unwrap();
        let mut dest =
            ErasedRawStridedUninitMut::from_raw_parts(KernelDType::F64, base, 64, &[0], &[1], 0)
                .unwrap();
        erased_map_into_uninit(
            KernelDType::F64,
            ErasedMapOp::Negate,
            &mut dest,
            &input,
            Exec::serial(),
        )
        .unwrap();
    }
    assert_eq!(values, [7.0; 8]);
}

#[test]
fn empty_reduction_with_shared_nonempty_backing_still_writes_identity() {
    let mut values = [MaybeUninit::new(7.0f64); 8];
    let mut dest = ErasedRawStridedUninitMut::from_uninit_slice(&mut values, &[], &[], 4).unwrap();
    let inside = NonNull::new(
        dest.data_as_uninit_mut::<f64>()
            .unwrap()
            .as_mut_ptr()
            .wrapping_add(4)
            .cast::<u8>(),
    )
    .unwrap();
    // SAFETY: the pointer derives from the destination's borrow and addresses eight
    // initialized bytes. The empty input forms no reference to those bytes; only
    // the destination writes them, after conversion has completed.
    let input =
        unsafe { ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 8, &[0], &[1], 0) }
            .unwrap();
    let plan = ErasedReducePlan::compile(KernelDType::F64, ReduceOp::Sum, &[0], &[1]).unwrap();
    plan.execute_uninit(&mut dest, &input, Exec::serial())
        .unwrap();
    // SAFETY: all slots were initialized above, and the successful reduction
    // overwrote only the scalar destination at offset 4 with the sum identity.
    let actual = values.map(|value| unsafe { value.assume_init() });
    assert_eq!(actual, [7.0, 7.0, 7.0, 7.0, 0.0, 7.0, 7.0, 7.0]);
}
