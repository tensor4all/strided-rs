//! Empty erased layouts expose no backing storage (#564).
use core::{mem::MaybeUninit, ptr::NonNull};
use strided_view::{
    ErasedRawStridedMut, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut,
    KernelDType, StridedError,
};

#[test]
fn empty_erased_layouts_expose_no_backing_storage() {
    let mut values = [1.0f64; 8];
    let empty = ErasedRawStridedRef::from_slice(&values, &[2, 0], &[0, 1], -7).unwrap();
    assert_eq!(empty.data_as::<f64>().unwrap(), &[]);
    assert_eq!(empty.offset(), -7);
    let mut empty = ErasedRawStridedMut::from_slice_mut(&mut values, &[0], &[1], 0).unwrap();
    assert_eq!(empty.data_as::<f64>().unwrap(), &[]);
    assert_eq!(empty.data_as_mut::<f64>().unwrap(), &[]);
    let mut slots = [MaybeUninit::new(1.0f64); 8];
    let mut empty =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut slots, &[0], &[1], 0).unwrap();
    assert_eq!(empty.data_as_uninit_mut::<f64>().unwrap().len(), 0);

    let ptr = NonNull::new(values.as_mut_ptr().cast::<u8>()).unwrap();
    // SAFETY: the allocation holds 64 initialized, aligned bytes. Every empty
    // descriptor below borrows zero bytes, and no conflicting accesses occur.
    unsafe {
        let empty =
            ErasedRawStridedRef::from_raw_parts(KernelDType::F64, ptr, 64, &[0], &[1], 0).unwrap();
        assert_eq!(empty.data_as::<f64>().unwrap(), &[]);
        let mut empty =
            ErasedRawStridedMut::from_raw_parts(KernelDType::F64, ptr, 64, &[0], &[1], 0).unwrap();
        assert_eq!(empty.data_as_mut::<f64>().unwrap(), &[]);
        let mut empty_uninit =
            ErasedRawStridedUninitMut::from_raw_parts(KernelDType::F64, ptr, 64, &[0], &[1], 0)
                .unwrap();
        assert_eq!(empty_uninit.data_as_uninit_mut::<f64>().unwrap().len(), 0);
        let input =
            ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, ptr, 64, &[1], &[1], 0).unwrap();
        assert!(!input.overlaps_mut(&empty).unwrap());
        assert!(!input.overlaps_uninit_mut(&empty_uninit).unwrap());
        let input = input.try_as_ref_after_no_overlap().unwrap();
        assert_eq!(input.data_as::<f64>().unwrap(), &[1.0; 8]);
    }
    assert_eq!(values, [1.0; 8]);
}

#[test]
fn empty_pointer_conversion_does_not_scan_bool_backing_bytes() {
    let bytes = [2u8; 8];
    let ptr = NonNull::new(bytes.as_ptr().cast_mut()).unwrap();
    // SAFETY: Ptr allows temporarily invalid bool bytes in initialized storage.
    // There is no mutable alias, and conversion validates any nonempty extent
    // before forming a typed bool reference.
    unsafe {
        let empty =
            ErasedRawStridedPtr::from_raw_parts(KernelDType::Bool, ptr, 8, &[0], &[1], 0).unwrap();
        let empty = empty.try_as_ref_after_no_overlap().unwrap();
        assert_eq!(empty.data_as::<bool>().unwrap(), &[]);
        let nonempty =
            ErasedRawStridedPtr::from_raw_parts(KernelDType::Bool, ptr, 8, &[1], &[0], 0).unwrap();
        assert!(matches!(
            nonempty.try_as_ref_after_no_overlap(),
            Err(StridedError::InvalidBoolByte { value: 2 })
        ));
    }
}

#[test]
fn empty_raw_storage_still_validates_original_extent() {
    let mut values = [1.0f64; 8];
    let ptr = NonNull::new(values.as_mut_ptr().cast::<u8>()).unwrap();
    // SAFETY: the live allocation supplies all claimed initialized bytes; these
    // malformed lengths are rejected before references or typed access are made.
    unsafe {
        assert!(matches!(
            ErasedRawStridedRef::from_raw_parts(KernelDType::F64, ptr, 7, &[0], &[1], 0,),
            Err(StridedError::ByteLengthMismatch { .. })
        ));
        assert!(matches!(
            ErasedRawStridedMut::from_raw_parts(KernelDType::F64, ptr, 7, &[0], &[1], 0,),
            Err(StridedError::ByteLengthMismatch { .. })
        ));
        assert!(matches!(
            ErasedRawStridedUninitMut::from_raw_parts(KernelDType::F64, ptr, 7, &[0], &[1], 0,),
            Err(StridedError::ByteLengthMismatch { .. })
        ));
    }
}
