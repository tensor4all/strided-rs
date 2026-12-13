use super::*;

#[test]
fn typed_erased_storage_covers_all_kernel_dtypes() {
    macro_rules! check {
        ($ty:ty, $value:expr) => {{
            let mut initialized = [$value, $value];
            let dims = [2usize];
            let strides = [1isize];
            let reference =
                ErasedRawStridedRef::from_slice(&initialized, &dims, &strides, 0).unwrap();
            assert_eq!(reference.data_as::<$ty>().unwrap().len(), 2);
            let mut mutable =
                ErasedRawStridedMut::from_slice_mut(&mut initialized, &dims, &strides, 0).unwrap();
            assert_eq!(mutable.data_as::<$ty>().unwrap().len(), 2);
            assert_eq!(mutable.data_as_mut::<$ty>().unwrap().len(), 2);
            let mut uninitialized = [MaybeUninit::<$ty>::uninit(); 2];
            let mut destination = ErasedRawStridedUninitMut::from_uninit_slice(
                &mut uninitialized,
                &dims,
                &strides,
                0,
            )
            .unwrap();
            assert_eq!(destination.data_as_uninit_mut::<$ty>().unwrap().len(), 2);
        }};
    }

    check!(f32, 1.0f32);
    check!(f64, 1.0f64);
    check!(i32, 1i32);
    check!(i64, 1i64);
    check!(bool, true);
    check!(Complex32, Complex32::new(1.0, 0.0));
    check!(Complex64, Complex64::new(1.0, 0.0));
}

#[test]
fn raw_bool_descriptor_reports_the_first_invalid_byte() {
    let mut bytes = vec![1u8; 4096];
    bytes[4000] = 3;
    bytes[4001] = 9;
    let dims = [bytes.len()];
    let strides = [1isize];
    let ptr = NonNull::new(bytes.as_mut_ptr()).unwrap();
    // SAFETY: `from_raw_parts` (raw.rs:204) wants a `bool`-aligned (align 1)
    // allocation of `bytes.len()` initialized bytes alive for the descriptor's
    // use: `ptr` heads the live `Vec<u8>` `bytes`, which outlives `erased` and
    // is accessed only through `ptr` from here on. Invalid bool bytes are
    // allowed until `try_as_ref_after_no_overlap` validates them.
    let erased = unsafe {
        ErasedRawStridedPtr::from_raw_parts(KernelDType::Bool, ptr, bytes.len(), &dims, &strides, 0)
    }
    .unwrap();
    // SAFETY: (raw.rs:270) nothing else is borrowed from `bytes`, so no mutable
    // allocation overlaps it and nothing writes during the call; the
    // allocation contract above still holds.
    assert!(matches!(
        unsafe { erased.try_as_ref_after_no_overlap() },
        Err(crate::StridedError::InvalidBoolByte { value: 3 })
    ));

    // Write through the handed off pointer so no reborrow of `bytes`
    // invalidates it.
    // SAFETY: indices 4000 and 4001 are below `bytes.len() == 4096`, `ptr`
    // carries the `Vec`'s write provenance, and the descriptor contract
    // (raw.rs:212) allows the owner's sequential mutation through
    // that same pointer before the next conversion.
    unsafe {
        *ptr.as_ptr().add(4000) = 0;
        *ptr.as_ptr().add(4001) = 1;
    }
    // SAFETY: as the first conversion above; the writes have finished.
    assert!(unsafe { erased.try_as_ref_after_no_overlap() }.is_ok());
}

#[test]
fn rejects_usize_max_dimension_before_isize_truncation() {
    let data = [false; 1];
    let dims = [usize::MAX];
    let strides = [-1isize];
    assert!(matches!(
        RawStridedRef::new(&data, &dims, &strides, 0),
        Err(crate::StridedError::OffsetOverflow)
    ));
    let mut data = [false; 1];
    assert!(matches!(
        RawStridedMut::new(&mut data, &dims, &strides, 0),
        Err(crate::StridedError::OffsetOverflow)
    ));
    assert!(matches!(
        ErasedRawStridedRef::from_slice(&data, &dims, &strides, 0),
        Err(crate::StridedError::OffsetOverflow)
    ));
    let mut data = [false; 1];
    assert!(matches!(
        ErasedRawStridedMut::from_slice_mut(&mut data, &dims, &strides, 0),
        Err(crate::StridedError::OffsetOverflow)
    ));
    let ptr = NonNull::new(data.as_mut_ptr()).unwrap();
    // SAFETY: `from_raw_parts` (raw.rs:204) wants an aligned allocation of
    // `data.len()` initialized bytes: `ptr` heads the live `[bool; 1]`
    // `data`, and `bool` is one aligned byte. The call returns the bounds
    // error before any byte is read.
    assert!(matches!(
        unsafe {
            ErasedRawStridedPtr::from_raw_parts(
                KernelDType::Bool,
                ptr.cast(),
                data.len(),
                &dims,
                &strides,
                0,
            )
        },
        Err(crate::StridedError::OffsetOverflow)
    ));
    let mut data = vec![MaybeUninit::<bool>::uninit(); 1];
    assert!(matches!(
        ErasedRawStridedUninitMut::from_uninit_slice(&mut data, &dims, &strides, 0),
        Err(crate::StridedError::OffsetOverflow)
    ));
}

#[test]
fn empty_raw_views_use_dangling_base_pointers_for_extreme_offsets() {
    let dims = [0usize];
    let strides = [1isize];
    let data: [f64; 0] = [];
    let raw = RawStridedRef::new(&data, &dims, &strides, isize::MAX).unwrap();
    assert_eq!(raw.ptr(), NonNull::<f64>::dangling().as_ptr());

    let mut data: [f64; 0] = [];
    let mut raw = RawStridedMut::new(&mut data, &dims, &strides, isize::MAX).unwrap();
    assert_eq!(raw.ptr(), NonNull::<f64>::dangling().as_ptr());
    assert_eq!(raw.as_mut_ptr(), NonNull::<f64>::dangling().as_ptr());
}

#[test]
fn raw_ref_rejects_out_of_bounds_layout() {
    let data = [0.0f64; 4];
    let err = RawStridedRef::new(&data, &[2, 3], &[3, 1], 0).unwrap_err();
    assert!(matches!(err, crate::StridedError::OffsetOverflow));
}

#[test]
fn raw_mut_can_reborrow_as_view() {
    let mut data = [1, 2, 3, 4];
    let mut raw = RawStridedMut::new(&mut data, &[2, 2], &[2, 1], 0).unwrap();
    {
        let view = raw.as_view();
        assert_eq!(view.dims(), &[2, 2]);
    }
    let view_mut = raw.as_view_mut();
    assert_eq!(view_mut.get(&[1, 1]), 4);
}

#[test]
fn raw_descriptors_debug_print_layout_without_the_buffer() {
    let dims = [64usize];
    let strides = [1isize];
    let values = [1.5f64; 64];
    let reference = ErasedRawStridedRef::from_slice(&values, &dims, &strides, 0).unwrap();
    let typed = RawStridedRef::new(&values, &dims, &strides, 0).unwrap();

    let mut mutable_values = [1.5f64; 64];
    let mutable =
        ErasedRawStridedMut::from_slice_mut(&mut mutable_values, &dims, &strides, 0).unwrap();
    let mut typed_values = [1.5f64; 64];
    let typed_mut = RawStridedMut::new(&mut typed_values, &dims, &strides, 0).unwrap();

    let mut uninit_values = [MaybeUninit::<f64>::uninit(); 64];
    let uninit_mut =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninit_values, &dims, &strides, 0)
            .unwrap();

    // Exact strings, so a summary that grows a `data` field fails here.
    assert_eq!(
        format!("{reference:?}"),
        "ErasedRawStridedRef { dtype: F64, byte_len: 512, dims: [64], strides: [1], offset: 0 }"
    );
    assert_eq!(
        format!("{mutable:?}"),
        "ErasedRawStridedMut { dtype: F64, byte_len: 512, dims: [64], strides: [1], offset: 0 }"
    );
    assert_eq!(
        format!("{uninit_mut:?}"),
        "ErasedRawStridedUninitMut { dtype: F64, byte_len: 512, dims: [64], strides: [1], offset: 0 }"
    );
    assert_eq!(
        format!("{typed:?}"),
        "RawStridedRef { data_len: 64, dims: [64], strides: [1], offset: 0 }"
    );
    assert_eq!(
        format!("{typed_mut:?}"),
        "RawStridedMut { data_len: 64, dims: [64], strides: [1], offset: 0 }"
    );
}

#[test]
fn zero_extent_with_nonzero_backing_bytes_does_not_overlap() {
    let mut initialized = [1.0f64; 8];
    let initialized_dest =
        ErasedRawStridedMut::from_slice_mut(&mut initialized, &[8], &[1], 0).unwrap();
    let inside = NonNull::new(initialized_dest.data.as_mut_ptr().wrapping_add(32)).unwrap();
    // SAFETY: the pointer derives from the destination's exclusive borrow and
    // addresses eight initialized, f64-aligned bytes within its live allocation.
    // Only addresses are compared; no input reference or conflicting access is made.
    let empty_input =
        unsafe { ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 8, &[0], &[1], 0) }
            .unwrap();
    // SAFETY: the same eight initialized bytes also cover this one-element layout.
    let nonempty_input =
        unsafe { ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 8, &[1], &[1], 0) }
            .unwrap();
    assert!(nonempty_input.overlaps_mut(&initialized_dest).unwrap());
    let initialized_overlap = empty_input.overlaps_mut(&initialized_dest).unwrap();

    let mut storage = [MaybeUninit::new(1.0f64); 8];
    let uninit_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut storage, &[8], &[1], 0).unwrap();
    let inside = NonNull::new(uninit_dest.data.as_mut_ptr().cast::<u8>().wrapping_add(32)).unwrap();
    // SAFETY: despite its MaybeUninit wrapper, every backing element was initialized
    // above. The pointer derives from the destination and addresses eight aligned,
    // readable bytes. The descriptor is used only for address comparisons.
    let empty_input =
        unsafe { ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 8, &[0], &[1], 0) }
            .unwrap();
    // SAFETY: the same initialized bytes cover this one-element layout too.
    let nonempty_input =
        unsafe { ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 8, &[1], &[1], 0) }
            .unwrap();
    assert!(nonempty_input.overlaps_uninit_mut(&uninit_dest).unwrap());
    let uninitialized_overlap = empty_input.overlaps_uninit_mut(&uninit_dest).unwrap();

    assert_eq!([initialized_overlap, uninitialized_overlap], [false, false]);
}

#[test]
fn a_zero_length_range_never_overlaps_another_range() {
    // #561: the half-open test alone reports an empty range whose start sits
    // strictly inside the other range as overlapping.
    let start = 0x1000usize;
    assert!(!ranges_overlap(start + 32, 0, start, 64).unwrap());
    assert!(!ranges_overlap(start, 64, start + 32, 0).unwrap());
    // A non-empty range at the same address still overlaps.
    assert!(ranges_overlap(start + 32, 8, start, 64).unwrap());
}

#[test]
fn a_zero_length_input_inside_its_destination_does_not_overlap() {
    // #561: an empty input whose base sits strictly inside the destination used
    // to be reported as overlapping its own destination.
    let empty_dims = [0usize];
    let one_dim = [1usize];
    let strides = [1isize];

    let mut initialized = [1.0f64; 8];
    let initialized_dest =
        ErasedRawStridedMut::from_slice_mut(&mut initialized, &[8], &[1], 0).unwrap();
    // An `f64`-aligned address strictly inside the 64-byte destination.
    let inside_initialized =
        NonNull::new(initialized_dest.data.as_mut_ptr().wrapping_add(32)).unwrap();
    // SAFETY: `from_raw_parts` (raw.rs:204) wants a pointer into an allocation
    // aligned for `dtype` with `byte_len` readable bytes: `inside_initialized`
    // sits 32 bytes into the live 64-byte destination, and `byte_len == 0`
    // claims no byte at all, so nothing is ever read through it. The address is
    // compared only, which the descriptor contract allows.
    let empty_input = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::F64,
            inside_initialized,
            0,
            &empty_dims,
            &strides,
            0,
        )
    }
    .unwrap();
    assert!(!empty_input.overlaps_mut(&initialized_dest).unwrap());
    // The same address with one readable element does overlap, so the empty
    // guard does not swallow the real case.
    // SAFETY: as above, with `byte_len == 8`: those 8 bytes lie 32..40 inside
    // the same live 64-byte destination, and `dims = [1]` reaches offset 0.
    let non_empty_input = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::F64,
            inside_initialized,
            8,
            &one_dim,
            &strides,
            0,
        )
    }
    .unwrap();
    assert!(non_empty_input.overlaps_mut(&initialized_dest).unwrap());

    let mut uninitialized = [MaybeUninit::<f64>::uninit(); 8];
    let uninit_dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut uninitialized, &[8], &[1], 0).unwrap();
    let inside_uninit =
        NonNull::new(uninit_dest.data.as_mut_ptr().cast::<u8>().wrapping_add(32)).unwrap();
    // SAFETY: `from_raw_parts` (raw.rs:204) wants a pointer into an allocation
    // aligned for `dtype` with `byte_len` readable bytes: `inside_uninit` sits
    // 32 bytes into the live 64-byte destination, and `byte_len == 0` claims no
    // byte, so nothing is read through it.
    let empty_uninit_input = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::F64,
            inside_uninit,
            0,
            &empty_dims,
            &strides,
            0,
        )
    }
    .unwrap();
    assert!(!empty_uninit_input
        .overlaps_uninit_mut(&uninit_dest)
        .unwrap());
}
