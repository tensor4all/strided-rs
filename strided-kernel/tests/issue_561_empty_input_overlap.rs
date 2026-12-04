//! A zero-byte erased input is a no-op, not an overlap (#561).
#![cfg(feature = "dtype-f64")]

use core::mem::MaybeUninit;
use core::ptr::NonNull;
use strided_kernel::{
    erased_map_into_uninit, ErasedMapOp, ErasedRawStridedPtr, ErasedRawStridedUninitMut, Exec,
    KernelDType,
};

#[test]
fn zero_length_input_inside_the_destination_is_not_an_overlap() {
    let mut buffer = vec![MaybeUninit::<f64>::new(7.0); 8];
    // An `f64`-aligned address strictly inside the 64-byte destination.
    let inside = NonNull::new(buffer.as_mut_ptr().wrapping_add(4).cast::<u8>()).unwrap();
    // SAFETY: `ErasedRawStridedUninitMut::from_uninit_slice` (strided-view/src/raw.rs:794) needs
    // an aligned, writable `MaybeUninit<f64>` buffer alive for the descriptor's use: `buffer` is
    // exactly that, and its only other handle is `inside`, a raw pointer that is never
    // dereferenced. The zero extent makes the call write nothing.
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut buffer, &[0], &[1], 0).unwrap();
    // SAFETY: `from_raw_parts` (strided-view/src/raw.rs:204) needs a pointer into an allocation
    // aligned for the dtype with `byte_len` initialized, readable bytes that stay alive for the
    // descriptor's use: `inside` sits 32 bytes into the live 64-byte `buffer` allocation and is
    // `f64`-aligned. `byte_len == 0` claims no readable byte and `dims = [0]` reaches no element,
    // so nothing is read through it; the address only has to be compared, which its contract
    // allows (strided-view/src/raw.rs:211).
    let input =
        unsafe { ErasedRawStridedPtr::from_raw_parts(KernelDType::F64, inside, 0, &[0], &[1], 0) }
            .unwrap();

    let result = erased_map_into_uninit(
        KernelDType::F64,
        ErasedMapOp::Negate,
        &mut dest,
        &input,
        Exec::serial(),
    );
    // A zero-byte input has nothing to read, so it cannot overlap the destination: the call is a
    // no-op instead of `StridedError::OverlappingInputOutput { input: 0 }`.
    assert!(
        result.is_ok(),
        "a zero-length input must not be reported as overlapping: {result:?}"
    );
    // The destination has a zero extent, so no slot was written.
    for slot in &buffer {
        // SAFETY: every slot was built by `MaybeUninit::new(7.0)` and the zero-extent call above
        // writes nothing, so each one is still initialized.
        assert_eq!(unsafe { slot.assume_init() }, 7.0);
    }
}
