use strided_kernel::Pool;

/// Shared four-worker pool for the bounded entries of this test.
fn pool() -> &'static Pool {
    static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Pool::builder().threads(4).build().unwrap())
}

/// A token with at most the given number of slots of the shared pool.
fn bounded(threads: usize) -> Exec<'static> {
    Exec::new(pool(), threads).unwrap()
}

use core::mem::MaybeUninit;
use num_complex::{Complex32, Complex64};
use strided_kernel::{
    ErasedConcatenatePlan, ErasedPadPlan, ErasedRawStridedMut, ErasedRawStridedPtr,
    ErasedRawStridedRef, ErasedRawStridedUninitMut, ErasedReversePlan, ErasedSlicePlan, Exec,
    KernelDType, StridedError,
};

fn as_bytes<T>(data: &[T]) -> &[u8] {
    // SAFETY: `slice::from_raw_parts` needs `size_of_val(data)` initialized, readable bytes at
    // `data`'s address for the borrow. `data` is a live `&[T]` covering exactly those bytes, and
    // `u8` needs no alignment. The bytes are all initialized only if `T` has no padding: every
    // call in this file (lines 200, 438, 474, 554, 569, 597, 648, 697, 715, 746, 774, 968, 981)
    // passes an `i32` or `f64` array, or a one-element array of a `KernelStorageElement` (`f32`,
    // `f64`, `i32`, `i64`, `bool`, `Complex32`, `Complex64`), none of which has padding. This
    // generic safe helper would expose padding bytes for a padded `T`.
    unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u8>(), core::mem::size_of_val(data)) }
}

fn assume_init_vec<T>(data: Vec<MaybeUninit<T>>) -> Vec<T> {
    let mut data = core::mem::ManuallyDrop::new(data);
    // SAFETY: `Vec::from_raw_parts` needs the pointer, length and capacity of a `Vec` allocated
    // for the target type, with the first `len` values initialized. `MaybeUninit<T>` has the size
    // and alignment of `T`, and `ManuallyDrop` hands over `data`'s own allocation exactly once.
    // Initialization is the callers': (lines 82, 163, 243, 984) pass buffers that a successful
    // `ErasedSlicePlan`, `ErasedReversePlan` or `ErasedConcatenatePlan` `execute_uninit` filled
    // through a layout that reaches every slot (`[len]`/`[1]`, `[2; 9]` column-major over 512
    // slots, `[4]`/`[1]`), each documented to overwrite every reachable slot
    // (strided-kernel/src/erased.rs:290, :417, strided-basic/src/erased.rs:230), or a buffer
    // created as `MaybeUninit::new(f64::NAN)` in every slot.
    unsafe { Vec::from_raw_parts(data.as_mut_ptr().cast::<T>(), data.len(), data.capacity()) }
}

fn assert_uninit_slice<T>(dtype: KernelDType, operand: Vec<T>, expected: Vec<T>)
where
    T: Copy + core::fmt::Debug + PartialEq + strided_kernel::KernelStorageElement,
{
    let dims = [operand.len()];
    let strides = [1isize];
    let starts = [0usize];
    let limits = [operand.len()];
    let slice_strides = [1usize];
    let plan = ErasedSlicePlan::compile(
        dtype,
        &dims,
        &strides,
        &dims,
        &strides,
        &starts,
        &limits,
        &slice_strides,
    )
    .unwrap();
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand_ref);
    let mut dest = Vec::<MaybeUninit<T>>::with_capacity(operand.len());
    // SAFETY: `set_len` needs `new_len <= capacity` and the first `new_len` values initialized.
    // The capacity is `operand.len()` from `with_capacity` just above, and `MaybeUninit<T>` needs
    // no initialization.
    unsafe {
        dest.set_len(operand.len());
    }
    let mut dest_ref =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut dest, &dims, &strides, 0).unwrap();

    plan.execute_uninit(&mut dest_ref, &operand_ptr, bounded(2))
        .unwrap();

    assert_eq!(assume_init_vec(dest), expected);
}

/// Build a zero-extent destination from `[MaybeUninit<T>; 0]`.
///
/// The buffer is correctly aligned for `T` (`[MaybeUninit<T>; 0]` has
/// `align_of::<T>()`), so this covers the zero-extent path rather than
/// acceptance of misaligned empty storage. The latter is rejected under the
/// #434 contract and is guarded by
/// `strided-view/tests/erased_empty_alignment.rs`.
fn assert_empty_uninit_slice<T>(dtype: KernelDType)
where
    T: Copy + strided_kernel::KernelStorageElement,
{
    let dims = [0usize];
    let strides = [1isize];
    let starts = [0usize];
    let limits = [0usize];
    let slice_strides = [1usize];
    let plan = ErasedSlicePlan::compile(
        dtype,
        &dims,
        &strides,
        &dims,
        &strides,
        &starts,
        &limits,
        &slice_strides,
    )
    .unwrap();
    let operand: [T; 0] = [];
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand_ref);
    let mut empty_bytes: [MaybeUninit<T>; 0] = [];
    let mut dest_ref =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut empty_bytes, &dims, &strides, 0).unwrap();

    plan.execute_uninit(&mut dest_ref, &operand_ptr, Exec::serial())
        .unwrap();
}

#[test]
fn erased_slice_uninit_executes_every_kernel_dtype() {
    if cfg!(feature = "dtype-f32") {
        assert_uninit_slice(KernelDType::F32, vec![1.0f32, -2.0], vec![1.0, -2.0]);
    }
    assert_uninit_slice(KernelDType::F64, vec![1.0f64, -2.0], vec![1.0, -2.0]);
    if cfg!(feature = "dtype-i32") {
        assert_uninit_slice(KernelDType::I32, vec![1i32, -2], vec![1, -2]);
    }
    if cfg!(feature = "dtype-i64") {
        assert_uninit_slice(KernelDType::I64, vec![1i64, -2], vec![1, -2]);
    }
    if cfg!(feature = "dtype-bool") {
        assert_uninit_slice(KernelDType::Bool, vec![true, false], vec![true, false]);
    }
    if cfg!(feature = "dtype-c32") {
        assert_uninit_slice(
            KernelDType::C32,
            vec![Complex32::new(1.0, 2.0), Complex32::new(-2.0, 3.0)],
            vec![Complex32::new(1.0, 2.0), Complex32::new(-2.0, 3.0)],
        );
    }
    if cfg!(feature = "dtype-c64") {
        assert_uninit_slice(
            KernelDType::C64,
            vec![Complex64::new(1.0, 2.0), Complex64::new(-2.0, 3.0)],
            vec![Complex64::new(1.0, 2.0), Complex64::new(-2.0, 3.0)],
        );
    }
}

#[test]
fn erased_slice_uninit_accepts_aligned_empty_storage_for_every_kernel_dtype() {
    if cfg!(feature = "dtype-f32") {
        assert_empty_uninit_slice::<f32>(KernelDType::F32);
    }
    assert_empty_uninit_slice::<f64>(KernelDType::F64);
    if cfg!(feature = "dtype-i32") {
        assert_empty_uninit_slice::<i32>(KernelDType::I32);
    }
    if cfg!(feature = "dtype-i64") {
        assert_empty_uninit_slice::<i64>(KernelDType::I64);
    }
    if cfg!(feature = "dtype-bool") {
        assert_empty_uninit_slice::<bool>(KernelDType::Bool);
    }
    if cfg!(feature = "dtype-c32") {
        assert_empty_uninit_slice::<Complex32>(KernelDType::C32);
    }
    if cfg!(feature = "dtype-c64") {
        assert_empty_uninit_slice::<Complex64>(KernelDType::C64);
    }
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_reverse_uninit_handles_rank_above_inline_limit() {
    let dims = [2usize; 9];
    let strides = [1isize, 2, 4, 8, 16, 32, 64, 128, 256];
    let axes = [0usize, 8];
    let operand: Vec<i32> = (0..512).collect();
    let plan =
        ErasedReversePlan::compile(KernelDType::I32, &dims, &strides, &strides, &axes).unwrap();
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand_ref);
    let mut dest = vec![MaybeUninit::<i32>::uninit(); operand.len()];
    let mut dest_ref =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut dest, &dims, &strides, 0).unwrap();

    plan.execute_uninit(&mut dest_ref, &operand_ptr, Exec::serial())
        .unwrap();

    let dest = assume_init_vec(dest);
    assert_eq!(dest[0], operand[257]);
    assert_eq!(dest[511], operand[254]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_pad_and_concatenate_uninit_cover_noncontiguous_and_multi_input_outputs() {
    let operand_dims = [2usize];
    let operand_strides = [1isize];
    let padded_dims = [4usize];
    let padded_strides = [2isize];
    let edge_low = [1i64];
    let edge_high = [1i64];
    let interior = [0i64];
    let operand = [10i32, 20];
    let fill = [-1i32];
    let pad = ErasedPadPlan::compile(
        KernelDType::I32,
        &operand_dims,
        &operand_strides,
        &padded_dims,
        &padded_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand_ref);
    let mut padded = vec![MaybeUninit::<i32>::uninit(); 7];
    let mut padded_ref =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut padded, &padded_dims, &padded_strides, 0)
            .unwrap();
    pad.execute_uninit(
        &mut padded_ref,
        &operand_ptr,
        as_bytes(&fill),
        Exec::serial(),
    )
    .unwrap();
    // SAFETY: `padded` has 7 slots under `padded_dims` `[4]` with stride `[2]`, so the layout
    // reaches exactly slots 0, 2, 4 and 6, the ones read here, and the successful
    // `ErasedPadPlan::execute_uninit` above overwrote every reachable slot
    // (strided-kernel/src/erased.rs:566).
    assert_eq!(
        [0usize, 2, 4, 6].map(|index| unsafe { padded[index].assume_init() }),
        [-1, 10, 20, -1]
    );

    let lhs = [1i32, 2];
    let rhs = [3i32, 4];
    let input_dims: [&[usize]; 2] = [&operand_dims, &operand_dims];
    let input_strides: [&[isize]; 2] = [&operand_strides, &operand_strides];
    let concat_dims = [4usize];
    let concat_strides = [1isize];
    let concat = ErasedConcatenatePlan::compile(
        KernelDType::I32,
        &input_dims,
        &input_strides,
        &concat_dims,
        &concat_strides,
        0,
    )
    .unwrap();
    let lhs_ref =
        ErasedRawStridedRef::from_slice(&lhs, &operand_dims, &operand_strides, 0).unwrap();
    let rhs_ref =
        ErasedRawStridedRef::from_slice(&rhs, &operand_dims, &operand_strides, 0).unwrap();
    let inputs = [
        ErasedRawStridedPtr::from_ref(&lhs_ref),
        ErasedRawStridedPtr::from_ref(&rhs_ref),
    ];
    let mut joined = vec![MaybeUninit::<i32>::uninit(); 4];
    let mut joined_ref =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut joined, &concat_dims, &concat_strides, 0)
            .unwrap();
    concat
        .execute_uninit(&mut joined_ref, &inputs, Exec::serial())
        .unwrap();
    assert_eq!(assume_init_vec(joined), [1, 2, 3, 4]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_uninit_static_replay_rejects_input_output_overlap_before_writing() {
    let dims = [2usize];
    let strides = [1isize];
    let starts = [0usize];
    let limits = [2usize];
    let slice_strides = [1usize];
    let plan = ErasedSlicePlan::compile(
        KernelDType::I32,
        &dims,
        &strides,
        &dims,
        &strides,
        &starts,
        &limits,
        &slice_strides,
    )
    .unwrap();
    let mut storage = vec![MaybeUninit::new(7i32), MaybeUninit::new(9i32)];
    // SAFETY: `from_raw_parts` (strided-view/src/raw.rs:204) needs a pointer into an allocation
    // aligned for the dtype with `byte_len` initialized bytes that stay alive for the
    // descriptor's use: the pointer heads the live `storage` (`i32`-aligned, both slots created
    // initialized). The descriptor overlaps the destination built from `storage` below, which its
    // contract allows (strided-view/src/raw.rs:211); `ErasedSlicePlan::execute_uninit` rejects
    // that overlap before converting or reading it (strided-kernel/src/erased.rs:317).
    let input_ptr = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::I32,
            core::ptr::NonNull::new(storage.as_mut_ptr().cast::<u8>()).unwrap(),
            core::mem::size_of_val(storage.as_slice()),
            &dims,
            &strides,
            0,
        )
        .unwrap()
    };
    let mut dest =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut storage, &dims, &strides, 0).unwrap();

    let error = plan
        .execute_uninit(&mut dest, &input_ptr, Exec::serial())
        .unwrap_err();

    assert!(matches!(
        error,
        StridedError::OverlappingInputOutput { input: 0 }
    ));
    // SAFETY: both slots of `storage` were created as `MaybeUninit::new`, and the failed call
    // wrote nothing; the uninitialized-destination path only ever stores initialized values
    // anyway.
    assert_eq!(
        storage
            .into_iter()
            .map(|value| unsafe { value.assume_init() })
            .collect::<Vec<_>>(),
        [7, 9]
    );
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_concatenate_validates_all_segment_offsets_before_writing() {
    let first_dims = [1usize];
    let empty_dims = [0usize];
    let input_strides = [1isize];
    let dest_dims = [1usize];
    let dest_strides = [isize::MAX];
    let input_dims: [&[usize]; 2] = [&first_dims, &empty_dims];
    let input_stride_sets: [&[isize]; 2] = [&input_strides, &input_strides];
    let plan = ErasedConcatenatePlan::compile(
        KernelDType::I32,
        &input_dims,
        &input_stride_sets,
        &dest_dims,
        &dest_strides,
        0,
    )
    .unwrap();
    let first = [11i32];
    let empty: [i32; 0] = [];
    let first_ref =
        ErasedRawStridedRef::from_slice(&first, &first_dims, &input_strides, 0).unwrap();
    let empty_ref =
        ErasedRawStridedRef::from_slice(&empty, &empty_dims, &input_strides, 0).unwrap();
    let inputs = [
        ErasedRawStridedPtr::from_ref(&first_ref),
        ErasedRawStridedPtr::from_ref(&empty_ref),
    ];
    let mut dest = [MaybeUninit::new(3i32), MaybeUninit::new(7i32)];
    let mut dest_ref =
        ErasedRawStridedUninitMut::from_uninit_slice(&mut dest, &dest_dims, &dest_strides, 1)
            .unwrap();

    let error = plan
        .execute_uninit(&mut dest_ref, &inputs, Exec::serial())
        .unwrap_err();

    assert!(matches!(error, StridedError::OffsetOverflow));
    // SAFETY: both slots of `dest` were created as `MaybeUninit::new`, and the
    // uninitialized-destination path only ever stores initialized values, so each slot is
    // initialized whatever the failed call did.
    assert_eq!(
        dest.map(|value| unsafe { value.assume_init() }),
        [3, 7],
        "validation failure must precede every segment write"
    );
}

#[test]
fn erased_slice_plan_executes_strided_static_slice() {
    let operand_dims = [4usize, 5];
    let operand_strides = [1isize, 4];
    let dest_dims = [2usize, 2];
    let dest_strides = [1isize, 2];
    let starts = [1usize, 1];
    let limits = [4usize, 5];
    let slice_strides = [2usize, 2];
    let operand = [
        0.0f64, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0, 30.0, 31.0, 32.0,
        33.0, 40.0, 41.0, 42.0, 43.0,
    ];
    let mut dest = [0.0f64; 4];

    let plan = ErasedSlicePlan::compile(
        KernelDType::F64,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &starts,
        &limits,
        &slice_strides,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 0).unwrap();

    plan.execute(&mut dest_ref, &operand_ref, Exec::serial())
        .unwrap();

    assert_eq!(dest, [11.0, 13.0, 31.0, 33.0]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_reverse_plan_executes_multi_axis_reverse() {
    let dims = [2usize, 3, 2];
    let strides = [1isize, 2, 6];
    let axes = [0usize, 2];
    let operand = [0i32, 1, 10, 11, 20, 21, 100, 101, 110, 111, 120, 121];
    let mut dest = [0i32; 12];

    let plan =
        ErasedReversePlan::compile(KernelDType::I32, &dims, &strides, &strides, &axes).unwrap();
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
    let mut dest_ref = ErasedRawStridedMut::from_slice_mut(&mut dest, &dims, &strides, 0).unwrap();

    plan.execute(&mut dest_ref, &operand_ref, bounded(1))
        .unwrap();

    assert_eq!(dest, [101, 100, 111, 110, 121, 120, 1, 0, 11, 10, 21, 20]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_pad_plan_fills_output_and_copies_cropped_interior_padded_input() {
    let operand_dims = [3usize];
    let operand_strides = [1isize];
    let dest_dims = [6usize];
    let dest_strides = [1isize];
    let edge_low = [-1i64];
    let edge_high = [2i64];
    let interior = [1i64];
    let operand = [10i32, 11, 12];
    let fill = [-1i32];
    let mut dest = [0i32; 6];

    let plan = ErasedPadPlan::compile(
        KernelDType::I32,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 0).unwrap();

    plan.execute(&mut dest_ref, &operand_ref, as_bytes(&fill), Exec::serial())
        .unwrap();

    assert_eq!(dest, [-1, 11, -1, 12, -1, -1]);
}

fn assert_dense_edge_pad<T>(dtype: KernelDType, operand: &[T], fill: T, expected: &[T])
where
    T: Copy + core::fmt::Debug + PartialEq + strided_kernel::KernelStorageElement,
{
    let operand_dims = [operand.len()];
    let operand_strides = [1isize];
    let dest_dims = [expected.len()];
    let dest_strides = [1isize];
    let edge_low = [2i64];
    let edge_high = [1i64];
    let interior = [0i64];
    let mut dest = vec![fill; expected.len()];
    let fill = [fill];

    let plan = ErasedPadPlan::compile(
        dtype,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(operand, &operand_dims, &operand_strides, 0).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 0).unwrap();

    plan.execute(&mut dest_ref, &operand_ref, as_bytes(&fill), bounded(4))
        .unwrap();
    assert_eq!(dest, expected);
}

#[test]
fn erased_pad_contiguous_run_matches_expected_for_every_kernel_dtype() {
    if cfg!(feature = "dtype-f32") {
        assert_dense_edge_pad(
            KernelDType::F32,
            &[1.0f32, 2.0],
            -1.0,
            &[-1.0, -1.0, 1.0, 2.0, -1.0],
        );
    }
    assert_dense_edge_pad(
        KernelDType::F64,
        &[1.0f64, 2.0],
        -1.0,
        &[-1.0, -1.0, 1.0, 2.0, -1.0],
    );
    if cfg!(feature = "dtype-i32") {
        assert_dense_edge_pad(KernelDType::I32, &[1i32, 2], -1, &[-1, -1, 1, 2, -1]);
    }
    if cfg!(feature = "dtype-i64") {
        assert_dense_edge_pad(KernelDType::I64, &[1i64, 2], -1, &[-1, -1, 1, 2, -1]);
    }
    if cfg!(feature = "dtype-bool") {
        assert_dense_edge_pad(
            KernelDType::Bool,
            &[true, false],
            false,
            &[false, false, true, false, false],
        );
    }
    if cfg!(feature = "dtype-c32") {
        assert_dense_edge_pad(
            KernelDType::C32,
            &[Complex32::new(1.0, 2.0), Complex32::new(3.0, 4.0)],
            Complex32::new(-1.0, 0.0),
            &[
                Complex32::new(-1.0, 0.0),
                Complex32::new(-1.0, 0.0),
                Complex32::new(1.0, 2.0),
                Complex32::new(3.0, 4.0),
                Complex32::new(-1.0, 0.0),
            ],
        );
    }
    if cfg!(feature = "dtype-c64") {
        assert_dense_edge_pad(
            KernelDType::C64,
            &[Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
            Complex64::new(-1.0, 0.0),
            &[
                Complex64::new(-1.0, 0.0),
                Complex64::new(-1.0, 0.0),
                Complex64::new(1.0, 2.0),
                Complex64::new(3.0, 4.0),
                Complex64::new(-1.0, 0.0),
            ],
        );
    }
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_pad_handles_empty_rank_zero_and_noncontiguous_fallbacks() {
    let empty_dims = [0usize];
    let empty_strides = [1isize];
    let padded_dims = [3usize];
    let padded_strides = [1isize];
    let edge_low = [1i64];
    let edge_high = [2i64];
    let interior = [0i64];
    let empty: [i32; 0] = [];
    let fill = [-7i32];
    let mut padded = [0i32; 3];
    let plan = ErasedPadPlan::compile(
        KernelDType::I32,
        &empty_dims,
        &empty_strides,
        &padded_dims,
        &padded_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let empty_ref =
        ErasedRawStridedRef::from_slice(&empty, &empty_dims, &empty_strides, 0).unwrap();
    let mut padded_ref =
        ErasedRawStridedMut::from_slice_mut(&mut padded, &padded_dims, &padded_strides, 0).unwrap();
    plan.execute(&mut padded_ref, &empty_ref, as_bytes(&fill), Exec::serial())
        .unwrap();
    assert_eq!(padded, [-7; 3]);

    let scalar = [42i32];
    let mut scalar_dest = [0i32];
    let scalar_plan =
        ErasedPadPlan::compile(KernelDType::I32, &[], &[], &[], &[], &[], &[], &[]).unwrap();
    let scalar_ref = ErasedRawStridedRef::from_slice(&scalar, &[], &[], 0).unwrap();
    let mut scalar_dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut scalar_dest, &[], &[], 0).unwrap();
    scalar_plan
        .execute(
            &mut scalar_dest_ref,
            &scalar_ref,
            as_bytes(&fill),
            Exec::serial(),
        )
        .unwrap();
    assert_eq!(scalar_dest, [42]);

    let operand = [10i32, 20];
    let mut strided_dest = [-9i32; 4];
    let dims = [2usize];
    let operand_strides = [1isize];
    let dest_strides = [2isize];
    let edge = [0i64];
    let fallback = ErasedPadPlan::compile(
        KernelDType::I32,
        &dims,
        &operand_strides,
        &dims,
        &dest_strides,
        &edge,
        &edge,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &dims, &operand_strides, 0).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut strided_dest, &dims, &dest_strides, 0).unwrap();
    fallback
        .execute(&mut dest_ref, &operand_ref, as_bytes(&fill), Exec::serial())
        .unwrap();
    assert_eq!(strided_dest, [10, -9, 20, -9]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_pad_generic_cursor_matches_rank_scaling_ground_truth() {
    for rank in [2usize, 4, 8] {
        let operand_dims = vec![2usize; rank];
        let operand_strides = (0..rank)
            .scan(1isize, |stride, _| {
                let current = *stride;
                *stride *= 2;
                Some(current)
            })
            .collect::<Vec<_>>();
        let mut dest_dims = operand_dims.clone();
        dest_dims[0] = 3;
        let dest_strides = dest_dims
            .iter()
            .scan(1isize, |stride, &dim| {
                let current = *stride;
                *stride *= dim as isize;
                Some(current)
            })
            .collect::<Vec<_>>();
        let edge = vec![0i64; rank];
        let mut interior = edge.clone();
        interior[0] = 1;
        let operand = (0..1usize << rank)
            .map(|value| value as i32)
            .collect::<Vec<_>>();
        let mut dest = vec![-1i32; dest_dims.iter().product()];
        let plan = ErasedPadPlan::compile(
            KernelDType::I32,
            &operand_dims,
            &operand_strides,
            &dest_dims,
            &dest_strides,
            &edge,
            &edge,
            &interior,
        )
        .unwrap();
        let operand_ref =
            ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
        let mut dest_ref =
            ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 0).unwrap();
        plan.execute(
            &mut dest_ref,
            &operand_ref,
            as_bytes(&[-1i32]),
            Exec::serial(),
        )
        .unwrap();

        let mut expected = vec![-1i32; dest.len()];
        for (linear, &value) in operand.iter().enumerate() {
            let mut remainder = linear;
            let mut output_linear = 0usize;
            for (axis, &stride) in dest_strides.iter().enumerate() {
                let coord = remainder % 2;
                remainder /= 2;
                output_linear += coord * stride as usize * if axis == 0 { 2 } else { 1 };
            }
            expected[output_linear] = value;
        }
        assert_eq!(dest, expected, "rank {rank}");
    }
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_pad_generic_cursor_handles_crops_negative_strides_offsets_and_holes() {
    let operand_dims = [2usize, 3];
    let operand_strides = [-1isize, 3];
    let dest_dims = [3usize, 2];
    let dest_strides = [-1isize, 4];
    let edge_low = [0i64, -1];
    let edge_high = [0i64, 0];
    let interior = [1i64, 0];
    let operand = [10i32, 20, 99, 30, 40, 99, 50, 60];
    let mut dest = [0i32; 7];
    let plan = ErasedPadPlan::compile(
        KernelDType::I32,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 1).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 2).unwrap();
    plan.execute(
        &mut dest_ref,
        &operand_ref,
        as_bytes(&[-7i32]),
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(dest, [30, -7, 40, 0, 50, -7, 60]);

    let mut fully_cropped = [0i32; 2];
    let cropped_plan =
        ErasedPadPlan::compile(KernelDType::I32, &[2], &[1], &[2], &[1], &[-4], &[3], &[1])
            .unwrap();
    let cropped_operand = [1i32, 2];
    let cropped_ref = ErasedRawStridedRef::from_slice(&cropped_operand, &[2], &[1], 0).unwrap();
    let mut cropped_dest =
        ErasedRawStridedMut::from_slice_mut(&mut fully_cropped, &[2], &[1], 0).unwrap();
    cropped_plan
        .execute(
            &mut cropped_dest,
            &cropped_ref,
            as_bytes(&[-9i32]),
            Exec::serial(),
        )
        .unwrap();
    assert_eq!(fully_cropped, [-9, -9]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i32"), ignore = "needs dtype-i32")]
fn erased_pad_contiguous_runs_honor_offsets_and_outer_axis_cropping() {
    let dims = [3usize];
    let strides = [1isize];
    let padded_dims = [5usize];
    let edge = [1i64];
    let interior = [0i64];
    let operand = [99i32, 10, 20, 30, 99];
    let mut dest = [99i32, 0, 0, 0, 0, 0, 99];
    let fill = [-7i32];
    let plan = ErasedPadPlan::compile(
        KernelDType::I32,
        &dims,
        &strides,
        &padded_dims,
        &strides,
        &edge,
        &edge,
        &interior,
    )
    .unwrap();
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 1).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &padded_dims, &strides, 1).unwrap();
    plan.execute(&mut dest_ref, &operand_ref, as_bytes(&fill), Exec::serial())
        .unwrap();
    assert_eq!(dest, [99, -7, 10, 20, 30, -7, 99]);

    let operand_dims = [2usize, 3];
    let operand_strides = [1isize, 2];
    let dest_dims = [4usize, 2];
    let dest_strides = [1isize, 4];
    let edge_low = [1i64, -1];
    let edge_high = [1i64, 0];
    let interior = [0i64, 0];
    let operand = [1i32, 2, 3, 4, 5, 6];
    let mut dest = [0i32; 8];
    let plan = ErasedPadPlan::compile(
        KernelDType::I32,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 0).unwrap();
    plan.execute(&mut dest_ref, &operand_ref, as_bytes(&fill), Exec::serial())
        .unwrap();
    assert_eq!(dest, [-7, 3, 4, -7, -7, 5, 6, -7]);
}

#[test]
#[cfg_attr(not(feature = "dtype-i64"), ignore = "needs dtype-i64")]
fn erased_concatenate_plan_executes_three_input_axis_concatenate() {
    let input0_dims = [2usize, 1];
    let input1_dims = [2usize, 2];
    let input2_dims = [2usize, 1];
    let input_strides = [1isize, 2];
    let dest_dims = [2usize, 4];
    let dest_strides = [1isize, 2];
    let axis = 1usize;
    let input0 = [0i64, 1];
    let input1 = [10i64, 11, 20, 21];
    let input2 = [30i64, 31];
    let mut dest = [0i64; 8];
    let input_dims = [&input0_dims[..], &input1_dims[..], &input2_dims[..]];
    let input_strides_list = [&input_strides[..], &input_strides[..], &input_strides[..]];

    let plan = ErasedConcatenatePlan::compile(
        KernelDType::I64,
        &input_dims,
        &input_strides_list,
        &dest_dims,
        &dest_strides,
        axis,
    )
    .unwrap();
    let input0_ref =
        ErasedRawStridedRef::from_slice(&input0, &input0_dims, &input_strides, 0).unwrap();
    let input1_ref =
        ErasedRawStridedRef::from_slice(&input1, &input1_dims, &input_strides, 0).unwrap();
    let input2_ref =
        ErasedRawStridedRef::from_slice(&input2, &input2_dims, &input_strides, 0).unwrap();
    let inputs = [input0_ref, input1_ref, input2_ref];
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut dest, &dest_dims, &dest_strides, 0).unwrap();

    plan.execute(&mut dest_ref, &inputs, Exec::serial())
        .unwrap();

    assert_eq!(dest, [0, 1, 10, 11, 20, 21, 30, 31]);
}

#[test]
#[cfg_attr(
    not(all(feature = "dtype-f64", feature = "dtype-c32", feature = "dtype-bool")),
    ignore = "needs dtype-f64, dtype-c32, dtype-bool"
)]
fn erased_static_indexing_plans_expose_dtype_and_inner_plan() {
    let dims = [2usize];
    let strides = [1isize];
    let starts = [0usize];
    let limits = [2usize];
    let slice_strides = [1usize];
    let edge = [0i64];
    let interior = [0i64];
    let input_dims = [&dims[..], &dims[..]];
    let input_strides = [&strides[..], &strides[..]];
    let dest_dims = [4usize];

    let slice = ErasedSlicePlan::compile(
        KernelDType::F32,
        &dims,
        &strides,
        &dims,
        &strides,
        &starts,
        &limits,
        &slice_strides,
    )
    .unwrap();
    let reverse =
        ErasedReversePlan::compile(KernelDType::F64, &dims, &strides, &strides, &[0]).unwrap();
    let pad = ErasedPadPlan::compile(
        KernelDType::Bool,
        &dims,
        &strides,
        &dims,
        &strides,
        &edge,
        &edge,
        &interior,
    )
    .unwrap();
    let concat = ErasedConcatenatePlan::compile(
        KernelDType::C32,
        &input_dims,
        &input_strides,
        &dest_dims,
        &strides,
        0,
    )
    .unwrap();

    assert_eq!(slice.dtype(), KernelDType::F32);
    assert!(format!("{:?}", slice.plan()).contains("SlicePlan"));
    assert_eq!(reverse.dtype(), KernelDType::F64);
    assert!(format!("{:?}", reverse.plan()).contains("ReversePlan"));
    assert_eq!(pad.dtype(), KernelDType::Bool);
    assert!(format!("{:?}", pad.plan()).contains("PadPlan"));
    assert_eq!(concat.dtype(), KernelDType::C32);
    assert!(format!("{:?}", concat.plan()).contains("ConcatenatePlan"));
}

#[test]
fn erased_static_indexing_plans_reject_mismatches_before_writing() {
    let dims = [2usize];
    let strides = [1isize];
    let starts = [0usize];
    let limits = [2usize];
    let slice_strides = [1usize];
    let operand = [1.0f64, 2.0];
    let mut f32_dest = [9.0f32, 9.0];

    let slice = ErasedSlicePlan::compile(
        KernelDType::F64,
        &dims,
        &strides,
        &dims,
        &strides,
        &starts,
        &limits,
        &slice_strides,
    )
    .unwrap();
    let operand_ref = ErasedRawStridedRef::from_slice(&operand, &dims, &strides, 0).unwrap();
    let mut dest_ref =
        ErasedRawStridedMut::from_slice_mut(&mut f32_dest, &dims, &strides, 0).unwrap();

    let err = slice
        .execute(&mut dest_ref, &operand_ref, Exec::serial())
        .unwrap_err();
    assert!(matches!(err, StridedError::DTypeMismatch { .. }));
    assert_eq!(f32_dest, [9.0, 9.0]);

    if cfg!(feature = "dtype-bool") {
        let edge = [0i64];
        let interior = [0i64];
        let pad = ErasedPadPlan::compile(
            KernelDType::Bool,
            &dims,
            &strides,
            &dims,
            &strides,
            &edge,
            &edge,
            &interior,
        )
        .unwrap();
        let bool_operand = [true, false];
        let mut bool_dest = [false, false];
        let operand_ref =
            ErasedRawStridedRef::from_slice(&bool_operand, &dims, &strides, 0).unwrap();
        let mut dest_ref =
            ErasedRawStridedMut::from_slice_mut(&mut bool_dest, &dims, &strides, 0).unwrap();

        let err = pad
            .execute(&mut dest_ref, &operand_ref, &[2u8], Exec::serial())
            .unwrap_err();
        assert!(matches!(err, StridedError::InvalidBoolByte { value: 2 }));
        assert_eq!(bool_dest, [false, false]);
    }
}

#[test]
fn erased_pad_single_pass_columns_matches_dense_generic_result() {
    // Dense column-major 5x4 operand padded to 9x8 with two edge rows/columns
    // on every side, so the typed plan selects the single-pass column write.
    let operand_dims = [5usize, 4];
    let operand_strides = [1isize, 5];
    let dest_dims = [9usize, 8];
    let dest_strides = [1isize, 9];
    let edge_low = [2i64, 2];
    let edge_high = [2i64, 2];
    let interior = [0i64, 0];
    let operand: Vec<f64> = (1..=20).map(|value| value as f64).collect();
    let fill = [-1.0f64];

    let plan = ErasedPadPlan::compile(
        KernelDType::F64,
        &operand_dims,
        &operand_strides,
        &dest_dims,
        &dest_strides,
        &edge_low,
        &edge_high,
        &interior,
    )
    .unwrap();
    let operand_ref =
        ErasedRawStridedRef::from_slice(&operand, &operand_dims, &operand_strides, 0).unwrap();
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand_ref);

    let mut initialized = vec![fill[0]; 72];
    {
        let mut dest_ref =
            ErasedRawStridedMut::from_slice_mut(&mut initialized, &dest_dims, &dest_strides, 0)
                .unwrap();
        plan.execute(&mut dest_ref, &operand_ref, as_bytes(&fill), Exec::serial())
            .unwrap();
    }

    let mut storage = vec![MaybeUninit::new(f64::NAN); 72];
    {
        let mut dest_ref = ErasedRawStridedUninitMut::from_uninit_slice(
            &mut storage,
            &dest_dims,
            &dest_strides,
            0,
        )
        .unwrap();
        plan.execute_uninit(&mut dest_ref, &operand_ptr, as_bytes(&fill), Exec::serial())
            .unwrap();
    }
    let values = assume_init_vec(storage);
    assert_eq!(values, initialized);
    assert!(values.iter().all(|value| !value.is_nan()));

    let at = |row: usize, col: usize| values[row + col * dest_dims[0]];
    assert_eq!(at(0, 0), fill[0]);
    assert_eq!(at(0, 2), fill[0]);
    assert_eq!(at(2, 0), fill[0]);
    assert_eq!(at(2, 2), 1.0);
    assert_eq!(at(6, 5), 20.0);
    assert_eq!(at(8, 7), fill[0]);
}
