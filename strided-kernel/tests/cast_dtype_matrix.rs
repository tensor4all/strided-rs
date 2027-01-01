//! Acceptance coverage for the shared checked dtype cast (#654).
#![cfg(all(
    feature = "dtype-f64",
    feature = "dtype-f32",
    feature = "dtype-c64",
    feature = "dtype-c32",
    feature = "dtype-i32",
    feature = "dtype-i64",
    feature = "dtype-bool"
))]

use core::fmt::Debug;
use core::mem::MaybeUninit;
use core::ptr::NonNull;
use num_complex::{Complex32, Complex64};
use strided_kernel::{
    cast_into, cast_into_uninit, erased_cast_into, erased_cast_into_uninit,
    validate_real_cast_to_i32, validate_real_cast_to_i64, CastError, CastFrom, ErasedRawStridedMut,
    ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut, Exec, KernelDType,
    KernelStorageElement, StridedError, StridedView, StridedViewMut,
};

fn assert_typed_and_erased<S, D>(src: &[S], expected: &[D])
where
    S: CastFrom + Send + Sync + Debug,
    D: KernelStorageElement + Send + Sync + Default + PartialEq + Debug,
{
    let len = src.len();
    let dims = [len];
    let strides = [1isize];
    let source = StridedView::new(src, &dims, &strides, 0).unwrap();

    let mut initialized: Vec<D> = vec![D::default(); len];
    cast_into(
        &mut StridedViewMut::new(&mut initialized, &dims, &strides, 0).unwrap(),
        &source,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(initialized, expected);

    let mut uninitialized = vec![MaybeUninit::<D>::uninit(); len];
    cast_into_uninit(
        &mut StridedViewMut::new(&mut uninitialized, &dims, &strides, 0).unwrap(),
        &source,
        Exec::serial(),
    )
    .unwrap();
    let got: Vec<D> = uninitialized
        .into_iter()
        .map(|value| unsafe { value.assume_init() })
        .collect();
    assert_eq!(got, expected);

    let raw_source = ErasedRawStridedRef::from_slice(src, &dims, &strides, 0).unwrap();
    let raw_ptr = ErasedRawStridedPtr::from_ref(&raw_source);
    let mut raw_initialized: Vec<D> = vec![D::default(); len];
    {
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut raw_initialized, &dims, &strides, 0).unwrap();
        erased_cast_into(&mut dest, &raw_ptr, Exec::serial()).unwrap();
    }
    assert_eq!(raw_initialized, expected);

    let mut raw_uninitialized = vec![MaybeUninit::<D>::uninit(); len];
    {
        let mut dest = ErasedRawStridedUninitMut::from_uninit_slice(
            &mut raw_uninitialized,
            &dims,
            &strides,
            0,
        )
        .unwrap();
        erased_cast_into_uninit(&mut dest, &raw_ptr, Exec::serial()).unwrap();
    }
    let got: Vec<D> = raw_uninitialized
        .into_iter()
        .map(|value| unsafe { value.assume_init() })
        .collect();
    assert_eq!(got, expected);
}

macro_rules! matrix_row {
    ($source:expr; $($dst:ty => $expected:expr),+ $(,)?) => {
        $(
            assert_typed_and_erased::<_, $dst>($source, &$expected);
        )+
    };
}

#[test]
fn full_dtype_matrix_covers_every_pair() {
    let f32_values = [1.25_f32, -2.75, 0.0];
    matrix_row!(&f32_values;
        f32 => [1.25, -2.75, 0.0],
        f64 => [1.25, -2.75, 0.0],
        i32 => [1, -2, 0],
        i64 => [1, -2, 0],
        bool => [true, true, false],
        Complex32 => [Complex32::new(1.25, 0.0), Complex32::new(-2.75, 0.0), Complex32::new(0.0, 0.0)],
        Complex64 => [Complex64::new(1.25, 0.0), Complex64::new(-2.75, 0.0), Complex64::new(0.0, 0.0)],
    );

    let f64_values = [1.25_f64, -2.75, 0.0];
    matrix_row!(&f64_values;
        f32 => [1.25, -2.75, 0.0],
        f64 => [1.25, -2.75, 0.0],
        i32 => [1, -2, 0],
        i64 => [1, -2, 0],
        bool => [true, true, false],
        Complex32 => [Complex32::new(1.25, 0.0), Complex32::new(-2.75, 0.0), Complex32::new(0.0, 0.0)],
        Complex64 => [Complex64::new(1.25, 0.0), Complex64::new(-2.75, 0.0), Complex64::new(0.0, 0.0)],
    );

    let i32_values = [1_i32, -2, 0];
    matrix_row!(&i32_values;
        f32 => [1.0, -2.0, 0.0],
        f64 => [1.0, -2.0, 0.0],
        i32 => [1, -2, 0],
        i64 => [1, -2, 0],
        bool => [true, true, false],
        Complex32 => [Complex32::new(1.0, 0.0), Complex32::new(-2.0, 0.0), Complex32::new(0.0, 0.0)],
        Complex64 => [Complex64::new(1.0, 0.0), Complex64::new(-2.0, 0.0), Complex64::new(0.0, 0.0)],
    );

    let i64_values = [1_i64, -2, 0];
    matrix_row!(&i64_values;
        f32 => [1.0, -2.0, 0.0],
        f64 => [1.0, -2.0, 0.0],
        i32 => [1, -2, 0],
        i64 => [1, -2, 0],
        bool => [true, true, false],
        Complex32 => [Complex32::new(1.0, 0.0), Complex32::new(-2.0, 0.0), Complex32::new(0.0, 0.0)],
        Complex64 => [Complex64::new(1.0, 0.0), Complex64::new(-2.0, 0.0), Complex64::new(0.0, 0.0)],
    );

    let bool_values = [true, false];
    matrix_row!(&bool_values;
        f32 => [1.0, 0.0],
        f64 => [1.0, 0.0],
        i32 => [1, 0],
        i64 => [1, 0],
        bool => [true, false],
        Complex32 => [Complex32::new(1.0, 0.0), Complex32::new(0.0, 0.0)],
        Complex64 => [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    );

    let c32_values = [
        Complex32::new(1.25, -0.5),
        Complex32::new(0.0, 2.0),
        Complex32::new(-2.75, 4.0),
    ];
    matrix_row!(&c32_values;
        f32 => [1.25, 0.0, -2.75],
        f64 => [1.25, 0.0, -2.75],
        i32 => [1, 0, -2],
        i64 => [1, 0, -2],
        bool => [true, true, true],
        Complex32 => c32_values,
        Complex64 => [
            Complex64::new(1.25, -0.5),
            Complex64::new(0.0, 2.0),
            Complex64::new(-2.75, 4.0),
        ],
    );

    let c64_values = [
        Complex64::new(1.25, -0.5),
        Complex64::new(0.0, 2.0),
        Complex64::new(-2.75, 4.0),
    ];
    matrix_row!(&c64_values;
        f32 => [1.25, 0.0, -2.75],
        f64 => [1.25, 0.0, -2.75],
        i32 => [1, 0, -2],
        i64 => [1, 0, -2],
        bool => [true, true, true],
        Complex32 => [
            Complex32::new(1.25, -0.5),
            Complex32::new(0.0, 2.0),
            Complex32::new(-2.75, 4.0),
        ],
        Complex64 => c64_values,
    );
}

fn cast_typed_serial<S, D>(src: &[S]) -> Result<Vec<D>, CastError>
where
    S: CastFrom + Send + Sync,
    D: KernelStorageElement + Send + Sync + Default,
{
    let dims = [src.len()];
    let strides = [1isize];
    let source = StridedView::new(src, &dims, &strides, 0).unwrap();
    let mut out = vec![D::default(); src.len()];
    cast_into(
        &mut StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap(),
        &source,
        Exec::serial(),
    )?;
    Ok(out)
}

#[test]
fn integer_range_edges_accept_exact_boundaries_and_refuse_neighbours() {
    for value in [i32::MIN as f64, i32::MAX as f64] {
        validate_real_cast_to_i32(value).unwrap();
    }
    for value in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        (i32::MIN as f64).next_down(),
        (i32::MAX as f64).next_up(),
    ] {
        assert!(validate_real_cast_to_i32(value).is_err(), "{value}");
        assert!(cast_typed_serial::<f64, i32>(&[value]).is_err(), "{value}");
    }

    let f64_i32 = cast_typed_serial::<f64, i32>(&[
        i32::MIN as f64,
        i32::MAX as f64,
        -0.0,
        0.0,
        f64::from_bits(1),
        -f64::from_bits(1),
    ])
    .unwrap();
    assert_eq!(f64_i32, [i32::MIN, i32::MAX, 0, 0, 0, 0]);

    validate_real_cast_to_i64(i64::MIN as f64).unwrap();
    let max_exclusive = 9_223_372_036_854_775_808.0_f64;
    let max_representable = max_exclusive.next_down();
    validate_real_cast_to_i64(max_representable).unwrap();
    for value in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        (i64::MIN as f64).next_down(),
        max_exclusive,
        max_exclusive.next_up(),
        i64::MAX as f64,
    ] {
        assert!(validate_real_cast_to_i64(value).is_err(), "{value}");
        assert!(cast_typed_serial::<f64, i64>(&[value]).is_err(), "{value}");
    }
    let f64_i64 = cast_typed_serial::<f64, i64>(&[
        i64::MIN as f64,
        max_representable,
        -0.0,
        0.0,
        f64::from_bits(1),
    ])
    .unwrap();
    assert_eq!(f64_i64, [i64::MIN, max_representable as i64, 0, 0, 0]);

    // f32 boundaries: the integer edge itself may round, so use the nearest
    // representable values on either side.
    let f32_min_i32 = i32::MIN as f32;
    let f32_max_valid_i32 = 2_147_483_648.0_f32.next_down();
    let f32_i32 = cast_typed_serial::<f32, i32>(&[f32_min_i32, f32_max_valid_i32]).unwrap();
    assert_eq!(f32_i32, [i32::MIN, 2_147_483_520]);
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32_min_i32.next_down(),
        2_147_483_648.0_f32,
    ] {
        assert!(cast_typed_serial::<f32, i32>(&[value]).is_err(), "{value}");
    }

    let f32_min_i64 = -9_223_372_036_854_775_808.0_f32;
    let f32_max_valid_i64 = 9_223_372_036_854_775_808.0_f32.next_down();
    let f32_i64 = cast_typed_serial::<f32, i64>(&[f32_min_i64, f32_max_valid_i64]).unwrap();
    assert_eq!(f32_i64, [i64::MIN, f32_max_valid_i64 as i64]);
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32_min_i64.next_down(),
        9_223_372_036_854_775_808.0_f32,
    ] {
        assert!(cast_typed_serial::<f32, i64>(&[value]).is_err(), "{value}");
    }

    // Complex values range-check the real part only; the imaginary part is
    // dropped even when it is non-finite.
    let c64 = cast_typed_serial::<Complex64, i64>(&[
        Complex64::new(i64::MIN as f64, f64::NAN),
        Complex64::new(2.0, f64::INFINITY),
    ])
    .unwrap();
    assert_eq!(c64, [i64::MIN, 2]);
    assert!(cast_typed_serial::<Complex64, i64>(&[Complex64::new(f64::NAN, 1.0)]).is_err());
    assert!(cast_typed_serial::<Complex32, i32>(&[Complex32::new(f32::INFINITY, 0.0)]).is_err());

    let c64_to_f64 = cast_typed_serial::<Complex64, f64>(&[Complex64::new(3.5, f64::NAN)]).unwrap();
    assert_eq!(c64_to_f64, [3.5]);
    let c32_to_f32 =
        cast_typed_serial::<Complex32, f32>(&[Complex32::new(-4.25, f32::INFINITY)]).unwrap();
    assert_eq!(c32_to_f32, [-4.25]);

    // Complex -> bool inspects both components.
    let c64_bool = cast_typed_serial::<Complex64, bool>(&[
        Complex64::new(0.0, f64::NAN),
        Complex64::new(0.0, -0.0),
    ])
    .unwrap();
    assert_eq!(c64_bool, [true, false]);
}

#[test]
fn i64_to_i32_refusal_and_f32_overflow_keep_their_semantics() {
    for bad in [
        i64::MAX,
        (1_i64 << 53) + 1,
        i64::MIN + 1,
        i64::MIN,
        0x1_0000_0001,
        -0x1_0000_0001,
        i32::MAX as i64 + 1,
        i32::MIN as i64 - 1,
    ] {
        let err = cast_typed_serial::<i64, i32>(&[bad]).unwrap_err();
        assert!(
            matches!(
                &err,
                CastError::RefusedInt {
                    value,
                    source: "i64",
                    target: "i32",
                } if *value == bad
            ),
            "{bad}: {err:?}"
        );
    }
    let max_err = cast_typed_serial::<i64, i32>(&[i64::MAX]).unwrap_err();
    assert_eq!(
        max_err.to_string(),
        "value 9223372036854775807 of dtype i64 cannot be cast to i32"
    );
    let in_range = cast_typed_serial::<i64, i32>(&[i32::MIN as i64, i32::MAX as i64, 0]).unwrap();
    assert_eq!(in_range, [i32::MIN, i32::MAX, 0]);

    let bad_src = [1_i64, i64::MAX, 3];
    let mut untouched = [7_i32; 6];
    let err = cast_into(
        &mut StridedViewMut::new(&mut untouched, &[3], &[2], 1).unwrap(),
        &StridedView::new(&bad_src, &[3], &[1], 0).unwrap(),
        Exec::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        CastError::RefusedInt {
            value,
            source: "i64",
            target: "i32"
        } if value == i64::MAX
    ));
    assert_eq!(untouched, [7_i32; 6]);

    let mut uninit_backing = [MaybeUninit::new(7_i32); 6];
    let err = cast_into_uninit(
        &mut StridedViewMut::new(&mut uninit_backing, &[3], &[2], 1).unwrap(),
        &StridedView::new(&bad_src, &[3], &[1], 0).unwrap(),
        Exec::serial(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        CastError::RefusedInt {
            value,
            source: "i64",
            target: "i32"
        } if value == i64::MAX
    ));
    for value in uninit_backing {
        assert_eq!(unsafe { value.assume_init() }, 7);
    }

    let raw_source = ErasedRawStridedRef::from_slice(&bad_src, &[3], &[1], 0).unwrap();
    let raw_ptr = ErasedRawStridedPtr::from_ref(&raw_source);
    let mut raw_untouched = [7_i32; 6];
    {
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut raw_untouched, &[3], &[2], 1).unwrap();
        let err = erased_cast_into(&mut dest, &raw_ptr, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedInt {
                value,
                source: "i64",
                target: "i32"
            } if value == i64::MAX
        ));
    }
    assert_eq!(raw_untouched, [7_i32; 6]);

    let mut raw_uninit = [MaybeUninit::new(7_i32); 6];
    {
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut raw_uninit, &[3], &[2], 1).unwrap();
        let err = erased_cast_into_uninit(&mut dest, &raw_ptr, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedInt {
                value,
                source: "i64",
                target: "i32"
            } if value == i64::MAX
        ));
    }
    for value in raw_uninit {
        assert_eq!(unsafe { value.assume_init() }, 7);
    }

    let f64_to_f32 = cast_typed_serial::<f64, f32>(&[
        f64::MAX,
        1.0e300,
        -1.0e300,
        f64::NAN,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
    ])
    .unwrap();
    assert!(f64_to_f32[0].is_infinite() && f64_to_f32[0].is_sign_positive());
    assert!(f64_to_f32[1].is_infinite() && f64_to_f32[1].is_sign_positive());
    assert!(f64_to_f32[2].is_infinite() && f64_to_f32[2].is_sign_negative());
    assert!(f64_to_f32[3].is_nan());
    assert_eq!(f64_to_f32[4], 0.0);
    assert_eq!(f64_to_f32[5], 0.0);

    let f32_subnormal = f32::from_bits(1);
    let f32_to_f64 = cast_typed_serial::<f32, f64>(&[f32_subnormal, -f32_subnormal]).unwrap();
    assert_eq!(f32_to_f64, [f32_subnormal as f64, -(f32_subnormal as f64)]);
    let f32_to_i32 = cast_typed_serial::<f32, i32>(&[f32_subnormal, -f32_subnormal]).unwrap();
    assert_eq!(f32_to_i32, [0, 0]);
    let f64_to_bool =
        cast_typed_serial::<f64, bool>(&[f64::from_bits(1), -f64::from_bits(1), -0.0, 0.0])
            .unwrap();
    assert_eq!(f64_to_bool, [true, true, false, false]);
}

#[test]
fn refusal_writes_nothing_to_initialized_or_uninitialized_destinations() {
    let src = [1.0_f64, f64::NAN, 3.0];
    let dims = [3usize];
    let strides = [2isize];
    let source = StridedView::new(&src, &dims, &[1isize], 0).unwrap();

    let mut backing = [7_i32; 10];
    {
        let mut dest = StridedViewMut::new(&mut backing, &dims, &strides, 1).unwrap();
        let err = cast_into(&mut dest, &source, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedValue {
                value,
                source: "f64",
                target: "i32"
            } if value.is_nan()
        ));
    }
    assert_eq!(backing, [7_i32; 10]);

    let mut uninit_backing = [MaybeUninit::new(7_i32); 10];
    {
        let mut dest = StridedViewMut::new(&mut uninit_backing, &dims, &strides, 1).unwrap();
        let err = cast_into_uninit(&mut dest, &source, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedValue {
                value,
                source: "f64",
                target: "i32"
            } if value.is_nan()
        ));
    }
    for value in uninit_backing {
        assert_eq!(unsafe { value.assume_init() }, 7);
    }

    let raw_source = ErasedRawStridedRef::from_slice(&src, &dims, &[1isize], 0).unwrap();
    let raw_ptr = ErasedRawStridedPtr::from_ref(&raw_source);
    let mut raw_backing = [9_i32; 10];
    {
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut raw_backing, &dims, &strides, 1).unwrap();
        let err = erased_cast_into(&mut dest, &raw_ptr, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedValue {
                value,
                source: "f64",
                target: "i32"
            } if value.is_nan()
        ));
    }
    assert_eq!(raw_backing, [9_i32; 10]);

    let mut raw_uninit = [MaybeUninit::new(9_i32); 10];
    {
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut raw_uninit, &dims, &strides, 1)
                .unwrap();
        let err = erased_cast_into_uninit(&mut dest, &raw_ptr, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedValue {
                value,
                source: "f64",
                target: "i32"
            } if value.is_nan()
        ));
    }
    for value in raw_uninit {
        assert_eq!(unsafe { value.assume_init() }, 9);
    }
}

#[test]
fn erased_cast_pointer_checks_overlap_and_bool_bytes_before_reading() {
    let dims = [3usize];
    let strides = [1isize];
    let mut data = [1_i32, 2, 3];
    let src = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::I32,
            NonNull::new(data.as_mut_ptr().cast::<u8>()).unwrap(),
            data.len() * core::mem::size_of::<i32>(),
            &dims,
            &strides,
            0,
        )
        .unwrap()
    };
    {
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut data, &dims, &strides, 0).unwrap();
        let err = erased_cast_into(&mut dest, &src, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::Strided(StridedError::OverlappingInputOutput { input: 0 })
        ));
    }
    assert_eq!(data, [1, 2, 3]);

    let mut uninit = [MaybeUninit::new(1_i32); 3];
    let src = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::I32,
            NonNull::new(uninit.as_mut_ptr().cast::<u8>()).unwrap(),
            uninit.len() * core::mem::size_of::<i32>(),
            &dims,
            &strides,
            0,
        )
        .unwrap()
    };
    {
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut uninit, &dims, &strides, 0).unwrap();
        let err = erased_cast_into_uninit(&mut dest, &src, Exec::serial()).unwrap_err();
        assert!(matches!(
            err,
            CastError::Strided(StridedError::OverlappingInputOutput { input: 0 })
        ));
    }
    assert!(uninit
        .iter()
        .all(|value| unsafe { value.assume_init() } == 1));

    let bytes = [2_u8];
    let bad_bool = unsafe {
        ErasedRawStridedPtr::from_raw_parts(
            KernelDType::Bool,
            NonNull::new(bytes.as_ptr().cast_mut()).unwrap(),
            bytes.len(),
            &[1],
            &[1],
            0,
        )
        .unwrap()
    };
    let mut out = [9_i32; 1];
    let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &[1], &[1], 0).unwrap();
    let err = erased_cast_into(&mut dest, &bad_bool, Exec::serial()).unwrap_err();
    assert!(matches!(
        err,
        CastError::Strided(StridedError::InvalidBoolByte { value: 2 })
    ));
    assert_eq!(out, [9]);
}

#[test]
fn strided_views_with_negative_strides_offsets_and_padding() {
    // Source dims [2, 2], strides [-1, 3], offset 4 over a padded buffer.
    // Logical column-major order visits offsets 4, 3, 7, 6.
    let mut source_backing = [10.0_f64; 12];
    for (slot, value) in [1.9, -2.9, 3.9, -4.9].into_iter().enumerate() {
        let offset = [4usize, 3, 7, 6][slot];
        source_backing[offset] = value;
    }
    source_backing[0] = f64::NAN; // padding outside the view must be ignored
    let source = StridedView::new(&source_backing, &[2, 2], &[-1isize, 3], 4).unwrap();

    let mut dest_backing = [99_i32; 12];
    {
        let mut dest = StridedViewMut::new(&mut dest_backing, &[2, 2], &[-1isize, 3], 8).unwrap();
        cast_into(&mut dest, &source, Exec::serial()).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(dest.get(&[i, j]), source.get(&[i, j]) as i32);
            }
        }
    }
    let touched = [8usize, 7, 11, 10];
    for (slot, value) in dest_backing.iter().enumerate() {
        if !touched.contains(&slot) {
            assert_eq!(*value, 99, "padding slot {slot} was written");
        }
    }
    assert_eq!(
        [
            dest_backing[8],
            dest_backing[7],
            dest_backing[11],
            dest_backing[10]
        ],
        [1, -2, 3, -4]
    );

    // The uninitialized form follows the same layout and leaves padding alone.
    let mut uninit_backing = [MaybeUninit::new(99_i32); 12];
    {
        let mut dest = StridedViewMut::new(&mut uninit_backing, &[2, 2], &[-1isize, 3], 8).unwrap();
        cast_into_uninit(&mut dest, &source, Exec::serial()).unwrap();
    }
    for (slot, value) in uninit_backing.into_iter().enumerate() {
        let value = unsafe { value.assume_init() };
        if touched.contains(&slot) {
            assert_ne!(value, 99, "logical slot {slot} was not initialized");
        } else {
            assert_eq!(value, 99, "padding slot {slot} was written");
        }
    }

    // Transposed non-contiguous source and destination over a rank-2 view.
    let transposed_data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let transposed = StridedView::new(&transposed_data, &[3, 2], &[2isize, 1], 0).unwrap();
    let mut out = [0_i64; 6];
    cast_into(
        &mut StridedViewMut::new(&mut out, &[3, 2], &[1isize, 3], 0).unwrap(),
        &transposed,
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(out, [1, 3, 5, 2, 4, 6]);
}

#[test]
fn complex_to_integer_range_edges_check_only_the_real_part() {
    let c64_i32 = cast_typed_serial::<Complex64, i32>(&[
        Complex64::new(i32::MIN as f64, f64::INFINITY),
        Complex64::new(i32::MAX as f64, f64::NAN),
        Complex64::new(-0.0, 5.0),
    ])
    .unwrap();
    assert_eq!(c64_i32, [i32::MIN, i32::MAX, 0]);
    for bad in [
        Complex64::new(f64::NAN, 0.0),
        Complex64::new(f64::INFINITY, 0.0),
        Complex64::new(f64::NEG_INFINITY, 0.0),
        Complex64::new((i32::MIN as f64).next_down(), 0.0),
        Complex64::new((i32::MAX as f64).next_up(), 0.0),
    ] {
        assert!(
            cast_typed_serial::<Complex64, i32>(&[bad]).is_err(),
            "{bad:?}"
        );
    }

    let max_exclusive = 9_223_372_036_854_775_808.0_f64;
    let max_representable = max_exclusive.next_down();
    let c64_i64 = cast_typed_serial::<Complex64, i64>(&[
        Complex64::new(i64::MIN as f64, f64::NEG_INFINITY),
        Complex64::new(max_representable, f64::NAN),
    ])
    .unwrap();
    assert_eq!(c64_i64, [i64::MIN, max_representable as i64]);
    for bad in [
        Complex64::new(f64::NAN, 1.0),
        Complex64::new(f64::NEG_INFINITY, 0.0),
        Complex64::new((i64::MIN as f64).next_down(), 0.0),
        Complex64::new(max_exclusive, 0.0),
        Complex64::new(i64::MAX as f64, 0.0),
    ] {
        assert!(
            cast_typed_serial::<Complex64, i64>(&[bad]).is_err(),
            "{bad:?}"
        );
    }

    let f32_min_i32 = i32::MIN as f32;
    let f32_max_valid_i32 = 2_147_483_648.0_f32.next_down();
    let c32_i32 = cast_typed_serial::<Complex32, i32>(&[
        Complex32::new(f32_min_i32, f32::INFINITY),
        Complex32::new(f32_max_valid_i32, f32::NAN),
    ])
    .unwrap();
    assert_eq!(c32_i32, [i32::MIN, 2_147_483_520]);
    for bad in [
        Complex32::new(f32::NAN, 0.0),
        Complex32::new(f32::INFINITY, 0.0),
        Complex32::new(f32::NEG_INFINITY, 0.0),
        Complex32::new(f32_min_i32.next_down(), 0.0),
        Complex32::new(2_147_483_648.0_f32, 0.0),
    ] {
        assert!(
            cast_typed_serial::<Complex32, i32>(&[bad]).is_err(),
            "{bad:?}"
        );
    }

    let f32_min_i64 = -9_223_372_036_854_775_808.0_f32;
    let f32_max_valid_i64 = 9_223_372_036_854_775_808.0_f32.next_down();
    let c32_i64 = cast_typed_serial::<Complex32, i64>(&[
        Complex32::new(f32_min_i64, f32::NAN),
        Complex32::new(f32_max_valid_i64, f32::INFINITY),
    ])
    .unwrap();
    assert_eq!(c32_i64, [i64::MIN, f32_max_valid_i64 as i64]);
    for bad in [
        Complex32::new(f32::NAN, 0.0),
        Complex32::new(f32::NEG_INFINITY, 0.0),
        Complex32::new(f32_min_i64.next_down(), 0.0),
        Complex32::new(9_223_372_036_854_775_808.0_f32, 0.0),
    ] {
        assert!(
            cast_typed_serial::<Complex32, i64>(&[bad]).is_err(),
            "{bad:?}"
        );
    }
}

#[cfg(feature = "parallel")]
mod parallel_identical {
    use super::*;
    use strided_kernel::Pool;

    fn cheap_pool() -> Pool {
        let cheap = threadteam::WidthCosts::flat(std::time::Duration::from_nanos(100));
        let costs = threadteam::DispatchCosts::for_class(threadteam::HostClass::Generic)
            .with(threadteam::DispatchKind::Team, cheap)
            .with(threadteam::DispatchKind::InPool, cheap)
            .with(threadteam::DispatchKind::Outside, cheap);
        Pool::builder()
            .dispatch_costs(costs)
            .threads(4)
            .build()
            .unwrap()
    }

    #[test]
    fn single_and_multi_threaded_casts_match_bitwise() {
        const ROWS: usize = 256;
        const COLS: usize = 256;
        let len = ROWS * COLS;
        let source: Vec<f64> = (0..len)
            .map(|index| ((index % 2000) as f64) * 0.25 - 250.0)
            .collect();
        let dims = [ROWS, COLS];
        let strides = [1isize, ROWS as isize];
        let source_view = StridedView::new(&source, &dims, &strides, 0).unwrap();

        let pool = cheap_pool();
        let serial = {
            let mut out = vec![0_i32; len];
            cast_into(
                &mut StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap(),
                &source_view,
                Exec::serial(),
            )
            .unwrap();
            out
        };
        let pooled = {
            let mut out = vec![0_i32; len];
            cast_into(
                &mut StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap(),
                &source_view,
                Exec::new(&pool, 4).unwrap(),
            )
            .unwrap();
            out
        };
        assert_eq!(serial, pooled);

        let serial_uninit = {
            let mut out = vec![MaybeUninit::<i64>::uninit(); len];
            cast_into_uninit(
                &mut StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap(),
                &source_view,
                Exec::serial(),
            )
            .unwrap();
            out.into_iter()
                .map(|value| unsafe { value.assume_init() })
                .collect::<Vec<_>>()
        };
        let pooled_uninit = {
            let mut out = vec![MaybeUninit::<i64>::uninit(); len];
            cast_into_uninit(
                &mut StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap(),
                &source_view,
                Exec::new(&pool, 4).unwrap(),
            )
            .unwrap();
            out.into_iter()
                .map(|value| unsafe { value.assume_init() })
                .collect::<Vec<_>>()
        };
        assert_eq!(serial_uninit, pooled_uninit);
    }

    #[test]
    fn strided_casts_match_serial_and_fork() {
        const ROWS: usize = 256;
        const COLS: usize = 256;
        let len = ROWS * COLS;
        let dims = [ROWS, COLS];
        let src_strides = [2isize, (2 * ROWS) as isize];
        let dst_strides = [1isize, ROWS as isize];
        let mut backing = vec![0.0_f64; 4 * len];
        for i in 0..ROWS {
            for j in 0..COLS {
                backing[i * 2 + j * 2 * ROWS] = ((i + j) % 2000) as f64 * 0.25 - 250.0;
            }
        }
        let source_view = StridedView::new(&backing, &dims, &src_strides, 0).unwrap();
        let pool = cheap_pool();
        let serial = {
            let mut out = vec![0_i32; len];
            cast_into(
                &mut StridedViewMut::new(&mut out, &dims, &dst_strides, 0).unwrap(),
                &source_view,
                Exec::serial(),
            )
            .unwrap();
            out
        };
        let pooled = {
            let mut out = vec![0_i32; len];
            let exec = Exec::new(&pool, 4).unwrap();
            let root = exec.ledger_root().unwrap();
            cast_into(
                &mut StridedViewMut::new(&mut out, &dims, &dst_strides, 0).unwrap(),
                &source_view,
                exec,
            )
            .unwrap();
            assert!(
                threadteam::ledger::installs(root) > 0,
                "the strided cast validation never left the calling thread"
            );
            out
        };
        assert_eq!(serial, pooled);
    }

    #[test]
    fn parallel_refusal_writes_nothing_and_forks() {
        const ROWS: usize = 256;
        const COLS: usize = 256;
        let len = ROWS * COLS;
        let dims = [ROWS, COLS];
        let src_strides = [2isize, (2 * ROWS) as isize];
        let dst_strides = [1isize, ROWS as isize];
        let mut backing = vec![1.0_f64; 4 * len];
        backing[(ROWS - 1) * 2 + (COLS - 1) * 2 * ROWS] = f64::NAN;
        let source_view = StridedView::new(&backing, &dims, &src_strides, 0).unwrap();
        let mut out = vec![7_i32; len];
        let pool = cheap_pool();
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        let err = cast_into(
            &mut StridedViewMut::new(&mut out, &dims, &dst_strides, 0).unwrap(),
            &source_view,
            exec,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedValue {
                source: "f64",
                target: "i32",
                ..
            }
        ));
        assert!(out.iter().all(|&value| value == 7));
        assert!(
            threadteam::ledger::installs(root) > 0,
            "the strided cast validation never left the calling thread"
        );
    }

    #[test]
    fn parallel_i64_to_i32_refusal_writes_nothing_and_reports_exact_value() {
        const ROWS: usize = 256;
        const COLS: usize = 256;
        let len = ROWS * COLS;
        let dims = [ROWS, COLS];
        let strides = [1isize, ROWS as isize];
        let mut src = vec![1_i64; len];
        src[(ROWS - 1) + (COLS - 1) * ROWS] = i64::MAX;
        let source_view = StridedView::new(&src, &dims, &strides, 0).unwrap();
        let mut out = vec![7_i32; len];
        let pool = cheap_pool();
        let exec = Exec::new(&pool, 4).unwrap();
        let root = exec.ledger_root().unwrap();
        let err = cast_into(
            &mut StridedViewMut::new(&mut out, &dims, &strides, 0).unwrap(),
            &source_view,
            exec,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedInt {
                value,
                source: "i64",
                target: "i32",
            } if value == i64::MAX
        ));
        assert!(out.iter().all(|&value| value == 7));
        assert!(
            threadteam::ledger::installs(root) > 0,
            "the strided cast validation never left the calling thread"
        );
    }
}
