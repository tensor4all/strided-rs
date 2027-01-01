//! Cast coverage for the reduced-dtype CI lanes.
//!
//! The full dtype-matrix test lives in `strided-kernel` and requires every
//! dtype feature, so the reduced lanes would only compile the cast code
//! without running it. These cases run inside the lanes that enable a subset.

#![cfg(any(
    all(feature = "dtype-f32", feature = "dtype-i32"),
    feature = "dtype-f64"
))]

#[cfg(all(feature = "dtype-f32", feature = "dtype-i32"))]
mod f32_i32 {
    use core::mem::MaybeUninit;
    use strided_basic::{
        cast_into, cast_into_uninit, CastError, Exec, StridedView, StridedViewMut,
    };

    #[test]
    fn f32_to_i32_cast_runs_validation_and_refuses() {
        let src = [i32::MIN as f32, 2_147_483_648.0_f32.next_down(), -0.0, 1.9];
        let mut out = [0_i32; 4];
        cast_into(
            &mut StridedViewMut::new(&mut out, &[4], &[1], 0).unwrap(),
            &StridedView::new(&src, &[4], &[1], 0).unwrap(),
            Exec::serial(),
        )
        .unwrap();
        assert_eq!(out, [i32::MIN, 2_147_483_520, 0, 1]);

        let mut uninit = [MaybeUninit::<i32>::uninit(); 4];
        cast_into_uninit(
            &mut StridedViewMut::new(&mut uninit, &[4], &[1], 0).unwrap(),
            &StridedView::new(&src, &[4], &[1], 0).unwrap(),
            Exec::serial(),
        )
        .unwrap();
        let values: Vec<i32> = uninit
            .into_iter()
            .map(|value| unsafe { value.assume_init() })
            .collect();
        assert_eq!(values, [i32::MIN, 2_147_483_520, 0, 1]);

        let bad = [1.0_f32, f32::NAN, 3.0];
        let mut untouched = [7_i32; 6];
        let err = cast_into(
            &mut StridedViewMut::new(&mut untouched, &[3], &[2], 1).unwrap(),
            &StridedView::new(&bad, &[3], &[1], 0).unwrap(),
            Exec::serial(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            CastError::RefusedValue {
                source: "f32",
                target: "i32",
                ..
            }
        ));
        assert_eq!(untouched, [7_i32; 6]);
    }
}

#[cfg(feature = "dtype-f64")]
mod f64_only {
    use core::mem::MaybeUninit;
    use strided_basic::{
        cast_into, cast_into_uninit, validate_real_cast_to_i32, validate_real_cast_to_i64, Exec,
        StridedView, StridedViewMut,
    };

    #[test]
    fn f64_cast_runs_in_the_f64_only_lane() {
        let backing = [1.5_f64, 9.0, -2.25, 9.0, 4.0, 9.0];
        let src = StridedView::new(&backing, &[3], &[2], 0).unwrap();
        let mut out = [0.0_f64; 3];
        cast_into(
            &mut StridedViewMut::new(&mut out, &[3], &[1], 0).unwrap(),
            &src,
            Exec::serial(),
        )
        .unwrap();
        assert_eq!(out, [1.5, -2.25, 4.0]);

        let mut uninit = [MaybeUninit::<f64>::uninit(); 3];
        cast_into_uninit(
            &mut StridedViewMut::new(&mut uninit, &[3], &[1], 0).unwrap(),
            &src,
            Exec::serial(),
        )
        .unwrap();
        let values: Vec<f64> = uninit
            .into_iter()
            .map(|value| unsafe { value.assume_init() })
            .collect();
        assert_eq!(values, [1.5, -2.25, 4.0]);

        validate_real_cast_to_i32(i32::MIN as f64).unwrap();
        assert!(validate_real_cast_to_i32((i32::MAX as f64).next_up()).is_err());
        validate_real_cast_to_i64(i64::MIN as f64).unwrap();
        assert!(validate_real_cast_to_i64(9_223_372_036_854_775_808.0_f64).is_err());
    }
}
