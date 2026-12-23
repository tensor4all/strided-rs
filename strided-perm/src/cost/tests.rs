use super::*;

fn avx512_cost<D>(dims: &[usize], dst: &[isize], src: &[isize]) -> Duration {
    serial_cost_for_layout::<D, D>(HostClass::X86_64Avx512, dims, dst, src)
}

#[test]
fn fixed_layouts_price_at_the_plan_aware_rates() {
    let host = HostClass::X86_64Avx512;
    let row = copy_ns_per_element_of(host);

    // Contiguous, L2-resident: the Copy row, exactly the old flat model.
    let contiguous = avx512_cost::<f64>(&[4096], &[1], &[1]);
    assert_eq!(contiguous, Duration::from_secs_f64(4096.0 * row * 1e-9));

    // Contiguous past L2: still one run, still the row.
    let beyond_contiguous = avx512_cost::<f64>(&[1 << 20], &[1], &[1]);
    assert_eq!(
        beyond_contiguous,
        Duration::from_secs_f64((1 << 20) as f64 * row * 1e-9)
    );

    // 64 x 64 f64 transpose: 4096 elements, 64 KiB working set, one-element runs.
    // Rate = 0.171 + 0.445 = 0.616 ns/element.
    let transpose_l2 = avx512_cost::<f64>(&[64, 64], &[1, 64], &[64, 1]);
    assert_eq!(
        transpose_l2,
        Duration::from_secs_f64(4096.0 * (row + COPY_NS_PER_RUN_RESIDENT_AVX512) * 1e-9)
    );

    // 512 x 512 f64 transpose: 4 MiB working set, past the 1 MiB L2, so the
    // one-element run pays the fitted beyond-L2 rate: 0.761 ns/element.
    let transpose_beyond = avx512_cost::<f64>(&[512, 512], &[1, 512], &[512, 1]);
    assert_eq!(
        transpose_beyond,
        Duration::from_secs_f64(512.0 * 512.0 * COPY_BEYOND_L2_NS_PER_RUN_AVX512 * 1e-9)
    );

    // A 4-element run with a gap on the outer axis: 4 x 4 f64, one run of 4
    // elements, working set inside L2. Rate = 0.171 + 0.445 / 4 = 0.28225.
    let run4 = avx512_cost::<f64>(&[4, 4], &[1, 8], &[1, 8]);
    assert_eq!(
        run4,
        Duration::from_secs_f64(16.0 * (row + COPY_NS_PER_RUN_RESIDENT_AVX512 / 4.0) * 1e-9)
    );

    // The AVX-2 class retains its provisional constants (0.090 row, 0.61 in-L2
    // extra, 3.0 beyond-L2 total) while ohtaka Rome calibration rows are pending.
    let avx2_row = copy_ns_per_element_of(HostClass::X86_64Avx2);
    assert_eq!(
        serial_cost_for_layout::<f64, f64>(HostClass::X86_64Avx2, &[64, 64], &[1, 64], &[64, 1]),
        Duration::from_secs_f64(4096.0 * (avx2_row + COPY_NS_PER_RUN_RESIDENT_AVX2) * 1e-9)
    );
    assert_eq!(
        serial_cost_for_layout::<f64, f64>(
            HostClass::X86_64Avx2,
            &[512, 512],
            &[1, 512],
            &[512, 1]
        ),
        Duration::from_secs_f64(512.0 * 512.0 * COPY_BEYOND_L2_NS_PER_RUN_AVX2 * 1e-9)
    );
    // Other host classes keep the row at every layout and size.
    for class in [
        HostClass::Aarch64Apple,
        HostClass::X86_64Scalar,
        HostClass::Generic,
    ] {
        let generic_row = copy_ns_per_element_of(class);
        assert_eq!(
            serial_cost_for_layout::<f64, f64>(class, &[512, 512], &[1, 512], &[512, 1]),
            Duration::from_secs_f64(512.0 * 512.0 * generic_row * 1e-9)
        );
    }
}

#[test]
fn cost_is_monotone_in_bytes_and_stride_irregularity() {
    let host = HostClass::X86_64Avx512;

    // Same transposing layout, growing past L2: cost strictly increases and
    // the rate crosses from the hit-line regime to the DRAM-line regime.
    let small = avx512_cost::<f64>(&[64, 64], &[1, 64], &[64, 1]);
    let at_l2 = avx512_cost::<f64>(&[256, 256], &[1, 256], &[256, 1]);
    let beyond = avx512_cost::<f64>(&[512, 512], &[1, 512], &[512, 1]);
    assert!(small < at_l2);
    assert!(at_l2 < beyond);
    let rate = |dims: &[usize]| {
        let stride = dims[1] as isize;
        let (run, one_run) = crate::hptt::permutation_walk_runs(dims, &[stride, 1], &[1, stride]);
        let bytes = 2 * span_elements(dims, &[1, stride]) * size_of::<f64>();
        if one_run {
            copy_ns_per_element_of(host)
        } else {
            copy_ns_per_element_for_plan(host, bytes, run)
        }
    };
    assert_eq!(rate(&[64, 64]), rate(&[256, 256]));
    assert!(rate(&[256, 256]) < rate(&[512, 512]));

    // Fixed 4 x 4, growing stride irregularity: contiguous (run 16) is cheaper
    // per element than a 4-element run, which is cheaper than a 1-element run.
    let contiguous = avx512_cost::<f64>(&[4, 4], &[1, 4], &[1, 4]);
    let strided4 = avx512_cost::<f64>(&[4, 4], &[1, 8], &[1, 8]);
    let transposed = avx512_cost::<f64>(&[4, 4], &[1, 4], &[4, 1]);
    let elements = 16.0;
    assert_eq!(contiguous, Duration::from_secs_f64(elements * 0.171 * 1e-9));
    assert_eq!(
        strided4,
        Duration::from_secs_f64(elements * (0.171 + 0.445 / 4.0) * 1e-9)
    );
    assert_eq!(
        transposed,
        Duration::from_secs_f64(elements * (0.171 + 0.445) * 1e-9)
    );
    assert!(contiguous < strided4);
    assert!(strided4 < transposed);
}

/// A negative/gapped pair must be priced by the run length the permutation
/// engine actually walks, not by `CopyPlan`'s signed destination-stride order.
/// `[128, 128]` with `[-1, -256]` on both sides: destination-stride order
/// would put `-256` first and see one-element runs, while the engine's
/// `ConstStride1` leaf copies the `-1` axis of 128 adjacent elements before
/// stepping to the next run.
#[test]
fn engine_copy_prices_its_128_element_runs_not_one_element_runs() {
    let host = HostClass::X86_64Avx512;
    let row = copy_ns_per_element_of(host);
    let dims = [128usize, 128];
    let strides = [-1isize, -256];
    assert_eq!(
        crate::hptt::permutation_walk_runs(&dims, &strides, &strides),
        (128, false)
    );
    let spans = 1 + 127 + 127 * 256;
    let bytes = 2 * spans * size_of::<f64>();
    assert!(bytes <= COPY_L2_BYTES);
    let expected_rate = row + COPY_NS_PER_RUN_RESIDENT_AVX512 / 128.0;
    assert_eq!(
        avx512_cost::<f64>(&dims, &strides, &strides),
        Duration::from_secs_f64((128 * 128) as f64 * expected_rate * 1e-9)
    );
    assert!(
        avx512_cost::<f64>(&dims, &strides, &strides)
            < Duration::from_secs_f64(
                (128 * 128) as f64 * (row + COPY_NS_PER_RUN_RESIDENT_AVX512) * 1e-9
            )
    );
}

/// Table-driven check pinning the fitted AVX-512 copy-cost constants
/// (`strided-rs#599`, `strided-rs-benchmark-suite#69`) and verifying that the
/// pending AVX2 provisional constants and uncalibrated host classes remain
/// unchanged on fixed inputs.
#[test]
fn plan_rates_pin_avx512_fit_and_keep_avx2_provisional() {
    let cases: &[(HostClass, usize, usize, f64)] = &[
        // AVX-512 in-L2 (<= 1 MiB): 0.171 + 0.445 / run_len
        (HostClass::X86_64Avx512, 8 << 10, 1, 0.171 + 0.445),
        (HostClass::X86_64Avx512, 128 << 10, 1, 0.171 + 0.445),
        (HostClass::X86_64Avx512, COPY_L2_BYTES, 1, 0.171 + 0.445),
        (HostClass::X86_64Avx512, 64 << 10, 4, 0.171 + 0.445 / 4.0),
        (HostClass::X86_64Avx512, 64 << 10, 0, 0.171 + 0.445),
        // AVX-512 beyond-L2 (> 1 MiB): 0.171 + (0.761 - 0.171) / run_len
        (HostClass::X86_64Avx512, COPY_L2_BYTES + 1, 1, 0.761),
        (HostClass::X86_64Avx512, 4 << 20, 1, 0.761),
        (HostClass::X86_64Avx512, 64 << 20, 1, 0.761),
        (
            HostClass::X86_64Avx512,
            4 << 20,
            16,
            0.171 + (0.761 - 0.171) / 16.0,
        ),
        // AVX2 provisional (unchanged while ohtaka Rome jobs 3271507-3271512 are pending)
        (HostClass::X86_64Avx2, COPY_L2_BYTES, 1, 0.090 + 0.61),
        (HostClass::X86_64Avx2, 64 << 10, 4, 0.090 + 0.61 / 4.0),
        (HostClass::X86_64Avx2, COPY_L2_BYTES + 1, 1, 3.0),
        (
            HostClass::X86_64Avx2,
            4 << 20,
            16,
            0.090 + (3.0 - 0.090) / 16.0,
        ),
        // Uncalibrated classes keep their flat Copy row at every footprint
        (HostClass::Aarch64Apple, 4 << 20, 1, 0.090),
        (HostClass::X86_64Scalar, 4 << 20, 1, 0.090),
        (HostClass::Aarch64, 4 << 20, 1, 0.090),
        (HostClass::Generic, 4 << 20, 1, 0.090),
    ];
    for &(host, bytes, run_len, expected) in cases {
        let got = copy_ns_per_element_for_plan(host, bytes, run_len);
        assert!(
            (got - expected).abs() <= 1e-12,
            "{} bytes={bytes} run_len={run_len}: got {got}, expected {expected}",
            host.name()
        );
    }
}

/// The AVX-512 plan rates reproduce the EVO-X2 equal-weight least-squares fit
/// of `strided-rs-benchmark-suite#69` (`result/amd-cpu/strided-599-evo2-2026-12-20.md`),
/// switch from the in-L2 term to the beyond-L2 term at [`COPY_L2_BYTES`], and
/// keep the row for every class without a per-run calibration.
#[test]
fn plan_rates_match_recorded_evo2_avx512_fit() {
    let avx512 = HostClass::X86_64Avx512;
    let row = copy_ns_per_element_of(avx512);
    // Recorded EVO-X2 one-element-run cell medians in ns/element
    // (strided-rs-benchmark-suite#69, strided-rs c10b86911f65ee24a3e68cc0b61d2fdf1a5eda4f):
    // in-L2 (8/32/128 KiB, strided & transpose) and beyond-L2 (4/16/64 MiB).
    let in_l2_medians = [1.099260, 0.905370, 0.508717, 0.458211, 0.350673, 0.376393];
    let beyond_l2_medians = [0.326985, 0.816999, 0.313381, 0.825002, 0.516730, 1.764126];
    let in_l2_mean = in_l2_medians.iter().sum::<f64>() / in_l2_medians.len() as f64;
    let beyond_l2_mean = beyond_l2_medians.iter().sum::<f64>() / beyond_l2_medians.len() as f64;

    let fitted_in_l2 = copy_ns_per_element_for_plan(avx512, COPY_L2_BYTES, 1);
    let fitted_beyond_l2 = copy_ns_per_element_for_plan(avx512, COPY_L2_BYTES + 1, 1);
    assert!(
        (fitted_in_l2 - in_l2_mean).abs() < 0.001,
        "in-L2 fitted rate {fitted_in_l2} differs from EVO-X2 cell mean {in_l2_mean}"
    );
    assert!(
        (fitted_beyond_l2 - beyond_l2_mean).abs() < 0.001,
        "beyond-L2 fitted rate {fitted_beyond_l2} differs from EVO-X2 cell mean {beyond_l2_mean}"
    );

    assert_eq!(fitted_in_l2, row + COPY_NS_PER_RUN_RESIDENT_AVX512);
    assert_eq!(fitted_beyond_l2, COPY_BEYOND_L2_NS_PER_RUN_AVX512);
    assert_eq!(
        copy_ns_per_element_for_plan(avx512, 4 << 20, 16),
        row + (COPY_BEYOND_L2_NS_PER_RUN_AVX512 - row) / 16.0
    );
    for run_len in [1usize, 2, 7, 64, 1024, usize::MAX] {
        assert!(copy_ns_per_element_for_plan(avx512, 4 << 20, run_len) >= row);
    }
    for class in [
        HostClass::Aarch64Apple,
        HostClass::X86_64Scalar,
        HostClass::Aarch64,
        HostClass::Generic,
    ] {
        for (bytes, run_len) in [(0usize, 1usize), (4 << 20, 1), (usize::MAX >> 8, 1_000_000)] {
            assert_eq!(
                copy_ns_per_element_for_plan(class, bytes, run_len),
                copy_ns_per_element_of(class),
                "{} has no per-run term",
                class.name()
            );
        }
    }
}
