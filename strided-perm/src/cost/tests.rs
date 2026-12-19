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
    // Rate = 0.171 + 0.61 = 0.781 ns/element.
    let transpose_l2 = avx512_cost::<f64>(&[64, 64], &[1, 64], &[64, 1]);
    assert_eq!(
        transpose_l2,
        Duration::from_secs_f64(4096.0 * (row + COPY_NS_PER_RUN_RESIDENT) * 1e-9)
    );

    // 512 x 512 f64 transpose: 4 MiB working set, past the 1 MiB L2, so the
    // one-element run pays the DRAM-line rate: 3.0 ns/element.
    let transpose_beyond = avx512_cost::<f64>(&[512, 512], &[1, 512], &[512, 1]);
    assert_eq!(
        transpose_beyond,
        Duration::from_secs_f64(512.0 * 512.0 * COPY_BEYOND_L2_NS_PER_RUN * 1e-9)
    );

    // A 4-element run with a gap on the outer axis: 4 x 4 f64, one run of 4
    // elements, working set inside L2. Rate = 0.171 + 0.61 / 4 = 0.3235.
    let run4 = avx512_cost::<f64>(&[4, 4], &[1, 8], &[1, 8]);
    assert_eq!(
        run4,
        Duration::from_secs_f64(16.0 * (row + COPY_NS_PER_RUN_RESIDENT / 4.0) * 1e-9)
    );

    // The AVX-2 class uses the same model: its row is 0.090 and its
    // beyond-L2 one-element-run rate is 3.0 (within 2x of the 3.37-5.59
    // measured in strided-rs#363).
    let avx2_row = copy_ns_per_element_of(HostClass::X86_64Avx2);
    assert_eq!(
        serial_cost_for_layout::<f64, f64>(HostClass::X86_64Avx2, &[64, 64], &[1, 64], &[64, 1]),
        Duration::from_secs_f64(4096.0 * (avx2_row + COPY_NS_PER_RUN_RESIDENT) * 1e-9)
    );
    assert_eq!(
        serial_cost_for_layout::<f64, f64>(
            HostClass::X86_64Avx2,
            &[512, 512],
            &[1, 512],
            &[512, 1]
        ),
        Duration::from_secs_f64(512.0 * 512.0 * COPY_BEYOND_L2_NS_PER_RUN * 1e-9)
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
    assert_eq!(strided4, Duration::from_secs_f64(elements * 0.3235 * 1e-9));
    assert_eq!(transposed, Duration::from_secs_f64(elements * 0.781 * 1e-9));
    assert!(contiguous < strided4);
    assert!(strided4 < transposed);
}

/// A negative/gapped pair must be priced by the run length the permutation
/// engine actually walks, not by `CopyPlan`'s signed destination-stride order.
/// `[128, 128]` with `[-1, -256]` on both sides: `CopyPlan` puts `-256` first
/// and sees one-element runs, while the engine's `ConstStride1` leaf copies
/// the `-1` axis of 128 adjacent elements before stepping to the next run.
#[test]
fn engine_copy_prices_its_128_element_runs_not_one_element_runs() {
    let host = HostClass::X86_64Avx512;
    let row = copy_ns_per_element_of(host);
    let dims = [128usize, 128];
    let strides = [-1isize, -256];
    assert_eq!(copy_walk_runs(&dims, &strides, &strides), (1, false));
    assert_eq!(
        crate::hptt::permutation_walk_runs(&dims, &strides, &strides),
        (128, false)
    );
    let spans = 1 + 127 * 1 + 127 * 256;
    let bytes = 2 * spans * size_of::<f64>();
    assert!(bytes <= COPY_L2_BYTES);
    let expected_rate = row + COPY_NS_PER_RUN_RESIDENT / 128.0;
    assert_eq!(
        avx512_cost::<f64>(&dims, &strides, &strides),
        Duration::from_secs_f64((128 * 128) as f64 * expected_rate * 1e-9)
    );
    assert!(
        avx512_cost::<f64>(&dims, &strides, &strides)
            < Duration::from_secs_f64((128 * 128) as f64 * (row + COPY_NS_PER_RUN_RESIDENT) * 1e-9)
    );
}

/// The plan rates reproduce the recorded transposing-copy measurements of
/// strided-rs#363 within 1.25x, switch from the in-L2 hit line to the DRAM
/// line at [`COPY_L2_BYTES`], and keep the row for every class without a
/// per-run calibration.
#[test]
fn plan_rates_match_recorded_transpose_measurements() {
    let avx512 = HostClass::X86_64Avx512;
    let row = copy_ns_per_element_of(avx512);
    // #363 measures, in ns per element: 64 -> 0.65-0.68, 128 -> 0.78,
    // 256 -> 0.90-0.94, 512 -> 3.09-3.24, 1024 -> 2.91-3.07.
    for (n, measured) in [
        (64usize, (0.65, 0.68)),
        (128, (0.78, 0.78)),
        (256, (0.90, 0.94)),
        (512, (3.09, 3.24)),
        (1024, (2.91, 3.07)),
    ] {
        let bytes = 2 * n * n * size_of::<f64>();
        let rate = copy_ns_per_element_for_plan(avx512, bytes, 1);
        assert!(
            (measured.0 / 1.25..=measured.1 * 1.25).contains(&rate),
            "{n} x {n}: the plan prices itself at {rate} ns per element, outside 1.25x \
             of the {measured:?} measured"
        );
    }
    assert_eq!(
        copy_ns_per_element_for_plan(avx512, COPY_L2_BYTES, 1),
        row + COPY_NS_PER_RUN_RESIDENT
    );
    assert_eq!(
        copy_ns_per_element_for_plan(avx512, COPY_L2_BYTES + 1, 1),
        COPY_BEYOND_L2_NS_PER_RUN
    );
    assert_eq!(
        copy_ns_per_element_for_plan(avx512, 4 << 20, 16),
        row + (COPY_BEYOND_L2_NS_PER_RUN - row) / 16.0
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
