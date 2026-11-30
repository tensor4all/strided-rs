//! The allocation gates, alone in their own test binary.
//!
//! The counting allocator is process-wide and `cargo test` runs the tests of one
//! target in parallel threads, so these live in a file of their own: a
//! concurrent gate would be charged for its neighbours' allocations and the
//! measurement would mean nothing.

use mace_ab::cg;

/// If the counting allocator is not installed, every counter reads 0 for
/// anything and the gates below would pass vacuously. Prove it sees 1 MiB first.
fn assert_counting_allocator_live() {
    mace_ab::measure::reset_alloc();
    let probe = vec![0u8; 1 << 20];
    std::hint::black_box(&probe);
    let seen = mace_ab::measure::alloc_snapshot();
    assert!(
        seen.bytes >= 1 << 20 && seen.calls >= 1,
        "the counting global allocator is not installed, so an allocation gate \
         cannot see a 1 MiB allocation and means nothing: {seen:?}"
    );
}

#[test]
fn the_executor_allocates_nothing_per_call() {
    let topology = mace_ab::topo::diamond_si([2, 2, 1], 6.0).expect("topology");
    let cg = cg::build::<f64>(&topology).expect("plans");
    let buffers = mace_ab::buffers(&cg, 9);
    let pool = cg::pool(4).expect("pool");
    assert_counting_allocator_live();

    // Serial forward. Output and `Exec` are created before the counter resets.
    let mut out = vec![0.0f64; cg.num_nodes * cg.out_m_total() * cg.feature_dim()];
    let exec = mace_ab::exec_for(1, None);
    cg.strided_forward(&buffers, &mut out, exec).expect("warm");
    let exec = mace_ab::exec_for(1, None);
    mace_ab::measure::reset_alloc();
    cg.strided_forward(&buffers, &mut out, exec).expect("timed");
    let serial = mace_ab::measure::alloc_snapshot();
    assert_eq!(
        (serial.bytes, serial.calls),
        (0, 0),
        "the serial executor must not allocate, got {serial:?}"
    );

    // Pooled `bar_w`. Two 4T cells record one 1 520-byte allocation in one of
    // their 30 timed calls; this shows that the pool's first use of a plan pays a
    // lazy per-worker initialization and every later execution is free. The
    // counter is process-wide, so it cannot attribute the bytes to a specific
    // structure — only show that they are per-worker first-touch, not per call.
    let mut grad_w = vec![0.0f64; cg.num_edges * 10 * cg.feature_dim()];
    let mut again = vec![0.0f64; grad_w.len()];
    let exec = mace_ab::exec_for(4, Some(&pool));
    cg.strided_vjp_w(&buffers, &mut grad_w, exec).expect("warm");
    let exec = mace_ab::exec_for(4, Some(&pool));
    mace_ab::measure::reset_alloc();
    cg.strided_vjp_w(&buffers, &mut again, exec)
        .expect("second");
    let pooled = mace_ab::measure::alloc_snapshot();
    assert_eq!(
        (pooled.bytes, pooled.calls),
        (0, 0),
        "per-worker initialization may allocate once, later executions may not, got {pooled:?}"
    );

    // The fused VJP walks all three gradients in one call: its per-output state
    // lives in the caller's scratch, so it must be as allocation-free as a
    // single-output plan.
    let mut grad_x = vec![0.0f64; cg.num_nodes * (128 + 3 * cg.feature_dim())];
    let mut grad_x_again = vec![0.0f64; grad_x.len()];
    let mut grad_y = vec![0.0f64; cg.num_edges * 16];
    let mut grad_y_again = vec![0.0f64; grad_y.len()];
    let exec = mace_ab::exec_for(4, Some(&pool));
    cg.strided_vjp_fused(&buffers, &mut grad_x, &mut grad_w, &mut grad_y, exec)
        .expect("warm fused");
    let exec = mace_ab::exec_for(4, Some(&pool));
    mace_ab::measure::reset_alloc();
    cg.strided_vjp_fused(
        &buffers,
        &mut grad_x_again,
        &mut again,
        &mut grad_y_again,
        exec,
    )
    .expect("timed fused");
    let fused = mace_ab::measure::alloc_snapshot();
    assert_eq!(
        (fused.bytes, fused.calls),
        (0, 0),
        "the fused VJP must not allocate per call, got {fused:?}"
    );
}

/// strided-rs#544 on the layer-1 plans: a new graph per call, after one warm-up
/// pass, allocates nothing -- `retopologize` (two `rebuild_from_dest`) plus the
/// forward and the one-pass VJP, serial and pooled.
#[test]
fn a_new_graph_allocates_nothing() {
    use mace_ab::cg::Cg;
    let topologies: Vec<_> = [[2, 2, 2], [2, 2, 1], [1, 2, 2], [2, 1, 1]]
        .iter()
        .map(|&repeats| mace_ab::topo::diamond_si(repeats, 6.0).expect("topology"))
        .collect();
    let max_edges = topologies.iter().map(|topology| topology.num_edges()).max().unwrap();
    let mut cg: Cg<f64> =
        cg::build_with_capacity(&topologies[0], max_edges).expect("plans for the first graph");
    // Inputs and outputs are the caller's, built per graph before any window.
    let prepared: Vec<_> = topologies
        .iter()
        .enumerate()
        .map(|(index, topology)| {
            let sized: Cg<f64> = cg::build(topology).expect("sized plans");
            (mace_ab::buffers(&sized, 5 + index as u64), sized.num_nodes, sized.num_edges)
        })
        .collect();
    let f = cg.feature_dim();
    let mut m = vec![0.0f64; topologies.iter().map(|t| t.num_nodes).max().unwrap() * cg.out_m_total() * f];
    let mut grad_x = vec![0.0f64; m.len().max(1) / cg.out_m_total() / f * (128 + 3 * f)];
    let mut grad_w = vec![0.0f64; max_edges * 10 * f];
    let mut grad_y = vec![0.0f64; max_edges * 16];
    let pool = cg::pool(4).expect("pool");
    assert_counting_allocator_live();
    for threads in [1usize, 4] {
        let mut run = |cg: &mut Cg<f64>, index: usize, topology: &mace_ab::topo::Topology| {
            let (buffers, nodes, edges) = &prepared[index];
            cg.retopologize(topology).expect("retopologize");
            let exec = mace_ab::exec_for(threads, Some(&pool));
            let slots = cg.out_m_total();
            cg.strided_forward(buffers, &mut m[..nodes * slots * f], exec)
                .expect("forward");
            let exec = mace_ab::exec_for(threads, Some(&pool));
            cg.strided_vjp_fused(
                buffers,
                &mut grad_x[..nodes * (128 + 3 * f)],
                &mut grad_w[..edges * 10 * f],
                &mut grad_y[..edges * 16],
                exec,
            )
            .expect("fused vjp");
        };
        // Warm-up: every graph once, so capacities and the pool's per-worker
        // state exist.
        for (index, topology) in topologies.iter().enumerate() {
            run(&mut cg, index, topology);
        }
        for round in 0..2 {
            for (index, topology) in topologies.iter().enumerate() {
                mace_ab::measure::reset_alloc();
                run(&mut cg, index, topology);
                let counted = mace_ab::measure::alloc_snapshot();
                assert_eq!(
                    (counted.bytes, counted.calls),
                    (0, 0),
                    "{threads}T round {round} graph {index}: a new topology allocated {counted:?}"
                );
            }
        }
    }
}
