//! Exercise the direct force VJP example fixture across the requested matrix:
//! f32/f64, workers 1 and 4, `_into`/`_acc`, compact radial rows and batched
//! weights, mixed-stride split `X` views, topology refresh, empty inputs and a
//! high-degree sender run.

#[allow(dead_code)]
#[path = "../examples/direct_force/fixture.rs"]
mod fixture;

use strided_basic::{Exec, Pool, RunIndex};
use strided_multilinear::BLOCK_ROWS;

use fixture::{
    check_outputs, check_vector, compile_direct, compile_split_bar_w, compile_split_views,
    contract_bar_w, directional_identity, execute_direct, execute_split_bar_w, execute_split_views,
    graph, graph_from_lists, inputs, reference_direct, reference_split, sender_runs, split_inputs,
    tangent, zero_tangent, Elem, OutputSelection, Outputs, Shape, SplitBarWOutputs, SplitOutputs,
    WMode, DIRECTIONAL_TOLERANCE_F32, DIRECTIONAL_TOLERANCE_F64, EDGE_ORDER_A, EDGE_ORDER_B, PATHS,
    SHAPE, TOLERANCE_F32, TOLERANCE_F64,
};

fn pool(threads: usize) -> Pool {
    use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};
    let cheap = WidthCosts::flat(core::time::Duration::from_nanos(100));
    Pool::builder()
        .threads(threads)
        .dispatch_costs(
            DispatchCosts::for_class(HostClass::Generic)
                .with(DispatchKind::Team, cheap)
                .with(DispatchKind::InPool, cheap)
                .with(DispatchKind::Outside, cheap),
        )
        .build()
        .expect("a test pool")
}

fn exec_for<'a>(pool: &'a Pool, budget: usize) -> Exec<'a> {
    if budget == 1 {
        Exec::serial()
    } else {
        Exec::new(pool, budget).expect("a token")
    }
}

fn seeded_expected<T: Elem>(seed: &Outputs<T>, reference: &Outputs<f64>) -> Outputs<f64> {
    let seed = seed.to_f64();
    Outputs {
        bar_x: seed
            .bar_x
            .iter()
            .zip(&reference.bar_x)
            .map(|(a, b)| a + b)
            .collect(),
        bar_y: seed
            .bar_y
            .iter()
            .zip(&reference.bar_y)
            .map(|(a, b)| a + b)
            .collect(),
        bar_r: seed
            .bar_r
            .iter()
            .zip(&reference.bar_r)
            .map(|(a, b)| a + b)
            .collect(),
    }
}

#[test]
fn example_verifies() {
    let report = fixture::verify().expect("the direct force example verifies");
    assert!(report
        .max_errors_direct
        .iter()
        .all(|&error| error <= TOLERANCE_F64));
    assert!(report.directional.difference <= DIRECTIONAL_TOLERANCE_F64);
    assert!(report.sender_runs_permuted);
    assert!(report.subset_outputs_unwritten);
}

fn check_dtype<T: Elem>(pool: &Pool, tolerance: f64, directional_tolerance: f64) {
    let shape = SHAPE;
    let label = std::any::type_name::<T>();
    for w_mode in [WMode::Compact, WMode::Batched] {
        let direct_plan = compile_direct::<T>(shape, w_mode, OutputSelection::ALL).expect("direct");
        let split_plan = compile_split_bar_w::<T>(shape, w_mode).expect("split bar_W");
        let split_view_plan = compile_split_views::<T>(shape, w_mode).expect("split views");

        for graph_value in [graph(&EDGE_ORDER_A), graph(&EDGE_ORDER_B)] {
            let logical = inputs::<T>(&graph_value, shape, w_mode);
            let reference = reference_direct::<T>(&graph_value, shape, &logical, w_mode);
            let split_reference = reference_split::<T>(&graph_value, shape, &logical, w_mode);
            let runs = sender_runs(&graph_value, shape).expect("sender runs");

            for into in [true, false] {
                let seed = if into {
                    Outputs::zeros(shape)
                } else {
                    Outputs::filled(shape, 0.375)
                };
                let expected = if into {
                    reference.clone()
                } else {
                    seeded_expected(&seed, &reference)
                };
                let mut baseline: Option<Outputs<T>> = None;
                for budget in [1usize, 4] {
                    let exec = exec_for(pool, budget);
                    let mut actual = seed.clone();
                    let mut scratch = vec![
                        T::from_f64(0.0);
                        direct_plan.plan.scratch_len(budget, shape.edges.max(1))
                    ];
                    execute_direct(
                        &direct_plan,
                        shape,
                        &graph_value,
                        &runs,
                        &logical,
                        &mut actual,
                        &mut scratch,
                        exec,
                        into,
                    )
                    .expect("direct executes");
                    check_outputs(
                        &format!("{label} direct {w_mode:?} budget {budget} into {into}"),
                        &actual.to_f64(),
                        &expected,
                        tolerance,
                    )
                    .expect("direct matches reference");
                    match &baseline {
                        None => baseline = Some(actual),
                        Some(first) => assert_eq!(
                            first, &actual,
                            "{label} {w_mode:?} into {into}: budget {budget} changed the bits"
                        ),
                    }
                }
            }

            // The existing split multi-output bar_W program followed by dot.
            let mut split_outputs = SplitBarWOutputs::zeros(shape);
            let mut split_scratch =
                vec![T::from_f64(0.0); split_plan.plan.scratch_len(1, shape.edges.max(1))];
            execute_split_bar_w(
                &split_plan,
                shape,
                &graph_value,
                &runs,
                &logical,
                &mut split_outputs,
                &mut split_scratch,
                Exec::serial(),
            )
            .expect("split bar_W executes");
            let actual_bar_w: Vec<f64> = split_outputs
                .bar_w
                .iter()
                .map(|value| value.to_f64())
                .collect();
            check_vector(
                &format!("{label} split bar_W {w_mode:?}"),
                &actual_bar_w,
                &split_reference.bar_w,
                tolerance,
            )
            .expect("bar_W matches reference");
            let mut combined = Outputs {
                bar_x: split_outputs.bar_x.clone(),
                bar_y: split_outputs.bar_y.clone(),
                bar_r: vec![T::from_f64(0.0); shape.edges],
            };
            contract_bar_w(
                &graph_value,
                shape,
                &logical,
                w_mode,
                &split_outputs.bar_w,
                &mut combined.bar_r,
            )
            .expect("contract");
            check_outputs(
                &format!("{label} split {w_mode:?}"),
                &combined.to_f64(),
                &reference,
                tolerance,
            )
            .expect("split bar_W + dot matches reference");

            // Mixed-stride split X views, both workers.
            let split_inputs_value = split_inputs(&logical, shape).expect("split inputs");
            let mut baseline: Option<Outputs<T>> = None;
            for budget in [1usize, 4] {
                let exec = exec_for(pool, budget);
                let mut split_outputs = SplitOutputs::zeros(shape).expect("split outputs");
                let mut scratch = vec![
                    T::from_f64(0.0);
                    split_view_plan.plan.scratch_len(budget, shape.edges.max(1))
                ];
                execute_split_views(
                    &split_view_plan,
                    shape,
                    &graph_value,
                    &runs,
                    &split_inputs_value,
                    &mut split_outputs,
                    &mut scratch,
                    exec,
                )
                .expect("split views execute");
                let logical_output = split_outputs.to_logical(shape).expect("logical outputs");
                check_outputs(
                    &format!("{label} split views {w_mode:?} budget {budget}"),
                    &logical_output.to_f64(),
                    &reference,
                    tolerance,
                )
                .expect("split views match reference");
                match &baseline {
                    None => baseline = Some(logical_output),
                    Some(first) => assert_eq!(
                        first, &logical_output,
                        "{label} {w_mode:?}: budget {budget} changed split-view bits"
                    ),
                }
            }

            // Directional identity on the direct plan outputs.
            let direct_plan_out = {
                let mut outputs = Outputs::zeros(shape);
                let mut scratch =
                    vec![T::from_f64(0.0); direct_plan.plan.scratch_len(1, shape.edges.max(1))];
                execute_direct(
                    &direct_plan,
                    shape,
                    &graph_value,
                    &runs,
                    &logical,
                    &mut outputs,
                    &mut scratch,
                    Exec::serial(),
                    true,
                )
                .expect("direct executes");
                outputs
            };
            let nonzero = tangent::<T>(shape);
            let report = directional_identity(
                &graph_value,
                shape,
                &logical,
                w_mode,
                &nonzero,
                &direct_plan_out,
            )
            .expect("directional identity");
            let scale = report.lhs.abs().max(report.rhs.abs()).max(1.0);
            assert!(
                report.difference / scale <= directional_tolerance,
                "{label} {w_mode:?}: directional identity lhs {} rhs {} diff {}",
                report.lhs,
                report.rhs,
                report.difference
            );
            let zero = zero_tangent::<T>(shape);
            let report_zero = directional_identity(
                &graph_value,
                shape,
                &logical,
                w_mode,
                &zero,
                &direct_plan_out,
            )
            .expect("zero directional identity");
            assert_eq!(report_zero.lhs, 0.0);
            assert_eq!(report_zero.rhs, 0.0);
        }
    }
}

#[test]
fn direct_force_matches_reference_f64_and_f32_with_workers_and_update_forms() {
    let pool = pool(4);
    check_dtype::<f64>(&pool, TOLERANCE_F64, DIRECTIONAL_TOLERANCE_F64);
    check_dtype::<f32>(&pool, TOLERANCE_F32, DIRECTIONAL_TOLERANCE_F32);
}

#[test]
fn smaller_descriptors_remove_arithmetic_and_storage_and_leave_omitted_outputs_untouched() {
    let shape = SHAPE;
    let graph_value = graph(&EDGE_ORDER_A);
    let runs = sender_runs(&graph_value, shape).expect("sender runs");
    let logical = inputs::<f64>(&graph_value, shape, WMode::Compact);
    let reference = reference_direct::<f64>(&graph_value, shape, &logical, WMode::Compact);
    let full_plan =
        compile_direct::<f64>(shape, WMode::Compact, OutputSelection::ALL).expect("full plan");
    let full_macs = full_plan.plan.macs(shape.edges);
    let full_scratch = full_plan.plan.scratch_len(1, shape.edges.max(1));

    for mask in 1u8..=7 {
        let selection = OutputSelection {
            bar_x: mask & 1 != 0,
            bar_y: mask & 2 != 0,
            bar_r: mask & 4 != 0,
        };
        let plan =
            compile_direct::<f64>(shape, WMode::Compact, selection).expect("subset compiles");
        let selected = [selection.bar_x, selection.bar_y, selection.bar_r]
            .into_iter()
            .filter(|selected| *selected)
            .count();
        let expected_macs = selected * PATHS.len() * shape.channels * shape.edges;
        assert_eq!(plan.plan.macs(shape.edges), expected_macs);
        let scratch_elems = plan.plan.scratch_len(1, shape.edges.max(1));
        assert!(
            scratch_elems <= full_scratch,
            "subset {selection:?} needs more scratch than the full descriptor"
        );
        if mask != 7 {
            assert!(plan.plan.macs(shape.edges) < full_macs);
        }
        if selection == OutputSelection::BAR_X {
            assert!(
                scratch_elems < full_scratch,
                "omitting bar_Y/bar_r must remove the streamed row tile"
            );
        }

        let mut canary = Outputs::<f64>::filled(shape, 42.0);
        let mut scratch = vec![0.0; scratch_elems];
        execute_direct(
            &plan,
            shape,
            &graph_value,
            &runs,
            &logical,
            &mut canary,
            &mut scratch,
            Exec::serial(),
            true,
        )
        .expect("subset executes");
        if selection.bar_x {
            check_vector("bar_X", &canary.bar_x, &reference.bar_x, TOLERANCE_F64).unwrap();
        } else {
            assert!(canary.bar_x.iter().all(|&value| value == 42.0));
        }
        if selection.bar_y {
            check_vector("bar_Y", &canary.bar_y, &reference.bar_y, TOLERANCE_F64).unwrap();
        } else {
            assert!(canary.bar_y.iter().all(|&value| value == 42.0));
        }
        if selection.bar_r {
            check_vector("bar_r", &canary.bar_r, &reference.bar_r, TOLERANCE_F64).unwrap();
        } else {
            assert!(canary.bar_r.iter().all(|&value| value == 42.0));
        }
    }
}

#[test]
fn directional_identity_holds_for_zero_and_independent_shared_radial_tangents() {
    let shape = SHAPE;
    let graph_value = graph(&EDGE_ORDER_A);
    let runs = sender_runs(&graph_value, shape).expect("sender runs");
    let logical = inputs::<f64>(&graph_value, shape, WMode::Compact);
    let reference = reference_direct::<f64>(&graph_value, shape, &logical, WMode::Compact);
    let plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::ALL).unwrap();
    let mut outputs = Outputs::zeros(shape);
    let mut scratch = vec![0.0; plan.plan.scratch_len(1, shape.edges.max(1))];
    execute_direct(
        &plan,
        shape,
        &graph_value,
        &runs,
        &logical,
        &mut outputs,
        &mut scratch,
        Exec::serial(),
        true,
    )
    .unwrap();

    let nonzero = tangent::<f64>(shape);
    let report = directional_identity(
        &graph_value,
        shape,
        &logical,
        WMode::Compact,
        &nonzero,
        &outputs,
    )
    .unwrap();
    let scale = report.lhs.abs().max(report.rhs.abs()).max(1.0);
    assert!(report.difference / scale <= DIRECTIONAL_TOLERANCE_F64);

    let zero = zero_tangent::<f64>(shape);
    let report_zero = directional_identity(
        &graph_value,
        shape,
        &logical,
        WMode::Compact,
        &zero,
        &outputs,
    )
    .unwrap();
    assert_eq!(report_zero.lhs, 0.0);
    assert_eq!(report_zero.rhs, 0.0);

    // Edges 0 and 8 share radial row 0 (identical W/W') but have different Y.
    // Perturb only their independent edge distances; the shared radial row is
    // expanded per physical edge in the reference, so the identity still holds.
    assert_eq!(
        graph_value.radial_rows[0], graph_value.radial_rows[8],
        "the pair must share a radial row"
    );
    let y_row = |edge: usize| &logical.y[edge * shape.j_segs..(edge + 1) * shape.j_segs];
    assert_ne!(y_row(0), y_row(8), "the pair must have different angular Y");
    assert_ne!(reference.bar_r[0], reference.bar_r[8]);
    assert_ne!(outputs.bar_r[0], outputs.bar_r[8]);

    let mut per_edge = zero_tangent::<f64>(shape);
    per_edge.r[0] = 1.0;
    per_edge.r[8] = -2.0;
    per_edge.r[3] = 0.5;
    for (label, outputs) in [("plan", &outputs), ("reference", &reference)] {
        let report = directional_identity(
            &graph_value,
            shape,
            &logical,
            WMode::Compact,
            &per_edge,
            outputs,
        )
        .unwrap();
        let scale = report.lhs.abs().max(report.rhs.abs()).max(1.0);
        assert!(
            report.difference / scale <= DIRECTIONAL_TOLERANCE_F64,
            "{label}: lhs {} rhs {} diff {}",
            report.lhs,
            report.rhs,
            report.difference
        );
    }
}

#[test]
fn empty_inputs_missing_senders_and_acc_keep_empty_runs_unchanged() {
    let shape = SHAPE;
    let graph_value = graph(&EDGE_ORDER_A);
    let runs = sender_runs(&graph_value, shape).expect("sender runs");
    let logical = inputs::<f64>(&graph_value, shape, WMode::Compact);
    let reference = reference_direct::<f64>(&graph_value, shape, &logical, WMode::Compact);
    let plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::ALL).unwrap();

    // execute_acc leaves a missing sender's seeded row untouched.
    let seed = Outputs::filled(shape, 7.0);
    let mut accumulated = seed.clone();
    let mut scratch = vec![0.0; plan.plan.scratch_len(1, shape.edges.max(1))];
    execute_direct(
        &plan,
        shape,
        &graph_value,
        &runs,
        &logical,
        &mut accumulated,
        &mut scratch,
        Exec::serial(),
        false,
    )
    .unwrap();
    let expected = seeded_expected(&seed, &reference);
    check_outputs("acc", &accumulated, &expected, TOLERANCE_F64).unwrap();
    let missing = 5usize;
    let row = &accumulated.bar_x
        [missing * shape.i_segs * shape.channels..(missing + 1) * shape.i_segs * shape.channels];
    assert!(row.iter().all(|&value| value == 7.0));

    // Empty edge list with existing nodes: every sender run is empty.
    let empty_shape = Shape { edges: 0, ..SHAPE };
    let empty_graph = graph_from_lists(vec![], vec![], vec![]);
    let empty_runs = sender_runs(&empty_graph, empty_shape).unwrap();
    assert_eq!(empty_runs.ptr(), &[0usize; 7]);
    for w_mode in [WMode::Compact, WMode::Batched] {
        let empty_plan = compile_direct::<f64>(empty_shape, w_mode, OutputSelection::ALL).unwrap();
        let empty_inputs = inputs::<f64>(&empty_graph, empty_shape, w_mode);
        let empty_reference =
            reference_direct::<f64>(&empty_graph, empty_shape, &empty_inputs, w_mode);
        let mut outputs = Outputs::filled(empty_shape, 3.0);
        let mut scratch = vec![0.0; empty_plan.plan.scratch_len(1, 1)];
        execute_direct(
            &empty_plan,
            empty_shape,
            &empty_graph,
            &empty_runs,
            &empty_inputs,
            &mut outputs,
            &mut scratch,
            Exec::serial(),
            true,
        )
        .unwrap();
        check_outputs(
            &format!("empty edges {w_mode:?}"),
            &outputs,
            &empty_reference,
            TOLERANCE_F64,
        )
        .unwrap();
        assert!(outputs.bar_x.iter().all(|&value| value == 0.0));
    }

    // No nodes and no edges.
    let zero_shape = Shape {
        nodes: 0,
        edges: 0,
        ..SHAPE
    };
    let zero_graph = graph_from_lists(vec![], vec![], vec![]);
    let zero_runs = sender_runs(&zero_graph, zero_shape).unwrap();
    assert_eq!(zero_runs.ptr(), &[0]);
    let zero_plan =
        compile_direct::<f64>(zero_shape, WMode::Compact, OutputSelection::ALL).unwrap();
    let zero_inputs = inputs::<f64>(&zero_graph, zero_shape, WMode::Compact);
    let zero_reference =
        reference_direct::<f64>(&zero_graph, zero_shape, &zero_inputs, WMode::Compact);
    let mut outputs = Outputs::zeros(zero_shape);
    let mut scratch = vec![0.0; zero_plan.plan.scratch_len(1, 1)];
    execute_direct(
        &zero_plan,
        zero_shape,
        &zero_graph,
        &zero_runs,
        &zero_inputs,
        &mut outputs,
        &mut scratch,
        Exec::serial(),
        true,
    )
    .unwrap();
    check_outputs("zero shape", &outputs, &zero_reference, TOLERANCE_F64).unwrap();
}

fn check_shape(shape: Shape, graph_value: &fixture::Graph, w_mode: WMode) {
    let runs = sender_runs(graph_value, shape).expect("sender runs");
    let logical = inputs::<f64>(graph_value, shape, w_mode);
    let reference = reference_direct::<f64>(graph_value, shape, &logical, w_mode);
    let plan = compile_direct::<f64>(shape, w_mode, OutputSelection::ALL).expect("compiles");
    let mut outputs = Outputs::zeros(shape);
    let mut scratch = vec![0.0; plan.plan.scratch_len(1, shape.edges.max(1))];
    execute_direct(
        &plan,
        shape,
        graph_value,
        &runs,
        &logical,
        &mut outputs,
        &mut scratch,
        Exec::serial(),
        true,
    )
    .expect("executes");
    check_outputs(
        &format!("shape {shape:?} {w_mode:?}"),
        &outputs,
        &reference,
        TOLERANCE_F64,
    )
    .expect("matches reference");
}

#[test]
fn mixed_channel_widths_and_high_degree_sender_runs() {
    let graph_value = graph(&EDGE_ORDER_A);
    for shape in [
        Shape {
            i_segs: 3,
            j_segs: 4,
            k_segs: 3,
            o_segs: 3,
            channels: 1,
            ..SHAPE
        },
        Shape {
            channels: 1,
            ..SHAPE
        },
        Shape {
            channels: 4,
            ..SHAPE
        },
    ] {
        for w_mode in [WMode::Compact, WMode::Batched] {
            check_shape(shape, &graph_value, w_mode);
        }
    }

    // A sender run longer than BLOCK_ROWS: the executor's fixed block combine
    // must produce the same bits at one and four workers.
    let hub_shape = Shape {
        nodes: 2,
        edges: 300,
        radial_rows: 3,
        i_segs: 2,
        j_segs: 3,
        k_segs: 2,
        o_segs: 2,
        channels: 2,
    };
    let senders = vec![0i32; hub_shape.edges];
    let receivers: Vec<i32> = (0..hub_shape.edges).map(|edge| (edge % 2) as i32).collect();
    let radial_rows: Vec<i32> = (0..hub_shape.edges)
        .map(|edge| (edge % hub_shape.radial_rows) as i32)
        .collect();
    let hub_graph = graph_from_lists(senders, receivers, radial_rows);
    let runs = sender_runs(&hub_graph, hub_shape).expect("hub runs");
    assert!(
        runs.ptr()[1] - runs.ptr()[0] > BLOCK_ROWS,
        "the hub run must exceed one fixed block"
    );
    let logical = inputs::<f64>(&hub_graph, hub_shape, WMode::Compact);
    let reference = reference_direct::<f64>(&hub_graph, hub_shape, &logical, WMode::Compact);
    let plan =
        compile_direct::<f64>(hub_shape, WMode::Compact, OutputSelection::ALL).expect("compiles");
    assert!(
        plan.plan.scratch_len(4, hub_shape.edges)
            < hub_shape.edges * hub_shape.k_segs * hub_shape.channels,
        "the direct route must not allocate an E x K x C bar_W"
    );
    let pool = pool(4);
    let mut baseline: Option<Outputs<f64>> = None;
    for budget in [1usize, 4] {
        let exec = exec_for(&pool, budget);
        let mut outputs = Outputs::zeros(hub_shape);
        let mut scratch = vec![0.0; plan.plan.scratch_len(budget, hub_shape.edges.max(1))];
        execute_direct(
            &plan,
            hub_shape,
            &hub_graph,
            &runs,
            &logical,
            &mut outputs,
            &mut scratch,
            exec,
            true,
        )
        .expect("hub executes");
        check_outputs(
            &format!("hub budget {budget}"),
            &outputs,
            &reference,
            TOLERANCE_F64,
        )
        .expect("hub matches reference");
        match &baseline {
            None => baseline = Some(outputs),
            Some(first) => assert_eq!(first, &outputs, "hub bits changed with {budget} workers"),
        }
    }
}

#[test]
fn topology_refresh_reuses_the_plan_and_run_index() {
    let shape = SHAPE;
    let plan = compile_direct::<f64>(shape, WMode::Compact, OutputSelection::ALL).unwrap();
    let graph_a = graph(&EDGE_ORDER_A);
    let inputs_a = inputs::<f64>(&graph_a, shape, WMode::Compact);
    let reference_a = reference_direct::<f64>(&graph_a, shape, &inputs_a, WMode::Compact);
    let mut runs = RunIndex::from_ptr(vec![0]).unwrap();
    runs.rebuild_from_dest(&graph_a.senders, shape.nodes)
        .unwrap();
    let mut scratch = vec![0.0; plan.plan.scratch_len(1, shape.edges.max(1))];
    let mut outputs_a = Outputs::zeros(shape);
    execute_direct(
        &plan,
        shape,
        &graph_a,
        &runs,
        &inputs_a,
        &mut outputs_a,
        &mut scratch,
        Exec::serial(),
        true,
    )
    .unwrap();
    check_outputs("graph A", &outputs_a, &reference_a, TOLERANCE_F64).unwrap();

    let graph_b = graph(&EDGE_ORDER_B);
    let inputs_b = inputs::<f64>(&graph_b, shape, WMode::Compact);
    let reference_b = reference_direct::<f64>(&graph_b, shape, &inputs_b, WMode::Compact);
    runs.rebuild_from_dest(&graph_b.senders, shape.nodes)
        .unwrap();
    let scratch_ptr = scratch.as_ptr();
    let scratch_capacity = scratch.capacity();
    let mut outputs_b = Outputs::zeros(shape);
    execute_direct(
        &plan,
        shape,
        &graph_b,
        &runs,
        &inputs_b,
        &mut outputs_b,
        &mut scratch,
        Exec::serial(),
        true,
    )
    .unwrap();
    check_outputs("graph B", &outputs_b, &reference_b, TOLERANCE_F64).unwrap();
    assert_eq!(scratch.as_ptr(), scratch_ptr);
    assert_eq!(scratch.capacity(), scratch_capacity);
    check_vector(
        "bar_X graph B vs A",
        &outputs_b.bar_x,
        &outputs_a.bar_x,
        TOLERANCE_F64,
    )
    .unwrap();
    for (new_edge, &old_edge) in EDGE_ORDER_B.iter().enumerate() {
        check_vector(
            &format!("bar_Y edge {new_edge}"),
            &outputs_b.bar_y[new_edge * shape.j_segs..(new_edge + 1) * shape.j_segs],
            &outputs_a.bar_y[old_edge * shape.j_segs..(old_edge + 1) * shape.j_segs],
            TOLERANCE_F64,
        )
        .unwrap();
        check_vector(
            &format!("bar_r edge {new_edge}"),
            &outputs_b.bar_r[new_edge..new_edge + 1],
            &outputs_a.bar_r[old_edge..old_edge + 1],
            TOLERANCE_F64,
        )
        .unwrap();
    }
}
