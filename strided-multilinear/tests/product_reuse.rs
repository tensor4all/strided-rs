//! Comprehensive tests for tensor4all/strided-rs#667:
//! Control (`SegPolyPlan`), Ordered prefix-reuse treatment, and Reassociated
//! grouped treatment across `f32` and `f64`, candidate tile matrix, channel
//! widths `{3, 32, 128, 129}`, receiver degrees `{0, 1, 7, 46, 257}`, 1 and 4
//! workers, overwrite (`into`) and accumulate (`acc`), strided inputs/outputs,
//! `Gather`/`Gather64`/`Shared`/`Batched`/`Scatter`, nonfinite inputs, plan key
//! caching rules, and fallback behavior.

#[allow(dead_code)]
#[path = "../benches/product_reuse/mod.rs"]
mod product_reuse;

use strided_basic::{Exec, Pool, RawStridedMut};
use strided_multilinear::BLOCK_ROWS;

use product_reuse::control::{
    convert_interleaved_to_major, convert_major_to_interleaved, get_or_compile_control,
    ControlCache,
};
use product_reuse::fixtures::{
    cubic_unsuitable_reassoc_problem, generate_mp0b3_so3_paths, minimal_collision_problem,
    mp0b3_problem, no_reuse_problem, non_mace_poly_problem, payload, Graph, Problem,
};
use product_reuse::key::{MapId, PlanKey};
use product_reuse::oracle::{
    assert_bitwise_eq, check_against_f64_ref, eval_exact_oracle, eval_f64_reference, ScalarElem,
};
use product_reuse::ordered::{
    OrderedCache, OrderedConfig, OrderedDispatch, OrderedPlan, ReuseMode,
};
use product_reuse::reassoc::{
    ReassocCache, ReassocConfig, ReassocDispatch, ReassocPlan, ReassocStrategy,
};

fn test_pool(threads: usize) -> Pool {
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
        .expect("test pool")
}

fn exec_for<'a>(pool: &'a Pool, workers: usize) -> Exec<'a> {
    if workers <= 1 {
        Exec::serial()
    } else {
        Exec::new(pool, workers).expect("pool token")
    }
}

fn check_problem_all_treatments<T: ScalarElem + OrderedDispatch + ReassocDispatch>(
    prob: &Problem<T>,
    pool: &Pool,
    workers_list: &[usize],
    ordered_configs: &[OrderedConfig],
    reassoc_configs: &[ReassocConfig],
    check_oracle: bool,
) {
    let map_ids = prob.map_ids();
    let e = prob.graph.num_edges();
    let out_len = prob.outputs[0].data.len();

    for into in [true, false] {
        let seed: Vec<T> = if into {
            vec![T::zero(); out_len]
        } else {
            payload::<T>(out_len, 999)
        };

        // 1) Control baseline (serial) + exact scalar oracle + independent f64 ref.
        let mut out_ctrl_serial = [seed.clone()];
        let mut out_oracle = [seed.clone()];
        let (ref64, abs_sum) = prob.with_call(
            &mut out_ctrl_serial,
            |spec, in_l, out_l, in_v, out_v_ctrl, topos| {
                let mut ctrl_cache = ControlCache::<T>::new();
                let ctrl = get_or_compile_control(&mut ctrl_cache, spec, in_l, out_l, &map_ids)
                    .expect("ctrl compile");
                let mut scratch = vec![T::zero(); ctrl.scratch_len(1, e.max(1))];
                if into {
                    ctrl.execute_into(
                        out_v_ctrl,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut scratch,
                        Exec::serial(),
                    )
                    .expect("ctrl into");
                } else {
                    ctrl.execute_acc(
                        out_v_ctrl,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut scratch,
                        Exec::serial(),
                    )
                    .expect("ctrl acc");
                }
                if check_oracle {
                    let mut out_v_or = [RawStridedMut::new(
                        &mut out_oracle[0],
                        &prob.outputs[0].dims,
                        &prob.outputs[0].strides,
                        prob.outputs[0].offset,
                    )
                    .expect("oracle view")];
                    eval_exact_oracle(spec, in_l, out_l, in_v, &mut out_v_or, topos, into);
                }
                let seed_opt = if into {
                    None
                } else if prob.outputs[0].strides[2] == 1 {
                    Some(seed.as_slice())
                } else {
                    None
                };
                eval_f64_reference(spec, in_v, prob.outputs[0].dims, topos, seed_opt)
            },
        );
        if check_oracle {
            assert_bitwise_eq(
                &format!("{}/{}/ctrl-vs-oracle/into={into}", prob.name, T::NAME),
                &out_ctrl_serial[0],
                &out_oracle[0],
            );
        }

        // 2) Ordered treatment: MUST match Control BIT-FOR-BIT across all configs & workers.
        for &cfg in ordered_configs {
            for &workers in workers_list {
                let mut out_ord = vec![seed.clone()];
                prob.with_call(&mut out_ord, |spec, in_l, out_l, in_v, out_v, topos| {
                    let plan = OrderedPlan::<T>::compile(spec, in_l, out_l, &map_ids, cfg)
                        .expect("ord compile");
                    let mut scratch = vec![T::zero(); plan.scratch_len(workers, e.max(1))];
                    let exec = exec_for(pool, workers);
                    if into {
                        plan.execute_into(out_v, in_v, spec.indexes, topos, &mut scratch, exec)
                            .expect("ord into");
                    } else {
                        plan.execute_acc(out_v, in_v, spec.indexes, topos, &mut scratch, exec)
                            .expect("ord acc");
                    }
                });
                assert_bitwise_eq(
                    &format!(
                        "{}/{}/ordered/{cfg:?}/w={workers}/into={into}",
                        prob.name,
                        T::NAME
                    ),
                    &out_ord[0],
                    &out_ctrl_serial[0],
                );
            }
        }

        // 3) Reassociated treatment: MUST pass A2 independent f64 accuracy gate
        //    (and when falling back, MUST match Control bit-for-bit!).
        for &cfg in reassoc_configs {
            for &workers in workers_list {
                let mut out_rea = vec![seed.clone()];
                let used_fast =
                    prob.with_call(&mut out_rea, |spec, in_l, out_l, in_v, out_v, topos| {
                        let plan = ReassocPlan::<T>::compile(spec, in_l, out_l, &map_ids, cfg)
                            .expect("rea compile");
                        let mut scratch = vec![T::zero(); plan.scratch_len(workers, e.max(1))];
                        let exec = exec_for(pool, workers);
                        if into {
                            plan.execute_into(out_v, in_v, spec.indexes, topos, &mut scratch, exec)
                                .expect("rea into");
                        } else {
                            plan.execute_acc(out_v, in_v, spec.indexes, topos, &mut scratch, exec)
                                .expect("rea acc");
                        }
                        plan.uses_fast_path()
                    });
                if !used_fast {
                    assert_bitwise_eq(
                        &format!(
                            "{}/{}/reassoc-fallback/{cfg:?}/w={workers}/into={into}",
                            prob.name,
                            T::NAME
                        ),
                        &out_rea[0],
                        &out_ctrl_serial[0],
                    );
                } else if prob.outputs[0].strides[2] == 1 {
                    let report = check_against_f64_ref(&out_rea[0], &ref64, abs_sum);
                    assert!(
                        report.gate_passed,
                        "{}/{}/reassoc/{cfg:?}/w={workers}/into={into} failed A2 gate: {report:?}",
                        prob.name,
                        T::NAME
                    );
                } else {
                    // Strided output: compare logical elements against Control (and f64 ref for into).
                    let dims = prob.outputs[0].dims;
                    let strides = prob.outputs[0].strides;
                    let mut dense_rea = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
                    let mut dense_ctrl = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
                    for r in 0..dims[0] {
                        for s in 0..dims[1] {
                            for l in 0..dims[2] {
                                let off = (r as isize * strides[0]
                                    + s as isize * strides[1]
                                    + l as isize * strides[2])
                                    as usize;
                                dense_rea.push(out_rea[0][off]);
                                dense_ctrl.push(out_ctrl_serial[0][off]);
                            }
                        }
                    }
                    let ctrl_f64: Vec<f64> = dense_ctrl.iter().map(|v| v.to_f64()).collect();
                    let report = check_against_f64_ref(&dense_rea, &ctrl_f64, abs_sum);
                    assert!(
                        report.gate_passed,
                        "{}/{}/reassoc-strided/{cfg:?}/w={workers}/into={into} failed gate: {report:?}",
                        prob.name,
                        T::NAME
                    );
                }
            }
        }
    }
}

fn all_ordered_configs() -> Vec<OrderedConfig> {
    vec![
        OrderedConfig {
            edge_tile: 1,
            out_tile: 1,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 1,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 1,
            out_tile: 2,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 2,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 1,
            out_tile: 4,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 4,
            reuse_mode: ReuseMode::Immediate,
        },
        OrderedConfig {
            edge_tile: 1,
            out_tile: 1,
            reuse_mode: ReuseMode::BoundedScratch,
        },
        OrderedConfig {
            edge_tile: 2,
            out_tile: 1,
            reuse_mode: ReuseMode::BoundedScratch,
        },
    ]
}

fn all_reassoc_configs() -> Vec<ReassocConfig> {
    vec![
        ReassocConfig {
            strategy: ReassocStrategy::ScalarGroupOnly,
            edge_tile: 1,
            out_tile: 4,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::ScalarGroupOnly,
            edge_tile: 2,
            out_tile: 4,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::BoundedScratchTile,
            edge_tile: 1,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::BoundedScratchTile,
            edge_tile: 2,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 1,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 1,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 1,
            out_tile: 2,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 2,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 1,
            out_tile: 4,
            allow_no_reuse: false,
        },
        ReassocConfig {
            strategy: ReassocStrategy::RegisterReuse,
            edge_tile: 2,
            out_tile: 4,
            allow_no_reuse: false,
        },
    ]
}

#[test]
fn mp0b3_so3_counts_are_86_76_22() {
    let mp = generate_mp0b3_so3_paths();
    assert_eq!(mp.narrow_segs.len() + mp.wide_segs.len(), 86);
    assert_eq!(mp.block_out_dims.iter().sum::<usize>(), 40);

    // Verify ReassocPlan independently derives `(86, 76, 22)` without hardcoding.
    let g = Graph::from_receiver_degrees(&[0, 1, 7], 1);
    let prob = mp0b3_problem::<f32>("mp0b3", g, 32, 1, false);
    let map_ids = prob.map_ids();
    let mut out = vec![vec![0.0f32; prob.outputs[0].data.len()]];
    prob.with_call(&mut out, |spec, in_l, out_l, _, _, _| {
        let plan =
            ReassocPlan::<f32>::compile(spec, in_l, out_l, &map_ids, ReassocConfig::default())
                .expect("compiles");
        assert!(plan.uses_fast_path());
        assert_eq!(plan.counts.raw_paths, 86);
        assert_eq!(plan.counts.triples, 76);
        assert_eq!(plan.counts.pairs, 22);
        assert_eq!(plan.counts.active_outputs, 40);
    });
}

#[test]
fn focused_matrix_mp0b3_f32_and_f64() {
    // Focused tests: C in {3, 32, 128, 129}, receiver degrees in {0, 1, 7, 46, 257}
    // (257 > BLOCK_ROWS = 256 tests fixed block boundaries!), 1 and 4 workers,
    // overwrite & add, all tile configs.
    assert_eq!(BLOCK_ROWS, 256);
    let pool = test_pool(4);
    let degrees = [0usize, 1, 7, 46, 257];
    let graph = Graph::from_receiver_degrees(&degrees, 77);
    let ord_cfgs = all_ordered_configs();
    let rea_cfgs = all_reassoc_configs();

    for &c in &[3usize, 32, 128, 129] {
        // Run the full 18-config candidate matrix on C=3 and C=129 (covers scalar tail,
        // full chunks, remainder vectors, and degree 257 > BLOCK_ROWS), and the primary
        // configs across C=32 and C=128 so debug `cargo test` stays brisk while covering
        // every (C, degree, dtype, worker, mode) point.
        let (o_slice, r_slice): (&[OrderedConfig], &[ReassocConfig]) = if c == 3 || c == 129 {
            (&ord_cfgs, &rea_cfgs)
        } else {
            (&ord_cfgs[4..], &rea_cfgs[2..])
        };
        let p32 = mp0b3_problem::<f32>(
            &format!("mp0b3-C{c}"),
            graph.clone(),
            c,
            10 + c as u64,
            false,
        );
        check_problem_all_treatments(&p32, &pool, &[1, 4], o_slice, r_slice, c <= 32);

        let p64 = mp0b3_problem::<f64>(
            &format!("mp0b3-C{c}"),
            graph.clone(),
            c,
            20 + c as u64,
            false,
        );
        check_problem_all_treatments(&p64, &pool, &[1, 4], o_slice, r_slice, c <= 32);
    }

    // Also test strided output (`lane_stride = 2`) for both dtypes.
    let p32_strided = mp0b3_problem::<f32>("mp0b3-strided-out", graph.clone(), 35, 31, true);
    check_problem_all_treatments(&p32_strided, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, true);
    let p64_strided = mp0b3_problem::<f64>("mp0b3-strided-out", graph, 35, 32, true);
    check_problem_all_treatments(&p64_strided, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, true);
}

#[test]
fn minimal_collision_fixture_exact_and_gated() {
    let pool = test_pool(4);
    let graph = Graph::from_receiver_degrees(&[0, 1, 7, 46, 257], 123);
    let ord_cfgs = all_ordered_configs();
    let rea_cfgs = all_reassoc_configs();

    for &c in &[3usize, 32, 129] {
        for &use_gather64 in &[false, true] {
            for &strided_out in &[false, true] {
                let p32 = minimal_collision_problem::<f32>(
                    graph.clone(),
                    c,
                    50 + c as u64,
                    use_gather64,
                    strided_out,
                );
                // Verify Ordered actually finds shared prefixes in the collision fixture!
                let map_ids = p32.map_ids();
                let mut tmp = vec![vec![0.0f32; p32.outputs[0].data.len()]];
                p32.with_call(&mut tmp, |spec, in_l, out_l, _, _, _| {
                    let ord = OrderedPlan::<f32>::compile(
                        spec,
                        in_l,
                        out_l,
                        &map_ids,
                        OrderedConfig::default(),
                    )
                    .expect("ord");
                    assert!(
                        ord.num_shared_prefixes > 0 && ord.num_prefix_reuses > 0,
                        "collision fixture must exercise ordered prefix sharing"
                    );
                });
                check_problem_all_treatments(&p32, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, true);

                let p64 = minimal_collision_problem::<f64>(
                    graph.clone(),
                    c,
                    60 + c as u64,
                    use_gather64,
                    strided_out,
                );
                check_problem_all_treatments(&p64, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, true);
            }
        }
    }
}

#[test]
fn non_mace_no_reuse_and_fallback_fixtures() {
    let pool = test_pool(4);
    let graph = Graph::from_receiver_degrees(&[0, 1, 7, 46, 257], 456);
    let ord_cfgs = all_ordered_configs();
    let rea_cfgs = all_reassoc_configs();

    // Non-MACE sparse polynomial: both Ordered and Reassociated find reuse.
    for &c in &[3usize, 32, 129] {
        let p32 = non_mace_poly_problem::<f32>(graph.clone(), c, 70 + c as u64);
        check_problem_all_treatments(&p32, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, c <= 32);
        let p64 = non_mace_poly_problem::<f64>(graph.clone(), c, 80 + c as u64);
        check_problem_all_treatments(&p64, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, c <= 32);
    }

    // No-reuse polynomial: Reassoc with `allow_no_reuse=false` falls back to Control,
    // and with `allow_no_reuse=true` still passes accuracy gate.
    let p_no32 = no_reuse_problem::<f32>(graph.clone(), 35, 90);
    let map_ids = p_no32.map_ids();
    let mut tmp = vec![vec![0.0f32; p_no32.outputs[0].data.len()]];
    p_no32.with_call(&mut tmp, |spec, in_l, out_l, _, _, _| {
        let rea_auto = ReassocPlan::<f32>::compile(
            spec,
            in_l,
            out_l,
            &map_ids,
            ReassocConfig {
                allow_no_reuse: false,
                ..ReassocConfig::default()
            },
        )
        .expect("compiles");
        assert!(
            !rea_auto.uses_fast_path(),
            "no-reuse descriptor should fall back to Control by default"
        );
    });
    let mut rea_both = rea_cfgs.clone();
    rea_both.push(ReassocConfig {
        allow_no_reuse: true,
        ..ReassocConfig::default()
    });
    check_problem_all_treatments(&p_no32, &pool, &[1, 4], &ord_cfgs, &rea_both, true);

    // Cubic (3 vector operands): unsuitable for bilinear reassociation -> MUST fall back!
    let p_cubic = cubic_unsuitable_reassoc_problem::<f64>(graph, 35, 95);
    let map_ids_c = p_cubic.map_ids();
    let mut tmp_c = vec![vec![0.0f64; p_cubic.outputs[0].data.len()]];
    p_cubic.with_call(&mut tmp_c, |spec, in_l, out_l, _, _, _| {
        let rea = ReassocPlan::<f64>::compile(
            spec,
            in_l,
            out_l,
            &map_ids_c,
            ReassocConfig {
                allow_no_reuse: true,
                ..ReassocConfig::default()
            },
        )
        .expect("compiles");
        assert!(
            !rea.uses_fast_path(),
            "3-vector-input cubic must fall back to original descriptor"
        );
    });
    check_problem_all_treatments(&p_cubic, &pool, &[1, 4], &ord_cfgs, &rea_cfgs, true);
}

#[test]
fn nonfinite_inputs_preserve_exact_ordered_and_never_multiply_missing_by_zero() {
    let pool = test_pool(1);
    // Receiver 0 has degree 0 (empty run); receiver 1 has edges with NaN/Inf in
    // UNUSED segments, verifying Reassociated never turns missing terms into `0 * NaN`!
    let graph = Graph::from_receiver_degrees(&[0, 3, 2], 789);
    let mut prob = minimal_collision_problem::<f64>(graph, 19, 321, false, false);

    // Inject NaN, +Inf, -Inf, and -0.0 into various active slots for Ordered bitwise test.
    prob.inputs[0].data[0] = f64::NAN;
    prob.inputs[0].data[1] = f64::INFINITY;
    prob.inputs[0].data[2] = f64::NEG_INFINITY;
    prob.inputs[0].data[3] = -0.0;
    prob.inputs[2].data[0] = -0.0;
    prob.inputs[3].data[5] = f64::INFINITY;

    let map_ids = prob.map_ids();
    let e = prob.graph.num_edges();
    let mut out_ctrl = vec![vec![0.0f64; prob.outputs[0].data.len()]];
    prob.with_call(&mut out_ctrl, |spec, in_l, out_l, in_v, out_v, topos| {
        let mut cache = ControlCache::<f64>::new();
        let ctrl = get_or_compile_control(&mut cache, spec, in_l, out_l, &map_ids).unwrap();
        let mut scratch = vec![0.0f64; ctrl.scratch_len(1, e)];
        ctrl.execute_into(
            out_v,
            in_v,
            spec.indexes,
            topos,
            &mut scratch,
            Exec::serial(),
        )
        .unwrap();
    });

    for cfg in all_ordered_configs() {
        let mut out_ord = vec![vec![0.0f64; prob.outputs[0].data.len()]];
        prob.with_call(&mut out_ord, |spec, in_l, out_l, in_v, out_v, topos| {
            let plan = OrderedPlan::<f64>::compile(spec, in_l, out_l, &map_ids, cfg).unwrap();
            let mut scratch = vec![0.0f64; plan.scratch_len(1, e)];
            plan.execute_into(
                out_v,
                in_v,
                spec.indexes,
                topos,
                &mut scratch,
                exec_for(&pool, 1),
            )
            .unwrap();
        });
        // NaN bit equality (or both NaN) and exact bits for finite/Inf/-0.0.
        assert_eq!(out_ord[0].len(), out_ctrl[0].len());
        for (i, (&a, &b)) in out_ord[0].iter().zip(out_ctrl[0].iter()).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "nonfinite ordered mismatch at {i} ({cfg:?}): {a:?} vs {b:?}"
            );
        }
    }

    // Now test Reassociated with NaN in an UNUSED Y segment: must NOT pollute
    // finite outputs (proving missing terms are never multiplied by 0).
    let g2 = Graph::from_receiver_degrees(&[0, 5, 2], 888);
    let mut mp = mp0b3_problem::<f32>("mp0b3-missing-nan", g2, 19, 111, false);
    // In MP-0b3, output segment 0 (`0x0->0`) uses ONLY `y_seg = 0`.
    // Set `y_seg = 1..16` on all edges to NaN! Output segment 0 MUST remain finite!
    for edge in 0..mp.graph.num_edges() {
        for j in 1..16 {
            mp.inputs[2].data[edge * 16 + j] = f32::NAN;
        }
    }
    let map_ids_mp = mp.map_ids();
    for cfg in all_reassoc_configs() {
        let mut out_rea = vec![vec![0.0f32; mp.outputs[0].data.len()]];
        mp.with_call(&mut out_rea, |spec, in_l, out_l, in_v, out_v, topos| {
            let plan = ReassocPlan::<f32>::compile(spec, in_l, out_l, &map_ids_mp, cfg).unwrap();
            let mut scratch = vec![0.0f32; plan.scratch_len(1, mp.graph.num_edges())];
            plan.execute_into(
                out_v,
                in_v,
                spec.indexes,
                topos,
                &mut scratch,
                Exec::serial(),
            )
            .unwrap();
        });
        // Check receiver 0 (empty -> all 0.0, finite) and receiver 1..3 output segment 0 (finite!).
        let c = mp.channels;
        for r in 0..mp.graph.num_nodes {
            for lane in 0..c {
                let val = out_rea[0][r * 40 * c + lane];
                assert!(
                    val.is_finite(),
                    "missing term polluted output segment 0 with NaN at r={r} lane={lane} ({cfg:?})"
                );
            }
        }
    }
}

#[test]
fn plan_key_cache_reuse_live_gather_and_invalidation() {
    // 1) Same structural layout, CHANGED features/weights AND CHANGED graph:
    //    MUST HIT cache (no recompile) and read NEW gather indices & NEW data!
    let g1 = Graph::from_receiver_degrees(&[0, 3, 5, 2], 10);
    let g2 = Graph::from_receiver_degrees(&[4, 1, 0, 7, 2], 99);
    let p1 = mp0b3_problem::<f32>("g1", g1, 32, 1, false);
    let p2 = mp0b3_problem::<f32>("g2", g2, 32, 2, false);

    let mut ctrl_cache = ControlCache::<f32>::new();
    let mut ord_cache = OrderedCache::<f32>::new(OrderedConfig::default());
    let mut rea_cache = ReassocCache::<f32>::new(ReassocConfig::default());

    let run_cached = |prob: &Problem<f32>,
                      cc: &mut ControlCache<f32>,
                      oc: &mut OrderedCache<f32>,
                      rc: &mut ReassocCache<f32>| {
        let map_ids = prob.map_ids();
        let e = prob.graph.num_edges();
        let mut o_ctrl = [vec![0.0f32; prob.outputs[0].data.len()]];
        let mut o_ord = [vec![0.0f32; prob.outputs[0].data.len()]];
        let mut o_rea = [vec![0.0f32; prob.outputs[0].data.len()]];
        let (ref64, abs_sum) =
            prob.with_call(&mut o_ctrl, |spec, in_l, out_l, in_v, out_v, topos| {
                let ctrl = get_or_compile_control(cc, spec, in_l, out_l, &map_ids).unwrap();
                let ord = oc.get_or_compile(spec, in_l, out_l, &map_ids).unwrap();
                let rea = rc.get_or_compile(spec, in_l, out_l, &map_ids).unwrap();
                let mut sc = vec![0.0f32; ctrl.scratch_len(1, e)];
                let mut so = vec![0.0f32; ord.scratch_len(1, e)];
                let mut sr = vec![0.0f32; rea.scratch_len(1, e)];
                ctrl.execute_into(out_v, in_v, spec.indexes, topos, &mut sc, Exec::serial())
                    .unwrap();
                let mut ov_ord = [RawStridedMut::new(
                    &mut o_ord[0],
                    &prob.outputs[0].dims,
                    &prob.outputs[0].strides,
                    0,
                )
                .unwrap()];
                let mut ov_rea = [RawStridedMut::new(
                    &mut o_rea[0],
                    &prob.outputs[0].dims,
                    &prob.outputs[0].strides,
                    0,
                )
                .unwrap()];
                ord.execute_into(
                    &mut ov_ord,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut so,
                    Exec::serial(),
                )
                .unwrap();
                rea.execute_into(
                    &mut ov_rea,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut sr,
                    Exec::serial(),
                )
                .unwrap();
                eval_f64_reference(spec, in_v, prob.outputs[0].dims, topos, None)
            });
        assert_bitwise_eq("cached-ordered", &o_ord[0], &o_ctrl[0]);
        let rep = check_against_f64_ref(&o_rea[0], &ref64, abs_sum);
        assert!(rep.gate_passed, "cached-reassoc failed gate: {rep:?}");
    };

    run_cached(&p1, &mut ctrl_cache, &mut ord_cache, &mut rea_cache);
    assert_eq!((ctrl_cache.stats().hits, ctrl_cache.stats().misses), (0, 1));
    assert_eq!((ord_cache.stats().hits, ord_cache.stats().misses), (0, 1));
    assert_eq!((rea_cache.stats().hits, rea_cache.stats().misses), (0, 1));

    // Different graph, different node count, different edge count, different features/weights:
    // MUST HIT cache!
    run_cached(&p2, &mut ctrl_cache, &mut ord_cache, &mut rea_cache);
    assert_eq!((ctrl_cache.stats().hits, ctrl_cache.stats().misses), (1, 1));
    assert_eq!((ord_cache.stats().hits, ord_cache.stats().misses), (1, 1));
    assert_eq!((rea_cache.stats().hits, rea_cache.stats().misses), (1, 1));

    // 2) Mutating a compiled coefficient MUST MISS the cache!
    let mut p3 = p2.clone();
    p3.ops[0].path_coeffs[0] += 1e-3;
    run_cached(&p3, &mut ctrl_cache, &mut ord_cache, &mut rea_cache);
    assert_eq!((ctrl_cache.stats().hits, ctrl_cache.stats().misses), (1, 2));
    assert_eq!((ord_cache.stats().hits, ord_cache.stats().misses), (1, 2));
    assert_eq!((rea_cache.stats().hits, rea_cache.stats().misses), (1, 2));

    // 3) Mutating channel width, stride class, map identity, or output segment
    //    produces distinct `PlanKey`s!
    let key_of = |p: &Problem<f32>| -> PlanKey {
        let map_ids = p.map_ids();
        let mut dummy = vec![vec![0.0f32; p.outputs[0].data.len()]];
        p.with_call(&mut dummy, |spec, in_l, out_l, _, _, _| {
            PlanKey::from_spec::<f32>(spec, in_l, out_l, &map_ids)
        })
    };
    let k_base = key_of(&p1);
    let k_same = key_of(&p2);
    assert_eq!(k_base, k_same, "different graph/data must share PlanKey");

    let mut p_map = p1.clone();
    p_map.inputs[1].map_id = Some(MapId(99));
    assert_ne!(
        k_base,
        key_of(&p_map),
        "different MapId must change PlanKey"
    );

    let p_c64 = mp0b3_problem::<f32>("c64", p1.graph.clone(), 64, 1, false);
    assert_ne!(
        k_base,
        key_of(&p_c64),
        "different channel width must change PlanKey"
    );

    let p_strided = mp0b3_problem::<f32>("strided", p1.graph.clone(), 32, 1, true);
    assert_ne!(
        k_base,
        key_of(&p_strided),
        "different stride class must change PlanKey"
    );

    let mut p_out_seg = p1.clone();
    p_out_seg.ops[0].path_segments[0][3] = 1;
    assert_ne!(
        k_base,
        key_of(&p_out_seg),
        "different output segment must change PlanKey"
    );

    // Signed zero coefficient bits: `+0.0` vs `-0.0` must produce distinct keys!
    let mut p_pos0 = p1.clone();
    p_pos0.ops[0].path_coeffs[0] = 0.0;
    let mut p_neg0 = p1;
    p_neg0.ops[0].path_coeffs[0] = -0.0;
    assert_ne!(
        key_of(&p_pos0),
        key_of(&p_neg0),
        "+0.0 and -0.0 coefficient bits must produce distinct PlanKeys"
    );
}

#[test]
fn receiver_layout_conversion_roundtrips() {
    let mp = generate_mp0b3_so3_paths();
    let n = 5usize;
    let c = 17usize;
    let total_slots: usize = mp.block_out_dims.iter().sum();
    let orig = payload::<f32>(n * total_slots * c, 42);
    let mut interleaved = vec![0.0f32; orig.len()];
    let mut back = vec![0.0f32; orig.len()];
    convert_major_to_interleaved(&orig, &mut interleaved, n, c, &mp.block_out_dims);
    convert_interleaved_to_major(&interleaved, &mut back, n, c, &mp.block_out_dims);
    assert_bitwise_eq("receiver-layout-roundtrip", &back, &orig);
}
