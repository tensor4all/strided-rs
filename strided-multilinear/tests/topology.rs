//! strided-rs#544: one compiled plan, many topologies.
//!
//! `tests/fixtures/topology_544.txt` was written by the **pre-change** plan, which
//! had to be compiled again for every graph: one FNV-1a hash per output of every
//! fixed-seed graph, for f32 and f64, `execute_into` and `execute_acc`, with the
//! generator asserting that 2 and 4 workers already matched serial. Here a single
//! plan per element type is compiled once and called with every graph's views,
//! gather lists and `RunIndex`es, and every output must hash to the same bits.

#[allow(dead_code)] // each test binary uses a different part of the harness
#[path = "support/mod.rs"]
mod support;

#[path = "support/topology.rs"]
mod topology;

#[path = "support/topology_run.rs"]
mod run;

use std::collections::BTreeMap;

use run::{call, compile, data, hashes, Float};
use strided_basic::{Exec, RunIndex};
use topology::graphs;

fn pool(threads: usize) -> strided_basic::Pool {
    use threadteam::{DispatchCosts, DispatchKind, HostClass, WidthCosts};
    let cheap = WidthCosts::flat(core::time::Duration::from_nanos(100));
    strided_basic::Pool::builder()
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

/// `(dtype, graph, form, output)` to the pre-change hash.
fn golden() -> BTreeMap<String, u64> {
    let text = include_str!("fixtures/topology_544.txt");
    text.lines()
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(fields.len(), 5, "{line}");
            let key = format!("{} {} {} {}", fields[0], fields[1], fields[2], fields[3]);
            (key, u64::from_str_radix(fields[4], 16).expect("a hex hash"))
        })
        .collect()
}

fn check<T: Float>(pool: &strided_basic::Pool) {
    let golden = golden();
    // One plan, compiled against a shape class: the extent argument is a
    // placeholder, and a deliberately wrong one at that.
    let plan = compile::<T>(0).expect("the shape class compiles");
    assert_eq!(plan.num_topology_slots(), 2);
    let mut seen = 0usize;
    for (name, graph) in graphs() {
        let runs_r = RunIndex::from_dest(&graph.receivers, graph.nodes).unwrap();
        let runs_s = RunIndex::from_dest(&graph.senders, graph.nodes).unwrap();
        for acc in [false, true] {
            for budget in [1usize, 2, 4] {
                let mut buffers = data::<T>(&graph, acc);
                let exec = if budget == 1 {
                    Exec::serial()
                } else {
                    Exec::new(pool, budget).expect("a token")
                };
                let mut scratch =
                    vec![T::from_f64(0.0); plan.scratch_len(budget, graph.senders.len())];
                call(
                    &plan,
                    &graph,
                    &mut buffers,
                    &runs_r,
                    &runs_s,
                    acc,
                    &mut scratch,
                    exec,
                )
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                for (index, hash) in hashes(&buffers).into_iter().enumerate() {
                    let key = format!(
                        "{} {} {} out{}",
                        T::NAME,
                        name,
                        if acc { "acc" } else { "into" },
                        index
                    );
                    assert_eq!(
                        hash, golden[&key],
                        "{key}: one plan, budget {budget}, differs from the pre-change plan"
                    );
                    seen += 1;
                }
            }
        }
    }
    assert_eq!(
        seen,
        golden.len() / 2 * 3,
        "every golden line was compared at 3 budgets"
    );
}

#[test]
fn one_plan_many_topologies_matches_the_pre_change_plan_f64() {
    check::<f64>(&pool(4));
}

#[test]
fn one_plan_many_topologies_matches_the_pre_change_plan_f32() {
    check::<f32>(&pool(4));
}

#[test]
fn a_topology_may_be_rebuilt_in_place_between_calls() {
    // The same plan and one pair of reused run indexes: rebuilding from each graph
    // gives the golden bits, including the order the graphs come in.
    let golden = golden();
    let plan = compile::<f64>(0).expect("compiles");
    let mut runs_r = RunIndex::from_ptr(vec![0]).unwrap();
    let mut runs_s = RunIndex::from_ptr(vec![0]).unwrap();
    let all = graphs();
    for (name, graph) in all.iter().rev().chain(all.iter()) {
        runs_r
            .rebuild_from_dest(&graph.receivers, graph.nodes)
            .unwrap();
        runs_s
            .rebuild_from_dest(&graph.senders, graph.nodes)
            .unwrap();
        let mut buffers = data::<f64>(graph, false);
        let mut scratch = vec![0.0f64; plan.scratch_len(1, graph.senders.len())];
        call(
            &plan,
            graph,
            &mut buffers,
            &runs_r,
            &runs_s,
            false,
            &mut scratch,
            Exec::serial(),
        )
        .unwrap();
        for (index, hash) in hashes(&buffers).into_iter().enumerate() {
            assert_eq!(
                hash,
                golden[&format!("f64 {name} into out{index}")],
                "{name} out{index}"
            );
        }
    }
}

#[test]
fn a_hub_run_longer_than_a_block_is_one_task_with_the_same_bits() {
    // The hub graph has a run of 300 receivers (two 256-row blocks) and a batch of
    // 700 rows (three shared blocks); at 4 workers the run is no longer split
    // across children, and the golden bits from the pre-change split still hold.
    let plan = compile::<f64>(0).unwrap();
    let (_, hub) = graphs()
        .into_iter()
        .find(|(name, _)| *name == "hub")
        .unwrap();
    let runs_r = RunIndex::from_dest(&hub.receivers, hub.nodes).unwrap();
    assert!(runs_r
        .ptr()
        .windows(2)
        .any(|w| w[1] - w[0] > strided_multilinear::BLOCK_ROWS));
    let runs_s = RunIndex::from_dest(&hub.senders, hub.nodes).unwrap();
    let pool = pool(4);
    let golden = golden();
    for budget in [1usize, 4] {
        let exec = if budget == 1 {
            Exec::serial()
        } else {
            Exec::new(&pool, budget).unwrap()
        };
        let mut buffers = data::<f64>(&hub, true);
        let mut scratch = vec![0.0f64; plan.scratch_len(budget, 700)];
        call(
            &plan,
            &hub,
            &mut buffers,
            &runs_r,
            &runs_s,
            true,
            &mut scratch,
            exec,
        )
        .unwrap();
        for (index, hash) in hashes(&buffers).into_iter().enumerate() {
            assert_eq!(
                hash,
                golden[&format!("f64 hub acc out{index}")],
                "budget {budget} out{index}"
            );
        }
    }
}
