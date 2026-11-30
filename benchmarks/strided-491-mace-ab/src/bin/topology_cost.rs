//! strided-rs#544 baseline: what one new graph topology costs a plan, next to one
//! `execute_into`.
//!
//! `cargo run --release --bin topology_cost -- --dtype f64 --atoms 1024`
//!
//! Prints one JSON record. The per-topology work is `RunIndex::from_dest` (one per
//! scattered side) plus `SegPolyPlan::compile` for the plan; `execute_into` is the
//! same plan's call. Every figure is a median over `--samples` fresh builds /
//! timed rounds, with the exact allocation bytes and calls of that phase.

use std::hint::black_box;
use std::time::Duration;

use mace_ab::cg::{self, Scalar};
use mace_ab::measure;
use mace_ab::topo;

fn repeats(atoms: usize) -> [usize; 3] {
    match atoms {
        128 => [2, 2, 4],
        1024 => [4, 4, 8],
        other => panic!("no supercell for {other} atoms"),
    }
}

/// A second supercell of the same atom count, so the graph differs in edge order.
fn swapped(atoms: usize) -> [usize; 3] {
    match atoms {
        128 => [2, 4, 2],
        1024 => [4, 8, 4],
        other => panic!("no supercell for {other} atoms"),
    }
}

fn main() {
    let mut dtype = "f64".to_owned();
    let mut atoms = 128usize;
    let mut samples = 15usize;
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        let value = argv.next().expect("a value");
        match flag.as_str() {
            "--dtype" => dtype = value,
            "--atoms" => atoms = value.parse().expect("atoms"),
            "--samples" => samples = value.parse().expect("samples"),
            other => panic!("unknown argument {other}"),
        }
    }
    match dtype.as_str() {
        "f64" => run::<f64>(&dtype, atoms, samples),
        "f32" => run::<f32>(&dtype, atoms, samples),
        other => panic!("unknown dtype {other}"),
    }
}

fn median(values: &mut [f64]) -> f64 {
    measure::median(values)
}

fn run<T: Scalar>(dtype: &str, atoms: usize, samples: usize) {
    let topology = topo::diamond_si(repeats(atoms), 6.0).expect("topology");
    // Warm-up build, then `samples` timed builds; each build records its phases.
    let _ = cg::build::<T>(&topology).expect("warm");
    let _ = cg::take_phases();
    let mut rows: Vec<Vec<cg::Phase>> = Vec::new();
    for _ in 0..samples {
        let _cg = cg::build::<T>(&topology).expect("build");
        rows.push(cg::take_phases());
    }
    let names: Vec<&'static str> = rows[0].iter().map(|phase| phase.name).collect();
    let mut json = format!(
        "{{\"issue\":544,\"dtype\":\"{dtype}\",\"atoms\":{atoms},\"edges\":{},\"samples\":{samples},\"phases\":{{",
        topology.num_edges()
    );
    for (index, name) in names.iter().enumerate() {
        let mut ns: Vec<f64> = rows.iter().map(|row| row[index].ns).collect();
        let bytes = rows[0][index].bytes;
        let calls = rows[0][index].calls;
        assert!(rows.iter().all(|row| row[index].bytes == bytes));
        if index > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "\"{name}\":{{\"median_ns\":{:.0},\"alloc_bytes\":{bytes},\"alloc_calls\":{calls}}}",
            median(&mut ns)
        ));
    }
    json.push('}');

    // Post-change: swapping the graph under the existing plans. Two graphs of the
    // same atom count but different edge order and count; capacities are warmed
    // by the first pass, so the timed rebuilds are the steady state.
    let other = topo::diamond_si(swapped(atoms), 6.0).expect("topology");
    let max_edges = topology.num_edges().max(other.num_edges());
    let mut swap_cg = cg::build_with_capacity::<T>(&topology, max_edges).expect("plans");
    let _ = cg::take_phases();
    for graph in [&other, &topology, &other, &topology] {
        swap_cg.retopologize(graph).expect("warm");
    }
    // Reserved up front: a push inside the counted window would be charged to the rebuild.
    let mut rebuild_ns: Vec<f64> = Vec::with_capacity(samples);
    let (mut rebuild_bytes, mut rebuild_calls) = (0u64, 0u64);
    for round in 0..samples {
        let graph = if round % 2 == 0 { &other } else { &topology };
        measure::reset_alloc();
        let start = std::time::Instant::now();
        swap_cg.retopologize(black_box(graph)).expect("retopologize");
        rebuild_ns.push(start.elapsed().as_secs_f64() * 1e9);
        let alloc = measure::alloc_snapshot();
        rebuild_bytes += alloc.bytes;
        rebuild_calls += alloc.calls;
    }
    json.push_str(&format!(
        ",\"retopologize\":{{\"median_ns\":{:.0},\"alloc_bytes\":{rebuild_bytes},\"alloc_calls\":{rebuild_calls},\"edges_other\":{}}}",
        median(&mut rebuild_ns),
        other.num_edges()
    ));

    // One execute_into of the forward and of the one-pass VJP, serial.
    let cg = cg::build::<T>(&topology).expect("plans");
    let _ = cg::take_phases();
    let buffers = mace_ab::buffers(&cg, 11);
    let target = Duration::from_millis(50);
    let mut out = vec![T::from_f64(0.0); cg.num_nodes * cg.out_m_total() * cg.feature_dim()];
    let mut run_fwd = || {
        let exec = mace_ab::exec_for(1, None);
        cg.strided_forward(&buffers, black_box(&mut out), exec)
            .expect("fwd");
    };
    let fwd = measure::measure(target, samples, &mut run_fwd);
    let mut grad_x = vec![T::from_f64(0.0); cg.num_nodes * (128 + 3 * cg.feature_dim())];
    let mut grad_w = vec![T::from_f64(0.0); cg.num_edges * 10 * cg.feature_dim()];
    let mut grad_y = vec![T::from_f64(0.0); cg.num_edges * 16];
    let mut run_vjp = || {
        let exec = mace_ab::exec_for(1, None);
        cg.strided_vjp_fused(
            &buffers,
            black_box(&mut grad_x),
            black_box(&mut grad_w),
            black_box(&mut grad_y),
            exec,
        )
        .expect("vjp");
    };
    let vjp = measure::measure(target, samples, &mut run_vjp);
    json.push_str(&format!(
        ",\"execute_into_fwd\":{{\"median_ns\":{:.0},\"alloc_bytes_per_call\":{:.3}}},\
         \"execute_into_vjp_fused\":{{\"median_ns\":{:.0},\"alloc_bytes_per_call\":{:.3}}}}}",
        fwd.median_ns,
        fwd.bytes_per_call(),
        vjp.median_ns,
        vjp.bytes_per_call()
    ));
    println!("{json}");
}
