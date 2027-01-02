//! Zero-allocation steady-state replay verification for Control, Ordered, and
//! Reassociated treatments (tensor4all/strided-rs#667).
//!
//! Also verifies that per-worker scratch stays bounded (never materializing
//! `[edges, 40, C]` or `[edges, 22, C]`).

#[allow(dead_code)]
#[path = "../benches/product_reuse/mod.rs"]
mod product_reuse;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use strided_basic::{Exec, Pool};

use product_reuse::control::{get_or_compile_control, ControlCache};
use product_reuse::fixtures::{mp0b3_problem, Graph};
use product_reuse::ordered::{OrderedConfig, OrderedPlan, ReuseMode};
use product_reuse::reassoc::{ReassocConfig, ReassocPlan, ReassocStrategy};

static COUNTING_ACTIVE: AtomicBool = AtomicBool::new(false);
static GLOBAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            GLOBAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            GLOBAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ACTIVE.load(Ordering::Relaxed) {
            GLOBAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Counts heap allocations across all threads in the process while `f` executes.
/// Callers must warm up the worker pool and replay path before invoking this.
fn count_allocs_all_threads(f: impl FnOnce()) -> usize {
    GLOBAL_ALLOCS.store(0, Ordering::SeqCst);
    COUNTING_ACTIVE.store(true, Ordering::SeqCst);
    f();
    COUNTING_ACTIVE.store(false, Ordering::SeqCst);
    GLOBAL_ALLOCS.load(Ordering::SeqCst)
}

fn check_allocs_for_workers(workers: usize, pool: Option<&Pool>) {
    let graph = Graph::uniform(64, 46, 7); // 2,944 edges
    let c = 128usize;
    let prob = mp0b3_problem::<f32>("alloc-check", graph, c, 1, false);
    let e = prob.graph.num_edges();
    let map_ids = prob.map_ids();

    // Forbidden edge-materialization sizes:
    let forbidden_e_22_c = e * 22 * c * core::mem::size_of::<f32>();
    let forbidden_e_40_c = e * 40 * c * core::mem::size_of::<f32>();

    // Reuse one root Exec token across warmup and counted steady-state replay so
    // dev-dependency `threadteam/ledger` root registration does not run inside
    // the counted replay window.
    let mut exec = if workers <= 1 {
        Exec::serial()
    } else {
        Exec::new(pool.expect("pool for multi-worker check"), workers).expect("pool token")
    };

    let mut out = vec![vec![0.0f32; prob.outputs[0].data.len()]];
    prob.with_call(&mut out, |spec, in_l, out_l, in_v, out_v, topos| {
        // 1) Control
        let mut cc = ControlCache::<f32>::new();
        let ctrl = get_or_compile_control(&mut cc, spec, in_l, out_l, &map_ids).unwrap();
        let mut s_ctrl = vec![0.0f32; ctrl.scratch_len(workers, e)];
        assert!(ctrl.scratch_bytes_per_worker(e) < forbidden_e_22_c / 100);
        for into in [true, false] {
            // Warm up with the exact worker configuration outside counting.
            if into {
                ctrl.execute_into(
                    out_v,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut s_ctrl,
                    exec.reborrow(),
                )
                .unwrap();
            } else {
                ctrl.execute_acc(
                    out_v,
                    in_v,
                    spec.indexes,
                    topos,
                    &mut s_ctrl,
                    exec.reborrow(),
                )
                .unwrap();
            }
            let allocs = count_allocs_all_threads(|| {
                if into {
                    ctrl.execute_into(
                        out_v,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ctrl,
                        exec.reborrow(),
                    )
                    .unwrap();
                } else {
                    ctrl.execute_acc(
                        out_v,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ctrl,
                        exec.reborrow(),
                    )
                    .unwrap();
                }
            });
            assert_eq!(
                allocs, 0,
                "control w={workers} into={into} allocated {allocs} times"
            );
        }

        // 2) Ordered (Immediate and BoundedScratch)
        for cfg in [
            OrderedConfig {
                edge_tile: 2,
                out_tile: 4,
                reuse_mode: ReuseMode::Immediate,
            },
            OrderedConfig {
                edge_tile: 2,
                out_tile: 1,
                reuse_mode: ReuseMode::BoundedScratch,
            },
        ] {
            let ord = OrderedPlan::<f32>::compile(spec, in_l, out_l, &map_ids, cfg).unwrap();
            let sw = ord.scratch_bytes_per_worker(e);
            assert!(
                sw < forbidden_e_22_c / 100 && sw < forbidden_e_40_c / 100,
                "ordered scratch {sw} B must stay bounded (<< [E,22,C]={forbidden_e_22_c} B)"
            );
            let mut s_ord = vec![0.0f32; ord.scratch_len(workers, e)];
            for into in [true, false] {
                if into {
                    ord.execute_into(
                        out_v,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ord,
                        exec.reborrow(),
                    )
                    .unwrap();
                } else {
                    ord.execute_acc(
                        out_v,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_ord,
                        exec.reborrow(),
                    )
                    .unwrap();
                }
                let allocs = count_allocs_all_threads(|| {
                    if into {
                        ord.execute_into(
                            out_v,
                            in_v,
                            spec.indexes,
                            topos,
                            &mut s_ord,
                            exec.reborrow(),
                        )
                        .unwrap();
                    } else {
                        ord.execute_acc(
                            out_v,
                            in_v,
                            spec.indexes,
                            topos,
                            &mut s_ord,
                            exec.reborrow(),
                        )
                        .unwrap();
                    }
                });
                assert_eq!(
                    allocs, 0,
                    "ordered ({cfg:?}) w={workers} into={into} allocated {allocs} times"
                );
            }
        }

        // 3) Reassociated (ScalarGroupOnly, BoundedScratchTile, RegisterReuse)
        for cfg in [
            ReassocConfig {
                strategy: ReassocStrategy::ScalarGroupOnly,
                edge_tile: 2,
                out_tile: 4,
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
                edge_tile: 2,
                out_tile: 4,
                allow_no_reuse: false,
            },
        ] {
            let rea = ReassocPlan::<f32>::compile(spec, in_l, out_l, &map_ids, cfg).unwrap();
            let sw = rea.scratch_bytes_per_worker(e);
            assert!(
                sw < forbidden_e_22_c / 100 && sw < forbidden_e_40_c / 100,
                "reassoc scratch {sw} B must stay bounded (<< [E,22,C]={forbidden_e_22_c} B)"
            );
            let mut s_rea = vec![0.0f32; rea.scratch_len(workers, e)];
            for into in [true, false] {
                if into {
                    rea.execute_into(
                        out_v,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_rea,
                        exec.reborrow(),
                    )
                    .unwrap();
                } else {
                    rea.execute_acc(
                        out_v,
                        in_v,
                        spec.indexes,
                        topos,
                        &mut s_rea,
                        exec.reborrow(),
                    )
                    .unwrap();
                }
                let allocs = count_allocs_all_threads(|| {
                    if into {
                        rea.execute_into(
                            out_v,
                            in_v,
                            spec.indexes,
                            topos,
                            &mut s_rea,
                            exec.reborrow(),
                        )
                        .unwrap();
                    } else {
                        rea.execute_acc(
                            out_v,
                            in_v,
                            spec.indexes,
                            topos,
                            &mut s_rea,
                            exec.reborrow(),
                        )
                        .unwrap();
                    }
                });
                assert_eq!(
                    allocs, 0,
                    "reassoc ({cfg:?}) w={workers} into={into} allocated {allocs} times"
                );
            }
        }
    });
}

#[test]
fn steady_state_replay_allocates_nothing_and_never_materializes_edge_temporaries() {
    // Run serial and 4-worker checks sequentially in a single test because the
    // process-wide CountingAllocator observes allocations across all threads.
    check_allocs_for_workers(1, None);
    let pool = Pool::builder().threads(4).build().expect("4-thread pool");
    check_allocs_for_workers(4, Some(&pool));
}
