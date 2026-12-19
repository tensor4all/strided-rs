use super::*;

std::thread_local! {
    /// Candidate widths `tree_width` priced with `Exec::pays` on this thread.
    pub(super) static TREE_PAYS_CALLS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// `tree_width` on `exec`, with the number of `Exec::pays` calls it made.
fn tree_width_counted(exec: &Exec<'_>, class: KernelClass, elements: usize) -> (usize, usize) {
    TREE_PAYS_CALLS.with(|c| c.set(0));
    let width = tree_width(exec, class, elements).get();
    (width, TREE_PAYS_CALLS.with(|c| c.get()))
}

/// Four reduced elements cannot pay one section at the cheapest width, so a
/// reserved team of eight answers 1 without pricing widths 2..=8 one by one
/// (strided-rs#589: seven `pays` calls before the gate); a large reduction
/// still reaches the exhaustive scan.
#[test]
fn tree_width_skips_the_scan_when_no_width_can_pay() {
    assert_eq!(
        tree_width_counted(&Exec::serial(), KernelClass::Reduce, 4),
        (1, 0)
    );

    let team = threadteam::Pool::builder()
        .threads(8)
        .dispatch_costs(crate::threading::test_dispatch_costs())
        .acquire_timeout(core::time::Duration::from_secs(10))
        .build()
        .unwrap()
        .into_team(8)
        .expect("an idle unit-test pool");
    let exec = team.exec(8);
    // Without `parallel` threadteam builds a serial team, so the token is serial
    // exactly when the feature is off; the positive control below needs it on.
    assert_eq!(exec.is_serial(), !cfg!(feature = "parallel"));
    let (width, calls) = tree_width_counted(&exec, KernelClass::Reduce, 4);
    assert_eq!(width, 1);
    assert_eq!(calls, 0, "{calls} pays calls for four elements");

    if !cfg!(feature = "parallel") {
        return;
    }
    assert_eq!(exec.budget().get(), 8);
    let (width, calls) = tree_width_counted(&exec, KernelClass::Reduce, 1 << 24);
    assert_eq!(calls, 7, "a payable reduction prices every width");
    assert!(width > 1, "a payable reduction fans out");
}
