//! Exercise the documented `cargo run` example through the same reusable
//! fixture another implementation can check against.

#[allow(dead_code)]
#[path = "../examples/sparse_message_vjp/fixture.rs"]
mod fixture;

#[test]
fn sparse_message_and_explicit_fused_vjp_match_the_fixture() {
    let report = fixture::verify().expect("the sparse message example verifies");
    assert!(
        report.sender_edges.iter().any(|edges| edges.len() > 1),
        "the example graph must have a repeated sender"
    );
}
