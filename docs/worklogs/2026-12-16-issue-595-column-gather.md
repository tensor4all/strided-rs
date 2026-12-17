# Contiguous-column gather for issue #595

The three December 16, 2026 comparisons on a shared AMD EPYC 7702P
passed bitwise output checks. Each comparison exceeded its predeclared
CPU load limit. The performance decision remains **inconclusive**.
[Issue #595](https://github.com/tensor4all/strided-rs/issues/595)

## Implementation and correctness

A prepared `GatherPlan` selects whole-column copies for nonempty compact
column-major rank-two input and output, a full axis-0 slice, and one compact
axis-1 index per destination column. Execution validates the compiled layouts,
applies the raw view offsets, clamps each source index once, and copies the
column. The validated spans and disjoint destination ranges cover both
initialized and uninitialized output writers. Padded matrices continue through
generic replay, and rank-one scalar takes retain their existing path. The
existing Copy cost model still selects the execution width.

The route-selection test failed at the expected assertion before the
implementation. Regression checks cover repeated and clamped indices, nonzero
offsets, signed zero, NaN payloads, empty output, and layout errors. A
65,537-column case forces four actual execution slots and checks both writer
types against an independent reference.

## Preliminary measurements

The baseline was `7f57d009618ceff064a0a964c50328ea505dbad7` and the
measured implementation was `0427eab541aae3ad0cc0ad7de79f2c4f7b0ef353`.
The submitted Rust diff matches the measured implementation. Both arms used
the same synthetic input, Rust 1.100.0, locked dependencies, and release
settings. The benchmark times repeated execution of a prepared GatherPlan on
preallocated buffers. The four main cases cover 24-row packing and 16-row
restoration at batches 512 and 2,048. A small eligible case, a rank-one take,
and a padded rank-two matrix provide coverage beyond those four cases.

Each comparison used three alternating process pairs per case and slot budget,
21 samples per process, and 1,764 samples in total. All 14 case/budget output
pairs matched bit for bit. With four slots available, the production scheduler
selected width one for every timed case. Four-way execution was verified by
the separate regression test.

| L3 group | Serial speedup across the four main cases | Pre/post windows over 10% CPU load | Peak load | Decision |
| --- | ---: | ---: | ---: | --- |
| CPUs 20–23 | 16.81–22.54× | 8 / 168 | 58.3% | Inconclusive |
| CPUs 48–51 | 17.32–22.57× | 5 / 168 | 28.0% | Inconclusive |
| CPUs 16–19 | 17.22–22.71× | 6 / 168 | 37.5% | Inconclusive |

The ratios describe this synthetic gather workload only. A complete paired
run under the same load protocol is pending. The draft PR's
`issue-595-benchmark-evidence.zip` attachment contains the protocol,
fixture generator and bytes, commands, all timing samples, per-process
affinity and CPU ticks, and the acceptance results for all three comparisons.
