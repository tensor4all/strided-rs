#!/usr/bin/env bash
# strided-rs#544 per-call overhead A/B: the pre-change harness (origin/main, plans
# compiled per topology, schedule precomputed) against this branch (one plan,
# schedule derived per call), same cells, alternating, pinned off CPU 0.
# usage: run.sh <pre-tree> <post-tree> <out-dir>
set -euo pipefail
PRE=$1; POST=$2; OUT=$3
mkdir -p "$OUT"
cells=()
for atoms in 128 1024; do
  for dt in f64 f32; do
    for cell in cg-fwd cg-vjp; do cells+=("$cell $dt 1 $atoms"); done
  done
done
for atoms in 128 1024; do
  for cell in cg-fwd cg-vjp; do cells+=("$cell f64 4 $atoms"); done
done
for rep in 1 2; do
  for spec in "${cells[@]}"; do
    set -- $spec
    cell=$1; dt=$2; th=$3; atoms=$4
    if [ "$th" = 1 ]; then cpus=4; else cpus=4,5,6,7; fi
    for side in pre post; do
      tree=$PRE; [ $side = post ] && tree=$POST
      taskset -c $cpus "$tree/benchmarks/strided-491-mace-ab/target/release/mace-ab" \
        --cell $cell --dtype $dt --threads $th --atoms $atoms \
        >> "$OUT/$side-$cell-$dt-${th}T-$atoms.jsonl"
    done
  done
done
