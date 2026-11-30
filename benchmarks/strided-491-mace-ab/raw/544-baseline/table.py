#!/usr/bin/env python3
"""strided-rs#544 baseline table (pre-change, origin/main d5864af) from the recorded JSON."""
import glob, json, os
here = os.path.dirname(__file__) or "."
print("| dtype | atoms | edges | from_dest (src+recv) us / B | compile fwd us / B / allocs | compile one-pass VJP us / B / allocs | execute_into fwd ms | execute_into one-pass VJP ms |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(here, "topology-cost-*.jsonl"))):
    d = json.loads(open(f).read().splitlines()[-1])
    p = d["phases"]
    fd = p["from_dest_source"]["median_ns"] + p["from_dest_receiver"]["median_ns"]
    fb = p["from_dest_source"]["alloc_bytes"] + p["from_dest_receiver"]["alloc_bytes"]
    print(f"| {d['dtype']} | {d['atoms']} | {d['edges']} | {fd/1e3:.1f} / {fb} | "
          f"{p['compile_fwd']['median_ns']/1e3:.1f} / {p['compile_fwd']['alloc_bytes']} / {p['compile_fwd']['alloc_calls']} | "
          f"{p['compile_vjp_fused']['median_ns']/1e3:.1f} / {p['compile_vjp_fused']['alloc_bytes']} / {p['compile_vjp_fused']['alloc_calls']} | "
          f"{d['execute_into_fwd']['median_ns']/1e6:.2f} | {d['execute_into_vjp_fused']['median_ns']/1e6:.2f} |")
