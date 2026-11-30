#!/usr/bin/env python3
"""strided-rs#544 per-call overhead table from the recorded cells (no re-run)."""
import glob, json, os, re, sys
rows = {}
for path in sorted(glob.glob(os.path.join(os.path.dirname(__file__) or ".", "*.jsonl"))):
    m = re.match(r"(pre|post)-(cg-fwd|cg-vjp)-(f32|f64)-(\d)T-(\d+)\.jsonl", os.path.basename(path))
    if not m:
        continue
    side, cell, dt, th, atoms = m.groups()
    for line in open(path):
        d = json.loads(line)
        t = d["timings"]
        if cell == "cg-fwd":
            strided, llmlip = t["strided"]["median_ns"], t["llmlip"]["median_ns"]
        else:
            strided, llmlip = t["strided_vjp_fused"]["median_ns"], t["llmlip"]["median_ns"]
        rows.setdefault((cell, dt, int(th), int(atoms)), {"pre": [], "post": []})[side].append((strided, llmlip))
print("| cell | dtype | T | atoms | pre strided (ms) | post strided (ms) | post/pre | pre/post llmlip anchor |")
print("|---|---|---|---|---|---|---|---|")
worst = 0.0
for key in sorted(rows, key=lambda k: (k[3], k[1], k[2], k[0])):
    cell, dt, th, atoms = key
    pre = rows[key]["pre"]; post = rows[key]["post"]
    pre_min = min(p[0] for p in pre); post_min = min(p[0] for p in post)
    ratio = post_min / pre_min
    anchor = min(p[1] for p in post) / min(p[1] for p in pre)
    worst = max(worst, ratio)
    reps = "/".join("%.2f" % (p[0] / 1e6) for p in pre), "/".join("%.2f" % (p[0] / 1e6) for p in post)
    print(f"| {cell} | {dt} | {th} | {atoms} | {reps[0]} | {reps[1]} | {ratio:.4f} | {anchor:.3f} |")
print(f"\nworst post/pre (min of reps): {worst:.4f}")

# The one cell that read +5 % in the table above, repeated 5x alternating.
rep_dir = os.path.join(os.path.dirname(__file__) or ".", "repeat")
if os.path.isdir(rep_dir):
    print("\nrepeat: cg-vjp f64 1T 1024 atoms, strided_vjp_fused (ms), 5 alternating runs")
    out = {}
    for side in ("pre", "post"):
        v = [json.loads(l)["timings"]["strided_vjp_fused"]["median_ns"] / 1e6
             for l in open(os.path.join(rep_dir, f"{side}-cg-vjp-f64-1T-1024.jsonl"))]
        out[side] = v
        print(f"  {side}: {' '.join('%.1f' % x for x in v)}  min {min(v):.1f}  median {sorted(v)[len(v)//2]:.1f}")
    print(f"  post/pre: min {min(out['post'])/min(out['pre']):.4f}, median "
          f"{sorted(out['post'])[2]/sorted(out['pre'])[2]:.4f}")
