#!/usr/bin/env python3
"""#522 parity table, generated from the recorded raw/ data only (no re-run).
usage: python3 raw/522-parity/522-parity-table.py   (from benchmarks/strided-491-mace-ab)
ratio = strided / llmlip, per platform; LOWER = strided faster.
vjp 'before'/'after' use strided's SPLIT total (x+w+y as three calls), which is what
raw/496-after recorded, so the column is like for like; 'fused' is the one-pass call (#499)."""
import json, glob, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
def cells(d):
    out = {}
    for f in glob.glob(f'{R}/{d}/cg-*.jsonl'):
        ls = open(f).read().splitlines(); assert len(ls) == 1, f'{f}: expected one record'
        r = json.loads(ls[0]); out[(r['cell'], r['dtype'], r['threads'], r['atoms'])] = r
    return out
def campaign(d):  # cells from a campaign.txt (no per-cell files); skip the anchor reads
    out = {}; lines = open(f'{R}/{d}/campaign.txt').read().splitlines()
    for i, l in enumerate(lines):
        if l.startswith('=== cg-') and i + 1 < len(lines) and lines[i+1].startswith('{'):
            r = json.loads(lines[i+1]); out[(r['cell'], r['dtype'], r['threads'], r['atoms'])] = r
    return out
def med(r, which, d_is_prefused=False):
    t = r['timings']; L = t['llmlip']['median_ns']
    if r['cell'] == 'cg-fwd': S = t['strided']['median_ns']
    elif which == 'fused': S = t['strided_vjp_fused']['median_ns']
    elif 'strided_split_total_ns' in t: S = t['strided_split_total_ns']
    elif d_is_prefused: S = t['strided_total_ns']  # 496-after: total == x+w+y, no fused call existed
    else: raise KeyError('no split total in record')
    return S, L
def row(plat, k, b, a):
    sb, lb = med(b, 'split', 'strided_vjp_fused' not in b['timings'] if b['cell']=='cg-vjp' else False); sa, la = med(a, 'split')
    fused = ''
    if k[0] == 'cg-vjp': sf, lf = med(a, 'fused'); fused = f'{sf/lf:.3f}'
    return (f'| {plat} | {k[0]} | {k[1]} | {k[3]} | {k[2]}T | {sb/lb:.3f} | {sa/la:.3f} | {fused} | '
            f'{(sa/la)/(sb/lb):.2f} | {sb/1e6:.1f} -> {sa/1e6:.1f} |')
ORDER = lambda k: (k[0] != 'cg-fwd', k[1] != 'f64', k[2], k[3])
hdr = ('| platform | cell | dtype | atoms | threads | before (ratio) | after (ratio, split) | after (ratio, fused) | after/before | strided ms before -> after |\n'
       '|---|---|---|---|---|---|---|---|---|---|')
print('## x86-64 (evo2, Ryzen AI MAX+ 395)  before = raw/496-after (#496 fix), after = raw/522-rebaseline (03e8760)')
print(hdr); xb, xa = cells('496-after'), cells('522-rebaseline')
for k in sorted(xa, key=ORDER): print(row('x86-64', k, xb[k], xa[k]))
print('\n## Apple M5 Max  before = raw/500-before4 (dcdf3f0), after = raw/500-after7 (#501 code, 6c86031)')
print(hdr); mb, ma = cells('500-before4'), cells('500-after7')
for k in sorted(ma, key=ORDER): print(row('Apple M5', k, mb[k], ma[k]))
print('\n## f32 4T vs 131baaa (x86-64; strided median ms, FUSED vjp call for cg-vjp rows (not the split total of the other tables); 131baaa = raw/522-x86/campaign.txt, 03e8760 = raw/522-rebaseline)')
print('| cell | dtype | atoms | 4T @131baaa | 4T @03e8760 | change | llmlip change |\n|---|---|---|---|---|---|---|')
o = campaign('522-x86')
for dt in ('f32', 'f64'):
    for c in ('cg-fwd', 'cg-vjp'):
        for n in (128, 1024):
            k = (c, dt, 4, n); s0, l0 = med(o[k], 'fused'); s1, l1 = med(xa[k], 'fused')
            print(f'| {c} | {dt} | {n} | {s0/1e6:.2f} | {s1/1e6:.2f} | {100*(s1/s0-1):+.1f} % | {100*(l1/l0-1):+.1f} % |')
print('\n## f64 -> f32 speedup per cell: median(f64 time) / median(f32 time). Width limit = f32 lanes / f64 lanes = 2 on both platforms.')
print('| platform | cell | atoms | threads | strided f64/f32 | llmlip f64/f32 | strided ahead f64 (1/ratio) | strided ahead f32 (1/ratio) |\n|---|---|---|---|---|---|---|---|')
for plat, d in (('x86-64 @03e8760', xa), ('Apple M5 @6c86031', ma)):
    for c in ('cg-fwd', 'cg-vjp'):
        for n in (128, 1024):
            for T in (1, 4):
                (s64, l64), (s32, l32) = med(d[(c,'f64',T,n)], 'fused'), med(d[(c,'f32',T,n)], 'fused')
                print(f'| {plat} | {c} | {n} | {T}T | {s64/s32:.2f}x | {l64/l32:.2f}x | {l64/s64:.2f}x | {l32/s32:.2f}x |')
