#!/usr/bin/env python3
"""Run-to-run variability of the stochastic planners: the same (model seed, task) evaluated by the per-task runner
(runs/, plan v1) and by the batched runner (runs_b/, plan v2), which use different sampler streams.
Prints, per condition, the agreement between the two replicates and the paired comparison with the official planner
within each replicate. Usage: repl.py [SET]"""
import os
import glob
import json
import sys
from math import comb

import numpy as np

A = os.environ.get("LAPA_RELEASED_ROOT", ".")
SET = sys.argv[1] if len(sys.argv) > 1 else "E75"


def load(base, h, c):
    d = {}
    for f in glob.glob(f"{A}/{base}/h{h}/{c}/{SET}_*/results.jsonl"):
        k = f.split("/")[-2]
        for l in open(f):
            r = json.loads(l)
            d[(k, r["task"])] = (bool(r["success"]), r["steps"] if r["success"] else np.inf)
    return d


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


for h in (42, 43, 44):
    for c in ("hier", "phi", "both", "l1"):
        v1, v2 = load("runs", h, c), load("runs_b", h, c)
        ks = sorted(set(v1) & set(v2))
        if not ks:
            continue
        a = np.array([v1[k][0] for k in ks]); b = np.array([v2[k][0] for k in ks])
        print(f"h{h} {c:5s} n={len(ks):3d} per-task {a.mean():.3f} batched {b.mean():.3f} | both ok {int((a & b).sum())} "
              f"both fail {int((~a & ~b).sum())} only per-task {int((a & ~b).sum())} only batched {int((~a & b).sum())} "
              f"| flip rate {np.mean(a != b):.3f}")
    for base in ("runs", "runs_b"):
        hb = load(base, h, "hier")
        for c in ("phi", "both", "l1"):
            d = load(base, h, c)
            ks = sorted(set(hb) & set(d))
            if not ks:
                continue
            w = sum(d[k][0] and not hb[k][0] for k in ks); l = sum(hb[k][0] and not d[k][0] for k in ks)
            print(f"   h{h} {base:6s} {c:5s} vs hier n={len(ks):3d} {np.mean([hb[k][0] for k in ks]):.3f} -> "
                  f"{np.mean([d[k][0] for k in ks]):.3f} (+{w}/-{l}, p={sign_p(w, l):.3f})")
    # pooled over the two replicates (each task counted once per replicate)
    for c in ("phi", "both", "l1"):
        w = l = n = 0
        sb = sc = 0
        for base in ("runs", "runs_b"):
            hb, d = load(base, h, "hier"), load(base, h, c)
            for k in set(hb) & set(d):
                n += 1; sb += hb[k][0]; sc += d[k][0]
                w += d[k][0] and not hb[k][0]; l += hb[k][0] and not d[k][0]
        if n:
            print(f"   h{h} pooled {c:5s} vs hier n={n:3d} {sb / n:.3f} -> {sc / n:.3f} (+{w}/-{l}, p={sign_p(w, l):.3f})")
    # which tasks fail: union over replicates
    hv1, hv2, pv1, pv2 = (load(b, h, c) for b, c in (("runs", "hier"), ("runs_b", "hier"), ("runs", "phi"), ("runs_b", "phi")))
    ks = sorted(set(hv1) & set(hv2) & set(pv1) & set(pv2))
    if ks:
        tab = {}
        for k in ks:
            key = (int(hv1[k][0]) + int(hv2[k][0]), int(pv1[k][0]) + int(pv2[k][0]))
            tab[key] = tab.get(key, 0) + 1
        print(f"   h{h} tasks by (#hier successes of 2, #phi successes of 2):", dict(sorted(tab.items())))
