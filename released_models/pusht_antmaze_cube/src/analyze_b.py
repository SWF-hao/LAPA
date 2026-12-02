#!/usr/bin/env python3
"""Tables for plan v2 (runs_b): success per condition and seed, paired comparison with the official planner on the same
tasks (exact two-sided sign/McNemar test on discordant pairs), success within k environment steps."""
import os
import glob
import json
import re
import sys
from math import comb

import numpy as np

A = os.environ.get("LAPA_RELEASED_ROOT", ".") + "/runs_b"
SET = sys.argv[1] if len(sys.argv) > 1 else "E75"
BASE = sys.argv[2] if len(sys.argv) > 2 else "hier"
BUDGET = {"E75": 210, "E100": 280, "P75": 210, "P100": 280, "X3_85": 240, "X2_90": 250}
_m = re.fullmatch(r"(.+)b(\d+)", SET)          # budget variants, e.g. E75b150 = the E75 tasks with a 150-step budget
B = int(_m.group(2)) if _m else BUDGET.get(SET, 280)
KS = (B - 60, B - 40, B - 20, B)


def load(h, c):
    d = {}
    for f in glob.glob(f"{A}/h{h}/{c}/{SET}_*/results.jsonl"):
        k = f.split("/")[-2]
        for l in open(f):
            r = json.loads(l)
            d[(h, k, r["task"])] = (bool(r["success"]), r["steps"] if r["success"] else np.inf)
    return d


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


conds = sorted({f.split("/")[-3] for f in glob.glob(f"{A}/h*/*/{SET}_*/results.jsonl")})
print(f"set {SET}, baseline {BASE}")
for c in conds:
    rows = []
    allb, allc = {}, {}
    for h in (42, 43, 44):
        b, d = load(h, BASE), load(h, c)
        ks = sorted(k for k in d if k in b)
        if not ks:
            continue
        allb.update({k: b[k] for k in ks}); allc.update({k: d[k] for k in ks})
        rows.append((f"h{h}", ks, b, d))
    if not rows:
        continue
    rows.append(("all", sorted(allc), allb, allc))
    for name, ks, b, d in rows:
        w = sum(d[k][0] and not b[k][0] for k in ks); l = sum(b[k][0] and not d[k][0] for k in ks)
        curve = " ".join(f"@{K}:{np.mean([b[k][1] <= K for k in ks]):.2f}>{np.mean([d[k][1] <= K for k in ks]):.2f}" for K in KS)
        bs = [k for k in ks if b[k][0] and d[k][0]]
        st = f"steps {np.mean([b[k][1] for k in bs]):.0f}>{np.mean([d[k][1] for k in bs]):.0f}" if bs else ""
        print(f"{c:8s} {name:4s} n={len(ks):3d} {np.mean([b[k][0] for k in ks]):.3f} -> {np.mean([d[k][0] for k in ks]):.3f} "
              f"(+{w}/-{l}, p={sign_p(w, l):.4f}) | {curve} | {st}")
