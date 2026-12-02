#!/usr/bin/env python3
"""Success by task stratum (geom.py): 'open' no door is closed, 'off-route' a door is closed but not on the route that
is shortest with all doors open, 'detour' the closed door lies on that route (the agent has to go around).
For every condition of one task set: successes / tasks per stratum, pooled over model seeds and per seed, and the
paired comparison with the official planner (hier) on the same (seed, task): gained / lost and the exact sign test.
Usage: python3 strata.py [SET] [BASE]"""
import os
import glob
import json
import re
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from geom import STRATA, stratum  # noqa: E402

A = Path(os.environ.get("LAPA_RELEASED_ROOT", "."))
SET = sys.argv[1] if len(sys.argv) > 1 else "E75"
BASE = sys.argv[2] if len(sys.argv) > 2 else "runs_b"
m = re.fullmatch(r"(.+)b(\d+)", SET)
meta = json.load(open(A / "analysis" / "task_meta" / f"{m.group(1) if m else SET}.json"))


def sign_p(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


R = {}                                             # cond -> {(seed, shard, task): (success, stratum)}
for f in sorted(glob.glob(f"{A}/{BASE}/h*/*/{SET}_*/results.jsonl")):
    rd = Path(f).parent
    if not (rd / "DONE").exists():
        continue
    h, c, k = rd.parent.parent.name, rd.parent.name, rd.name.rsplit("_", 1)[1]
    for r in map(json.loads, open(f)):
        t = meta[k][r["task"]]
        R.setdefault(c, {})[(h, k, r["task"])] = (bool(r["success"]), stratum(t["start"], t["goal"], t["door"])[0])
print(f"set {SET}, base {BASE}; strata of the task set: " + ", ".join(
    f"{s} {sum(stratum(t['start'], t['goal'], t['door'])[0] == s for v in meta.values() for t in v)}" for s in STRATA))
seeds = sorted({k[0] for v in R.values() for k in v})
for c in sorted(R, key=lambda x: (x != "hier", x)):
    for scope in ["all"] + seeds:
        rows = {k: v for k, v in R[c].items() if scope == "all" or k[0] == scope}
        if not rows or (scope != "all" and len(seeds) == 1):
            continue
        line = f"{c:8s} {scope:4s} n={len(rows):3d}"
        for s in STRATA + ("total",):
            sub = {k: v for k, v in rows.items() if s == "total" or v[1] == s}
            ok = sum(v[0] for v in sub.values())
            line += f" | {s} {ok}/{len(sub)}" + (f" ({100 * ok / len(sub):.0f}%)" if sub else "")
            if c != "hier" and "hier" in R:
                pair = [(R["hier"][k][0], v[0]) for k, v in sub.items() if k in R["hier"]]
                up, dn = sum(1 for a, b in pair if b and not a), sum(1 for a, b in pair if a and not b)
                line += f" +{up}/-{dn} p={sign_p(up, dn):.3f}"
        print(line)
