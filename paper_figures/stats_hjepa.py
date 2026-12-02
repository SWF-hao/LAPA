#!/usr/bin/env python3
"""Official two-level H-JEPA (FourRoom) study: success rates and paired tests under the paper's protocol.

Input: data/hjepa_outcomes.json, exported on server B by src/export_hjepa.py ({set: {cond: {h42|h43|h44: {task: 0/1}}}}).
The three official high-level/low-level checkpoint pairs (seeds 42-44) play the role of the high-level seeds; every
task is shared by all seeds. A method's outcome on a task is averaged over seeds; per-task differences against the
official planner are tested with the sign-flip permutation test and bootstrap CI of stats.py.
Writes data/analysis_hjepa.json.
"""
import json
from pathlib import Path

import numpy as np

from stats import N_BOOT, key_rng, perm_p

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "data" / "hjepa_outcomes.json").read_text())
SEEDS = ["h42", "h43", "h44"]
CMP = [("hier", c) for c in ("flat", "phi", "l1", "both", "phidemo", "l1demo", "r2", "cx")] + [("cx", "r2"), ("phi", "r2"), ("both", "r2"),
       ("phidemo", "phi"), ("l1demo", "l1")]


def outcome(s, c, seeds):
    tasks = sorted(D[s][c][seeds[0]], key=int)
    return tasks, np.array([[D[s][c][h][t] for h in seeds] for t in tasks], float)


res = {}
OUT = D["outcomes"]
for s, conds in OUT.items():
    if s.startswith("P"):
        continue
    r = res.setdefault(s, {"succ": {}, "per_seed": {}, "cmp": {}})
    for c, by in conds.items():
        seeds = [h for h in SEEDS if h in by]
        tasks = sorted(by[seeds[0]], key=int)
        m = np.array([[by[h][t] for h in seeds] for t in tasks], float)
        r["succ"][c] = 100 * m.mean()
        r["per_seed"][c] = {h: 100 * m[:, i].mean() for i, h in enumerate(seeds)}
        r.setdefault("n", {})[c] = len(tasks)
    for a, b in CMP:
        if a not in conds or b not in conds:
            continue
        seeds = [h for h in SEEDS if h in conds[a] and h in conds[b]]
        tasks = sorted(set(conds[a][seeds[0]]) & set(conds[b][seeds[0]]), key=int)
        da = np.array([[conds[a][h][t] for h in seeds] for t in tasks], float).mean(1)
        db = np.array([[conds[b][h][t] for h in seeds] for t in tasks], float).mean(1)
        d = 100 * (db - da)
        rng = key_rng("hjepa", f"{s}/{a}/{b}")
        boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
        seed_d = {h: 100 * float(np.mean([conds[b][h][t] - conds[a][h][t] for t in tasks])) for h in seeds}
        r["cmp"][f"{b}-{a}"] = dict(n=len(d), seeds=len(seeds), diff=float(d.mean()),
                                    ci=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                                    p=perm_p(d, rng), per_seed=seed_d)
res["routes"] = D["routes"]
(HERE / "data" / "analysis_hjepa.json").write_text(json.dumps(res, indent=1))
for s in res:
    if s == "routes":
        continue
    print(f"== {s}  " + "  ".join(f"{c} {v:.1f}" for c, v in sorted(res[s]["succ"].items())))
    for k, v in res[s]["cmp"].items():
        print(f"   {k:14s} {v['diff']:+5.1f} [{v['ci'][0]:+.1f},{v['ci'][1]:+.1f}] p={v['p']:.4f} n={v['n']}x{v['seeds']} "
              + " ".join(f"{h}:{x:+.0f}" for h, x in v["per_seed"].items()))
