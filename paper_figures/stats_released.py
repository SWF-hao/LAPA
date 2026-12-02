#!/usr/bin/env python3
"""Released-model study (H-JEPA and HWM checkpoints, several environments): success rates and paired tests under the
paper's protocol, one entry per cell <env>_<model>.

Inputs: data/hjepa_outcomes.json (cell fourroom_hjepa_l2, exported on server B by src/export_hjepa.py) and
data/released/<cell>.json (src/export_cells.py on server B / server C), both {"outcomes": {set: {cond: {h42: {task: 0/1}}}},
"routes": {...}}. The three released checkpoints of a cell play the role of the high-level seeds; a method's outcome on
a task is averaged over seeds, and per-task differences are tested with the sign-flip permutation test and bootstrap CI
of stats.py. Only conditions with every seed on the same tasks enter. Writes data/analysis_released.json.
"""
import json
from pathlib import Path

import numpy as np

from stats import N_BOOT, key_rng, perm_p

HERE = Path(__file__).resolve().parent
SEEDS = ["h42", "h43", "h44"]
CMP = [("hier", c) for c in ("flat", "phi", "l1", "both", "phidemo", "l1demo", "round1", "r2", "cx", "phi3")] + \
      [("cx", "r2"), ("phi", "r2"), ("both", "r2"), ("phidemo", "phi"), ("l1demo", "l1"), ("phi", "phi3"), ("round1", "l1"), ("phi3", "l1")]


def cells():
    out = {}
    f = HERE / "data" / "hjepa_outcomes.json"
    if f.exists():
        out["fourroom_hjepa_l2"] = json.loads(f.read_text())
    for g in sorted((HERE / "data" / "released").glob("*.json")):
        out[g.stem] = json.loads(g.read_text())
    return out


def complete(by):
    """seeds present and the tasks every one of them has"""
    seeds = [h for h in SEEDS if h in by]
    if not seeds:
        return [], []
    tasks = set(by[seeds[0]])
    for h in seeds[1:]:
        tasks &= set(by[h])
    return seeds, sorted(tasks, key=int)


RHO_H, RHO_L = 0.05, 0.5


def add_round1(D):
    """synthetic condition `round1`: for each seed, the update its round-0 attribution selects (both / phi / l1).
    Three-level cells evaluate the recursively routed planner directly (condition `routed`), which is used as is."""
    if any("routed" in conds for conds in D["outcomes"].values()):
        for conds in D["outcomes"].values():
            if "routed" in conds:
                conds["round1"] = conds["routed"]
        return {h: "routed" for h in D.get("routes", {})}
    pick = {}
    for h, r in D.get("routes", {}).items():
        r0 = r.get("route_r0")
        if not r0:
            continue
        hi, lo = r0["competence_of_failures"] >= RHO_H, r0["dynamics_of_failures"] >= RHO_L
        pick[h] = "both" if hi and lo else ("phi" if hi else ("l1" if lo else "hier"))
    for s, conds in D["outcomes"].items():
        by = {h: conds[c][h] for h, c in pick.items() if c in conds and h in conds[c]}
        if by:
            conds["round1"] = by
    return pick


res = {}
for cell, D in cells().items():
    R = res.setdefault(cell, {"routes": D.get("routes", {})})
    R["round1_pick"] = add_round1(D)
    for s, conds in D["outcomes"].items():
        if s.startswith("P"):
            continue
        r = R.setdefault(s, {"succ": {}, "per_seed": {}, "n": {}, "seeds": {}, "cmp": {}})
        for c, by in conds.items():
            seeds, tasks = complete(by)
            if not tasks:
                continue
            m = np.array([[by[h][t] for h in seeds] for t in tasks], float)
            r["succ"][c] = 100 * m.mean()
            r["per_seed"][c] = {h: 100 * m[:, i].mean() for i, h in enumerate(seeds)}
            r["n"][c], r["seeds"][c] = len(tasks), len(seeds)
        for a, b in CMP:
            if a not in conds or b not in conds:
                continue
            seeds = [h for h in SEEDS if h in conds[a] and h in conds[b]]
            if not seeds:
                continue
            tasks = set(conds[a][seeds[0]]) & set(conds[b][seeds[0]])
            for h in seeds[1:]:
                tasks &= set(conds[a][h]) & set(conds[b][h])
            tasks = sorted(tasks, key=int)
            if not tasks:
                continue
            da = np.array([[conds[a][h][t] for h in seeds] for t in tasks], float).mean(1)
            db = np.array([[conds[b][h][t] for h in seeds] for t in tasks], float).mean(1)
            d = 100 * (db - da)
            rng = key_rng("hjepa" if cell == "fourroom_hjepa_l2" else cell, f"{s}/{a}/{b}")
            boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
            seed_d = {h: 100 * float(np.mean([conds[b][h][t] - conds[a][h][t] for t in tasks])) for h in seeds}
            r["cmp"][f"{b}-{a}"] = dict(n=len(d), seeds=len(seeds), diff=float(d.mean()),
                                        ci=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                                        p=perm_p(d, rng), per_seed=seed_d)
(HERE / "data" / "analysis_released.json").write_text(json.dumps(res, indent=1))
for cell, R in res.items():
    for s, r in R.items():
        if s in ("routes", "round1_pick"):
            continue
        print(f"== {cell} {s}  " + "  ".join(f"{c} {v:.1f}(n={r['n'][c]}x{r['seeds'][c]})" for c, v in sorted(r["succ"].items())))
        for k, v in r["cmp"].items():
            print(f"   {k:14s} {v['diff']:+5.1f} [{v['ci'][0]:+.1f},{v['ci'][1]:+.1f}] p={v['p']:.4f} n={v['n']}x{v['seeds']} "
                  + " ".join(f"{h}:{x:+.0f}" for h, x in v["per_seed"].items()))
