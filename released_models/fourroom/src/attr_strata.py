#!/usr/bin/env python3
"""Attribution by task stratum and outcome: where do a planner's failures come from, and which of them can a landing
model address?  For every condition of one task set, tasks are grouped by stratum (geom.py) and outcome, and over
their recorded segments that pursued a level-2 subgoal:
  latent (rule of route.py, tau of the model seed)
     reach / comp / dyn   share of segments that reached the subgoal / competence failures / dynamics failures
  pixels (positions decoded by xy_probe.py, where available)
     xdoor   share of subgoals placed in the room behind the closed door (tasks with a closed door; impossible crossing)
     away    share of subgoals that do not shorten the walking distance to the goal (around the closed door)
     cmd     median commanded progress in walking distance (px);  prog  median achieved progress (an expert makes 25)
Usage: $PY attr_strata.py [SET] [BASE]
"""
import os
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geom import EDGE, ORDER, STRATA, length, room, routes, stratum  # noqa: E402
from hj_common import load_segments  # noqa: E402
from route import classify  # noqa: E402

A = Path(os.environ.get("LAPA_RELEASED_ROOT", "."))
SET = sys.argv[1] if len(sys.argv) > 1 else "E75"
BASE = sys.argv[2] if len(sys.argv) > 2 else "runs_b"
mt = re.fullmatch(r"(.+)b(\d+)", SET)
meta = json.load(open(A / "analysis" / "task_meta" / f"{mt.group(1) if mt else SET}.json"))


def geo(p, g, door):
    """walking distance from p to g through door centres, not using the closed door"""
    return min(length(p, g, r) for r in routes(room(p), room(g)) if door < 0 or ORDER[door] not in r)


G = {}


def acc(key, **kw):
    d = G.setdefault(key, {})
    for k, v in kw.items():
        d.setdefault(k, []).append(np.atleast_1d(v))


for f in sorted(glob.glob(f"{A}/{BASE}/h*/*/{SET}_*/DONE")):
    rd = Path(f).parent
    h, c, k = rd.parent.parent.name, rd.parent.name, rd.name.rsplit("_", 1)[1]
    tau = json.load(open(A / "runs" / "models" / h / "tau.json"))["tau"]
    res = {r["task"]: bool(r["success"]) for r in map(json.loads, open(rd / "results.jsonl"))}
    key = {t: (c, stratum(meta[k][t]["start"], meta[k][t]["goal"], meta[k][t]["door"])[0], ok) for t, ok in res.items()}
    for t in res:
        acc(key[t], tasks=1)
    s = load_segments([str(rd)])
    if len(s["task"]):
        r, comp, dyn, _, _, _ = classify(s, tau)
        for t in res:
            i = s["task"] == t
            if i.any():
                acc(key[t], reach=r[i], comp=comp[i], dyn=dyn[i])
    x = A / "analysis" / "xy" / BASE / h / c / f"{rd.name}.npz"
    if not x.exists():
        continue
    z = np.load(x)
    for j, t in enumerate(z["tasks"]):
        i = (z["task"] == t) & z["has_sub"].astype(bool)
        if not i.any() or int(t) not in key:
            continue
        g, door = z["goal"][j], int(z["door"][j])
        d0 = np.array([geo(q, g, door) for q in z["xy0"][i]])
        d1 = np.array([geo(q, g, door) for q in z["xy1"][i]])
        ds = np.array([geo(q, g, door) for q in z["sub_xy"][i]])
        acc(key[int(t)], prog=d0 - d1, cmd=d0 - ds, away=(d0 - ds) <= 0)
        if door >= 0:
            e = set(EDGE[ORDER[door]])
            acc(key[int(t)], xdoor=np.array([{room(a), room(b)} == e for a, b in zip(z["xy0"][i], z["sub_xy"][i])]))

pc = lambda d, k: f"{100 * np.concatenate(d[k]).mean():5.1f}" if k in d else "    -"  # noqa: E731
md = lambda d, k: f"{np.median(np.concatenate(d[k])):5.1f}" if k in d else "    -"  # noqa: E731
print(f"set {SET}, base {BASE}")
print("cond     stratum   outcome tasks  segs | reach% comp% dyn% | xdoor% away%  cmd  prog (px, walking distance)")
for c in sorted({k[0] for k in G}, key=lambda x: (x != "hier", x)):
    for st in STRATA:
        for ok in (True, False):
            d = G.get((c, st, ok))
            if not d:
                continue
            n = int(np.concatenate(d["tasks"]).sum())
            segs = len(np.concatenate(d["reach"])) if "reach" in d else 0
            print(f"{c:8s} {st:9s} {'ok  ' if ok else 'FAIL'} {n:5d} {segs:6d} | {pc(d, 'reach')} {pc(d, 'comp')} {pc(d, 'dyn')} | "
                  f"{pc(d, 'xdoor')} {pc(d, 'away')} {md(d, 'cmd')} {md(d, 'prog')}")
