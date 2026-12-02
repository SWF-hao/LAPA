#!/usr/bin/env python3
"""Export per-task outcomes and routing decisions of one (environment, model family) cell of the released-model study.
  --runs   root with h<seed>/<cond>/<SET>_<kk>/results.jsonl (batched runner; task id = kk * 25 + task)
  --models root with h<seed>/route_r0.json, route_r1.json
  --flat   optional root with h<seed>/flat/<SET>_<kk>/metrics.yaml (official flat planner)
Writes {"outcomes": {SET: {cond: {h42: {task: 0/1}}}}, "routes": {h42: {route_r0: {...}, route_r1: {...}}}}."""
import argparse
import glob
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--flat", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = {"outcomes": {}, "routes": {}, "done": {}}
for f in glob.glob(f"{a.runs}/h*/*/*/results.jsonl"):
    h, c, sk = f.split("/")[-4:-1]
    m = re.fullmatch(r"(.+)_(\d\d)", sk)
    if not m or not Path(f).with_name("DONE").exists():
        continue
    s, k = m.group(1), int(m.group(2))
    d = out["outcomes"].setdefault(s, {}).setdefault(c, {}).setdefault(h, {})
    for line in open(f):
        r = json.loads(line.replace("NaN", "null"))
        d[str(k * 25 + r["task"])] = int(bool(r["success"]))
if a.flat:
    for f in glob.glob(f"{a.flat}/h*/flat/*/metrics.yaml"):
        h, _, sk = f.split("/")[-4:-1]
        m = re.fullmatch(r"(.+)_(\d\d)", sk)
        s, k = m.group(1), int(m.group(2))
        txt = open(f).read().split("episode_successes:")[1]
        vals = []
        for line in txt.splitlines()[1:]:
            if not line.startswith("- "):
                break
            vals.append(int(line[2:].strip() == "true"))
        d = out["outcomes"].setdefault(s, {}).setdefault("flat", {}).setdefault(h, {})
        for i, v in enumerate(vals):
            d[str(k * 25 + i)] = v
for f in sorted(glob.glob(f"{a.models}/h*/route_r*.json") + glob.glob(f"{a.models}/h*/route3_r*.json")):
    h, r = f.split("/")[-2], Path(f).stem
    j = json.load(open(f))
    out["routes"].setdefault(h, {})[r] = {k: j[k] for k in ("tau", "segments", "reached", "competence", "dynamics",
                                                             "competence_of_failures", "dynamics_of_failures") if k in j}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out))
print("EXPORT", a.out, {s: {c: {h: len(v) for h, v in cc.items()} for c, cc in ss.items()} for s, ss in out["outcomes"].items()})
