#!/usr/bin/env python3
"""Interface statistics of evaluation runs (mechanism check): per condition, the level-2/level-1 segments' reach rate under
the seed's fixed tau, the median miss / planned miss / model error, and the competence share of failures; with --level 3,
the level-3/level-2 interface of three-level runs (tau3.json).
Usage: seg_stats.py --cell-runs RUNS_ROOT --models MODELS_ROOT --conds hier phi l1 [--set E] [--level 2|3]"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import load_segments, load_segments3  # noqa: E402
from route import classify  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cell-runs", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--conds", nargs="+", required=True)
ap.add_argument("--set", default="E")
ap.add_argument("--level", type=int, default=2)
a = ap.parse_args()
for h in ("h42", "h43", "h44"):
    tf = Path(a.models) / h / ("tau3.json" if a.level == 3 else "tau.json")
    if not tf.exists():
        continue
    tau = json.loads(tf.read_text())["tau"]
    for c in a.conds:
        runs = sorted(d for d in glob.glob(f"{a.cell_runs}/{h}/{c}/{a.set}_[0-9][0-9]") if Path(d, "DONE").exists())
        if not runs:
            continue
        if a.level == 3:
            s = load_segments3(runs)
            ok = np.isfinite(s["pred3"]).all(-1) if len(s["task"]) else np.zeros(0, bool)
            s = {k: v[ok] for k, v in s.items()}
        else:
            s = load_segments(runs)
        if not len(s["task"]):
            continue
        r, comp, dyn, m, p, e = classify(s, tau)
        f = max(1, int(comp.sum() + dyn.sum()))
        print(f"{h} {c:7s} L{a.level} n={len(m):5d} reach {100 * r.mean():5.1f}%  miss {np.median(m):6.2f}  planned "
              f"{np.median(p):6.2f}  model-err {np.median(e):6.2f}  comp {100 * comp.sum() / f:5.1f}% of failures", flush=True)
