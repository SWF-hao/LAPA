#!/usr/bin/env python3
"""Low-level rows of the gap table for a released two-level model on FourRoom: 10-step (two action blocks) error of
level 1 in its own latent, ||rollout(e1_0, executed blocks) - e1 reached||^2, on
  demo     held-out demonstrator windows (demo*/heldout_<seed>.npz)
  agent    the official planner's own held-out segments (runs*_b/h<seed>/hier/<SET>_*)
and, on the same agent segments, level 1 adapted on demonstrator data (models/h<seed>/demo_l1) or on agent practice
(models/h<seed>/r0_l1). Also the high-level rows (f_H on held-out demonstrations; subgoal; no motion).
Usage: $PY gap_ll.py [--model hjepa_l2] [--set E75]   -> analysis/gap_<model>_<SET>.json"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import AIL, l1_rollout, load_hjepa, load_segments  # noqa: E402


def err(m, z0, act, z1, stride, bs=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(z0), bs):
            a = torch.tensor(act[i:i + bs], device="cuda").view(len(z0[i:i + bs]), stride, -1)
            p = l1_rollout(m, torch.tensor(z0[i:i + bs], device="cuda"), a)[:, stride]
            out.append((p - torch.tensor(z1[i:i + bs], device="cuda")).pow(2).sum(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hjepa_l2")
    ap.add_argument("--set", default="E75")
    a = ap.parse_args()
    tag = "" if a.model == "hjepa_l2" else "_" + a.model.replace("_l2", "")
    models_dir = AIL / ("runs" + tag) / "models"
    runs_b = AIL / ("runs" + tag + "_b") if tag else AIL / "runs_b"
    demo = AIL / ("demo" + tag)
    res = {}
    sq = lambda x, y: ((x - y) ** 2).sum(-1)  # noqa: E731
    for h in (42, 43, 44):
        runs = sorted(str(Path(f).parent) for f in glob.glob(f"{runs_b}/h{h}/hier/{a.set}_*/DONE"))
        s = load_segments(runs)
        d = np.load(demo / f"heldout_{h}.npz")
        r = dict(n_agent=int(len(s["task"])), n_demo=int(len(d["t"])))
        # high level (level-2 latent)
        r["hl_demo"] = float(sq(d["fh"], d["e2_1"]).mean())
        r["hl_subgoal"] = float(sq(s["sub"], s["e2_1"]).mean())
        r["hl_stay"] = float(sq(s["e2_0"], s["e2_1"]).mean())
        # low level (level-1 latent, the executed two action blocks)
        base = load_hjepa(h, model=a.model)
        stride = int(base.get_level(2).temporal_stride)
        r["ll_demo"] = float(err(base, d["e1_0"], d["act"], d["e1_1"], stride).mean())
        r["ll_agent"] = float(err(base, s["e1_0"], s["act"], s["e1_1"], stride).mean())
        for name, sub in (("ll_agent_adapt_demo", "demo_l1"), ("ll_agent_adapt_agent", "r0_l1")):
            p = models_dir / f"h{h}" / sub / "level1.pt"
            if p.exists():
                m = load_hjepa(h, l1=str(p), model=a.model)
                r[name] = float(err(m, s["e1_0"], s["act"], s["e1_1"], stride).mean())
        res[f"h{h}"] = r
        print(h, json.dumps(r), flush=True)
    keys = sorted({k for r in res.values() for k in r})
    res["mean"] = {k: float(np.mean([r[k] for r in res.values() if k in r])) for k in keys}
    out = AIL / "analysis" / f"gap_{a.model}_{a.set}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("GAP_DONE", out, json.dumps(res["mean"]))


if __name__ == "__main__":
    main()
