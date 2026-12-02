#!/usr/bin/env python3
"""Landing error of several Phi models (and the HWM / stay baselines) on the SAME held-out agent segments.

Paper Table I needs every row of a column measured on one segment set. Segments: all fully executed segments
of the given eval runs (as in train_phi.py --xeval-runs). Prints mean/median latent SSE per model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ail_common import RUNS, write_json
from phi_model import load_phi
from train_phi import load


def load_subgoal_only(run_dirs):
    """Fully executed segments whose target was a high-level subgoal (not the final goal)."""
    Z0, ZT, ZR = [], [], []
    for d in run_dirs:
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)   # z_t, target, z_real, term_pred
        segs = [s for rec in res["records"] for s in rec["segments"]]
        assert len(segs) == len(lat), d
        for s, l in zip(segs, lat):
            if s["full"] and not s["direct"]:
                Z0.append(l[0]); ZT.append(l[1]); ZR.append(l[2])
    return np.stack(Z0), np.stack(ZT), np.stack(ZR)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--phis", nargs="+", required=True, help="names under RUNS/phi/")
    p.add_argument("--out", required=True)
    p.add_argument("--subgoal-only", action="store_true")
    a = p.parse_args()
    dev = "cuda"
    dirs = [RUNS / "eval" / r for r in a.runs]
    if a.subgoal_only:
        x0, xt, xr = load_subgoal_only(dirs)
    else:
        x0, xt, xr, _, _ = load(dirs, hindsight=False)
    X0, XT, XR = (torch.tensor(v, device=dev) for v in (x0, xt, xr))
    rows = {}
    with torch.no_grad():
        base = {"hwm_subgoal": (XT - XR).pow(2).sum(-1), "stay": (X0 - XR).pow(2).sum(-1)}
        for name in a.phis:
            phi = load_phi(RUNS / "phi" / name / "phi.pt", dev)
            pr = torch.cat([phi.land(X0[i:i + 4096], XT[i:i + 4096])[0] for i in range(0, len(X0), 4096)])
            base[name] = (pr - XR).pow(2).sum(-1)
    for k, e in base.items():
        rows[k] = dict(mean=float(e.mean()), median=float(e.median()))
        print(f"{k:22s} n={len(e):5d} mean={rows[k]['mean']:8.2f} median={rows[k]['median']:8.2f}", flush=True)
    write_json(Path(a.out), dict(n=int(len(x0)), runs=a.runs, rows=rows))


if __name__ == "__main__":
    main()
