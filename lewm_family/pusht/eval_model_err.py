#!/usr/bin/env python3
"""25-step (5-token) rollout error of a LeWM variant on
  (a) the agent's own executed plans from held-out evaluation runs, and
  (b) expert windows from held-out (eval-split) episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ail_common import DATA, HF_DIR, RUNS, episode_split, load_world_model, write_json
from finetune_l1 import rollout_terminal
from train_hl import episode_layout, load_cache


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wm-dirs", nargs="+", required=True, help="'base' or l1ft run names")
    p.add_argument("--runs", nargs="+", required=True, help="held-out eval runs providing agent segments")
    p.add_argument("--out", type=Path, default=RUNS / "analysis" / "model_err.json")
    a = p.parse_args()
    dev = torch.device("cuda")
    Z0, PL, ZR = [], [], []
    for r in a.runs:
        d = RUNS / "eval" / r
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)
        plans = np.load(d / "segment_plans.npy").astype(np.float32)
        segs = [s for rec in res["records"] for s in rec["segments"]]
        for s, l, q in zip(segs, lat, plans):
            if s["full"]:
                Z0.append(l[0]); ZR.append(l[2]); PL.append(q)
    Z0, PL, ZR = (torch.tensor(np.stack(x), device=dev) for x in (Z0, PL, ZR))
    c = load_cache(DATA / "cache")
    pos, n = episode_layout(c["ep"])
    _, eval_eps = episode_split(int(c["ep"].max()) + 1)
    g = np.nonzero(((n - 1 - pos) >= 5) & np.isin(c["ep"], eval_eps))[0]
    g = np.random.default_rng(0).choice(g, size=min(8192, len(g)), replace=False)
    EZ = torch.tensor(c["z"], dtype=torch.float32, device=dev)
    ET = torch.tensor(c["tok"], dtype=torch.float32, device=dev)
    gt = torch.tensor(g, device=dev)
    out = {}
    for name in a.wm_dirs:
        wm = load_world_model(dev, HF_DIR if name == "base" else RUNS / "l1ft" / name)
        ea = torch.cat([(rollout_terminal(wm, Z0[i:i + 1024], PL[i:i + 1024]) - ZR[i:i + 1024]).pow(2).sum(-1)
                        for i in range(0, len(Z0), 1024)])
        rows = gt[:, None] + torch.arange(5, device=dev)[None]
        ee = torch.cat([(rollout_terminal(wm, EZ[gt[i:i + 1024]], ET[rows[i:i + 1024]]) - EZ[gt[i:i + 1024] + 5]).pow(2).sum(-1)
                        for i in range(0, len(gt), 1024)])
        out[name] = dict(agent_heldout_mean=float(ea.mean()), agent_heldout_median=float(ea.median()),
                         expert_heldout_mean=float(ee.mean()), expert_heldout_median=float(ee.median()),
                         n_agent=len(ea), n_expert=len(ee))
        print(name, out[name], flush=True)
    write_json(a.out, out)


if __name__ == "__main__":
    main()
