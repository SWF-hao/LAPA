#!/usr/bin/env python3
"""Does Phi predict where the agent lands better than the low level's own model does?
On the held-out subgoal segments of Table I (same runs as xeval_phi.py --subgoal-only), compares the latent SSE to the
real landing z_real of: the subgoal z_sub (HWM assumption), the low level's own prediction z_term = M(z_t, a*), and
Phi(z_t, z_sub). Usage: AIL_DOMAIN=<dom> python landing_vs_model.py --runs ... --phi <name> [--out f.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ail_common import RUNS
from phi_model import load_phi


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--phi", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    Z = {k: [] for k in ("z0", "sub", "real", "term")}
    for r in a.runs:
        d = RUNS / "eval" / r
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)   # z_t, target, z_real, term_pred
        segs = [s for rec in res["records"] for s in rec["segments"]]
        assert len(segs) == len(lat), d
        for s, l in zip(segs, lat):
            if s["full"] and not s["direct"]:
                for k, i in (("z0", 0), ("sub", 1), ("real", 2), ("term", 3)):
                    Z[k].append(l[i])
    T = {k: torch.tensor(np.stack(v), device="cuda") for k, v in Z.items()}
    phi = load_phi(RUNS / "phi" / a.phi / "phi.pt", "cuda")
    with torch.no_grad():
        pr = torch.cat([phi.land(T["z0"][i:i + 4096], T["sub"][i:i + 4096])[0] for i in range(0, len(T["z0"]), 4096)])
    err = lambda x: (x - T["real"]).pow(2).sum(-1)
    out = {k: dict(mean=float(e.mean()), median=float(e.median()))
           for k, e in (("subgoal", err(T["sub"])), ("low_level_model", err(T["term"])), ("phi", err(pr)))}
    out["n"] = len(T["z0"])
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(out, runs=a.runs, phi_name=a.phi), indent=1))


if __name__ == "__main__":
    main()
