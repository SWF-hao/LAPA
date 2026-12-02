#!/usr/bin/env python3
"""Fit the competence model kappa on the agent's own executed segments.

Each fully executed 25-step segment gives (z_t, target) -> miss = ||z_real - target||^2.
Optionally adds hindsight pairs (z_t, z_real) whose label is the low-level model
error of the executed plan (what the agent achieves when the target is exactly
where it ended up)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ail_common import RUNS, write_json
from kappa_model import KappaEnsemble


def load_segments(run_dirs: list[Path], hindsight: bool):
    """Returns pairs plus an episode-group id so validation can hold out whole episodes."""
    X0, X1, Y, src, grp = [], [], [], [], []
    for ri, d in enumerate(run_dirs):
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)   # (S, 4, D): z_t, target, z_real, term_pred
        segs = [(ei, s) for ei, rec in enumerate(res["records"]) for s in rec["segments"]]
        if len(segs) != len(lat):
            raise ValueError(f"{d}: {len(segs)} segments vs {len(lat)} latents")
        for (ei, s), l in zip(segs, lat):
            if not s["full"]:
                continue
            g = ri * 100_000 + ei
            X0.append(l[0]); X1.append(l[1]); Y.append(s["miss"]); src.append(0); grp.append(g)
            if hindsight and s["model_err"] is not None:
                X0.append(l[0]); X1.append(l[2]); Y.append(s["model_err"]); src.append(1); grp.append(g)
    return np.stack(X0), np.stack(X1), np.asarray(Y, np.float32), np.asarray(src), np.asarray(grp)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="eval run names (under runs/pusht/eval)")
    p.add_argument("--name", required=True)
    p.add_argument("--hindsight", action="store_true")
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")

    dirs = [RUNS / "eval" / r for r in a.runs]
    z0, z1, y, src, grp = load_segments(dirs, a.hindsight)
    n = len(y)
    groups = np.unique(grp)
    val_groups = rng.choice(groups, size=max(1, len(groups) // 10), replace=False)
    in_val = np.isin(grp, val_groups)            # hold out whole episodes (no hindsight twins leak)
    tr = np.nonzero(~in_val)[0]
    va = np.nonzero(in_val & (src == 0))[0]      # validate on real attempts only
    Z0, Z1 = torch.tensor(z0, device=dev), torch.tensor(z1, device=dev)
    Y = torch.log1p(torch.tensor(y, device=dev))
    model = KappaEnsemble(n=a.members).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    boots = [torch.tensor(rng.choice(tr, size=len(tr), replace=True), device=dev) for _ in range(a.members)]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        loss = 0.0
        for m, b in enumerate(boots):
            i = b[torch.randint(0, len(b), (512,), device=dev)]
            loss = loss + (model.members[m](Z0[i], Z1[i]) - Y[i]).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        vi = torch.tensor(va, device=dev)
        pred = model(Z0[vi], Z1[vi]).mean(0).cpu().numpy()
        true = Y[vi].cpu().numpy()
    from scipy.stats import spearmanr
    rho = float(spearmanr(pred, true).correlation) if len(va) > 3 else float("nan")
    mse = float(np.mean((pred - true) ** 2))
    base = float(np.mean((true.mean() - true) ** 2))
    out = RUNS / "kappa" / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "args": vars(a)}, out / "kappa.pt")
    rep = dict(args=vars(a), n_pairs=n, n_real=int((src == 0).sum()), n_val=len(va),
               val_spearman=rho, val_mse_log=mse, val_mse_log_const=base, sec=time.time() - t0)
    write_json(out / "report.json", rep)
    print("KAPPA_DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
