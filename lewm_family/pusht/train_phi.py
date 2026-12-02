#!/usr/bin/env python3
"""Fit the closed-loop outcome model Phi on the agent's own executed segments:
(z_t, target) -> z_real.  Validation holds out whole episodes and compares with
the HWM assumption (Phi = target) and the 'no progress' baseline (Phi = z_t)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ail_common import RUNS, write_json
from phi_model import PhiEnsemble


def load(run_dirs: list[Path], hindsight: bool, label: str = "real"):
    """label = real: the landing the agent reached (l[2]); model: the low-level planner's own predicted terminal
    latent for the same executed segment (l[3]), i.e. the landing imagined inside the offline low-level model under the
    same command and the same CEM budget (App. K.3)."""
    li = 2 if label == "real" else 3
    Z0, ZT, ZR, src, grp = [], [], [], [], []
    for ri, d in enumerate(run_dirs):
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)   # z_t, target, z_real, term_pred
        segs = [(ei, s) for ei, rec in enumerate(res["records"]) for s in rec["segments"]]
        assert len(segs) == len(lat), d
        for (ei, s), l in zip(segs, lat):
            if not s["full"]:
                continue
            g = ri * 100_000 + ei
            Z0.append(l[0]); ZT.append(l[1]); ZR.append(l[li]); src.append(0); grp.append(g)
            if hindsight:   # had the agent aimed exactly where it landed, it would (approximately) land there
                Z0.append(l[0]); ZT.append(l[li]); ZR.append(l[li]); src.append(1); grp.append(g)
    return (np.stack(Z0), np.stack(ZT), np.stack(ZR), np.asarray(src), np.asarray(grp))


@torch.no_grad()
def load_expert(n: int, hindsight: bool, hl_path: Path, seed: int, device):
    """CONTROL: the same (z_t, target) -> landing regression, but from expert data only.
    target = the high level's prediction for the expert's own macro action,
    landing = the latent the expert actually reached 5 tokens later (train split)."""
    from ail_common import DATA, episode_split
    from hl_model import load_high_level
    from train_hl import episode_layout, load_cache
    c = load_cache(DATA / "cache")
    pos, cnt = episode_layout(c["ep"])
    train_eps, _ = episode_split(int(c["ep"].max()) + 1)
    g = np.nonzero(((cnt - 1 - pos) >= 5) & np.isin(c["ep"], train_eps))[0]
    g = np.random.default_rng(seed + 123).choice(g, size=min(n, len(g)), replace=False)
    hl = load_high_level(hl_path, device)
    Z = torch.tensor(c["z"], dtype=torch.float32, device=device)
    T = torch.tensor(c["tok"], dtype=torch.float32, device=device)
    gt = torch.tensor(g, device=device)
    rows = gt[:, None] + torch.arange(5, device=device)[None]
    z0, zr = Z[gt], Z[gt + 5]
    zt = torch.cat([hl.pred(z0[i:i + 4096], hl.enc(T[rows[i:i + 4096]])) for i in range(0, len(gt), 4096)])
    z0, zt, zr = (x.cpu().numpy() for x in (z0, zt, zr))
    ep = c["ep"][g]
    src, grp = np.zeros(len(g), int), ep.astype(np.int64)
    if hindsight:
        z0, zt, zr = np.concatenate([z0, z0]), np.concatenate([zt, zr]), np.concatenate([zr, zr])
        src, grp = np.concatenate([src, np.ones_like(src)]), np.concatenate([grp, grp])
    return z0, zt, zr, src, grp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--name", required=True)
    p.add_argument("--hindsight", action="store_true")
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--no-residual", action="store_true", help="ablation: predict the landing directly")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source", choices=["agent", "expert"], default="agent")
    p.add_argument("--label", choices=["real", "model"], default="real",
                   help="regression target: real landing (paper) or the low level's predicted landing (App. K.3)")
    p.add_argument("--n-expert", type=int, default=3821)
    p.add_argument("--hl", type=Path, default=RUNS / "hl" / "hl_k5_u8_m3" / "hl_final.pt")
    p.add_argument("--xeval-runs", nargs="*", default=[],
                   help="held-out AGENT runs: how well does this Phi predict where the agent actually lands?")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    if a.source == "agent":
        z0, zt, zr, src, grp = load([RUNS / "eval" / r for r in a.runs], a.hindsight, a.label)
    else:
        z0, zt, zr, src, grp = load_expert(a.n_expert, a.hindsight, a.hl, a.seed, dev)
    groups = np.unique(grp)
    vg = rng.choice(groups, size=max(1, len(groups) // 10), replace=False)
    in_val = np.isin(grp, vg)
    tr, va = np.nonzero(~in_val)[0], np.nonzero(in_val & (src == 0))[0]
    Z0, ZT, ZR = (torch.tensor(x, device=dev) for x in (z0, zt, zr))
    model = (PhiEnsemble(n=a.members, residual=False) if a.no_residual else PhiEnsemble(n=a.members)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    boots = [torch.tensor(rng.choice(tr, size=len(tr), replace=True), device=dev) for _ in range(a.members)]
    t0 = time.time()
    for step in range(1, a.steps + 1):
        loss = 0.0
        for m, b in enumerate(boots):
            i = b[torch.randint(0, len(b), (512,), device=dev)]
            loss = loss + (model.members[m](Z0[i], ZT[i]) - ZR[i]).pow(2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        vi = torch.tensor(va, device=dev)
        pred, spread = model.land(Z0[vi], ZT[vi])
        err = (pred - ZR[vi]).pow(2).sum(-1)
        err_hwm = (ZT[vi] - ZR[vi]).pow(2).sum(-1)       # HWM: lands on the subgoal
        err_stay = (Z0[vi] - ZR[vi]).pow(2).sum(-1)      # does not move
        corr = float(np.corrcoef(spread.cpu().numpy(), err.cpu().numpy())[0, 1])
    out = RUNS / "phi" / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "args": vars(a) | {"hl": str(a.hl)}},
               out / "phi.pt")
    rep = dict(args=vars(a) | {"hl": str(a.hl)}, n_pairs=len(z0), n_val=len(va),
               val_landing_err_phi=float(err.mean()), val_landing_err_hwm=float(err_hwm.mean()),
               val_landing_err_stay=float(err_stay.mean()),
               val_landing_err_phi_median=float(err.median()), val_landing_err_hwm_median=float(err_hwm.median()),
               val_spread_err_corr=corr, sec=time.time() - t0)
    if a.xeval_runs:
        x0, xt, xr, xs, _ = load([RUNS / "eval" / r for r in a.xeval_runs], hindsight=False)
        with torch.no_grad():
            X0, XT, XR = (torch.tensor(v, device=dev) for v in (x0, xt, xr))
            pr = torch.cat([model.land(X0[i:i + 4096], XT[i:i + 4096])[0] for i in range(0, len(X0), 4096)])
            e_phi = (pr - XR).pow(2).sum(-1)
            e_hwm = (XT - XR).pow(2).sum(-1)
        rep.update(xeval_n=len(x0), xeval_err_phi=float(e_phi.mean()), xeval_err_hwm=float(e_hwm.mean()),
                   xeval_err_phi_median=float(e_phi.median()), xeval_err_hwm_median=float(e_hwm.median()))
    write_json(out / "report.json", rep)
    print("PHI_DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
