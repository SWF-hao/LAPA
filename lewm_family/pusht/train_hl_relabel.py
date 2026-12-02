#!/usr/bin/env python3
"""Baseline (ICML extension): HIRO-style relabelled high level.

Instead of learning a separate landing model Phi, re-train the high-level dynamics f_H itself on the agent's
own executions. Every fully executed practice segment gives a relabelled transition
    (z_t, u = enc(a*_{1:5})) -> z_real,
i.e. the macro action is the one the agent actually executed and the target is where it actually landed.
The macro encoder (and its BatchNorm statistics, which define the planner's search space u ~ N(0, I)) stays
frozen; the predictor is fine-tuned on these pairs mixed 1:1 with demonstrator windows (free M-step rollouts,
exactly the original objective) to limit forgetting. The checkpoint with the lowest landing error on held-out
practice episodes is kept, so the baseline gets its best shot.

The planner then COMMANDS and PREDICTS with the relabelled model (no Phi). This tests whether making f_H model
the agent is enough, or whether commanding (f_H) and predicting the landing (Phi) must be decoupled.
Usage: train_hl_relabel.py --name h0_hlRelabel_r0 --hl <hl_final.pt> --runs <practice runs...>
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ail_common import DATA, RUNS, episode_split, write_json
from hl_model import load_high_level
from train_hl import batch_loss, load_cache, windows


def load_agent(run_dirs):
    Z0, PL, ZR, grp = [], [], [], []
    for ri, d in enumerate(run_dirs):
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)
        plans = np.load(d / "segment_plans.npy").astype(np.float32)
        segs = [(ei, s) for ei, rec in enumerate(res["records"]) for s in rec["segments"]]
        assert len(segs) == len(lat) == len(plans), d
        for (ei, s), l, q in zip(segs, lat, plans):
            if not s["full"]:
                continue
            Z0.append(l[0]); ZR.append(l[2]); PL.append(q); grp.append(ri * 100_000 + ei)
    return np.stack(Z0), np.stack(PL), np.stack(ZR), np.asarray(grp)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--hl", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--agent-frac", type=float, default=0.5)
    p.add_argument("--m-steps", type=int, default=3)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")

    hl = load_high_level(a.hl, dev)
    hl.requires_grad_(False)
    hl.pred.requires_grad_(True)
    K = hl.config["k_blocks"]

    z0, pl, zr, grp = load_agent([RUNS / "eval" / r for r in a.runs])
    groups = np.unique(grp)
    vg = rng.choice(groups, size=max(1, len(groups) // 10), replace=False)
    va = np.isin(grp, vg)
    tr_i, va_i = np.nonzero(~va)[0], np.nonzero(va)[0]
    Z0, PL, ZR = (torch.tensor(x, device=dev) for x in (z0, pl, zr))
    with torch.no_grad():
        hl.enc.eval()
        U = torch.cat([hl.enc(PL[i:i + 4096]) for i in range(0, len(PL), 4096)])   # frozen macro encoder
    tr_t, va_t = torch.tensor(tr_i, device=dev), torch.tensor(va_i, device=dev)

    c = load_cache(DATA / "cache")
    train_eps, _ = episode_split(int(c["ep"].max()) + 1)
    g, meff = windows(c, train_eps, K, a.m_steps)
    EZ = torch.tensor(c["z"], dtype=torch.float32, device=dev)
    ET = torch.tensor(c["tok"], dtype=torch.float32, device=dev)
    g_t, m_t = torch.tensor(g, device=dev), torch.tensor(meff, device=dev)

    def val_err():
        hl.eval()
        with torch.no_grad():
            pr = hl.pred(Z0[va_t], U[va_t])
            return float((pr - ZR[va_t]).pow(2).sum(-1).mean())

    def val_err_demo():
        hl.eval()
        with torch.no_grad():
            i = torch.arange(0, len(g_t), max(1, len(g_t) // 20000), device=dev)
            l_, _, _ = batch_loss(hl, EZ, ET, g_t[i], m_t[i], K, a.m_steps, 0.0, dev)
            return float(l_)

    opt = torch.optim.AdamW(hl.pred.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    na = int(a.batch * a.agent_frac)
    out = RUNS / "hl" / a.name
    out.mkdir(parents=True, exist_ok=True)
    e0, d0 = val_err(), val_err_demo()
    best, best_step, log, t0 = e0, 0, [dict(step=0, val_agent_landing=e0, val_demo_loss=d0)], time.time()
    torch.save({"config": hl.config, "state_dict": hl.state_dict(), "step": 0}, out / "hl_final.pt")
    for step in range(1, a.steps + 1):
        hl.pred.train()
        ia = tr_t[torch.randint(0, len(tr_t), (na,), device=dev)]
        la = (hl.pred(Z0[ia], U[ia]) - ZR[ia]).pow(2).mean(-1).mean()
        ie = torch.randint(0, len(g_t), (a.batch - na,), device=dev)
        ld, _, _ = batch_loss(hl, EZ, ET, g_t[ie], m_t[ie], K, a.m_steps, a.noise, dev)
        loss = a.agent_frac * la + (1 - a.agent_frac) * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hl.pred.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == a.steps:
            e, d = val_err(), val_err_demo()
            log.append(dict(step=step, train_agent=la.item(), train_demo=ld.item(), val_agent_landing=e,
                            val_demo_loss=d, sec=time.time() - t0))
            print(log[-1], flush=True)
            if e < best:
                best, best_step = e, step
                torch.save({"config": hl.config, "state_dict": hl.state_dict(), "step": step}, out / "hl_final.pt")
    rep = dict(args=vars(a) | {"hl": str(a.hl)}, n_agent=len(z0), n_val=len(va_i), init_val_agent_landing=e0,
               best_val_agent_landing=best, best_step=best_step, init_val_demo_loss=d0, log=log)
    write_json(out / "report.json", rep)
    print("RELABEL_DONE", json.dumps({k: v for k, v in rep.items() if k != "log"}), flush=True)


if __name__ == "__main__":
    main()
