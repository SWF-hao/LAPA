#!/usr/bin/env python3
"""Dynamics-only agent-in-the-loop baseline (AdaJEPA / SimDist style).

Fine-tunes the LeWM predictor + action encoder (encoder/projector frozen) on the
agent's own executed 25-step segments, mixed 50/50 with expert replay windows
to avoid forgetting.  Objective = the planner's own use of the model: terminal
latent SSE after rolling out 5 action tokens from the current-frame embedding."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ail_common import DATA, HF_DIR, RUNS, episode_split, load_world_model, write_json
from train_hl import load_cache, episode_layout

HIST = 3


def rollout_terminal(wm, z0: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Differentiable copy of the public get_cost rollout: z0 (B,D), cand (B,H,10) -> (B,D)."""
    embs, acts = [z0], [cand[:, 0]]
    for step in range(1, cand.shape[1]):
        L = min(HIST, len(embs), len(acts))
        e = torch.stack(embs[-L:], 1)
        a = wm.action_encoder(torch.stack(acts[-L:], 1))
        embs.append(wm.predict(e, a)[:, -1])
        acts.append(cand[:, step])
    L = min(HIST, len(embs), len(acts))
    e = torch.stack(embs[-L:], 1)
    a = wm.action_encoder(torch.stack(acts[-L:], 1))
    return wm.predict(e, a)[:, -1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--agent-frac", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    wm = load_world_model(dev)
    for mod in (wm.predictor, wm.action_encoder, wm.pred_proj):
        mod.requires_grad_(True)
    # fine-tune in eval mode: pred_proj contains BatchNorm (keep its running statistics, as used
    # by the planner) and dropout stays off, so the loss is exactly the planner-time model error
    wm.eval()

    # agent segments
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
    # expert replay windows (train split): 5-token windows inside an episode
    c = load_cache(DATA / "cache")
    pos, n = episode_layout(c["ep"])
    train_eps, _ = episode_split(int(c["ep"].max()) + 1)
    ok = ((n - 1 - pos) >= 5) & np.isin(c["ep"], train_eps)
    g = np.nonzero(ok)[0]
    EZ = torch.tensor(c["z"], dtype=torch.float32, device=dev)
    ET = torch.tensor(c["tok"], dtype=torch.float32, device=dev)
    g_t = torch.tensor(g, device=dev)

    params = [p_ for m in (wm.predictor, wm.action_encoder, wm.pred_proj) for p_ in m.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    na = int(a.batch * a.agent_frac)
    t0, log = time.time(), []
    for step in range(1, a.steps + 1):
        ia = torch.randint(0, len(Z0), (na,), device=dev)
        ie = g_t[torch.randint(0, len(g_t), (a.batch - na,), device=dev)]
        rows = ie[:, None] + torch.arange(5, device=dev)[None]
        z0 = torch.cat([Z0[ia], EZ[ie]])
        cand = torch.cat([PL[ia], ET[rows]])
        tgt = torch.cat([ZR[ia], EZ[ie + 5]])
        pred = rollout_terminal(wm, z0, cand)
        err = (pred - tgt).pow(2).sum(-1)
        loss = err.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 500 == 0 or step == 1:
            rec = dict(step=step, loss=loss.item(), agent_err=err[:na].mean().item(), expert_err=err[na:].mean().item(),
                       sec=time.time() - t0)
            log.append(rec)
            print(rec, flush=True)
    out = RUNS / "l1ft" / a.name
    out.mkdir(parents=True, exist_ok=True)
    wm.eval()
    torch.save(wm.state_dict(), out / "weights.pt")
    (out / "config.json").write_text((HF_DIR / "config.json").read_text())
    write_json(out / "report.json", dict(args=vars(a), n_agent=len(Z0), log=log))
    print("L1FT_DONE", out, flush=True)


if __name__ == "__main__":
    main()
