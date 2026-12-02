#!/usr/bin/env python3
"""Train the HWM-style high level (macro encoder + long-horizon predictor) on the
frozen-LeWM latent cache of the PushT expert data (train split only)."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from ail_common import DATA, RUNS, episode_split, write_json
from hl_model import HighLevel


def load_cache(cache_dir: Path) -> dict[str, np.ndarray]:
    parts = [np.load(p) for p in sorted(cache_dir.glob("shard_*.npz"))]
    if len(parts) != 8:
        raise FileNotFoundError(f"expected 8 shards in {cache_dir}, found {len(parts)}")
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("z", "ep", "step", "state", "tok", "tokmask")}
    order = np.lexsort((d["step"], d["ep"]))
    return {k: v[order] for k, v in d.items()}


def episode_layout(ep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """position of each row inside its episode, and the episode length (in latents)."""
    _, first, counts = np.unique(ep, return_index=True, return_counts=True)
    inv = np.repeat(np.arange(len(first)), counts)
    pos = np.arange(len(ep)) - first[inv]
    return pos, counts[inv]


def windows(d, episodes: np.ndarray, K: int, M: int) -> tuple[np.ndarray, np.ndarray]:
    pos, n = episode_layout(d["ep"])
    meff = np.minimum(M, (n - 1 - pos) // K)
    keep = (meff >= 1) & np.isin(d["ep"], episodes)
    return np.nonzero(keep)[0], meff[keep]


def batch_loss(hl, Z, T, g, meff, K, M, noise, device):
    B = len(g)
    m_idx = torch.arange(1, M + 1, device=device)
    valid = m_idx[None, :] <= meff[:, None]                      # (B, M)
    tgt_rows = (g[:, None] + K * m_idx[None, :]).clamp(max=Z.shape[0] - 1)
    tgt = Z[tgt_rows]                                            # (B, M, D)
    tok_rows = (g[:, None, None] + K * (m_idx[None, :, None] - 1) + torch.arange(K, device=device)[None, None, :])
    tok_rows = tok_rows.clamp(max=T.shape[0] - 1)
    toks = T[tok_rows]                                           # (B, M, K, 10)
    U = torch.zeros(B, M, hl.config["u_dim"], device=device)
    U[valid] = hl.enc(toks[valid])
    z0 = Z[g]
    if noise > 0:
        z0 = z0 + noise * torch.randn_like(z0)
    pred = hl.rollout(z0, U)                                     # free rollout
    err = (pred - tgt).pow(2).mean(-1)                           # (B, M)
    loss = (err * valid).sum() / valid.sum()
    per_m = [(err[:, m][valid[:, m]].mean().item() if valid[:, m].any() else float("nan")) for m in range(M)]
    copy = [((z0 - tgt[:, m]).pow(2).mean(-1)[valid[:, m]].mean().item() if valid[:, m].any() else float("nan"))
            for m in range(M)]
    return loss, per_m, copy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--k-blocks", type=int, default=5)
    p.add_argument("--m-steps", type=int, default=3)
    p.add_argument("--u-dim", type=int, default=8)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-at", type=int, default=0, help="stop early at this step (LR schedule still spans --steps)")
    p.add_argument("--cache", type=Path, default=DATA / "cache")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda")
    out = RUNS / "hl" / a.name
    out.mkdir(parents=True, exist_ok=True)
    d = load_cache(a.cache)
    n_eps = int(d["ep"].max()) + 1
    train_eps, eval_eps = episode_split(n_eps)
    K, M = a.k_blocks, a.m_steps
    tr_g, tr_m = windows(d, train_eps, K, M)
    ev_g, ev_m = windows(d, eval_eps, K, M)
    rng = np.random.default_rng(a.seed + 1)
    sel = rng.choice(len(ev_g), size=min(20000, len(ev_g)), replace=False)
    ev_g, ev_m = ev_g[sel], ev_m[sel]
    print(f"latents {len(d['z'])}, train windows {len(tr_g)}, eval windows {len(ev_g)}", flush=True)

    Z = torch.tensor(d["z"], dtype=torch.float32, device=dev)
    T = torch.tensor(d["tok"], dtype=torch.float32, device=dev)
    tr_g_t, tr_m_t = torch.tensor(tr_g, device=dev), torch.tensor(tr_m, device=dev)
    ev_g_t, ev_m_t = torch.tensor(ev_g, device=dev), torch.tensor(ev_m, device=dev)

    hl = HighLevel(k_blocks=K, u_dim=a.u_dim, hidden=a.hidden, depth=a.depth, token_dim=int(T.shape[1])).to(dev)
    opt = torch.optim.AdamW(hl.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    log, best, t0 = [], float("inf"), time.time()
    for step in range(1, a.steps + 1):
        hl.train()
        i = torch.randint(0, len(tr_g_t), (a.batch,), device=dev)
        loss, _, _ = batch_loss(hl, Z, T, tr_g_t[i], tr_m_t[i], K, M, a.noise, dev)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hl.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == a.steps:
            hl.eval()
            with torch.no_grad():
                tot, per, cp, nb = 0.0, np.zeros(M), np.zeros(M), 0
                for s in range(0, len(ev_g_t), 4096):
                    l_, pm, cm = batch_loss(hl, Z, T, ev_g_t[s:s + 4096], ev_m_t[s:s + 4096], K, M, 0.0, dev)
                    tot += l_.item(); per += np.nan_to_num(pm); cp += np.nan_to_num(cm); nb += 1
            rec = dict(step=step, train_loss=loss.item(), eval_loss=tot / nb, eval_per_m=(per / nb).tolist(),
                       copy_per_m=(cp / nb).tolist(), sec=time.time() - t0)
            log.append(rec)
            print(rec, flush=True)
            if rec["eval_loss"] < best:
                best = rec["eval_loss"]
                torch.save({"config": hl.config, "state_dict": hl.state_dict(), "step": step, "args": vars(a) | {"cache": str(a.cache)}},
                           out / "hl.pt")
            if a.stop_at and step >= a.stop_at:
                break
    write_json(out / "train_log.json", {"args": vars(a) | {"cache": str(a.cache)}, "log": log, "best_eval_loss": best})
    print("TRAIN_DONE", best, flush=True)


if __name__ == "__main__":
    main()
