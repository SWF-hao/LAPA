"""One-macro-step landing error of the high level on EXPERT transitions, train split vs held-out split.

The high level predicts z_{t+25} from (z_t, expert macro action). Its error on the expert's own landings is the
offline reference against which the agent's landing error (on held-out agent segments) is compared. The paper's
comparison must use held-out expert episodes, since the high level was trained on the train split.
Also reports the "agent stays put" and HWM-assumption errors on the same pairs for scale.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ail_common import DATA, RUNS, episode_split, write_json
from hl_model import load_high_level
from train_hl import episode_layout, load_cache


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--hl", default=str(RUNS / "hl" / "hl_k5_u8_m3" / "hl_final.pt"))
    p.add_argument("--out", default=str(RUNS / "analysis" / "hl_expert_landing.json"))
    a = p.parse_args()
    dev = "cuda"
    c = load_cache(DATA / "cache")
    pos, cnt = episode_layout(c["ep"])
    train_eps, eval_eps = episode_split(int(c["ep"].max()) + 1)
    hl = load_high_level(a.hl, dev)
    Z = torch.tensor(c["z"], dtype=torch.float32, device=dev)
    T = torch.tensor(c["tok"], dtype=torch.float32, device=dev)
    out = {}
    for name, eps in (("train_split", train_eps), ("heldout_split", eval_eps)):
        g = np.nonzero(((cnt - 1 - pos) >= 5) & np.isin(c["ep"], eps))[0]
        g = np.random.default_rng(0).choice(g, size=min(a.n, len(g)), replace=False)
        gt = torch.tensor(g, device=dev)
        err, stay = [], []
        with torch.no_grad():
            for i in range(0, len(gt), 4096):
                b = gt[i:i + 4096]
                rows = b[:, None] + torch.arange(5, device=dev)[None]
                pred = hl.pred(Z[b], hl.enc(T[rows]))
                err.append((pred - Z[b + 5]).pow(2).sum(-1).cpu())
                stay.append((Z[b] - Z[b + 5]).pow(2).sum(-1).cpu())
        e, s = torch.cat(err).numpy(), torch.cat(stay).numpy()
        out[name] = dict(n=int(len(e)), n_episodes=int(len(np.unique(c["ep"][g]))),
                         hl_mean=float(e.mean()), hl_median=float(np.median(e)),
                         stay_mean=float(s.mean()), stay_median=float(np.median(s)))
        print(name, out[name], flush=True)
    write_json(Path(a.out), out)


if __name__ == "__main__":
    main()
