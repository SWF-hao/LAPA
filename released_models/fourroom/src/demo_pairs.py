#!/usr/bin/env python3
"""Demonstrator (offline-data) transitions in the units of the agent's segments.

For random windows (episode, t) of a FourRoom HDF5 file: frames t, t+5, t+10 and the 10 recorded actions,
normalised with the checkpoint's own action statistics and grouped into the two level-1 action blocks.
Writes, per window: e1_0, e1_1 (level-1 latents at t, t+10), e2_0, e2_1 (level-2), fh (level-2 prediction for the
demonstrator's own macro action), pred1/pred2 (level-1 model's 2-block rollout of the demonstrator actions, in level-1
and projected to level-2 space), act (20-d blocks).
Used for: the gap denominators (f_H and level-1 error on demonstrator transitions), Phi trained on demonstrator data,
and level-1 adaptation on demonstrator data (the two data-source controls).
"""
import argparse
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (Blosc filters)
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import (ENV_IMG, PROPRIO_ENVS, action_scaler, encode_pixels, fh_predict, l1_rollout,  # noqa: E402
                       load_hjepa, proprio_of, to_level2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--model-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--model", default="hjepa_l2")
    ap.add_argument("--env", default="fourroom")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--per-episode", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift", type=int, default=0, help="action alignment check: use actions a[t+shift : t+shift+10]")
    ap.add_argument("--out", required=True, help="output pattern with {seed}")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    models = {s: load_hjepa(s, model=a.model, env=a.env) for s in a.model_seeds}
    scal = {s: action_scaler(m) for s, m in models.items()}
    f = h5py.File(a.h5, "r")
    off, ln = f["ep_offset"][:], f["ep_len"][:]
    eps = rng.permutation(len(ln))
    n_ep = min(len(eps), int(np.ceil(a.n / a.per_episode)))
    eps = eps[:n_ep][a.shard::a.n_shards]
    n_target = int(np.ceil(a.n / a.n_shards))
    keys = ("e1_0", "e1_1", "e2_0", "e2_1", "fh", "pred1", "pred2", "act")
    accs = {s: {k: [] for k in keys} for s in models}
    meta = {"ep": [], "t": []}
    for e in eps:
        o, L = int(off[e]), int(ln[e])
        hi = L - 11 - max(0, a.shift)
        if hi <= max(0, -a.shift):
            continue
        ts = np.sort(rng.choice(np.arange(max(0, -a.shift), hi), size=min(a.per_episode, hi), replace=False))
        need = np.unique(np.concatenate([ts, ts + 5, ts + 10]))
        lo, hi2 = int(need.min()), int(need.max()) + 1
        pix = f["pixels"][o + lo:o + hi2]                # only the 100-frame chunks that hold the windows
        act = f["action"][o:o + L].astype(np.float32)
        frames = np.stack([pix[ts - lo], pix[ts + 5 - lo], pix[ts + 10 - lo]], 1)      # (k, 3, H, W, C)
        raw = np.stack([act[t + a.shift:t + a.shift + 10] for t in ts])  # (k, 10, 2)
        ok = np.isfinite(raw).all((1, 2))
        if not ok.any():
            continue
        frames, raw, ts = frames[ok], raw[ok], ts[ok]
        for sd, m in models.items():
            mean, std = scal[sd]
            blocks = ((raw - mean) / std).reshape(len(ts), 2, 5 * raw.shape[-1])
            prop = None
            if a.env in PROPRIO_ENVS:
                idx = np.stack([ts, ts + 5, ts + 10], 1).reshape(-1)
                prop = proprio_of(m, f, o, idx)
            with torch.no_grad():
                e1 = encode_pixels(m, frames.reshape(-1, *frames.shape[2:]), img=ENV_IMG[a.env],
                                   proprio=prop).view(len(ts), 3, -1)
                b = torch.tensor(blocks, device="cuda")
                b3 = torch.cat([b, torch.zeros_like(b[:, :1])], 1)
                e2_0, fh, e2_1 = fh_predict(m, e1, b3)
                seq = l1_rollout(m, e1[:, 0], b)
                p2 = to_level2(m, seq)[:, 1]
            for k, v in (("e1_0", e1[:, 0]), ("e1_1", e1[:, 2]), ("e2_0", e2_0), ("e2_1", e2_1), ("fh", fh),
                         ("pred1", seq[:, 2]), ("pred2", p2), ("act", b.reshape(len(ts), -1))):
                accs[sd][k].append(v.float().cpu().numpy())
        meta["ep"].append(np.full(len(ts), e))
        meta["t"].append(ts)
        if sum(len(x) for x in meta["t"]) >= n_target:
            break
    sq = lambda x, y: ((x - y) ** 2).sum(-1)  # noqa: E731
    for sd, acc in accs.items():
        out = {k: np.concatenate(v) for k, v in acc.items()}
        out.update({k: np.concatenate(v) for k, v in meta.items()})
        path = Path(a.out.format(seed=sd))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
        print("DEMO_DONE", path, "n", len(out["t"]), "fh_err mean %.2f med %.2f" % (sq(out["fh"], out["e2_1"]).mean(),
              np.median(sq(out["fh"], out["e2_1"]))), "l1_err(L2) mean %.2f" % sq(out["pred2"], out["e2_1"]).mean(),
              "stay %.2f" % sq(out["e2_0"], out["e2_1"]).mean(), "sec %.0f" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
