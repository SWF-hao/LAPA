#!/usr/bin/env python3
"""Latent geometry of a LeWM checkpoint: latent squared distance between single-frame embeddings vs. state distance,
plus the typical displacement per model step (5 env steps). Usage: AIL_DOMAIN=<dom> latent_geom.py <pos_key> [ckpt_dir]"""
import os
import sys

sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
import h5py  # noqa: E402
import hdf5plugin  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pathlib import Path  # noqa: E402

from ail_common import HDF5, encode_frames, load_world_model  # noqa: E402
from encode_cache import episode_index  # noqa: E402

key = sys.argv[1]
dev = torch.device("cuda")
wm = load_world_model(dev) if len(sys.argv) < 3 else load_world_model(dev, Path(sys.argv[2]))
h5 = h5py.File(HDF5, "r")
L, O = episode_index(h5)
P = np.asarray(h5[key][:], np.float64)[:, :2]
rng = np.random.default_rng(0)
# step displacement per 5 env steps within episodes
eps = rng.choice(len(L), 200, replace=False)
d5 = [np.linalg.norm(P[O[e] + t + 5] - P[O[e] + t]) for e in eps for t in range(0, int(L[e]) - 6, 7)]
print(os.environ.get("AIL_DOMAIN"), "median |dpos| per 5 steps", round(float(np.median(d5)), 3),
      "pos range", P.min(0).round(1), P.max(0).round(1))
idx = np.sort(rng.choice(P.shape[0], 400, replace=False))
fr = np.stack([h5["pixels"][int(j)] for j in idx])
zz = encode_frames(wm, fr, dev).float()
D = torch.cdist(zz, zz).pow(2).cpu().numpy()
X = np.linalg.norm(P[idx][:, None] - P[idx][None], axis=-1)
iu = np.triu_indices(len(idx), 1)
print("embedding var per dim (mean)", round(float(zz.var(0).mean()), 3), "2*sum var", round(float(2 * zz.var(0).sum()), 1))
qs = np.quantile(X[iu], [0, .02, .05, .1, .2, .35, .5, .75, 1.0])
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (X[iu] >= lo) & (X[iu] < hi)
    print(f"pos dist [{lo:7.2f},{hi:7.2f}): n {m.sum():5d} latent sqdist {D[iu][m].mean():8.1f} sd {D[iu][m].std():7.1f}")
# same episode, increasing time lag (smoothness along trajectories)
for lag in (1, 2, 5, 10, 25, 50):
    ds, xs = [], []
    for e in eps[:60]:
        if L[e] <= lag + 1:
            continue
        t = int(rng.integers(0, int(L[e]) - lag))
        a, b = O[e] + t, O[e] + t + lag
        z = encode_frames(wm, np.stack([h5["pixels"][int(a)], h5["pixels"][int(b)]]), dev).float()
        ds.append(float((z[0] - z[1]).pow(2).sum())); xs.append(float(np.linalg.norm(P[a] - P[b])))
    if ds:
        print(f"lag {lag:3d}: |dpos| {np.mean(xs):7.2f} latent sqdist {np.mean(ds):8.1f}")
print("GEOM_DONE")
