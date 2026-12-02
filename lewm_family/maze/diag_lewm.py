#!/usr/bin/env python3
"""Diagnose a LeWM checkpoint's train/val gap: next-embedding MSE on train vs val windows, in eval mode (BN running
stats) and train mode (batch stats, no grad), plus embedding statistics. Usage: diag_lewm.py --h5 X --ckpt DIR --action-dim 2"""
import os
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, h5py, hdf5plugin  # noqa
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/scene")
import train_lewm as T
from hydra.utils import instantiate

p = argparse.ArgumentParser(); p.add_argument("--h5"); p.add_argument("--ckpt"); p.add_argument("--action-dim", type=int, default=2)
p.add_argument("--n", type=int, default=1024)
a = p.parse_args()
dev = torch.device("cuda")
ck = Path(a.ckpt)
split = json.loads((ck / "split.json").read_text())
with h5py.File(a.h5, "r") as f:
    L, O = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
am, asd = np.array(split["action_mean"]), np.array(split["action_std"])
tr = T.Windows(a.h5, np.array(split["train"]), L, O, am, asd)
va = T.Windows(a.h5, np.array(split["val"]), L, O, am, asd)
model = instantiate(json.loads((ck / "config.json").read_text())).to(dev)
model.load_state_dict(torch.load(ck / "weights.pt", map_location=dev))
sm = T.StepModule(model)
mean, std = T.IMNET_MEAN.to(dev), T.IMNET_STD.to(dev)

def batches(ds, n, seed):
    idx = np.random.default_rng(seed).choice(len(ds), size=min(n, len(ds)), replace=False)
    for i in range(0, len(idx), 128):
        items = [ds[int(j)] for j in idx[i:i + 128]]
        yield torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items])

@torch.no_grad()
def run(ds, train_mode):
    model.train(train_mode)
    out, embs = [], []
    for pix, act in batches(ds, a.n, 0):
        pix = pix.to(dev).permute(0, 1, 4, 2, 3).float().div_(255.0); pix = (pix - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, pred = sm(pix, act.to(dev))
        out.append((pred.float() - emb[:, T.NPRED:].float()).pow(2).mean().item()); embs.append(emb.float()[:, 0].cpu())
    E = torch.cat(embs)
    return float(np.mean(out)), float(E.std(0).mean()), float(E.std(0).min())

for name, ds in (("train", tr), ("val", va)):
    for mode in (False, True):
        l, s, smin = run(ds, mode)
        print(f"{name:5s} {'train-mode' if mode else 'eval-mode ':10s} pred_mse {l:.4f}  emb std mean {s:.3f} min {smin:.4f}")
