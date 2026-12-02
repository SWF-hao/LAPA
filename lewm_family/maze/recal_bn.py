#!/usr/bin/env python3
"""Recompute the BatchNorm running statistics of a trained LeWM checkpoint on training windows (SWA-style
'bn_update'): every BatchNorm layer (in the projector and the prediction projector) is reset and accumulates the exact
population mean/variance (momentum=None) over N training windows, with only the BatchNorm layers in train mode (no
dropout), so eval-mode forward passes - as used by the planner - see statistics of the final network. Weights are
unchanged. The previous weights are kept as weights_prebn.pt.
Needed for PointMaze: its frames differ only in the agent's position, so the exponential running statistics lag the
encoder during training (eval-mode next-embedding error ~30x the batch-statistics error at 5k steps).
Usage: recal_bn.py --h5 pointmaze.h5 --ckpt hf_pointmaze [--batches 300] ; prints RECAL_DONE"""
import os
import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/scene")
import train_lewm as T  # noqa: E402
from hydra.utils import instantiate  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--batches", type=int, default=300)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--dry", action="store_true", help="report only, do not overwrite weights.pt")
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
        for i in range(0, len(idx), a.batch):
            items = [ds[int(j)] for j in idx[i:i + a.batch]]
            yield torch.stack([x[0] for x in items]), torch.stack([x[1] for x in items])

    def fwd(pix, act):
        pix = pix.to(dev).permute(0, 1, 4, 2, 3).float().div_(255.0)
        pix = (pix - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, pred = sm(pix, act.to(dev))
        return (pred.float() - emb[:, T.NPRED:].float()).pow(2).mean().item()

    @torch.no_grad()
    def val_err(n=2048):
        model.eval()
        return float(np.mean([fwd(px, ac) for px, ac in batches(va, n, 0)]))

    before = val_err()
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                     # cumulative average = exact population statistics
        m.train()
    with torch.no_grad():
        for px, ac in batches(tr, a.batches * a.batch, 1):
            fwd(px, ac)
    for m in bns:
        m.momentum = 0.1
    after = val_err()
    with torch.no_grad():
        model.train()
        for m in model.modules():             # batch-statistics reference (dropout off)
            if isinstance(m, torch.nn.Dropout):
                m.eval()
        ref = float(np.mean([fwd(px, ac) for px, ac in batches(va, 2048, 0)]))
    print(json.dumps(dict(bn_layers=len(bns), val_eval_before=before, val_eval_after=after, val_batchstats=ref)), flush=True)
    if not a.dry:
        shutil.copy(ck / "weights.pt", ck / "weights_prebn.pt")
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(sd, ck / "weights.tmp")
        (ck / "weights.tmp").replace(ck / "weights.pt")
        (ck / "recal_bn.json").write_text(json.dumps(dict(batches=a.batches, batch=a.batch, val_eval_before=before,
                                                          val_eval_after=after, val_batchstats=ref), indent=1))
    print("RECAL_DONE", ck, flush=True)


if __name__ == "__main__":
    main()
