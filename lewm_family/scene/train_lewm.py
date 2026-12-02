#!/usr/bin/env python3
"""Train a LeWM world model on a new swm-format HDF5 dataset with the official LeWM recipe
(le-wm config/train/lewm.yaml + model/lewm.yaml): ViT-tiny/14 encoder at 224 px, 192-d CLS latent, 6-layer
autoregressive predictor over a 3-frame history, frameskip 5 (one action token = 5 primitive actions),
loss = next-embedding MSE + 0.09 * SIGReg(17 knots, 1024 projections), AdamW lr 5e-5 wd 1e-3, bf16, clip 1.0.
Differences to the official train.py, for robustness on this server only: a plain PyTorch loop (optionally DDP)
instead of stable-pretraining/Lightning, a step budget instead of epochs, and a 90/10 split by EPISODE (the
official script splits windows). Writes <out>/config.json + weights.pt in the format of the released HF
checkpoints (stable_worldmodel.wm.lewm.LeWM), so the evaluation code loads it unchanged.
Usage (1 GPU):  train_lewm.py --h5 scene_play.h5 --out hf_scene --action-dim 5 --steps 100000
       (DDP):   torchrun --nproc_per_node 2 train_lewm.py ... """
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, Dataset

HIST, NPRED, FS = 3, 1, 5
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def model_config(action_dim: int) -> dict:
    mlp = {"_target_": "stable_worldmodel.wm.lewm.module.MLP", "input_dim": 192, "output_dim": 192, "hidden_dim": 2048,
           "norm_fn": {"_target_": "torch.nn.BatchNorm1d", "_partial_": True}}
    return {
        "_target_": "stable_worldmodel.wm.lewm.LeWM",
        "encoder": {"_target_": "stable_pretraining.backbone.utils.vit_hf", "size": "tiny", "patch_size": 14,
                    "image_size": 224, "pretrained": False, "use_mask_token": False},
        "predictor": {"_target_": "stable_worldmodel.wm.lewm.module.Predictor", "num_frames": HIST, "input_dim": 192,
                      "hidden_dim": 192, "output_dim": 192, "depth": 6, "heads": 16, "mlp_dim": 2048, "dim_head": 64,
                      "dropout": 0.1, "emb_dropout": 0.0},
        "action_encoder": {"_target_": "stable_worldmodel.wm.lewm.module.Embedder", "input_dim": FS * action_dim,
                           "emb_dim": 192},
        "projector": dict(mlp), "pred_proj": dict(mlp),
    }


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regulariser (copied from le-wm module.py)."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):  # proj (T, B, D)
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class StepModule(nn.Module):
    """Forward pass of one LeWM training step as a module, so that DistributedDataParallel sees it (calling the
    wrapped model's methods directly would bypass DDP's gradient synchronisation)."""

    def __init__(self, wm):
        super().__init__()
        self.wm = wm

    def forward(self, pix, act):
        info = self.wm.encode({"pixels": pix, "action": act})
        emb, act_emb = info["emb"], info["act_emb"]
        pred = self.wm.predict(emb[:, :HIST], act_emb[:, :HIST])
        return emb, pred


class Windows(Dataset):
    def __init__(self, h5_path, episodes, lengths, offsets, a_mean, a_std):
        self.h5_path, self.h5 = h5_path, None
        span = (HIST + NPRED) * FS                      # 20 primitive steps -> 4 frames, 4 action tokens
        self.rows = np.concatenate([offsets[e] + np.arange(0, lengths[e] - span + 1) for e in episodes
                                    if lengths[e] >= span]).astype(np.int64)
        self.a_mean, self.a_std = a_mean.astype(np.float32), a_std.astype(np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.h5 is None:
            self.h5 = h5py.File(self.h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)
        r = int(self.rows[i])
        n = HIST + NPRED
        pix = np.stack([self.h5["pixels"][r + FS * k] for k in range(n)])            # (4, H, W, 3) uint8
        act = np.asarray(self.h5["action"][r:r + FS * n], np.float32)                # (20, A)
        act = np.nan_to_num((act - self.a_mean) / self.a_std).reshape(n, -1)         # (4, 5A)
        return torch.from_numpy(pix), torch.from_numpy(act)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--action-dim", type=int, required=True)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=128, help="per GPU")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--sigreg", type=float, default=0.09)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=3072)
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--max-episodes", type=int, default=0)
    a = p.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda")
    torch.manual_seed(a.seed + rank)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(a.h5, "r") as f:
        L, O = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
        act = np.asarray(f["action"][:], np.float64)
    act = act[np.isfinite(act).all(1)]
    a_mean, a_std = act.mean(0), np.maximum(act.std(0), 1e-12)   # population statistics, as ail_common.action_stats
    n_eps = len(L) if not a.max_episodes else min(len(L), a.max_episodes)
    with h5py.File(a.h5, "r") as f:
        grouped = "ep_demo" in f
    if grouped:     # LIBERO: same grouped split as ail_common.grouped_split (held-out demos AND their noisy replays)
        with h5py.File(a.h5, "r") as f:
            gid = f["ep_task"][:].astype(np.int64) * 10_000 + f["ep_demo"][:].astype(np.int64)
        groups = np.unique(gid)
        gp = np.random.default_rng(789).permutation(len(groups))
        held = set(groups[gp[int(np.floor(0.9 * len(groups))):]].tolist())
        ev_mask = np.array([g in held for g in gid])
        train_eps, val_eps = np.nonzero(~ev_mask)[0], np.nonzero(ev_mask)[0]
    else:
        perm = np.random.default_rng(789).permutation(n_eps)
        n_tr = int(np.floor(0.9 * n_eps))   # = evaluate_pusht_table_v2.split_episodes(seed=789, 0.9)
        train_eps, val_eps = np.sort(perm[:n_tr]), np.sort(perm[n_tr:])
    if rank == 0:
        (out / "split.json").write_text(json.dumps(dict(train=train_eps.tolist(), val=val_eps.tolist(),
                                                        action_mean=a_mean.tolist(), action_std=a_std.tolist())))
    tr = Windows(a.h5, train_eps, L, O, a_mean, a_std)
    va = Windows(a.h5, val_eps, L, O, a_mean, a_std)
    sampler = torch.utils.data.DistributedSampler(tr, seed=a.seed, drop_last=True) if ddp else None
    loader = DataLoader(tr, batch_size=a.batch, shuffle=sampler is None, sampler=sampler, num_workers=a.workers,
                        drop_last=True, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    vidx = np.random.default_rng(0).choice(len(va), size=min(4096, len(va)), replace=False)
    vloader = DataLoader(torch.utils.data.Subset(va, vidx), batch_size=a.batch, num_workers=4)

    from hydra.utils import instantiate
    cfg = model_config(a.action_dim)
    model = instantiate(cfg).to(dev)
    sig = SIGReg().to(dev)
    step_mod = StepModule(model)
    net = torch.nn.parallel.DistributedDataParallel(step_mod, device_ids=[dev.index]) if ddp else step_mod
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = max(1, a.steps // 100)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    mean, std = IMNET_MEAN.to(dev), IMNET_STD.to(dev)

    def losses(pix, act, train=True):
        pix = pix.to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        pix = (pix - mean) / std
        act = act.to(dev, non_blocking=True)
        m = net if train else step_mod
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, pred = m(pix, act)
            pred_loss = (pred.float() - emb[:, NPRED:].float()).pow(2).mean()
            sreg = sig(emb.float().transpose(0, 1))
        return pred_loss, sreg

    log, t0, step = [], time.time(), 0
    epoch = 0
    while step < a.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for pix, act in loader:
            model.train()
            pl, sr = losses(pix, act)
            loss = pl + a.sigreg * sr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if rank == 0 and (step % 500 == 0 or step == 1):
                print(dict(step=step, pred=round(pl.item(), 5), sigreg=round(sr.item(), 4), lr=sched.get_last_lr()[0],
                           sec=round(time.time() - t0)), flush=True)
            if rank == 0 and (step % a.val_every == 0 or step == a.steps):
                model.eval()
                with torch.no_grad():
                    vl = [losses(px, ac, train=False)[0].item() for px, ac in vloader]
                rec = dict(step=step, val_pred=float(np.mean(vl)), train_pred=pl.item(), sec=time.time() - t0)
                log.append(rec)
                print("VAL", rec, flush=True)
                sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(sd, out / "weights.tmp")
                (out / "weights.tmp").replace(out / "weights.pt")
                (out / "config.json").write_text(json.dumps(cfg, indent=4))
                (out / "train_log.json").write_text(json.dumps(dict(args=vars(a), log=log), indent=1))
            if step >= a.steps:
                break
        epoch += 1
    if rank == 0:
        (out / "DONE").write_text("ok")
        print("LEWM_DONE", out, flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
