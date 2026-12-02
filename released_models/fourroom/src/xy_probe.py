#!/usr/bin/env python3
"""Position probe for failure analysis in physical units (pixels of the 224 x 224 FourRoom world).

Per model seed: two small MLPs, level-1 latent -> agent (x, y) and level-2 latent -> (x, y), trained on the expert
frames of the practice task files (pixels + xy; P75 / P100 shards 0-3) and validated on expert frames of evaluation
task files (E75, X3_85 shard 0). Then every finished run of the seed is decoded: for each recorded 10-step segment
  xy0, xy1   agent position at the start / end of the segment (from the level-1 latents of the real observations)
  sub_xy     position of the commanded level-2 subgoal, pred_xy  position the level-1 plan predicted (level-2 probe)
and per task the start / goal position, closed door, success and steps. Output: analysis/xy/<base>/h<seed>/<cond>/<run>.npz
The probe only reads latents the runs already recorded; it changes nothing in the planner.
Usage: $PY xy_probe.py --seed 42 [--retrain]
"""
import os
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import encode_pixels, load_hjepa, to_level2  # noqa: E402

A = Path(os.environ.get("LAPA_RELEASED_ROOT", "."))
TRAIN = [f"{A}/tasks/{s}/shard_{k:02d}.pt" for s in ("P75", "P100") for k in range(4)]
VAL = [f"{A}/tasks/E75/shard_00.pt", f"{A}/tasks/X3_85/shard_00.pt"]
TASKSET = {"E75b120": "E75", "E75b150": "E75", "E75b180": "E75"}


class Probe(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.net = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2))

    def forward(self, z):
        return self.net((z - self.mu) / self.sd) * 112.0 + 112.0


def encode_file(model, f, dev):
    d = torch.load(f, weights_only=False)
    e1s, e2s, xys = [], [], []
    for x in d["data"]:
        pix = np.asarray(x["pixels"]).transpose(0, 2, 3, 1)
        e1 = encode_pixels(model, pix, device=dev)
        with torch.no_grad():
            e2 = to_level2(model, e1[:, None])[:, 0].float()
        e1s.append(e1.cpu()), e2s.append(e2.cpu()), xys.append(torch.tensor(np.asarray(x["xy"], np.float32)))
    return torch.cat(e1s), torch.cat(e2s), torch.cat(xys)


def fit(z, xy, zv, xyv, dev, steps=4000):
    torch.manual_seed(0)
    p = Probe(z.shape[1]).to(dev)
    p.mu.copy_(z.mean(0)), p.sd.copy_(z.std(0) + 1e-6)
    z, xy, zv, xyv = z.to(dev), xy.to(dev), zv.to(dev), xyv.to(dev)
    opt = torch.optim.AdamW(p.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(z), (1024,), device=dev)
        loss = ((p(z[i]) - xy[i]) / 112.0).pow(2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    p.eval()
    with torch.no_grad():
        err = (p(zv) - xyv).norm(dim=-1)
    return p, dict(val_mean_px=float(err.mean()), val_median_px=float(err.median()), val_p90_px=float(err.quantile(0.9)),
                   n_train=int(len(z)), n_val=int(len(zv)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = A / "analysis" / "xy"
    out.mkdir(parents=True, exist_ok=True)
    pf = out / f"probe_h{a.seed}.pt"
    p1, p2 = Probe().to(dev), Probe().to(dev)
    if pf.exists() and not a.retrain:
        ck = torch.load(pf, map_location=dev)
        p1.load_state_dict(ck["p1"]), p2.load_state_dict(ck["p2"])
        p1.eval(), p2.eval()
    else:
        model = load_hjepa(a.seed, device=dev)
        tr = [encode_file(model, f, dev) for f in TRAIN]
        va = [encode_file(model, f, dev) for f in VAL]
        e1, e2, xy = (torch.cat([t[i] for t in tr]) for i in range(3))
        v1, v2, vxy = (torch.cat([t[i] for t in va]) for i in range(3))
        p1, r1 = fit(e1, xy, v1, vxy, dev)
        p2, r2 = fit(e2, xy, v2, vxy, dev)
        # the recorded latents come from the planner's own encoding path: check it against this one on a start frame
        chk = {}
        run = A / "runs_b" / f"h{a.seed}" / "hier" / "E75_00" / "seg" / "task_0000.npz"
        if run.exists():
            z = np.load(run)
            if len(z["t"]) and z["t"][0] == 0:
                chk = dict(e1_rel=float(np.linalg.norm(z["e1_0"][0] - v1[0].numpy()) / np.linalg.norm(z["e1_0"][0])),
                           e2_rel=float(np.linalg.norm(z["e2_0"][0] - v2[0].numpy()) / np.linalg.norm(z["e2_0"][0])))
        torch.save(dict(p1=p1.state_dict(), p2=p2.state_dict(), level1=r1, level2=r2, check=chk), pf)
        print("PROBE", a.seed, json.dumps(dict(level1=r1, level2=r2, check=chk)), flush=True)
        del model
        torch.cuda.empty_cache()
    dec = lambda p, x: p(torch.tensor(x, dtype=torch.float32, device=dev)).cpu().numpy()  # noqa: E731
    cache = {}
    n = 0
    for base in ("runs_b", "runs"):
        for done in sorted(glob.glob(f"{A}/{base}/h{a.seed}/*/*/DONE")):
            rd = Path(done).parent
            cond, name = rd.parent.name, rd.name
            s, k = name.rsplit("_", 1)
            tf = f"{A}/tasks/{TASKSET.get(s, s)}/shard_{k}.pt"
            of = out / base / f"h{a.seed}" / cond / f"{name}.npz"
            if of.exists() or not Path(tf).exists():
                continue
            if tf not in cache:
                d = torch.load(tf, weights_only=False)
                # the evaluated goal is the last expert frame of the segment (goal_state is the episode's sampled goal)
                cache = {tf: dict(start=np.stack([np.asarray(x["xy"][0], np.float32) for x in d["data"]]),
                                  goal=np.stack([np.asarray(x["xy"][-1], np.float32) for x in d["data"]]),
                                  goal_sampled=np.stack([np.asarray(x["goal_state"][0], np.float32) for x in d["data"]]),
                                  door=np.array([int(np.asarray(x["closed_door_idx"])[0]) for x in d["data"]]),
                                  expert_len=np.array([len(x["action"]) for x in d["data"]]))}
            T = cache[tf]
            res = {r["task"]: r for r in map(json.loads, open(rd / "results.jsonl"))}
            rows = {k2: [] for k2 in ("task", "t", "has_sub", "xy0", "xy1", "sub_xy", "pred_xy")}
            with torch.no_grad():
                for f in sorted(glob.glob(str(rd / "seg" / "task_*.npz"))):
                    z = np.load(f)
                    if not len(z["task"]):
                        continue
                    hs = z["has_sub"].astype(bool)
                    sub = np.where(hs[:, None], np.nan_to_num(z["sub"]), z["e2_1"])
                    rows["task"].append(z["task"]), rows["t"].append(z["t"]), rows["has_sub"].append(hs)
                    rows["xy0"].append(dec(p1, z["e1_0"])), rows["xy1"].append(dec(p1, z["e1_1"]))
                    sx = dec(p2, sub)
                    sx[~hs] = np.nan
                    rows["sub_xy"].append(sx), rows["pred_xy"].append(dec(p2, z["pred2"]))
            ids = sorted(res)
            of.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                of, **{k2: (np.concatenate(v) if v else np.zeros((0,))) for k2, v in rows.items()},
                tasks=np.array(ids), success=np.array([bool(res[i]["success"]) for i in ids]),
                steps=np.array([res[i]["steps"] if res[i]["success"] else np.nan for i in ids], float),
                start=T["start"][ids], goal=T["goal"][ids], goal_sampled=T["goal_sampled"][ids], door=T["door"][ids],
                expert_len=T["expert_len"][ids])
            n += 1
    print("DECODED", a.seed, n, "runs", flush=True)


if __name__ == "__main__":
    main()
