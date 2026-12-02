#!/usr/bin/env python3
"""Evaluate flat vs hierarchical latent MPC on PushT for a goal offset G
(goal = archived state G steps later in a held-out episode; budget = mult*G).

Starts, resets and success follow the audited public PushT protocol
(sample_eval_starts, seeded reset -> dataset state -> dataset goal state,
archived HDF5 pixels as initial/goal images, success only after a step)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from ail_common import HDF5, RUNS, SPLIT_SEED, TRAIN_FRACTION, action_stats, ev, load_world_model, write_json
from hl_model import load_high_level
from hplan import run_episode

LOW = {"low": dict(samples=50, iters=10, elites=5), "full": dict(samples=300, iters=30, elites=30)}


def sample_train_starts(h5, *, seed: int, episodes: int, goal_offset_steps: int):
    """Practice tasks drawn only from TRAINING episodes (never the held-out eval split)."""
    lengths = np.asarray(h5["ep_len"][:], dtype=np.int64)
    offsets = np.asarray(h5["ep_offset"][:], dtype=np.int64)
    train_eps, _ = ev.split_episodes(len(lengths), seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)
    valid = [ev.EvalStart(int(offsets[e]) + s, int(e), s)
             for e in train_eps if lengths[e] > goal_offset_steps
             for s in range(int(lengths[e]) - goal_offset_steps)]
    rng = np.random.default_rng(seed + 70_000)
    idx = rng.choice(len(valid), size=episodes, replace=False)
    return [valid[int(i)] for i in idx]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["flat", "hier"], required=True)
    p.add_argument("--goal-offset", type=int, required=True)
    p.add_argument("--budget-mult", type=float, default=2.0)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=111)
    p.add_argument("--low", choices=list(LOW), default="full")
    p.add_argument("--low-horizon", type=int, default=5, help="flat baseline: plan this many tokens, execute 5")
    p.add_argument("--wm-dir", type=Path, default=None, help="fine-tuned LeWM (config.json + weights.pt)")
    p.add_argument("--hl", type=Path, default=None)
    p.add_argument("--hl-M", type=int, default=6)
    p.add_argument("--hl-samples", type=int, default=1000)
    p.add_argument("--hl-iters", type=int, default=20)
    p.add_argument("--hl-elites", type=int, default=50)
    p.add_argument("--hl-step-pen", type=float, default=0.0)
    p.add_argument("--kappa", type=Path, default=None)
    p.add_argument("--kappa-weight", type=float, default=0.0)
    p.add_argument("--kappa-direct", action="store_true",
                   help="go straight for the goal when (1+lambda)*kappa(z_t, z_goal) <= best hierarchical cost")
    p.add_argument("--phi", type=Path, default=None, help="closed-loop outcome model (agent-in-the-loop)")
    p.add_argument("--phi-pess", type=float, default=0.0)
    p.add_argument("--phi-direct", action="store_true",
                   help="go straight for the goal when phi predicts a closer landing than the hierarchical plan")
    p.add_argument("--split", choices=["eval", "train"], default="eval",
                   help="train = practice tasks from training episodes (agent-in-the-loop data collection)")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    dev = torch.device("cuda")
    wm = load_world_model(dev) if a.wm_dir is None else load_world_model(dev, a.wm_dir)
    hl = load_high_level(a.hl, dev) if a.mode == "hier" else None
    kappa = None
    if a.kappa is not None:
        from kappa_model import load_kappa
        kappa = load_kappa(a.kappa, dev)
    phi = None
    if a.phi is not None:
        from phi_model import load_phi
        phi = load_phi(a.phi, dev)
    from stable_worldmodel.envs.pusht.env import PushT

    G = a.goal_offset
    budget = int(round(a.budget_mult * G))
    name = a.tag or f"{a.mode}_G{G}_{a.low}_s{a.eval_seed}" + ("_train" if a.split == "train" else "")
    out = a.out or (RUNS / "eval" / name)
    out.mkdir(parents=True, exist_ok=True)
    high_cfg = dict(M=a.hl_M, samples=a.hl_samples, iters=a.hl_iters, elites=a.hl_elites, step_pen=a.hl_step_pen)

    records, lats, t0 = [], [], time.time()
    with h5py.File(HDF5, "r") as h5:
        mean, scale = action_stats(h5)
        if a.split == "eval":
            starts = ev.sample_eval_starts(h5, split_seed=SPLIT_SEED, eval_seed=a.eval_seed, episodes=a.episodes,
                                           train_fraction=TRAIN_FRACTION, goal_offset_steps=G)
        else:
            starts = sample_train_starts(h5, seed=a.eval_seed, episodes=a.episodes, goal_offset_steps=G)
        for i, st in enumerate(starts):
            seed = int(a.eval_seed) * 1_000_000 + i
            torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
            env = PushT(render_mode="rgb_array", resolution=224)
            env.reset(seed=a.eval_seed + i)
            env._set_state(np.asarray(h5["state"][st.row], dtype=np.float64))
            env._set_goal_state(np.asarray(h5["state"][st.row + G], dtype=np.float64))
            init_img = np.asarray(h5["pixels"][st.row], dtype=np.uint8)
            goal_img = np.asarray(h5["pixels"][st.row + G], dtype=np.uint8)
            res, lat = run_episode(env, wm, hl, mode=a.mode, init_image=init_img, goal_image=goal_img,
                                   budget=budget, action_mean=mean, action_scale=scale, device=dev,
                                   low_cfg=LOW[a.low] | dict(horizon=a.low_horizon), high_cfg=high_cfg,
                                   kappa=kappa, kappa_weight=a.kappa_weight, kappa_direct=a.kappa_direct,
                                   phi=phi, phi_pess=a.phi_pess, phi_direct=a.phi_direct)
            res.update(index=i, row=int(st.row), episode=int(st.episode), start_step=int(st.step))
            records.append(res)
            lats.extend(lat)
            env.close()
            if (i + 1) % 10 == 0:
                sr = np.mean([r["success"] for r in records])
                print(f"{name}: {i + 1}/{len(starts)} success {sr:.3f} ({time.time() - t0:.0f}s)", flush=True)
    summary = dict(name=name, mode=a.mode, goal_offset=G, budget=budget, low=a.low, eval_seed=a.eval_seed,
                   episodes=len(records), success_rate=float(np.mean([r["success"] for r in records])),
                   mean_final_distance=float(np.mean([r["final_distance"] for r in records])),
                   hl=str(a.hl) if a.hl else None, high_cfg=high_cfg if a.mode == "hier" else None,
                   kappa=str(a.kappa) if a.kappa else None, kappa_weight=a.kappa_weight, kappa_direct=a.kappa_direct,
                   phi=str(a.phi) if a.phi else None, phi_pess=a.phi_pess, phi_direct=a.phi_direct,
                   wm_dir=str(a.wm_dir) if a.wm_dir else None, low_horizon=a.low_horizon, split=a.split,
                   sec=time.time() - t0)
    write_json(out / "result.json", dict(summary=summary, records=records))
    np.save(out / "segment_latents.npy", np.stack([l for l, _ in lats]) if lats else np.zeros((0, 4, 192), np.float16))
    np.save(out / "segment_plans.npy", np.stack([q for _, q in lats]) if lats else np.zeros((0, 5, 10), np.float32))
    print("EVAL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
