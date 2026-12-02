#!/usr/bin/env python3
"""TwoRoom (stable-worldmodel swm/TwoRoom-v1) evaluation with the same flat / hierarchical / Phi planners.

Protocol follows LeWM's config/eval/tworoom.yaml: reset -> _set_state(agent position of the archived start row)
-> _set_goal_state(agent position of the row G steps later); archived HDF5 pixels as start/goal images;
success = the environment's own termination (agent within 16 px of the goal position).
min_move > 0 keeps only non-trivial tasks: the demonstrator moved more than min_move pixels between start and goal.
Run with AIL_DOMAIN=tworoom."""
from __future__ import annotations

import os

os.environ.setdefault("AIL_DOMAIN", "tworoom")

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

from ail_common import ACTION_DIM, DOMAIN, HDF5, RUNS, SPLIT_SEED, TRAIN_FRACTION, action_stats, ev, load_world_model, write_json
from encode_cache import episode_index
from hl_model import load_high_level
from hplan import run_episode

assert DOMAIN == "tworoom", "run with AIL_DOMAIN=tworoom"
LOW = {"low": dict(samples=50, iters=10, elites=5), "full": dict(samples=300, iters=30, elites=30)}
POS_KEY = os.environ.get("AIL_TWOROOM_POS_KEY", "proprio")


def agent_pos(h5, rows):
    x = np.asarray(h5[POS_KEY][rows], np.float32)
    return x[..., :2]


def sample_starts(h5, *, split: str, seed: int, episodes: int, G: int, min_move: float = 0.0):
    L, O = episode_index(h5)
    train_eps, eval_eps = ev.split_episodes(len(L), seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)
    eps = eval_eps if split == "eval" else train_eps
    valid = [(int(O[e]) + s, int(e), s) for e in eps if L[e] > G for s in range(int(L[e]) - G)]
    if min_move > 0:
        pos = np.asarray(h5[POS_KEY][:], np.float32)[:, :2]
        rows = np.array([v[0] for v in valid])
        keep = np.linalg.norm(pos[rows + G] - pos[rows], axis=1) > min_move
        valid = [v for v, k in zip(valid, keep) if k]
    rng = np.random.default_rng(seed + (30_000 if split == "eval" else 70_000))
    idx = rng.choice(len(valid), size=min(episodes, len(valid)), replace=False)
    return [valid[int(i)] for i in idx]


def tworoom_inverse(token, mean, scale):
    raw = token.detach().float().cpu().reshape(-1, ACTION_DIM) * scale.reshape(1, -1) + mean.reshape(1, -1)
    return raw.numpy().astype(np.float32)


def make_step_fn():
    def step(env, action):
        _, _, terminated, _, info = env.step(action)
        return bool(terminated), float(info.get("distance_to_target", float("nan")))
    return step


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["flat", "hier"], required=True)
    p.add_argument("--goal-offset", type=int, required=True)
    p.add_argument("--budget-mult", type=float, default=2.0)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=111)
    p.add_argument("--split", choices=["eval", "train"], default="eval")
    p.add_argument("--low", choices=list(LOW), default="full")
    p.add_argument("--hl", type=Path, default=None)
    p.add_argument("--hl-M", type=int, default=6)
    p.add_argument("--hl-samples", type=int, default=1000)
    p.add_argument("--hl-iters", type=int, default=20)
    p.add_argument("--hl-elites", type=int, default=50)
    p.add_argument("--phi", type=Path, default=None)
    p.add_argument("--kappa", type=Path, default=None, help="baseline: learned miss predictor used as a subgoal penalty")
    p.add_argument("--kappa-weight", type=float, default=0.0)
    p.add_argument("--wm-dir", type=Path, default=None)
    p.add_argument("--min-move", type=float, default=0.0, help="non-trivial tasks only (pixels the agent must move)")
    p.add_argument("--tag", default="")
    a = p.parse_args()

    dev = torch.device("cuda")
    wm = load_world_model(dev) if a.wm_dir is None else load_world_model(dev, a.wm_dir)
    hl = load_high_level(a.hl, dev) if a.mode == "hier" else None
    phi = None
    if a.phi is not None:
        from phi_model import load_phi
        phi = load_phi(a.phi, dev)
    kappa = None
    if a.kappa is not None:
        from kappa_model import load_kappa
        kappa = load_kappa(a.kappa, dev)
    from stable_worldmodel.envs.two_room import TwoRoomEnv

    G = a.goal_offset
    budget = int(round(a.budget_mult * G))
    name = a.tag or f"{a.mode}_G{G}_{a.low}_s{a.eval_seed}" + ("_train" if a.split == "train" else "")
    out = RUNS / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    high_cfg = dict(M=a.hl_M, samples=a.hl_samples, iters=a.hl_iters, elites=a.hl_elites)
    step_fn = make_step_fn()
    records, lats, t0 = [], [], time.time()
    with h5py.File(HDF5, "r") as h5:
        mean, scale = action_stats(h5)
        starts = sample_starts(h5, split=a.split, seed=a.eval_seed, episodes=a.episodes, G=G, min_move=a.min_move)
        env = TwoRoomEnv()
        for i, (row, epi, st) in enumerate(starts):
            seed = int(a.eval_seed) * 1_000_000 + i
            torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
            env.reset(seed=a.eval_seed + i)
            env._set_state(agent_pos(h5, row))
            env._set_goal_state(agent_pos(h5, row + G))
            init_img = np.asarray(h5["pixels"][row], np.uint8)
            goal_img = np.asarray(h5["pixels"][row + G], np.uint8)
            res, lat = run_episode(env, wm, hl, mode=a.mode, init_image=init_img, goal_image=goal_img, budget=budget,
                                   action_mean=mean, action_scale=scale, device=dev,
                                   low_cfg=LOW[a.low] | dict(token_dim=int(mean.numel()) * 5),
                                   high_cfg=high_cfg, phi=phi, kappa=kappa, kappa_weight=a.kappa_weight, step_fn=step_fn, inverse_fn=tworoom_inverse)
            res.update(index=i, row=int(row), episode=int(epi), start_step=int(st))
            records.append(res)
            lats.extend(lat)
            if (i + 1) % 10 == 0:
                print(f"{name}: {i + 1}/{len(starts)} success {np.mean([r['success'] for r in records]):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    summary = dict(name=name, mode=a.mode, goal_offset=G, budget=budget, low=a.low, eval_seed=a.eval_seed,
                   episodes=len(records), success_rate=float(np.mean([r["success"] for r in records])),
                   hl=str(a.hl) if a.hl else None, phi=str(a.phi) if a.phi else None, split=a.split,
                   min_move=a.min_move, wm_dir=str(a.wm_dir) if a.wm_dir else None, sec=time.time() - t0)
    write_json(out / "result.json", dict(summary=summary, records=records))
    np.save(out / "segment_latents.npy", np.stack([l for l, _ in lats]) if lats else np.zeros((0, 4, 192), np.float16))
    np.save(out / "segment_plans.npy", np.stack([q for _, q in lats]) if lats else np.zeros((0, 5, 10), np.float32))
    print("EVAL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
