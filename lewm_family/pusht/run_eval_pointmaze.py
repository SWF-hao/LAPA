#!/usr/bin/env python3
"""OGBench PointMaze (medium maze, 224x224 top-down pixels; held-out domain) evaluation with the flat / hierarchical /
Phi planners.

Same protocol as the other domains: a task starts from a row of a held-out episode (the agent is placed at the archived
position, so the archived frame is reproduced exactly) and the row G steps later is the goal; archived pixels are the
start and goal images; budget 2G steps; success = OGBench's own criterion for the point agent (agent within 1.0 of the
goal position). --nontrivial keeps only tasks whose start is more than 1.25 (the tolerance x 1.25, as in Scene and
LIBERO) from the goal, so no task is a free success.
The environment does not clip actions (qpos += 0.2 * action), so every executed primitive action is clipped to the
action space [-1, 1], and the low-level CEM rolls the world model out on these executed actions (as for LIBERO).
The observation renderer (maze_render.py: global / bigball / follow) is read from the dataset's attributes, so the
planner always sees frames rendered exactly as the training data.
Run with AIL_DOMAIN=pointmaze and MUJOCO_GL=egl."""
from __future__ import annotations

import os

os.environ.setdefault("AIL_DOMAIN", "pointmaze")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maze"))
from maze_render import setup_render  # noqa: E402

assert DOMAIN == "pointmaze", "run with AIL_DOMAIN=pointmaze"
LOW = {"low": dict(samples=50, iters=10, elites=5), "full": dict(samples=300, iters=30, elites=30)}
GOAL_TOL = 1.0          # OGBench point-maze success radius


def sample_starts(h5, *, split: str, seed: int, episodes: int, G: int, nontrivial: bool):
    L, O = episode_index(h5)
    train_eps, eval_eps = ev.split_episodes(len(L), seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)
    eps = eval_eps if split == "eval" else train_eps
    valid = [(int(O[e]) + s, int(e), s) for e in eps if L[e] > G for s in range(int(L[e]) - G)]
    if nontrivial:
        xy = np.asarray(h5["observation"][:], np.float64)
        rows = np.array([v[0] for v in valid])
        keep = np.linalg.norm(xy[rows + G] - xy[rows], axis=1) > 1.25 * GOAL_TOL
        valid = [v for v, k in zip(valid, keep) if k]
    rng = np.random.default_rng(seed + (30_000 if split == "eval" else 70_000))
    idx = rng.choice(len(valid), size=episodes, replace=False)
    return [valid[int(i)] for i in idx]


def inverse(token, mean, scale):
    raw = token.detach().float().cpu().reshape(-1, ACTION_DIM) * scale.reshape(1, -1) + mean.reshape(1, -1)
    return np.clip(raw.numpy(), -1.0, 1.0).astype(np.float32)


def make_projection(mean, scale, device):
    """Standardised token -> executed token: clip every primitive action to [-1, 1]."""
    m = mean.to(device).reshape(-1)
    sc = scale.to(device).reshape(-1)

    def project(tok):
        shp = tok.shape
        raw = (tok.reshape(*shp[:-1], -1, ACTION_DIM) * sc + m).clamp(-1.0, 1.0)
        return ((raw - m) / sc).reshape(shp)
    return project


def make_step_fn():
    def step(env, action):
        env.step(np.clip(np.asarray(action, np.float32), -1.0, 1.0))
        u = env.unwrapped
        d = float(np.linalg.norm(u.get_xy() - u._ail_goal_xy))
        return d <= GOAL_TOL, d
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
    p.add_argument("--nontrivial", action="store_true")
    p.add_argument("--min-move", type=float, default=0.0, help="alias: >0 enables --nontrivial (CLI parity with Cube)")
    p.add_argument("--maze", default="medium")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    nontrivial = a.nontrivial or a.min_move > 0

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
    from stable_worldmodel.envs.ogbench.maze_env import MazeEnv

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
        project = make_projection(mean, scale, dev)
        starts = sample_starts(h5, split=a.split, seed=a.eval_seed, episodes=a.episodes, G=G, nontrivial=nontrivial)
        env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type=a.maze, ob_type="pixels",
                      terminate_at_goal=False, width=224, height=224)
        render_mode = str(h5.attrs.get("render", "global"))
        env.reset(seed=0)
        setup_render(env, render_mode)
        model_id = id(env.unwrapped.model)
        for i, (row, epi, st) in enumerate(starts):
            seed = int(a.eval_seed) * 1_000_000 + i
            torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
            env.reset(seed=a.eval_seed + i)
            u = env.unwrapped
            if id(u.model) != model_id:
                setup_render(env, render_mode)
                model_id = id(u.model)
            u.set_xy(np.asarray(h5["observation"][row], np.float64))
            u._ail_goal_xy = np.asarray(h5["observation"][row + G], np.float64)
            init_img = np.asarray(h5["pixels"][row], np.uint8)
            goal_img = np.asarray(h5["pixels"][row + G], np.uint8)
            res, lat = run_episode(env, wm, hl, mode=a.mode, init_image=init_img, goal_image=goal_img, budget=budget,
                                   action_mean=mean, action_scale=scale, device=dev,
                                   low_cfg=LOW[a.low] | dict(token_dim=int(mean.numel()) * 5, project=project),
                                   high_cfg=high_cfg, phi=phi, kappa=kappa, kappa_weight=a.kappa_weight,
                                   step_fn=step_fn, inverse_fn=inverse)
            res.update(index=i, row=int(row), episode=int(epi), start_step=int(st),
                       start_goal_dist=float(np.linalg.norm(u._ail_goal_xy - np.asarray(h5["observation"][row]))))
            records.append(res)
            lats.extend(lat)
            if (i + 1) % 10 == 0:
                print(f"{name}: {i + 1}/{len(starts)} success {np.mean([r['success'] for r in records]):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    summary = dict(name=name, mode=a.mode, goal_offset=G, budget=budget, low=a.low, eval_seed=a.eval_seed,
                   episodes=len(records), success_rate=float(np.mean([r["success"] for r in records])),
                   hl=str(a.hl) if a.hl else None, phi=str(a.phi) if a.phi else None, split=a.split,
                   nontrivial=nontrivial, wm_dir=str(a.wm_dir) if a.wm_dir else None, maze=a.maze, render=render_mode, project=True,
                   sec=time.time() - t0)
    write_json(out / "result.json", dict(summary=summary, records=records))
    np.save(out / "segment_latents.npy", np.stack([l for l, _ in lats]) if lats else np.zeros((0, 4, 192), np.float16))
    np.save(out / "segment_plans.npy", np.stack([q for _, q in lats]) if lats else np.zeros((0, 5, 10), np.float32))
    print("EVAL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
