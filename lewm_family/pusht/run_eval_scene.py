#!/usr/bin/env python3
"""OGBench Scene (cube + drawer + window + two lock buttons) evaluation with the flat / hierarchical / Phi planners.

Same protocol as run_eval_cube.py: seeded reset -> set_state(qpos, qvel, button states) of the archived start row
-> the full goal configuration of the row G steps later becomes the target (cube position/orientation, both button
states, drawer and window positions); archived pixels as start/goal images; success = the environment's own OGBench
task-mode success (every object at its target: cube within 4 cm, buttons equal, drawer/window within 4 cm).
--nontrivial keeps only tasks in which the start does not already satisfy the goal with a 5 cm margin (cube moved
> 5 cm, drawer or window moved > 5 cm, or a button toggled), so no task is a free success.
Run with AIL_DOMAIN=scene and MUJOCO_GL=egl."""
from __future__ import annotations

import os

os.environ.setdefault("AIL_DOMAIN", "scene")
os.environ.setdefault("MUJOCO_GL", "egl")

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

assert DOMAIN == "scene", "run with AIL_DOMAIN=scene"
LOW = {"low": dict(samples=50, iters=10, elites=5), "full": dict(samples=300, iters=30, elites=30)}
KEYS = dict(qpos="qpos", qvel="qvel", buttons="button_states", block_pos="privileged/block_0_pos",
            block_quat="privileged/block_0_quat", drawer="privileged/drawer_pos", window="privileged/window_pos")


def resolve_keys(h5):
    out = {}
    for k, name in KEYS.items():
        cands = [name, name.replace("/", "_"), name.split("/")[-1]]
        hit = next((c for c in cands if c in h5), None)
        if hit is None:
            raise KeyError(f"{k}: none of {cands} in HDF5")
        out[k] = hit
    return out


def nontrivial_mask(h5, keys, rows, G, margin=0.05):
    pos = np.asarray(h5[keys["block_pos"]][:])
    btn = np.asarray(h5[keys["buttons"]][:])
    drw = np.asarray(h5[keys["drawer"]][:]).reshape(len(pos), -1)[:, 0]
    win = np.asarray(h5[keys["window"]][:]).reshape(len(pos), -1)[:, 0]
    r, g = rows, rows + G
    return ((np.linalg.norm(pos[g] - pos[r], axis=1) > margin) | (np.abs(drw[g] - drw[r]) > margin)
            | (np.abs(win[g] - win[r]) > margin) | (btn[g] != btn[r]).any(1))


def sample_starts(h5, keys, *, split: str, seed: int, episodes: int, G: int, nontrivial: bool):
    L, O = episode_index(h5)
    train_eps, eval_eps = ev.split_episodes(len(L), seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)
    eps = eval_eps if split == "eval" else train_eps
    valid = [(int(O[e]) + s, int(e), s) for e in eps if L[e] > G for s in range(int(L[e]) - G)]
    if nontrivial:
        rows = np.array([v[0] for v in valid])
        keep = nontrivial_mask(h5, keys, rows, G)
        valid = [v for v, k in zip(valid, keep) if k]
    rng = np.random.default_rng(seed + (30_000 if split == "eval" else 70_000))
    idx = rng.choice(len(valid), size=episodes, replace=False)
    return [valid[int(i)] for i in idx]


def inverse(token, mean, scale):
    raw = token.detach().float().cpu().reshape(-1, ACTION_DIM) * scale.reshape(1, -1) + mean.reshape(1, -1)
    return raw.numpy().astype(np.float32)


def make_step_fn():
    def step(env, action):
        _, _, _, _, info = env.step(action)
        ok = bool(info.get("success", False))
        pos = np.asarray(info.get("privileged/block_0_pos", np.zeros(3)))
        tgt = np.asarray(env.unwrapped._data.mocap_pos[env.unwrapped._cube_target_mocap_ids[0]])
        return ok, float(np.linalg.norm(pos - tgt))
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
    from stable_worldmodel.envs.ogbench.scene_env import SceneEnv

    G = a.goal_offset
    budget = int(round(a.budget_mult * G))
    name = a.tag or f"{a.mode}_G{G}_{a.low}_s{a.eval_seed}" + ("_train" if a.split == "train" else "")
    out = RUNS / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    high_cfg = dict(M=a.hl_M, samples=a.hl_samples, iters=a.hl_iters, elites=a.hl_elites)
    step_fn = make_step_fn()
    records, lats, t0 = [], [], time.time()
    with h5py.File(HDF5, "r") as h5:
        keys = resolve_keys(h5)
        mean, scale = action_stats(h5)
        starts = sample_starts(h5, keys, split=a.split, seed=a.eval_seed, episodes=a.episodes, G=G, nontrivial=nontrivial)
        env = SceneEnv(env_type="scene", ob_type="states", height=224, width=224, terminate_at_goal=True,
                       visualize_info=False)
        for i, (row, epi, st) in enumerate(starts):
            seed = int(a.eval_seed) * 1_000_000 + i
            torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
            env.reset(seed=a.eval_seed + i)
            b0 = np.asarray(h5[keys["buttons"]][row]).astype(int)
            env.unwrapped.set_state(qpos=np.asarray(h5[keys["qpos"]][row], np.float64),
                                    qvel=np.asarray(h5[keys["qvel"]][row], np.float64),
                                    button_state_0=int(b0[0]), button_state_1=int(b0[1]))
            u = env.unwrapped
            g = row + G
            u.set_cube_target_pos(0, np.asarray(h5[keys["block_pos"]][g], np.float64),
                                  np.asarray(h5[keys["block_quat"]][g], np.float64))
            bg = np.asarray(h5[keys["buttons"]][g]).astype(int)
            for j in range(len(bg)):
                u.set_target_button_state(j, int(bg[j]))
            u.set_target_drawer_pos(float(np.asarray(h5[keys["drawer"]][g]).reshape(-1)[0]))
            u.set_target_window_pos(float(np.asarray(h5[keys["window"]][g]).reshape(-1)[0]))
            init_img = np.asarray(h5["pixels"][row], np.uint8)
            goal_img = np.asarray(h5["pixels"][g], np.uint8)
            res, lat = run_episode(env, wm, hl, mode=a.mode, init_image=init_img, goal_image=goal_img, budget=budget,
                                   action_mean=mean, action_scale=scale, device=dev,
                                   low_cfg=LOW[a.low] | dict(token_dim=int(mean.numel()) * 5),
                                   high_cfg=high_cfg, phi=phi, kappa=kappa, kappa_weight=a.kappa_weight, step_fn=step_fn, inverse_fn=inverse)
            res.update(index=i, row=int(row), episode=int(epi), start_step=int(st))
            records.append(res)
            lats.extend(lat)
            if (i + 1) % 10 == 0:
                print(f"{name}: {i + 1}/{len(starts)} success {np.mean([r['success'] for r in records]):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    summary = dict(name=name, mode=a.mode, goal_offset=G, budget=budget, low=a.low, eval_seed=a.eval_seed,
                   episodes=len(records), success_rate=float(np.mean([r["success"] for r in records])),
                   hl=str(a.hl) if a.hl else None, phi=str(a.phi) if a.phi else None, split=a.split,
                   nontrivial=nontrivial, wm_dir=str(a.wm_dir) if a.wm_dir else None, sec=time.time() - t0)
    write_json(out / "result.json", dict(summary=summary, records=records))
    np.save(out / "segment_latents.npy", np.stack([l for l, _ in lats]) if lats else np.zeros((0, 4, 192), np.float16))
    np.save(out / "segment_plans.npy", np.stack([q for _, q in lats]) if lats else np.zeros((0, 5, 25), np.float32))
    print("EVAL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
