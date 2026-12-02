#!/usr/bin/env python3
"""v2, review item 3: does re-commanding a realised landing land there?  (PointMaze; the simulator state is the xy position)

Hindsight pairs (z, y) -> y label the command y with the landing y that an execution of ANOTHER command c produced.
The label is exact iff phi(z, phi(z, c)) = phi(z, c). This script measures the violation directly. At every segment of
an ordinary practice episode (planner as in round 0 unless --phi is given), from the same simulator state s:
  A  command c (the planner's command)            -> landing y   (state s_A)
  B  reset to s, command y (the landing of A)     -> landing y'
  C  reset to s, command c again (fresh CEM noise) -> landing y''
then the episode continues from s_A. Per segment it stores, in squared latent distance (the unit of tau = 75):
  gap   = |y - c|^2      what the HWM assumption gets wrong
  idem  = |y' - y|^2     error of the hindsight label
  noise = |y'' - y|^2    run-to-run spread of the controller for one command (floor for idem)
  move  = |y - z|^2      how far the segment moved
and the same in maze units (xy). Usage (AIL_DOMAIN=pointmaze MUJOCO_GL=egl):
  python idem_test.py --hl HL.pt --goal-offset 100 --eval-seed 1001 --episodes 50 [--phi PHI.pt] --tag NAME
"""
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

from ail_common import ACTION_BLOCK, HDF5, HORIZON_BLOCKS, RUNS, action_stats, encode_frames, load_world_model, write_json
from hl_model import load_high_level
from hplan import cem_high, cem_low
from run_eval_pointmaze import GOAL_TOL, LOW, inverse, make_projection, sample_starts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maze"))
from maze_render import setup_render  # noqa: E402


def execute(env, plan, mean, scale):
    for b in range(HORIZON_BLOCKS):
        for act in inverse(plan[b], mean, scale):
            env.step(np.clip(np.asarray(act, np.float32), -1.0, 1.0))
    u = env.unwrapped
    return np.asarray(env.render(), np.uint8), np.asarray(u.get_xy(), np.float64).copy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hl", type=Path, required=True)
    p.add_argument("--phi", type=Path, default=None)
    p.add_argument("--goal-offset", type=int, default=100)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seed", type=int, default=1001)
    p.add_argument("--split", choices=["eval", "train"], default="train")
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    wm = load_world_model(dev)
    hl = load_high_level(a.hl, dev)
    phi = None
    if a.phi is not None:
        from phi_model import load_phi
        phi = load_phi(a.phi, dev)
    from stable_worldmodel.envs.ogbench.maze_env import MazeEnv
    G = a.goal_offset
    budget = 2 * G
    out = RUNS / "idem" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    high_cfg = dict(M=6, samples=1000, iters=20, elites=50)
    sq = lambda x, y: float((x - y).pow(2).sum())  # noqa: E731
    rows_out, t0 = [], time.time()
    with h5py.File(HDF5, "r") as h5:
        mean, scale = action_stats(h5)
        low_cfg = LOW["full"] | dict(token_dim=int(mean.numel()) * 5, project=make_projection(mean, scale, dev))
        starts = sample_starts(h5, split=a.split, seed=a.eval_seed, episodes=a.episodes, G=G, nontrivial=False)
        env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type="medium", ob_type="pixels",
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
            goal_xy = np.asarray(h5["observation"][row + G], np.float64)
            cur = np.asarray(h5["pixels"][row], np.uint8)
            z_g = encode_frames(wm, np.asarray(h5["pixels"][row + G], np.uint8)[None], dev)[0]
            steps, success = 0, False
            while steps < budget and not success:
                s0 = np.asarray(u.get_xy(), np.float64).copy()
                z_t = encode_frames(wm, cur[None], dev)[0]
                sub, kstar, _, _ = cem_high(hl, z_t, z_g, phi=phi, **high_cfg)
                c = z_g if kstar == 0 else sub
                planA, _, pmA = cem_low(wm, z_t[None, None], c[None], **low_cfg)
                imgA, sA = execute(env, planA, mean, scale)
                y = encode_frames(wm, imgA[None], dev)[0]
                u.set_xy(s0)                                    # B: aim at the landing of A
                planB, _, pmB = cem_low(wm, z_t[None, None], y[None], **low_cfg)
                imgB, sB = execute(env, planB, mean, scale)
                yB = encode_frames(wm, imgB[None], dev)[0]
                u.set_xy(s0)                                    # C: the same command again
                planC, _, pmC = cem_low(wm, z_t[None, None], c[None], **low_cfg)
                imgC, sC = execute(env, planC, mean, scale)
                yC = encode_frames(wm, imgC[None], dev)[0]
                u.set_xy(sA)                                    # continue the episode from the landing of A
                cur = imgA
                steps += HORIZON_BLOCKS * ACTION_BLOCK
                success = float(np.linalg.norm(sA - goal_xy)) <= GOAL_TOL
                rows_out.append(dict(ep=i, t0=steps - HORIZON_BLOCKS * ACTION_BLOCK, direct=bool(kstar == 0),
                                     gap=sq(y, c), idem=sq(yB, y), noise=sq(yC, y), move=sq(y, z_t), cmd=sq(c, z_t),
                                     pm_A=pmA, pm_B=pmB, pm_C=pmC,
                                     xy_move=float(np.linalg.norm(sA - s0)), xy_idem=float(np.linalg.norm(sB - sA)),
                                     xy_noise=float(np.linalg.norm(sC - sA))))
            if (i + 1) % 5 == 0:
                print(f"{a.tag}: {i + 1}/{len(starts)} segs {len(rows_out)} ({time.time() - t0:.0f}s)", flush=True)
    sel = [r for r in rows_out if not r["direct"]]
    med = lambda k, R: float(np.median([r[k] for r in R])) if R else None  # noqa: E731
    mean_ = lambda k, R: float(np.mean([r[k] for r in R])) if R else None  # noqa: E731
    summ = dict(tag=a.tag, G=G, episodes=len(starts), segments=len(rows_out), subgoal_segments=len(sel), phi=str(a.phi) if a.phi else None,
                **{f"mean_{k}": mean_(k, sel) for k in ("gap", "idem", "noise", "move", "cmd", "xy_move", "xy_idem", "xy_noise")},
                **{f"median_{k}": med(k, sel) for k in ("gap", "idem", "noise", "move", "cmd", "xy_move", "xy_idem", "xy_noise")},
                idem_le_tau=float(np.mean([r["idem"] <= 75 for r in sel])) if sel else None,
                noise_le_tau=float(np.mean([r["noise"] <= 75 for r in sel])) if sel else None,
                gap_le_tau=float(np.mean([r["gap"] <= 75 for r in sel])) if sel else None, sec=time.time() - t0)
    write_json(out / "result.json", dict(summary=summ, rows=rows_out))
    print("IDEM_DONE", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
