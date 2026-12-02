#!/usr/bin/env python3
"""LIBERO-Goal goal-reaching evaluation with the flat / hierarchical / Phi planners.

Protocol (mirrors Push-T/Cube): a task starts from the recorded simulator state of a held-out HUMAN demonstration
(source 0) and its goal is the same demonstration G steps later (start/goal images = archived renders, which were
produced with the evaluation camera). Success: every movable object (bowl, cream cheese, wine bottle, plate) within
4 cm of its goal position, every cabinet drawer within 3 cm of its goal opening, and the stove knob within
--knob-tol rad of its goal angle; the robot's own pose is not scored. --nontrivial keeps tasks in which the start
does not already satisfy the goal with margins (object moved > 5 cm, drawer > 4 cm, or knob > 2 * knob-tol).

Shift (LIBERO-Plus-style robot initial state): --robot-perturb d adds U(-d, d) rad to each arm joint of the start
state (gripper untouched) before planning; the goal image is unchanged. LIBERO-Plus reports this as one of the two
most damaging perturbations for VLA policies. Practice (--split train) can use the same shift.
Run with AIL_DOMAIN=libero."""
from __future__ import annotations

import os

os.environ.setdefault("AIL_DOMAIN", "libero")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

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

assert DOMAIN == "libero", "run with AIL_DOMAIN=libero"
LOW = {"low": dict(samples=50, iters=10, elites=5), "full": dict(samples=300, iters=30, elites=30)}
OBJ_TOL, DRAWER_TOL = 0.04, 0.03


class LiberoAdapter:
    """Exposes step(action) -> info dict and render() -> current 224x224 agentview frame, as run_episode expects."""

    def __init__(self, env):
        self.env, self.obs = env, None

    def set_state(self, state):
        self.env.reset()
        self.obs = self.env.set_init_state(state)

    def step(self, action):
        self.obs, r, done, info = self.env.step(np.asarray(action, np.float64))
        return self.obs

    def render(self):
        return np.asarray(self.obs["agentview_image"], np.uint8)


def object_state(adapter):
    sim, obs = adapter.env.sim, adapter.obs
    import convert_names as cn
    pos = np.stack([np.asarray(obs[f"{o}_pos"], np.float64) for o in cn.OBJS])
    art = np.array([sim.data.qpos[sim.model.get_joint_qpos_addr(j)] for j in cn.ART], np.float64)
    return pos, art


def satisfied(pos, art, gpos, gart, knob_tol, margin=1.0):
    ok_obj = np.linalg.norm(pos - gpos, axis=-1) <= OBJ_TOL * margin
    ok_drw = np.abs(art[..., :3] - gart[..., :3]) <= DRAWER_TOL * margin
    ok_knob = np.abs(art[..., 3] - gart[..., 3]) <= knob_tol * margin
    return ok_obj.all(-1) & ok_drw.all(-1) & ok_knob


def sample_starts(h5, *, split, seed, episodes, G, nontrivial, knob_tol):
    L, O = episode_index(h5)
    src = np.asarray(h5["ep_source"][:])
    train_eps, eval_eps = ev.split_episodes(len(L), seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)
    eps = eval_eps if split == "eval" else train_eps
    eps = [e for e in eps if src[e] == 0]                         # tasks come from human demonstrations only
    valid = [(int(O[e]) + s, int(e), s) for e in eps if L[e] > G for s in range(int(L[e]) - G)]
    if nontrivial:
        rows = np.array([v[0] for v in valid])
        pos, art = np.asarray(h5["obj_pos"][:]), np.asarray(h5["art_qpos"][:])
        free = satisfied(pos[rows], art[rows], pos[rows + G], art[rows + G], knob_tol,
                         margin=np.array([1.25]))                 # 5 cm / 3.75 cm / 1.25 tol margins
        valid = [v for v, f in zip(valid, free) if not f]
    rng = np.random.default_rng(seed + (30_000 if split == "eval" else 70_000))
    idx = rng.choice(len(valid), size=min(episodes, len(valid)), replace=False)
    return [valid[int(i)] for i in idx]


def inverse(token, mean, scale):
    raw = token.detach().float().cpu().reshape(-1, ACTION_DIM) * scale.reshape(1, -1) + mean.reshape(1, -1)
    raw = raw.numpy().astype(np.float32)
    raw = np.clip(raw, -1, 1)
    raw[:, -1] = np.where(raw[:, -1] > 0, 1.0, -1.0)           # binary gripper command, as in the demonstrations
    return raw


def make_projection(mean, scale, device):
    """Standardised token -> executed token: clip every primitive action to [-1, 1] and binarise the gripper (dim 6)."""
    m = mean.to(device).reshape(1, 1, 1, -1)
    sc = scale.to(device).reshape(1, 1, 1, -1)

    def project(tok):
        shp = tok.shape
        raw = tok.reshape(*shp[:-1], -1, ACTION_DIM) * sc.reshape(-1) + m.reshape(-1)
        raw = raw.clamp(-1.0, 1.0)
        grip = torch.where(raw[..., -1] > 0, torch.ones_like(raw[..., -1]), -torch.ones_like(raw[..., -1]))
        raw = torch.cat([raw[..., :-1], grip[..., None]], dim=-1)
        return ((raw - m.reshape(-1)) / sc.reshape(-1)).reshape(shp)
    return project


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
    p.add_argument("--min-move", type=float, default=0.0, help="alias: >0 enables --nontrivial")
    p.add_argument("--knob-tol", type=float, default=0.2)
    p.add_argument("--robot-perturb", type=float, default=0.0, help="LIBERO-Plus-style arm-joint perturbation (rad)")
    p.add_argument("--no-project", action="store_true", help="ablation: plan with unclipped, continuous gripper tokens")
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
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    G = a.goal_offset
    budget = int(round(a.budget_mult * G))
    name = a.tag or f"{a.mode}_G{G}_{a.low}_s{a.eval_seed}" + ("_train" if a.split == "train" else "")
    out = RUNS / "eval" / name
    out.mkdir(parents=True, exist_ok=True)
    high_cfg = dict(M=a.hl_M, samples=a.hl_samples, iters=a.hl_iters, elites=a.hl_elites)
    bddl = os.path.join(get_libero_path("bddl_files"), "libero_goal", "turn_on_the_stove.bddl")   # same scene, all tasks
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224, camera_names=["agentview"],
                             ignore_done=True)
    env.seed(0)
    ad = LiberoAdapter(env)
    arm_qpos = None
    records, lats, t0 = [], [], time.time()
    with h5py.File(HDF5, "r") as h5:
        mean, scale = action_stats(h5)
        project = None if a.no_project else make_projection(mean, scale, dev)
        starts = sample_starts(h5, split=a.split, seed=a.eval_seed, episodes=a.episodes, G=G, nontrivial=nontrivial,
                               knob_tol=a.knob_tol)
        for i, (row, epi, st) in enumerate(starts):
            seed = int(a.eval_seed) * 1_000_000 + i
            torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
            state = np.asarray(h5["state"][row], np.float64).copy()
            init_img = np.asarray(h5["pixels"][row], np.uint8)
            if a.robot_perturb > 0:
                sim = env.sim
                if arm_qpos is None:
                    arm_qpos = [sim.model.get_joint_qpos_addr(f"robot0_joint{j}") for j in range(1, 8)]
                rng = np.random.default_rng(seed)
                # flattened MuJoCo state = [time, qpos, qvel]; qpos addresses are offset by one
                for adr in arm_qpos:
                    state[1 + adr] += rng.uniform(-a.robot_perturb, a.robot_perturb)
            ad.set_state(state)
            if a.robot_perturb > 0:
                init_img = ad.render()                           # the perturbed start, as the camera sees it
            gpos, gart = np.asarray(h5["obj_pos"][row + G]), np.asarray(h5["art_qpos"][row + G])
            goal_img = np.asarray(h5["pixels"][row + G], np.uint8)

            def step_fn(_, action, gpos=gpos, gart=gart):
                ad.step(action)
                pos, art = object_state(ad)
                return bool(satisfied(pos, art, gpos, gart, a.knob_tol)), float(np.linalg.norm(pos - gpos, axis=-1).max())

            res, lat = run_episode(ad, wm, hl, mode=a.mode, init_image=init_img, goal_image=goal_img, budget=budget,
                                   action_mean=mean, action_scale=scale, device=dev,
                                   low_cfg=LOW[a.low] | dict(token_dim=int(mean.numel()) * 5, project=project),
                                   high_cfg=high_cfg, phi=phi, kappa=kappa, kappa_weight=a.kappa_weight, step_fn=step_fn, inverse_fn=inverse)
            res.update(index=i, row=int(row), episode=int(epi), start_step=int(st),
                       task=int(np.asarray(h5["ep_task"][epi])))
            records.append(res)
            lats.extend(lat)
            if (i + 1) % 10 == 0:
                print(f"{name}: {i + 1}/{len(starts)} success {np.mean([r['success'] for r in records]):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    summary = dict(name=name, mode=a.mode, goal_offset=G, budget=budget, low=a.low, eval_seed=a.eval_seed,
                   episodes=len(records), success_rate=float(np.mean([r["success"] for r in records])),
                   hl=str(a.hl) if a.hl else None, phi=str(a.phi) if a.phi else None, split=a.split,
                   nontrivial=nontrivial, robot_perturb=a.robot_perturb, knob_tol=a.knob_tol, project=not a.no_project,
                   wm_dir=str(a.wm_dir) if a.wm_dir else None, sec=time.time() - t0)
    write_json(out / "result.json", dict(summary=summary, records=records))
    np.save(out / "segment_latents.npy", np.stack([l for l, _ in lats]) if lats else np.zeros((0, 4, 192), np.float16))
    np.save(out / "segment_plans.npy", np.stack([q for _, q in lats]) if lats else np.zeros((0, 5, 35), np.float32))
    print("EVAL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
