#!/usr/bin/env python3
"""Build a LeWM-format offline dataset from LIBERO-Goal (one kitchen scene, 10 tasks x 50 human demonstrations).

For every demonstration we write
  (1) the demonstration itself, re-rendered from its recorded simulator states with the evaluation camera
      (agentview, 224x224, same renderer as the planner sees at test time; source = 0), and
  (2) --noisy closed-loop "noisy replays": from the demonstration's first state, execute its actions with
      episode-level Gaussian noise (std ~ U(0, noise_max), as OGBench's noisy oracles) and, with probability
      p_burst per 5-step token, a burst of uniform random actions (source = 1). They add action coverage for the
      world model, like the noisy expert data LeWM uses on OGBench; they are reward-free and task-agnostic.
Per row: pixels, action (7), state (79, flattened MuJoCo state for exact resets), object positions/quats
(bowl, cream cheese, wine bottle, plate), cabinet drawer joints (top/middle/bottom), stove knob joint, eef pos,
gripper qpos, arm joint pos; per episode: task id, source, noise std, demo id.
One shard per task file (run 10 processes); merge with ../scene/merge_h5.py.
Usage: convert_libero.py --task-idx 0 --out shard_00.h5 [--noisy 2]"""
import argparse
import json
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import h5py
import numpy as np
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv

D = os.environ.get("LIBERO_DATA_DIR", ".") + "/libero_goal"
OBJS = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]
ART = ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level", "wooden_cabinet_1_bottom_level", "flat_stove_1_button"]


def bddl_for(fn: str) -> str:
    bd = os.path.join(get_libero_path("bddl_files"), "libero_goal")
    name = fn.replace("_demo.hdf5", ".bddl")
    assert os.path.exists(os.path.join(bd, name)), name
    return os.path.join(bd, name)


def make_env(bddl):
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=224, camera_widths=224, camera_names=["agentview"],
                             ignore_done=True)   # robosuite's 1000-step horizon would otherwise stop long sessions
    env.seed(0)
    env.reset()
    return env


def snapshot(env, obs):
    sim = env.sim
    row = dict(pixels=np.asarray(obs["agentview_image"], np.uint8),
               state=np.asarray(sim.get_state().flatten(), np.float64),
               eef_pos=np.asarray(obs["robot0_eef_pos"], np.float64),
               gripper=np.asarray(obs["robot0_gripper_qpos"], np.float64),
               joint_pos=np.asarray(obs["robot0_joint_pos"], np.float64))
    row["obj_pos"] = np.stack([np.asarray(obs[f"{o}_pos"], np.float64) for o in OBJS])
    row["obj_quat"] = np.stack([np.asarray(obs[f"{o}_quat"], np.float64) for o in OBJS])
    row["art_qpos"] = np.array([sim.data.qpos[sim.model.get_joint_qpos_addr(j)] for j in ART], np.float64)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-idx", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--noisy", type=int, default=2)
    p.add_argument("--noise-max", type=float, default=0.3)
    p.add_argument("--p-burst", type=float, default=0.05)
    p.add_argument("--max-demos", type=int, default=0)
    a = p.parse_args()
    fs = sorted(f for f in os.listdir(D) if f.endswith(".hdf5"))
    fn = fs[a.task_idx]
    rng = np.random.default_rng(1000 + a.task_idx)
    env = make_env(bddl_for(fn))
    t0 = time.time()
    episodes = []
    with h5py.File(os.path.join(D, fn), "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        if a.max_demos:
            demos = demos[:a.max_demos]
        for di, dk in enumerate(demos):
            st = f[f"data/{dk}/states"][:]
            act = f[f"data/{dk}/actions"][:].astype(np.float32)
            rows = []
            for t in range(len(st)):                       # (1) the demonstration, re-rendered from its states
                obs = env.set_init_state(st[t])
                r = snapshot(env, obs)
                r["action"] = act[t]
                rows.append(r)
            episodes.append((rows, dict(task=a.task_idx, source=0, noise=0.0, demo=di)))
            for k in range(a.noisy):                        # (2) noisy closed-loop replays from the first state
                sigma = float(rng.uniform(0.0, a.noise_max))
                obs = env.set_init_state(st[0])
                rows = []
                burst = None
                for t in range(len(act)):
                    if t % 5 == 0:
                        burst = rng.uniform(-1, 1, size=(5, 7)).astype(np.float32) if rng.uniform() < a.p_burst else None
                    u = burst[t % 5] if burst is not None else act[t] + rng.normal(0, sigma, size=7).astype(np.float32)
                    u = np.clip(u, -1, 1)
                    u[-1] = 1.0 if u[-1] > 0 else -1.0          # the gripper command is binary in LIBERO demos
                    r = snapshot(env, obs)
                    r["action"] = u
                    rows.append(r)
                    obs, _, _, _ = env.step(u)
                episodes.append((rows, dict(task=a.task_idx, source=1, noise=sigma, demo=di)))
            if di % 10 == 0:
                print(f"task {a.task_idx} demo {di}/{len(demos)} episodes {len(episodes)} {time.time() - t0:.0f}s", flush=True)
    cols = list(episodes[0][0][0].keys())
    with h5py.File(a.out, "w") as g:
        n = sum(len(r) for r, _ in episodes)
        for c in cols:
            s0 = np.asarray(episodes[0][0][0][c])
            g.create_dataset(c, shape=(n, *s0.shape), dtype=s0.dtype, chunks=(1, *s0.shape))
        for c in ("ep_task", "ep_source", "ep_demo"):
            g.create_dataset(c, data=np.array([m[c.split("_")[1]] for _, m in episodes], np.int32))
        g.create_dataset("ep_noise", data=np.array([m["noise"] for _, m in episodes], np.float32))
        g.create_dataset("ep_len", data=np.array([len(r) for r, _ in episodes], np.int32))
        g.create_dataset("ep_offset", data=np.concatenate([[0], np.cumsum([len(r) for r, _ in episodes])[:-1]]).astype(np.int64))
        ptr = 0
        for rows, _ in episodes:
            for c in cols:
                g[c][ptr:ptr + len(rows)] = np.stack([r[c] for r in rows])
            ptr += len(rows)
        g.attrs["task_file"] = fn
        g.attrs["objects"] = json.dumps(OBJS)
        g.attrs["articulated"] = json.dumps(ART)
    print("CONVERT_DONE", a.out, len(episodes), n, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
