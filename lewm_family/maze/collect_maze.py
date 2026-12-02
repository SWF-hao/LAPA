#!/usr/bin/env python3
"""Collect an OGBench PointMaze offline dataset (held-out domain) in the swm-HDF5 schema used for Scene
(pixels Blosc-zstd-5 one chunk per frame, action, ep_len/ep_offset), plus the agent position for evaluation.
Oracle: OGBench's own BFS waypoints (get_oracle_subgoal, as in OGBench's 'navigate' datasets). The agent repeatedly walks
to a uniformly drawn free cell (a point inside it); the action is the unit vector to the next cell centre on the
shortest path plus Gaussian noise whose scale xi ~ U(0.1, noise) is drawn per episode. Episodes start at a uniformly
drawn free cell. 224x224 top-down pixels in OGBench's pixel mode (no goal marker).
Row t holds the frame and position BEFORE action t (as swm's World).
--render selects the observation (maze_render.py): global (OGBench's fixed top-down view), bigball, follow
(agent-centred top-down view over OGBench's position-coded floor). Rendering never consumes the RNG, so the same seed gives
the same trajectories under every renderer.
Usage: collect_maze.py --out shard_00.h5 --episodes 75 --seed 0 --steps 501 [--maze medium] [--render follow]"""
import argparse
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import h5py  # noqa: E402
import hdf5plugin  # noqa: E402
import numpy as np  # noqa: E402
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maze_render import MODES, setup_render  # noqa: E402


def free_cells(u):
    return [(i, j) for i in range(u.maze_map.shape[0]) for j in range(u.maze_map.shape[1]) if u.maze_map[i, j] == 0]


def point_in(u, ij, rng):
    x, y = u.ij_to_xy(ij)
    q = u._maze_unit / 4
    return np.array([x + rng.uniform(-q, q), y + rng.uniform(-q, q)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=75)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=501)
    p.add_argument("--maze", default="medium")
    p.add_argument("--noise", type=float, default=0.5)
    p.add_argument("--render", choices=MODES, default="global")
    p.add_argument("--codec", choices=["zstd5", "lz4"], default="zstd5",
                   help="Blosc codec of the pixels: zstd at Blosc level 5 (2.8 ms/frame, ~2x smaller than lz4 for the follow "
                        "view); Blosc level 9 maps to zstd's ultra mode (115 ms/frame) - do not use it")
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    np.random.seed(a.seed)
    env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type=a.maze, ob_type="pixels",
                  terminate_at_goal=False, width=224, height=224)
    u = env.unwrapped
    env.reset(seed=0)
    setup_render(env, a.render)
    model_id = id(u.model)
    free = free_cells(u)
    T, N = a.steps, a.episodes
    t0 = time.time()
    with h5py.File(a.out, "w") as f:
        codec = dict(cname="zstd", clevel=5) if a.codec == "zstd5" else dict(cname="lz4", clevel=5)
        px = f.create_dataset("pixels", shape=(N * T, 224, 224, 3), dtype=np.uint8, chunks=(1, 224, 224, 3),
                              **hdf5plugin.Blosc(**codec, shuffle=hdf5plugin.Blosc.SHUFFLE))
        act = np.zeros((N * T, 2), np.float32)
        pos = np.zeros((N * T, 2), np.float64)
        stp = np.zeros(N * T, np.int64)
        for e in range(N):
            env.reset(seed=int(rng.integers(1 << 30)))
            if id(u.model) != model_id:                         # recompiled -> re-apply the render patch
                setup_render(env, a.render)
                model_id = id(u.model)
            u.set_xy(point_in(u, free[rng.integers(len(free))], rng))
            xi = rng.uniform(0.1, a.noise)
            goal = None
            frame = u.render()
            for t in range(T):
                r = e * T + t
                xy = u.get_xy().copy()
                px[r] = frame                                  # pixel-mode observation = the rendered frame
                pos[r], stp[r] = xy, t
                cur = tuple(u.xy_to_ij(xy))
                if goal is None or np.linalg.norm(xy - goal) <= 1.0:
                    goal = point_in(u, [c for c in free if c != cur][rng.integers(len(free) - 1)], rng)
                if cur == tuple(u.xy_to_ij(goal)):
                    target = goal
                else:
                    target, _ = u.get_oracle_subgoal(xy, goal)
                d = np.asarray(target, np.float64) - xy
                ac = np.clip(d / (np.linalg.norm(d) + 1e-6) + rng.normal(0.0, xi, 2), -1.0, 1.0)
                act[r] = ac
                if t < T - 1:
                    frame = env.step(ac.astype(np.float32))[0]
            if (e + 1) % 10 == 0:
                print(f"episode {e + 1}/{N} {time.time() - t0:.0f}s", flush=True)
        f.create_dataset("action", data=act)
        f.create_dataset("observation", data=pos)          # agent (x, y) before the action
        f.create_dataset("step_idx", data=stp)
        f.create_dataset("id", data=np.arange(N * T, dtype=np.int64))
        f.create_dataset("ep_len", data=np.full(N, T, np.int32))
        f.create_dataset("ep_offset", data=np.arange(N, dtype=np.int64) * T)
        f.attrs["maze_type"] = a.maze
        f.attrs["noise"] = a.noise
        f.attrs["render"] = a.render
    print("COLLECT_DONE", a.out, N, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
