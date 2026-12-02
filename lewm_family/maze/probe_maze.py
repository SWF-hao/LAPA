#!/usr/bin/env python3
"""Probe OGBench PointMaze (pixels, 224x224 top-down): render frames, timing, maze map, action/obs spaces."""
import os
import time
import numpy as np
from PIL import Image
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv

for mt in ("medium", "large"):
    env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type=mt, ob_type="pixels", width=224, height=224)
    obs, info = env.reset(seed=0)
    u = env.unwrapped
    print(mt, "obs", getattr(obs, "shape", type(obs)), "act", env.action_space, "map", u.maze_map.shape,
          "unit", getattr(u, "_maze_unit", None), "offset", getattr(u, "_offset_x", None), getattr(u, "_offset_y", None))
    print(u.maze_map)
    print("qpos", u.data.qpos, "xy", u.get_xy() if hasattr(u, "get_xy") else None, "info keys", list(info.keys())[:20])
    frames = [obs]
    t0 = time.time()
    for i in range(200):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        if i % 50 == 0:
            frames.append(obs)
    dt = (time.time() - t0) / 200
    print(mt, f"{dt*1000:.1f} ms/step")
    Image.fromarray(np.concatenate(frames[:4], axis=1)).save(os.environ.get("LAPA_ROOT", ".") + f"/logs/maze_probe_{mt}.png")
