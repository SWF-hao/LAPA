#!/usr/bin/env python3
"""Collect an OGBench-Scene offline dataset with the same stack LeWM used for OGBench Cube
(stable-worldmodel World + OGBench Markov oracles with episode-level Gaussian action noise), 224x224 pixels.
One shard per process; shards are merged by merge_h5.py.
Usage: collect_scene.py --out shard_00.h5 --episodes 250 --seed 0 --steps 301 [--num-envs 1]"""
import argparse
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.envs.ogbench.expert_policy import ExpertPolicy  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--episodes", type=int, default=250)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=301)
p.add_argument("--num-envs", type=int, default=1)
p.add_argument("--env", default="swm/OGBScene-v0")
p.add_argument("--env-type", default="scene")
p.add_argument("--noise", type=float, default=0.1)
a = p.parse_args()
t0 = time.time()
world = swm.World(a.env, num_envs=a.num_envs, image_shape=(224, 224), max_episode_steps=a.steps,
                  env_type=a.env_type, ob_type="states", mode="data_collection", visualize_info=False,
                  terminate_at_goal=False, height=224, width=224)   # native 224 px render: eval env.render() matches
pol = ExpertPolicy(policy_type="markov_oracle", action_noise=a.noise, min_norm=0.4, seed=a.seed)
world.set_policy(pol)
world.collect(path=a.out, episodes=a.episodes, seed=a.seed, format="hdf5", progress=False)
print("COLLECT_DONE", a.out, a.episodes, f"{time.time() - t0:.0f}s", flush=True)
