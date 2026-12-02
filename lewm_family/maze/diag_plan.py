#!/usr/bin/env python3
"""Diagnose PointMaze flat-planner failure: rendering parity, replay determinism, latent geometry along the demo,
model rollout of the demonstrator's actions vs the CEM plan."""
import os
import sys

os.environ["AIL_DOMAIN"] = "pointmaze"
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
import h5py  # noqa: E402
import hdf5plugin  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ail_common import ACTION_DIM, HDF5, action_stats, encode_frames, load_world_model  # noqa: E402
from hplan import cem_low, rollout_low  # noqa: E402
from run_eval_pointmaze import LOW, make_projection, sample_starts  # noqa: E402
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv  # noqa: E402

G = int(sys.argv[1]) if len(sys.argv) > 1 else 25
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 6
dev = torch.device("cuda")
wm = load_world_model(dev)
h5 = h5py.File(HDF5, "r")
mean, scale = action_stats(h5)
print("action mean", mean.numpy().round(3), "scale", scale.numpy().round(3))
project = make_projection(mean, scale, dev)
starts = sample_starts(h5, split="eval", seed=111, episodes=50, G=G, nontrivial=True)
env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type="medium", ob_type="pixels",
              terminate_at_goal=False, width=224, height=224)
XY = h5["observation"]


def tokens(acts):
    t = (torch.tensor(np.asarray(acts), dtype=torch.float32) - mean.reshape(1, -1)) / scale.reshape(1, -1)
    return t.reshape(-1, 5 * ACTION_DIM)


for i, (row, epi, st) in enumerate(starts[:NT]):
    env.reset(seed=111 + i)
    u = env.unwrapped
    u.set_xy(np.asarray(XY[row], np.float64))
    img = np.asarray(env.render(), np.uint8)
    arch = np.asarray(h5["pixels"][row])
    diff = np.abs(img.astype(int) - arch.astype(int)).max(-1)
    acts = np.asarray(h5["action"][row:row + G], np.float32)
    for a_ in acts:
        env.step(a_)
    rep_err = float(np.linalg.norm(u.get_xy() - XY[row + G]))
    frames = np.asarray(h5["pixels"][row:row + G + 1])
    z = encode_frames(wm, frames, dev)
    zg = z[-1]
    ld = [round(float((z[k] - zg).pow(2).sum()), 1) for k in range(0, G + 1, 5)]
    xd = [round(float(np.linalg.norm(XY[row + k] - XY[row + G])), 2) for k in range(0, G + 1, 5)]
    # model rollout of the demonstrator's first 25 actions from the start frame, vs the latent of frame row+25
    tok = tokens(acts[:25]).to(dev)[None]
    term_demo = rollout_low(wm, z[0][None, None], tok)[0]
    demo_vs_real25 = float((term_demo - z[min(25, G)]).pow(2).sum())
    demo_vs_goal = float((term_demo - zg).pow(2).sum())
    # CEM plan from the archived start to the goal latent, executed from the archived start
    torch.manual_seed(0)
    plan, term_pred, pm = cem_low(wm, z[0][None, None], zg[None], **LOW["full"], token_dim=10, project=project)
    env.reset(seed=111 + i)
    u.set_xy(np.asarray(XY[row], np.float64))
    raw = (plan.float().cpu().reshape(-1, ACTION_DIM) * scale + mean).clamp(-1, 1).numpy()
    path = [u.get_xy().copy()]
    for a_ in raw:
        env.step(a_.astype(np.float32))
        path.append(u.get_xy().copy())
    zr = encode_frames(wm, np.asarray(env.render(), np.uint8)[None], dev)[0]
    print(f"task {i} row {row} G{G}: start {XY[row]} goal {XY[row + G]} |dxy| {np.linalg.norm(XY[row+G]-XY[row]):.2f}")
    print(f"  render-vs-archive max {diff.max()} npix>10 {(diff > 10).sum()} ; replay err {rep_err:.4f}")
    print(f"  demo latent dist to goal every 5 steps {ld}")
    print(f"  demo xy dist to goal every 5 steps    {xd}")
    print(f"  model(demo actions) vs real z25 {demo_vs_real25:.2f} ; vs goal {demo_vs_goal:.2f}")
    print(f"  CEM planned miss {pm:.2f} ; real miss {float((zr - zg).pow(2).sum()):.2f} ; "
          f"model err {float((term_pred - zr).pow(2).sum()):.2f}")
    print(f"  CEM raw actions mean {raw.mean(0).round(2)} |a| {np.abs(raw).mean():.2f} ; path end {path[-1].round(2)} "
          f"dist to goal {np.linalg.norm(path[-1] - XY[row + G]):.2f} ; net move {np.linalg.norm(path[-1]-path[0]):.2f}")
    # how does the agent move under the CEM actions vs expected 0.2*a?
    exp = path[0] + 0.2 * raw.sum(0)
    print(f"  expected end if free {exp.round(2)}")

# latent-distance vs xy-distance over random frame pairs
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(h5["pixels"].shape[0], 400, replace=False))
fr = np.stack([h5["pixels"][int(j)] for j in idx])
zz = encode_frames(wm, fr, dev)
xy = np.asarray(XY[:])[idx]
D = torch.cdist(zz.float(), zz.float()).pow(2).cpu().numpy()
X = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
iu = np.triu_indices(len(idx), 1)
for lo, hi in [(0, .5), (.5, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 40)]:
    m = (X[iu] >= lo) & (X[iu] < hi)
    if m.sum():
        print(f"xy dist [{lo},{hi}): n {m.sum():5d} latent sqdist mean {D[iu][m].mean():8.1f} sd {D[iu][m].std():7.1f}")
print("DIAG_DONE")
