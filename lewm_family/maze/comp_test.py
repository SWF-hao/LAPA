"""Bytes per frame of PointMaze frames under several Blosc codecs (one chunk per frame, as the dataset writer)."""
import os
import sys
import tempfile
import time

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h5py  # noqa: E402
import hdf5plugin  # noqa: E402
import numpy as np  # noqa: E402
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv  # noqa: E402

from maze_render import setup_render  # noqa: E402

rng = np.random.default_rng(0)
for mode in sys.argv[1:] or ["follow", "bigball"]:
    env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type="medium", ob_type="pixels",
                  terminate_at_goal=False, width=224, height=224)
    env.reset(seed=0)
    setup_render(env, mode)
    u = env.unwrapped
    u.set_xy(np.array([0.0, 0.0]))
    frames = []
    for t in range(400):
        frames.append(np.asarray(env.step(np.clip(rng.normal(0, 0.7, 2), -1, 1).astype(np.float32))[0], np.uint8))
    X = np.stack(frames)
    for cname, shuf, lvl in [("lz4", hdf5plugin.Blosc.SHUFFLE, 5), ("zstd", hdf5plugin.Blosc.SHUFFLE, 5),
                             ("zstd", hdf5plugin.Blosc.BITSHUFFLE, 5), ("zstd", hdf5plugin.Blosc.NOSHUFFLE, 5),
                             ("zstd", hdf5plugin.Blosc.SHUFFLE, 9)]:
        fn = tempfile.mktemp(suffix=".h5", dir=os.environ.get("LAPA_ROOT", ".") + "/logs/maze_diag")
        with h5py.File(fn, "w") as f:
            f.create_dataset("pixels", data=X, chunks=(1, 224, 224, 3), **hdf5plugin.Blosc(cname=cname, clevel=lvl, shuffle=shuf))
        sz = os.path.getsize(fn) / len(X) / 1024
        t0 = time.time()
        with h5py.File(fn, "r") as f:
            for i in rng.choice(len(X), 200):
                _ = f["pixels"][int(i)]
        rd = (time.time() - t0) / 200 * 1000
        os.remove(fn)
        print(f"{mode:8s} {cname:4s} shuffle={shuf} clevel={lvl}: {sz:6.1f} KB/frame, read {rd:.2f} ms/frame, "
              f"1.5M frames = {sz * 1.5e6 / 1024 / 1024:.1f} GB", flush=True)
print("COMP_DONE")
