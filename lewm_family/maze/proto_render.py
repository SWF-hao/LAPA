"""Render the three PointMaze observation variants at a few positions; check env.render() == step frame."""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv  # noqa: E402

from maze_render import setup_render  # noqa: E402

rows = []
for mode in ("global", "bigball", "follow"):
    env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type="medium", ob_type="pixels",
                  terminate_at_goal=False, width=224, height=224)
    env.reset(seed=0)
    setup_render(env, mode)
    u = env.unwrapped
    ims = []
    for xy in [(0.0, 0.0), (1.0, 0.0), (4.0, 0.0), (8.0, 0.0), (12.0, 8.0), (20.0, 20.0)]:
        u.set_xy(np.array(xy))
        ims.append(np.asarray(env.render(), np.uint8))
    u.set_xy(np.array([0.0, 0.0]))
    fr = env.step(np.array([1.0, 0.0], np.float32))[0]
    r2 = np.asarray(env.render(), np.uint8)
    print(mode, "step frame == render:", np.array_equal(np.asarray(fr), r2), "xy", u.get_xy().round(3),
          "d(0,1)", np.abs(ims[0].astype(int) - ims[1].astype(int)).mean().round(2),
          "d(0,4)", np.abs(ims[0].astype(int) - ims[2].astype(int)).mean().round(2),
          "d(0,8)", np.abs(ims[0].astype(int) - ims[3].astype(int)).mean().round(2))
    rows.append(np.concatenate(ims, 1))
Image.fromarray(np.concatenate(rows, 0)).save(sys.argv[1])
print("PROTO_DONE")
