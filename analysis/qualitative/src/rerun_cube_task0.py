"""Cube: re-run the offline HWM-style hierarchy (high-level seed 0, no Phi) on task 0 of evaluation seed 111 at G=150
on server C, with exactly the evaluation's task sampling, seeding and planner settings (run_eval_cube.py defaults,
--min-move 0.05). Needed because the server A episodes cannot be replayed exactly on server C: its OGBench/MuJoCo build
differs (Push-T and PointMaze replay exactly; server C-logged Cube episodes replay exactly on server C).
Writes inputs/seg_cube.npz in extract_episodes.py's format, for replay_seg.py."""
import json, os, sys
V3 = os.environ.get("LAPA_ROOT", ".")
os.environ["AIL_ROOT"] = V3
os.environ["AIL_DOMAIN"] = "cube"
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, f"{V3}/src/pusht")
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, action_stats, load_world_model
from hl_model import load_high_level
from hplan import run_episode
from run_eval_cube import LOW, resolve_keys, sample_starts, cube_inverse, make_step_fn

G, ES, I = 150, 111, 0
HL = Path(f"{V3}/runs/cube/hl/hl_k5_u8_m3/hl_final.pt")     # md5 identical to server A's runs/cube/hl/hl_k5_u8_m3
dev = torch.device("cuda")
wm = load_world_model(dev)
hl = load_high_level(HL, dev)
from stable_worldmodel.envs.ogbench import CubeEnv
high_cfg = dict(M=6, samples=1000, iters=20, elites=50)
with h5py.File(HDF5, "r") as h5:
    keys = resolve_keys(h5)
    mean, scale = action_stats(h5)
    starts = sample_starts(h5, split="eval", seed=ES, episodes=50, G=G, min_move=0.05)
    row, epi, st = starts[I]
    assert row == 1737859, row
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, height=224, width=224,
                  terminate_at_goal=True, visualize_info=False)
    seed = ES * 1_000_000 + I
    torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
    env.reset(seed=ES + I)
    env.set_state(qpos=np.asarray(h5[keys["qpos"]][row], np.float64), qvel=np.asarray(h5[keys["qvel"]][row], np.float64))
    env.set_target_pos(cube_id=0, target_pos=np.asarray(h5[keys["block_pos"]][row + G], np.float64),
                       target_quat=np.asarray(h5[keys["block_quat"]][row + G], np.float64))
    init_img = np.asarray(h5["pixels"][row], np.uint8)
    goal_img = np.asarray(h5["pixels"][row + G], np.uint8)
    res, lat = run_episode(env, wm, hl, mode="hier", init_image=init_img, goal_image=goal_img, budget=2 * G,
                           action_mean=mean, action_scale=scale, device=dev,
                           low_cfg=LOW["full"] | dict(token_dim=int(mean.numel()) * 5),
                           high_cfg=high_cfg, phi=None, kappa=None, kappa_weight=0.0, step_fn=make_step_fn(),
                           inverse_fn=cube_inverse)
res.update(index=I, row=int(row), episode=int(epi), start_step=int(st))
summary = dict(name="rerun_nthier_G150_full_s111_task0", mode="hier", goal_offset=G, budget=2 * G, low="full",
               eval_seed=ES, hl=str(HL), phi=None, split="eval", min_move=0.05, server="C")
meta = {"cube_dyn": dict(dom="cube", run=summary["name"], idx=I, summary=summary, record=res)}
np.savez(Path(os.environ.get("LAPA_VIZ_ROOT", ".")) / "inputs/seg_cube.npz", meta=np.frombuffer(json.dumps(meta).encode(), np.uint8),
         cube_dyn__z=np.stack([l for l, _ in lat]), cube_dyn__plans=np.stack([q for _, q in lat]))
print("RERUN_DONE success", res["success"], "steps", res["steps"], "segments", len(res["segments"]), flush=True)
os._exit(0)
