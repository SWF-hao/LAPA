"""Exact replay of logged PointMaze evaluation episodes (no re-planning) + nearest-position readout of latents.

For each episode in inputs/pm_B.npz: place the agent as the evaluation did, execute the logged plan tokens segment by
segment with the evaluation's own inverse transform and clipping, stop where the log stopped, and check the replay
against the log (executed steps, distance to goal after each segment, success, and the encoder latent of every
segment-end frame against the logged landing latent). Latent commands are read out as the agent position, on a 0.25-unit
grid over the visited free space, whose rendered frame has the nearest latent. Run on server C with CUDA_VISIBLE_DEVICES=0."""
import json, os, sys
os.environ.setdefault("AIL_DOMAIN", "pointmaze")
os.environ.setdefault("AIL_ROOT", os.environ.get("LAPA_ROOT", "."))
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/maze")
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, ACTION_DIM, HORIZON_BLOCKS, ACTION_BLOCK, action_stats, load_world_model, encode_frames
from maze_render import setup_render
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv
from PIL import Image

OUT = Path(os.environ.get("LAPA_VIZ_ROOT", ".")) / "out/pm"
OUT.mkdir(parents=True, exist_ok=True)
GOAL_TOL = 1.0
dev = torch.device("cuda")


def inverse(token, mean, scale):
    raw = token.detach().float().cpu().reshape(-1, ACTION_DIM) * scale.reshape(1, -1) + mean.reshape(1, -1)
    return np.clip(raw.numpy(), -1.0, 1.0).astype(np.float32)


def main():
    z = np.load(Path(os.environ.get("LAPA_VIZ_ROOT", ".")) / "inputs/pm_B.npz")
    meta = json.loads(bytes(z["meta"]).decode())
    wm = load_world_model(dev)
    h5 = h5py.File(HDF5, "r")
    assert str(h5.attrs["render"]) == "bigball"
    obs = np.asarray(h5["observation"][:], np.float64)
    mean, scale = action_stats(h5)
    env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type="medium", ob_type="pixels",
                  terminate_at_goal=False, width=224, height=224)
    env.reset(seed=0)
    setup_render(env, "bigball")
    u = env.unwrapped
    model_id = id(u.model)
    report = {}
    for name, m in meta.items():
        rec, summ = m["record"], m["summary"]
        G, budget, es, idx = summ["goal_offset"], summ["budget"], summ["eval_seed"], m["idx"]
        plans = torch.tensor(z[f"{name}__plans"]); Z = torch.tensor(z[f"{name}__z"].astype(np.float32))
        env.reset(seed=es + idx)
        u = env.unwrapped
        if id(u.model) != model_id:
            setup_render(env, "bigball"); model_id = id(u.model)
        row = rec["row"]
        u.set_xy(obs[row].copy())
        goal = obs[row + G]
        start_img = np.asarray(h5["pixels"][row], np.uint8)
        path, seg_end, frames, checks = [u.get_xy().copy()], [], [], []
        steps, success, dist = 0, False, float(np.linalg.norm(u.get_xy() - goal))
        for k, seg in enumerate(rec["segments"]):
            executed = 0
            for b in range(HORIZON_BLOCKS):
                for act in inverse(plans[k, b], mean, scale):
                    env.step(np.clip(np.asarray(act, np.float32), -1.0, 1.0))
                    steps += 1; executed += 1
                    path.append(u.get_xy().copy())
                    dist = float(np.linalg.norm(u.get_xy() - goal))
                    if dist <= GOAL_TOL:
                        success = True; break
                    if steps >= budget:
                        break
                if success or steps >= budget:
                    break
            fr = np.asarray(env.render(), np.uint8)
            frames.append(fr); seg_end.append(len(path) - 1)
            checks.append(dict(k=k, executed=executed, log_executed=seg["executed"], dist=dist,
                               log_dist=seg["state_dist_after"], success=success, log_success=seg["success_after"]))
        # latent checks: start frame vs logged z_t of segment 0, segment-end frames vs logged landing latents
        lat = encode_frames(wm, np.stack([start_img] + frames), dev).float().cpu()
        d_start = float((lat[0] - Z[0, 0]).pow(2).sum())
        d_land = (lat[1:] - Z[:, 2]).pow(2).sum(-1).tolist()
        ok = all(c["executed"] == c["log_executed"] and abs(c["dist"] - c["log_dist"]) < 1e-6 for c in checks) \
            and success == rec["success"] and steps == rec["steps"]
        report[name] = dict(exact=ok, steps=steps, log_steps=rec["steps"], success=success, log_success=rec["success"],
                            d_start_latent=d_start, d_landing_latent_max=max(d_land), checks=checks)
        np.savez(OUT / f"{name}.npz", path=np.array(path), seg_end=np.array(seg_end), goal=goal, start=obs[row],
                 frames=np.stack(frames), start_img=start_img, goal_img=np.asarray(h5["pixels"][row + G], np.uint8))
        print(name, "exact" if ok else "MISMATCH", "steps", steps, rec["steps"], "success", success, rec["success"],
              f"d_start {d_start:.2e} d_land_max {max(d_land):.2e}", flush=True)
    # dense grid of agent positions over the visited free space; render and encode each
    lo = obs.min(0) - 0.5
    bins = np.unique(np.floor((obs - lo) / 0.25).astype(np.int64), axis=0)
    grid = lo + (bins + 0.5) * 0.25
    imgs = []
    for p in grid:
        u.set_xy(p.copy()); imgs.append(np.asarray(env.render(), np.uint8))
    glat = encode_frames(wm, np.stack(imgs), dev).float().cpu()
    np.savez(OUT / "grid.npz", grid=grid, lat=glat.half().numpy())
    # maze geometry for drawing
    geo = dict(maze_map=np.asarray(u.maze_map).tolist(), unit=float(u._maze_unit), offset_x=float(u._offset_x),
               offset_y=float(u._offset_y))
    json.dump(dict(report=report, geometry=geo, n_grid=len(grid)), open(OUT / "replay_report.json", "w"), indent=1)
    print("grid", len(grid), "geometry", geo["unit"], geo["offset_x"], geo["offset_y"])
    Image.fromarray(imgs[len(imgs) // 2]).save(OUT / "grid_example.png")
    os._exit(0)          # EGL raises at renderer teardown on server C


if __name__ == "__main__":
    main()
