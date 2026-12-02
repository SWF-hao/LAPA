"""Exact replay of many logged PointMaze episodes (inputs/<npz>, extract_episodes.py format), with the same checks as
replay_pm.py, plus the grid readout of every logged latent and, for planners that plan through a landing model, that
model's predicted landing for every sent command. Usage: replay_pm2.py <inputs npz> <out json>
Phi models: inputs/phi/<h>_<phiExp_n100k|phi_r01>.pt (copied from server A runs/pointmaze/phi/<...>/phi.pt)."""
import json, os, sys
os.environ.setdefault("AIL_DOMAIN", "pointmaze")
os.environ.setdefault("AIL_ROOT", os.environ.get("LAPA_ROOT", "."))
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/maze")
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, ACTION_DIM, HORIZON_BLOCKS, action_stats, load_world_model, encode_frames
from maze_render import setup_render
from phi_model import load_phi
from stable_worldmodel.envs.ogbench.maze_env import MazeEnv

H = Path(os.environ.get("LAPA_VIZ_ROOT", "."))
GOAL_TOL = 1.0
dev = torch.device("cuda")


def inverse(token, mean, scale):
    raw = token.detach().float().cpu().reshape(-1, ACTION_DIM) * scale.reshape(1, -1) + mean.reshape(1, -1)
    return np.clip(raw.numpy(), -1.0, 1.0).astype(np.float32)


z = np.load(H / "inputs" / sys.argv[1]); meta = json.loads(bytes(z["meta"]).decode())
wm = load_world_model(dev)
h5 = h5py.File(HDF5, "r"); obs = np.asarray(h5["observation"][:], np.float64); mean, scale = action_stats(h5)
g = np.load(H / "out/pm/grid.npz"); grid = g["grid"]; glat = torch.tensor(g["lat"].astype(np.float32), device=dev)
env = MazeEnv(loco_env_type="point", maze_env_type="maze", maze_type="medium", ob_type="pixels",
              terminate_at_goal=False, width=224, height=224)
env.reset(seed=0); setup_render(env, "bigball"); model_id = id(env.unwrapped.model)
phis = {}
out = {}
for name, m in meta.items():
    rec, summ = m["record"], m["summary"]
    G, budget, es, idx = summ["goal_offset"], summ["budget"], summ["eval_seed"], m["idx"]
    plans = torch.tensor(z[f"{name}__plans"]); Z = torch.tensor(z[f"{name}__z"].astype(np.float32), device=dev)
    env.reset(seed=es + idx); u = env.unwrapped
    if id(u.model) != model_id:
        setup_render(env, "bigball"); model_id = id(u.model)
    row = rec["row"]; u.set_xy(obs[row].copy()); goal = obs[row + G]
    path, seg_end, frames, ok = [u.get_xy().copy()], [], [], True
    steps, success = 0, False
    for k, seg in enumerate(rec["segments"]):
        executed = 0
        for b in range(HORIZON_BLOCKS):
            for act in inverse(plans[k, b], mean, scale):
                env.step(np.clip(np.asarray(act, np.float32), -1.0, 1.0)); steps += 1; executed += 1
                path.append(u.get_xy().copy())
                dist = float(np.linalg.norm(u.get_xy() - goal))
                if dist <= GOAL_TOL:
                    success = True; break
                if steps >= budget:
                    break
            if success or steps >= budget:
                break
        frames.append(np.asarray(env.render(), np.uint8)); seg_end.append(len(path) - 1)
        ok = ok and executed == seg["executed"] and abs(dist - seg["state_dist_after"]) < 1e-6
    ok = ok and success == rec["success"] and steps == rec["steps"]
    lat = encode_frames(wm, np.stack([np.asarray(h5["pixels"][row], np.uint8)] + frames), dev).float()
    d_lat = max(float((lat[0] - Z[0, 0]).pow(2).sum()), float((lat[1:] - Z[:, 2]).pow(2).sum(-1).max()))

    def nn(q):
        d = torch.cdist(q, glat).pow(2); dm, im = d.min(1)
        return grid[im.cpu().numpy()].tolist(), dm.cpu().numpy().tolist()
    res = dict(exact=bool(ok), d_lat_max=d_lat, steps=steps, success=success, start=obs[row].tolist(), goal=goal.tolist(),
               path=np.round(np.array(path), 4).tolist(), seg_end=seg_end, phi=summ.get("phi"), hl=summ.get("hl"))
    for j, key in enumerate(("z_t", "target", "landing", "pred")):
        res[f"nn_{key}"], res[f"d_{key}"] = nn(Z[:, j])
    if summ.get("phi"):
        tag = Path(summ["phi"]).parent.name                       # e.g. h1_phi_r01
        if tag not in phis:
            phis[tag] = load_phi(H / "inputs/phi" / f"{tag}.pt", dev)
        with torch.no_grad():
            land, _ = phis[tag].land(Z[:, 0], Z[:, 1])
        res["nn_phi"], res["d_phi"] = nn(land)
        res["phi_miss_check"] = float(np.abs((land - Z[:, 1]).pow(2).sum(-1).cpu().numpy()
                                             - np.array([s["phi_pred_miss_sub"] for s in rec["segments"]])).max())
    out[name] = res
    print(name, "exact" if ok else "MISMATCH", steps, success, f"dlat {d_lat:.1e}", res.get("phi_miss_check"), flush=True)
json.dump(out, open(H / "out" / sys.argv[2], "w"))
os._exit(0)
