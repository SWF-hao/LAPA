"""Exact replay of a logged Push-T or Cube evaluation episode (task 0 of eval seed 111, a fresh environment as in the
evaluation), with every segment-end frame checked against the logged landing latent; plus nearest-neighbour
readout of logged latents among the encoded offline TRAINING frames (server A latent cache, same encoder).
Usage (server C, project wrapper python): replay_seg.py <dom> <name> [inputs npz]   dom in {pusht, cube}"""
import json, os, sys
dom, name = sys.argv[1], sys.argv[2]
V3 = os.environ.get("LAPA_ROOT", ".")
os.environ["AIL_ROOT"] = V3
os.environ["AIL_DOMAIN"] = dom
os.environ.setdefault("MUJOCO_GL", "egl")
if dom == "pusht":
    os.environ["AIL_HDF5"] = f"{V3}/data/pusht/pusht_expert_train.h5"
    os.environ["AIL_HF_DIR"] = f"{V3}/data/pusht/hf_pusht"
sys.path.insert(0, f"{V3}/src/pusht")
from pathlib import Path
import glob
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, HORIZON_BLOCKS, SPLIT_SEED, TRAIN_FRACTION, action_stats, load_world_model, encode_frames, ev

OUT = Path(os.environ.get("LAPA_VIZ_ROOT", ".")) / "out/seg"
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
z = np.load(Path(os.environ.get("LAPA_VIZ_ROOT", ".")) / "inputs" / (sys.argv[3] if len(sys.argv) > 3 else "seg_B3.npz"))
meta = json.loads(bytes(z["meta"]).decode())[name]
rec, summ = meta["record"], meta["summary"]
G, budget, es, idx = summ["goal_offset"], summ["budget"], summ["eval_seed"], meta["idx"]
assert idx == 0, "a fresh environment reproduces the evaluation only for the first task of a run"
plans = torch.tensor(z[f"{name}__plans"]); Z = torch.tensor(z[f"{name}__z"].astype(np.float32))
wm = load_world_model(dev)
h5 = h5py.File(HDF5, "r")
mean, scale = action_stats(h5)
row = rec["row"]
seed = int(es) * 1_000_000 + int(idx)          # the evaluation seeds the global RNGs before every task
torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
if dom == "pusht":
    from hplan import pusht_step as step_fn, pusht_inverse as inverse_fn
    from stable_worldmodel.envs.pusht.env import PushT
    env = PushT(render_mode="rgb_array", resolution=224)
    env.reset(seed=es + idx)
    env._set_state(np.asarray(h5["state"][row], dtype=np.float64))
    env._set_goal_state(np.asarray(h5["state"][row + G], dtype=np.float64))
else:
    from run_eval_cube import resolve_keys, cube_inverse as inverse_fn, make_step_fn
    from stable_worldmodel.envs.ogbench import CubeEnv
    step_fn = make_step_fn()
    keys = resolve_keys(h5)
    env = CubeEnv(env_type="single", ob_type="states", multiview=False, height=224, width=224,
                  terminate_at_goal=True, visualize_info=False)
    env.reset(seed=es + idx)
    env.set_state(qpos=np.asarray(h5[keys["qpos"]][row], np.float64), qvel=np.asarray(h5[keys["qvel"]][row], np.float64))
    env.set_target_pos(cube_id=0, target_pos=np.asarray(h5[keys["block_pos"]][row + G], np.float64),
                       target_quat=np.asarray(h5[keys["block_quat"]][row + G], np.float64))
start_img = np.asarray(h5["pixels"][row], np.uint8)
frames, checks = [], []
steps, success = 0, False
for k, seg in enumerate(rec["segments"]):
    executed, dist = 0, float("nan")
    for b in range(HORIZON_BLOCKS):
        for act in inverse_fn(plans[k, b], mean, scale):
            ok, dist = step_fn(env, act)
            steps += 1; executed += 1
            if ok:
                success = True; break
            if steps >= budget:
                break
        if success or steps >= budget:
            break
    frames.append(np.asarray(env.render(), np.uint8))
    checks.append(dict(k=k, executed=executed, log_executed=seg["executed"], dist=dist, log_dist=seg["state_dist_after"]))
lat = encode_frames(wm, np.stack([start_img] + frames), dev).float().cpu()
d_start = float((lat[0] - Z[0, 0]).pow(2).sum())
d_land = (lat[1:] - Z[:, 2]).pow(2).sum(-1).tolist()
exact = all(c["executed"] == c["log_executed"] and abs(c["dist"] - c["log_dist"]) < 1e-6 for c in checks) \
    and success == rec["success"] and steps == rec["steps"]
print(name, "exact" if exact else "MISMATCH", "steps", steps, rec["steps"], "success", success, rec["success"],
      f"d_start {d_start:.2e} d_land max {max(d_land):.2e}", flush=True)
if not exact:
    for c in checks:
        print("  ", c)
# nearest offline TRAINING frame for every logged latent of every segment (z_t, command, landing, model prediction)
C = sorted(glob.glob(str(Path(os.environ.get("LAPA_VIZ_ROOT", ".")) / f"inputs/cache_{dom}/shard_*.npz")))
cz, cep, cst = [], [], []
for f in C:
    s = np.load(f); cz.append(s["z"]); cep.append(s["ep"]); cst.append(s["step"])
cz = torch.tensor(np.concatenate(cz).astype(np.float32)); cep = np.concatenate(cep); cst = np.concatenate(cst)
L = np.asarray(h5["ep_len"][:]); O = np.asarray(h5["ep_offset"][:])
train_eps, eval_eps = ev.split_episodes(len(L), seed=SPLIT_SEED, train_fraction=TRAIN_FRACTION)
is_train = np.isin(cep, train_eps)
print("cache", cz.shape, "train-episode share", float(is_train.mean()), flush=True)
cz_t = cz[torch.tensor(is_train)]; rows_t = (O[cep] + cst)[is_train]
q = Z.reshape(-1, Z.shape[-1])                               # (nseg*4, 192)
d = torch.cdist(q, cz_t).pow(2)                              # squared distances
dmin, imin = d.min(1)
nn_rows = rows_t[imin.numpy()].reshape(Z.shape[0], 4)
nn_d = dmin.numpy().reshape(Z.shape[0], 4)
# check that the cache lives in the encoder's latent space: re-encode a few cached frames
chk = rows_t[:8]
d_cache = (encode_frames(wm, np.stack([np.asarray(h5["pixels"][r], np.uint8) for r in chk]), dev).float().cpu()
           - cz_t[:8]).pow(2).sum(-1).max().item()
nn_imgs = np.stack([[np.asarray(h5["pixels"][int(r)], np.uint8) for r in rr] for rr in nn_rows])
np.savez(OUT / f"{name}.npz", start_img=start_img, goal_img=np.asarray(h5["pixels"][row + G], np.uint8),
         frames=np.stack(frames), nn_rows=nn_rows, nn_d=nn_d, nn_imgs=nn_imgs, z=Z.numpy())
json.dump(dict(exact=exact, steps=steps, success=success, d_start=d_start, d_land=d_land, d_cache_check=d_cache,
               checks=checks, nn_d=nn_d.tolist(), segments=rec["segments"]),
          open(OUT / f"{name}_report.json", "w"), indent=1)
print("nn done; cache re-encode check max sq dist", f"{d_cache:.2e}", flush=True)
os._exit(0)
