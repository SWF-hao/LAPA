"""Exact replay of logged Push-T evaluation episodes (inputs/<npz>, extract_episodes.py format); every task gets a fresh
environment, as in the evaluation. Saves the frame after every segment. Usage: replay_pusht_show.py <npz> <out npz>"""
import json, os, sys
V3 = os.environ.get("LAPA_ROOT", ".")
os.environ["AIL_ROOT"] = V3; os.environ["AIL_DOMAIN"] = "pusht"
os.environ["AIL_HDF5"] = f"{V3}/data/pusht/pusht_expert_train.h5"; os.environ["AIL_HF_DIR"] = f"{V3}/data/pusht/hf_pusht"
sys.path.insert(0, f"{V3}/src/pusht")
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, HORIZON_BLOCKS, action_stats, load_world_model, encode_frames
from hplan import pusht_step, pusht_inverse
from stable_worldmodel.envs.pusht.env import PushT

H = Path(os.environ.get("LAPA_VIZ_ROOT", "."))
dev = torch.device("cuda")
z = np.load(H / "inputs" / sys.argv[1]); meta = json.loads(bytes(z["meta"]).decode())
wm = load_world_model(dev); h5 = h5py.File(HDF5, "r"); mean, scale = action_stats(h5)
arrs, rep = {}, {}
for name, m in meta.items():
    rec, summ = m["record"], m["summary"]
    G, budget, es, idx = summ["goal_offset"], summ["budget"], summ["eval_seed"], m["idx"]
    plans = torch.tensor(z[f"{name}__plans"]); Z = torch.tensor(z[f"{name}__z"].astype(np.float32))
    seed = int(es) * 1_000_000 + int(idx)
    torch.manual_seed(seed); np.random.seed(seed % (2 ** 32))
    env = PushT(render_mode="rgb_array", resolution=224); env.reset(seed=es + idx)
    row = rec["row"]
    env._set_state(np.asarray(h5["state"][row], dtype=np.float64)); env._set_goal_state(np.asarray(h5["state"][row + G], dtype=np.float64))
    frames, steps, success, ok = [], 0, False, True
    for k, seg in enumerate(rec["segments"]):
        executed = 0
        for b in range(HORIZON_BLOCKS):
            for act in pusht_inverse(plans[k, b], mean, scale):
                success_now, dist = pusht_step(env, act); steps += 1; executed += 1
                if success_now:
                    success = True; break
                if steps >= budget:
                    break
            if success or steps >= budget:
                break
        frames.append(np.asarray(env.render(), np.uint8))
        ok = ok and executed == seg["executed"] and abs(dist - seg["state_dist_after"]) < 1e-6
    env.close()
    ok = ok and success == rec["success"] and steps == rec["steps"]
    start = np.asarray(h5["pixels"][row], np.uint8)
    lat = encode_frames(wm, np.stack([start] + frames), dev).float().cpu()
    d_lat = max(float((lat[0] - Z[0, 0]).pow(2).sum()), float((lat[1:] - Z[:, 2]).pow(2).sum(-1).max()))
    arrs[f"{name}__frames"] = np.stack(frames); arrs[f"{name}__start"] = start
    arrs[f"{name}__goal"] = np.asarray(h5["pixels"][row + G], np.uint8)
    arrs[f"{name}__seg_end_step"] = np.cumsum([s["executed"] for s in rec["segments"]])
    rep[name] = dict(exact=bool(ok), d_lat_max=d_lat, steps=steps, success=success)
    print(name, "exact" if ok else "MISMATCH", steps, success, f"dlat {d_lat:.1e}", flush=True)
np.savez_compressed(H / "out" / sys.argv[2], report=np.frombuffer(json.dumps(rep).encode(), np.uint8), **arrs)
os._exit(0)
