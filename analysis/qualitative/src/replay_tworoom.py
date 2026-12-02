"""Exact replay of logged TwoRoom evaluation episodes (inputs/<npz>, extract_episodes.py format), recording the agent's
pixel position after every step. Checks: executed steps, distance to the target after every segment, success, and the
encoder latents of the start and segment-end frames against the log. Usage: replay_tworoom.py <npz> <out npz>"""
import json, os, sys
V3 = os.environ.get("LAPA_ROOT", ".")
os.environ["AIL_ROOT"] = V3; os.environ["AIL_DOMAIN"] = "tworoom"
sys.path.insert(0, f"{V3}/src/pusht")
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, HORIZON_BLOCKS, action_stats, load_world_model, encode_frames
from run_eval_tworoom import agent_pos, tworoom_inverse, make_step_fn
from stable_worldmodel.envs.two_room import TwoRoomEnv

H = Path(os.environ.get("LAPA_VIZ_ROOT", "."))
dev = torch.device("cuda")
z = np.load(H / "inputs" / sys.argv[1]); meta = json.loads(bytes(z["meta"]).decode())
wm = load_world_model(dev); h5 = h5py.File(HDF5, "r"); mean, scale = action_stats(h5)
step_fn = make_step_fn()
arrs, rep = {}, {}
for name, m in meta.items():
    rec, summ = m["record"], m["summary"]
    G, budget, es, idx = summ["goal_offset"], summ["budget"], summ["eval_seed"], m["idx"]
    plans = torch.tensor(z[f"{name}__plans"]); Z = torch.tensor(z[f"{name}__z"].astype(np.float32))
    seed = int(es) * 1_000_000 + int(idx)
    torch.manual_seed(seed); np.random.seed(seed % (2 ** 32))
    env = TwoRoomEnv(); env.reset(seed=es + idx)
    row = rec["row"]
    env._set_state(agent_pos(h5, row)); env._set_goal_state(agent_pos(h5, row + G))
    start_render = np.asarray(env.render(), np.uint8)
    path, seg_end, frames, ok = [env.agent_position.clone().numpy()], [], [], True
    steps, success = 0, False
    for k, seg in enumerate(rec["segments"]):
        executed = 0
        for b in range(HORIZON_BLOCKS):
            for act in tworoom_inverse(plans[k, b], mean, scale):
                success_now, dist = step_fn(env, act); steps += 1; executed += 1
                path.append(env.agent_position.clone().numpy())
                if success_now:
                    success = True; break
                if steps >= budget:
                    break
            if success or steps >= budget:
                break
        frames.append(np.asarray(env.render(), np.uint8)); seg_end.append(len(path) - 1)
        ok = ok and executed == seg["executed"] and abs(dist - seg["state_dist_after"]) < 1e-4
    ok = ok and success == rec["success"] and steps == rec["steps"]
    start = np.asarray(h5["pixels"][row], np.uint8)
    lat = encode_frames(wm, np.stack([start] + frames), dev).float().cpu()
    d_lat = max(float((lat[0] - Z[0, 0]).pow(2).sum()), float((lat[1:] - Z[:, 2]).pow(2).sum(-1).max()))
    arrs[f"{name}__path"] = np.array(path); arrs[f"{name}__seg_end"] = np.array(seg_end)
    arrs[f"{name}__start"] = start; arrs[f"{name}__start_render"] = start_render
    arrs[f"{name}__goal"] = np.asarray(h5["pixels"][row + G], np.uint8)
    arrs[f"{name}__goal_pos"] = env.target_position.clone().numpy()
    rep[name] = dict(exact=bool(ok), d_lat_max=d_lat, steps=steps, success=success)
    print(name, "exact" if ok else "MISMATCH", steps, success, f"dlat {d_lat:.1e}", flush=True)
np.savez_compressed(H / "out" / sys.argv[2], report=np.frombuffer(json.dumps(rep).encode(), np.uint8), **arrs)
os._exit(0)
