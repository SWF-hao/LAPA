"""What the planner imagines at the first step of a logged PointMaze episode: re-run the first high-level planning
call with the evaluation's seeding and settings (M=6, 1000 samples, 20 iterations, 50 elites), and read out the
imagined landings of the chosen plan (offline hierarchy: its subgoals, HWM's assumption; LAPA: the landing model's
rollout Phi(z_k, f_H(z_k, u_k))). The re-run's first command is checked against the logged command of segment 1.
Usage: imagine_pm.py <inputs npz> <name,name,...> <out json>"""
import json, os, sys
os.environ.setdefault("AIL_DOMAIN", "pointmaze")
os.environ.setdefault("AIL_ROOT", os.environ.get("LAPA_ROOT", "."))
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from ail_common import HDF5, load_world_model, encode_frames
from hl_model import load_high_level
from hplan import cem_high
from phi_model import load_phi

H = Path(os.environ.get("LAPA_VIZ_ROOT", "."))
dev = torch.device("cuda")
z = np.load(H / "inputs" / sys.argv[1]); meta = json.loads(bytes(z["meta"]).decode())
wm = load_world_model(dev); h5 = h5py.File(HDF5, "r")
g = np.load(H / "out/pm/grid.npz"); grid = g["grid"]; glat = torch.tensor(g["lat"].astype(np.float32), device=dev)


def nn(q):
    d = torch.cdist(q, glat).pow(2); dm, im = d.min(1)
    return grid[im.cpu().numpy()].tolist(), dm.cpu().numpy().tolist()


out = {}
for name in sys.argv[2].split(","):
    m = meta[name]; rec, summ = m["record"], m["summary"]
    G, es, idx = summ["goal_offset"], summ["eval_seed"], m["idx"]
    hl = load_high_level(Path(os.environ.get("LAPA_ROOT", ".") + "/runs/pointmaze/hl") / Path(summ["hl"]).parent.name / "hl_final.pt", dev)
    phi = load_phi(H / "inputs/phi" / f"{Path(summ['phi']).parent.name}.pt", dev) if summ.get("phi") else None
    row = rec["row"]
    seed = int(es) * 1_000_000 + int(idx)
    torch.manual_seed(seed); np.random.seed(seed % (2 ** 32)); torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        z_g = encode_frames(wm, np.asarray(h5["pixels"][row + G], np.uint8)[None], dev)[0]
        z_t = encode_frames(wm, np.asarray(h5["pixels"][row], np.uint8)[None], dev)[0]
        sub, kstar, hcost, subs = cem_high(hl, z_t, z_g, M=6, samples=1000, iters=20, elites=50, phi=phi, phi_pess=0.0)
        if phi is not None:
            lands, prev = [], z_t
            for k in range(subs.shape[0]):
                land, _ = phi.land(prev[None], subs[k][None]); lands.append(land[0]); prev = land[0]
            lands = torch.stack(lands)
        else:
            lands = subs
    Z = torch.tensor(z[f"{name}__z"].astype(np.float32), device=dev)
    seg0 = rec["segments"][0]
    sent = z_g if kstar == 0 else sub
    res = dict(kstar=kstar, hcost=hcost, log_kstar=seg0.get("kstar"), log_hcost=seg0.get("hcost"),
               d_first_command_vs_log=float((sent - Z[0, 1]).pow(2).sum()), phi=summ.get("phi"))
    res["subs_pos"], res["subs_d"] = nn(subs)
    res["lands_pos"], res["lands_d"] = nn(lands)
    res["goal_lat_of_lands"] = (lands - z_g).pow(2).sum(-1).tolist()
    out[name] = res
    print(name, "kstar", kstar, res["log_kstar"], "hcost %.2f %.2f" % (hcost, res["log_hcost"] or float("nan")),
          "d_first_cmd %.3g" % res["d_first_command_vs_log"], flush=True)
json.dump(out, open(H / "out" / sys.argv[3], "w"))
os._exit(0)
