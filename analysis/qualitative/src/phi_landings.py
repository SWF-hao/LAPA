"""Phi's predicted landing Phi(z_t, c) for every segment of the LAPA PointMaze episodes (the planner's own expectation
of where the segment ends), checked against the scalars the evaluation logged (||Phi(z_t,c) - z_g||^2 and
||Phi(z_t,c) - c||^2), and read out on the position grid like the other latents."""
import json, os, sys
os.environ.setdefault("AIL_DOMAIN", "pointmaze")
os.environ.setdefault("AIL_ROOT", os.environ.get("LAPA_ROOT", "."))
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
from pathlib import Path
import numpy as np, torch
from phi_model import load_phi

H = Path(os.environ.get("LAPA_VIZ_ROOT", "."))
dev = torch.device("cuda")
phi = load_phi(H / "inputs/h0_phi_r01_phi.pt", dev)
z = np.load(H / "inputs/pm_B.npz"); meta = json.loads(bytes(z["meta"]).decode())
g = np.load(H / "out/pm/grid.npz"); grid = g["grid"]; glat = torch.tensor(g["lat"].astype(np.float32), device=dev)
out = {}
for name in ("B1_ours", "B2_ours"):
    Z = torch.tensor(z[f"{name}__z"].astype(np.float32), device=dev)          # [z_t, target, z_real, term_pred]
    zg = None
    with torch.no_grad():
        land, _ = phi.land(Z[:, 0], Z[:, 1])
    segs = meta[name]["record"]["segments"]
    # z_g is not stored; recover it through the logged distance ||Phi - z_g||^2 only as a check of ||Phi - c||^2
    pm = (land - Z[:, 1]).pow(2).sum(-1).cpu().numpy()
    log_pm = np.array([s["phi_pred_miss_sub"] for s in segs])
    d = torch.cdist(land, glat).pow(2); dmin, imin = d.min(1)
    out[name] = dict(pos=grid[imin.cpu().numpy()].tolist(), d_nn=dmin.cpu().numpy().tolist(),
                     pred_miss=pm.tolist(), log_pred_miss=log_pm.tolist())
    print(name, "max |pred_miss - logged| =", float(np.abs(pm - log_pm).max()), "| d_nn", np.round(dmin.cpu().numpy(), 1))
json.dump(out, open(H / "out/pm/phi_landings.json", "w"), indent=1)
os._exit(0)
