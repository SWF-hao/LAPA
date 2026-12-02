"""Per-segment prediction error of the landing model each LAPA episode planned with: ||Phi(z_t, c) - z_real||^2
(squared latent distance between predicted and actual landing; no position readout involved).
Usage: phi_err.py <inputs npz> <name,name,...> <out json>"""
import json, os, sys
os.environ.setdefault("AIL_DOMAIN", "pointmaze"); os.environ.setdefault("AIL_ROOT", os.environ.get("LAPA_ROOT", "."))
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/pusht")
from pathlib import Path
import numpy as np, torch
from phi_model import load_phi
H = Path(os.environ.get("LAPA_VIZ_ROOT", ".")); dev = torch.device("cuda")
z = np.load(H / "inputs" / sys.argv[1]); meta = json.loads(bytes(z["meta"]).decode())
out = {}
for name in sys.argv[2].split(","):
    summ = meta[name]["summary"]; segs = meta[name]["record"]["segments"]
    phi = load_phi(H / "inputs/phi" / f"{Path(summ['phi']).parent.name}.pt", dev)
    Z = torch.tensor(z[f"{name}__z"].astype(np.float32), device=dev)
    with torch.no_grad():
        land, _ = phi.land(Z[:, 0], Z[:, 1])
    err = (land - Z[:, 2]).pow(2).sum(-1).cpu().numpy()
    full = np.array([s["full"] for s in segs])
    out[name] = dict(phi=summ["phi"], err=err.tolist(), full=full.tolist(), median_full=float(np.median(err[full])),
                     miss=[s["miss"] for s in segs])
    print(name, Path(summ["phi"]).parent.name, "median err (full segs) %.1f" % out[name]["median_full"], np.round(err, 0).tolist(), flush=True)
json.dump(out, open(H / "out" / sys.argv[3], "w"))
os._exit(0)
