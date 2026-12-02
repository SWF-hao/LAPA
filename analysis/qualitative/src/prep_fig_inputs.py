"""Slim figure inputs in analysis/qualitative/data from the server C replay outputs (scratch copies)."""
import json, numpy as np
from PIL import Image
Q = str(Path(__file__).resolve().parents[1] / "data")
rep = json.load(open("pm/replay_report.json")); geo = rep["geometry"]
g = np.load("pm/grid.npz"); grid = g["grid"]; glat = g["lat"].astype(np.float32)
B = np.load("pm_B.npz"); meta = json.loads(bytes(B["meta"]).decode())
phi = json.load(open("pm/phi_landings.json"))


def nn(q):
    d = ((q[:, None, :] - glat[None]) ** 2).sum(-1); i = d.argmin(1); return grid[i], d[np.arange(len(q)), i]


eps = {}
for name in ["B1_hier", "B1_ours", "B2_ours", "B2_hier"]:
    e = np.load(f"pm/{name}.npz"); Z = B[f"{name}__z"].astype(np.float32); rec = meta[name]["record"]
    land = e["path"][e["seg_end"]]
    cpos, cd = nn(Z[:, 1]); lpos, ld = nn(Z[:, 2])
    if name.endswith("ours"):
        ppos = np.array(phi[name]["pos"]); pd = np.array(phi[name]["d_nn"]); kind = "phi_landing"
    else:
        ppos, pd, kind = cpos, cd, "subgoal"
    r = dict(rep["report"][name]); r.pop("checks", None)
    eps[name] = dict(run=meta[name]["run"], task_index=meta[name]["idx"], row=rec["row"], success=rec["success"],
                     steps=rec["steps"], start=e["start"].tolist(), goal=e["goal"].tolist(),
                     path=np.round(e["path"], 4).tolist(), seg_end=e["seg_end"].tolist(), landing=land.tolist(),
                     plan_kind=kind, planned=ppos.tolist(), planned_d_nn=pd.tolist(), subgoal=cpos.tolist(),
                     subgoal_d_nn=cd.tolist(), readout_err_landing=np.linalg.norm(lpos - land, axis=1).tolist(),
                     p=[s["planned_miss"] for s in rec["segments"]], e=[s["model_err"] for s in rec["segments"]],
                     m=[s["miss"] for s in rec["segments"]], direct=[s["direct"] for s in rec["segments"]],
                     full=[s["full"] for s in rec["segments"]], replay=r)
json.dump(dict(geometry=geo, grid_spacing=0.25, n_grid=int(len(grid)), episodes=eps), open(f"{Q}/pm_episodes.json", "w"))
rows = {}
for name, k, label in [("pusht_comp", 1, "Push-T"), ("cube_dyn", 1, "Cube")]:
    e = np.load(f"seg/{name}.npz"); r = json.load(open(f"seg/{name}_report.json")); s = r["segments"][k]
    start = e["start_img"] if k == 0 else e["frames"][k - 1]
    ims = dict(start=start, subgoal=e["nn_imgs"][k, 1], predicted=e["nn_imgs"][k, 3], landing=e["frames"][k], goal=e["goal_img"])
    for kk, im in ims.items():
        Image.fromarray(im).save(f"{Q}/segments/{name}_{kk}.png")
    rows[name] = dict(domain=label, segment=k, p=s["planned_miss"], e=s["model_err"], m=s["miss"], direct=s["direct"],
                      full=s["full"], d_nn=dict(zip(["z_t", "subgoal", "landing", "predicted"], [float(x) for x in e["nn_d"][k]])),
                      nn_rows=dict(zip(["z_t", "subgoal", "landing", "predicted"], [int(x) for x in e["nn_rows"][k]])),
                      replay=dict(d_start=r["d_start"], d_land_max=max(r["d_land"]), exact_steps=r["steps"]),
                      task_success=r["success"], n_segments=len(r["segments"]))
json.dump(rows, open(f"{Q}/segments/segments.json", "w"), indent=1)
for n, v in eps.items():
    print(n, v["plan_kind"], "planned d_nn", np.round(v["planned_d_nn"], 1).tolist(), "| readout err max", round(max(v["readout_err_landing"]), 2))
print(json.dumps({k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk in ("p", "e", "m", "segment")} for k, v in rows.items()}))
