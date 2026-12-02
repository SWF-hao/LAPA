"""Showcase data, from the server C replays, into data/showcase2:
round 1 vs the other planners: PointMaze q1 (h0, eval seed 222, task 24), Push-T t7 (h0, eval seed 222, task 47)."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
Q = Path(__file__).resolve().parents[1] / "data" / "showcase2"
Q.mkdir(parents=True, exist_ok=True)
R1 = json.load(open("pm_r1.json"))
M1 = json.loads(bytes(np.load("pm_r1.npz")["meta"]).decode())
PE = {**json.load(open("phi_err_r1.json")), **json.load(open("phi_err_c2r2.json"))}


def ep(R, M, name, planned=None):
    e, rec = R[name], M[name]["record"]
    p = np.array(e["path"]); la = p[e["seg_end"]]
    d = dict(run=M[name]["run"], idx=M[name]["idx"], row=rec["row"], success=e["success"], steps=e["steps"],
             exact=e["exact"], d_lat_max=e["d_lat_max"], start=e["start"], goal=e["goal"], path=e["path"],
             landing=la.tolist(), direct=[s["direct"] for s in rec["segments"]],
             p=[s["planned_miss"] for s in rec["segments"]])
    if planned == "subgoal":
        d["planned"], d["planned_d"] = e["nn_target"], e["d_target"]
    elif planned == "phi":
        d["planned"], d["planned_d"] = e["nn_phi"], e["d_phi"]
    return d


r1 = {k: ep(R1, M1, f"q1_{k}") for k in ("flat", "kappa", "relabel", "phidemo")}
r1["hier"] = ep(R1, M1, "q1_hier", "subgoal"); r1["r1"] = ep(R1, M1, "q1_r1", "phi")
json.dump(dict(task=dict(domain="pointmaze", G=150, h=0, eval_seed=222, index=24), tau=75.0, episodes=r1,
               phi_err_median=dict(r1=PE["q1_r1"]["median_full"])), open(Q / "pm_round1.json", "w"))
F = np.load("pt_r1_frames.npz"); rep = json.loads(bytes(F["report"]).decode())


def save_frames(tag, out, pls, nseg):
    Image.fromarray(F[f"{tag}_{pls[0]}__start"]).save(Q / f"{out}_start.png")
    Image.fromarray(F[f"{tag}_{pls[0]}__goal"]).save(Q / f"{out}_goal.png")
    info = {}
    for pl in pls:
        fr = F[f"{tag}_{pl}__frames"]
        for k in range(min(nseg, len(fr))):
            Image.fromarray(fr[k]).save(Q / f"{out}_{pl}_seg{k + 1}.png")
        Image.fromarray(fr[-1]).save(Q / f"{out}_{pl}_final.png")
        info[pl] = dict(rep[f"{tag}_{pl}"], n_frames=int(len(fr)), seg_end_step=F[f"{tag}_{pl}__seg_end_step"].tolist())
    return info


i7 = save_frames("t7", "pt_round1", ["hier", "r1", "flat", "kappa", "relabel", "phidemo", "r2"], 4)
json.dump(dict(round1=dict(task=dict(domain="pusht", G=150, h=0, eval_seed=222, index=47), report=i7)),
          open(Q / "pusht.json", "w"), indent=1)
print("ok", {k: (v["success"], v["steps"]) for k, v in i7.items()})
