"""Showcase data for Cube / Scene (server C re-runs, visualization only) and FourRoom (server B re-run, visualization only)
into analysis/qualitative/data/showcase3. Usage: prep_showcase3.py cube c2 | scene s1 | fourroom t6 | antmaze t<local index>"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
Q = Path(__file__).resolve().parents[1] / "data" / "showcase3"; Q.mkdir(parents=True, exist_ok=True)
dom, tk = sys.argv[1], sys.argv[2]
if dom in ("cube", "scene"):
    F = np.load(f"{dom}_show.npz"); rep = json.loads(bytes(F["report"]).decode())
    ms = [m for m in ("flat", "hier", "kappa", "relabel", "phidemo", "r1") if f"{tk}_{m}" in rep]
    assert "r1" in ms and "hier" in ms, ms
    Image.fromarray(F[f"{tk}_r1__start"]).save(Q / f"{dom}_start.png"); Image.fromarray(F[f"{tk}_r1__goal"]).save(Q / f"{dom}_goal.png")
    out = {}
    for m in ms:
        fr = F[f"{tk}_{m}__frames"]; r = rep[f"{tk}_{m}"]
        for k in range(min(len(F[f"{tk}_r1__frames"]), len(fr))):
            Image.fromarray(fr[k]).save(Q / f"{dom}_{m}_seg{k + 1}.png")
        Image.fromarray(fr[-1]).save(Q / f"{dom}_{m}_final.png")
        out[m] = dict(success=r["success"], steps=r["steps"], n_frames=int(len(fr)), row=r["row"], es=r["es"], idx=r["idx"])
    json.dump(dict(task=dict(domain=dom, G=150, h=0, eval_seed=out["r1"]["es"], index=out["r1"]["idx"], row=out["r1"]["row"]),
                   source="server C re-run, visualization only", report=out), open(Q / f"{dom}.json", "w"), indent=1)
    print(dom, tk, {m: (v["success"], v["steps"]) for m, v in out.items()})
elif dom == "antmaze":
    F = np.load("ant_show.npz"); meta = json.loads(bytes(F["meta"]).decode())["meta"]
    out = {}; arr = {k: F[k] for k in ("maze_map", "unit", "offset_x", "offset_y")}
    for m, key in (("hier", "hier"), ("phidemo", "phidemo"), ("l1demo", "l1demo"), ("l1", "r1")):
        arr[f"{key}__path"] = F[f"{tk}_{m}__path"]; arr[f"{key}__seg_end"] = F[f"{tk}_{m}__seg_end"]
        out[key] = meta[f"{tk}_{m}"]
    arr["goal_pos"] = F[f"{tk}__goal"]
    np.savez(Q / "antmaze.npz", **arr)
    json.dump(dict(task=dict(domain="antmaze", model="hjepa_l2", checkpoint=42, task_set="E", shard=1,
                             local_index=int(tk[1:]), global_index=25 + int(tk[1:])),
                   source="server C re-run, visualization only", budget=350, report=out), open(Q / "antmaze.json", "w"), indent=1)
    print("antmaze", tk, out)
else:
    F = np.load("fourroom_show.npz"); meta = json.loads(bytes(F["meta"]).decode())
    out = {}; arr = {}
    for m, key in (("hier", "hier"), ("phidemo", "phidemo"), ("both", "r1")):
        arr[f"{key}__path"] = F[f"{tk}_{m}__path"]; arr[f"{key}__seg_end"] = F[f"{tk}_{m}__seg_end"]
        out[key] = meta[f"{tk}_{m}"]
    arr["goal_pos"] = F[f"{tk}__goal_pos"]
    np.savez(Q / "fourroom.npz", **arr)
    Image.fromarray(F[f"{tk}__start_img"]).save(Q / "fourroom_start.png"); Image.fromarray(F[f"{tk}__goal_img"]).save(Q / "fourroom_goal.png")
    json.dump(dict(task=dict(domain="fourroom", model="hjepa_l2", checkpoint=42, task_set="X3_85", shard=0, index=int(tk[1:])),
                   source="server B re-run, visualization only", budget=240, report=out), open(Q / "fourroom.json", "w"), indent=1)
    print("fourroom", tk, out)
