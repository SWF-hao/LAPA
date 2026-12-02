"""VISUALIZATION ONLY. AntMaze (released H-JEPA, checkpoint 42, evaluation shard 1 = tasks 25-49): compare the
position-recording re-runs with the study's logged results, and export the paths (maze coordinates) of the tasks on
which LAPA (round 1 = level 1 adapted on practice, run tag l1) succeeds and the offline planner, Phi from demonstrations
and level 1 adapted on demonstrations fail, with the maze layout and the start/goal positions."""
import os
import json
from pathlib import Path
import numpy as np, torch
GS = os.environ.get("LAPA_RELEASED_ROOT", "."); V = Path(os.environ.get("LAPA_VIZ_ROOT", ".") + "/out/ant")
d = torch.load(f"{GS}/tasks/ant/E/shard_01.pt", map_location="cpu", weights_only=False)
M = ["hier", "phidemo", "l1demo", "l1"]
rd = lambda f: {json.loads(l)["task"]: json.loads(l) for l in open(f) if l.strip()}  # noqa: E731
res = {m: rd(V / m / "E_01" / "results.jsonl") for m in M}
log = {m: rd(f"{GS}/runs/ant_hjepa_l2/h42/{m}/E_01/results.jsonl") for m in M}
P = {m: np.load(V / m / "E_01" / "positions.npz") for m in M}
n = len(res["l1"])
print("re-run success rates", {m: round(np.mean([r["success"] for r in res[m].values()]), 2) for m in M},
      "| logged", {m: round(np.mean([r["success"] for r in log[m].values()]), 2) for m in M})
print("re-run equals log on", {m: sum(res[m][t]["success"] == log[m][t]["success"] for t in range(n)) for m in M}, "of", n)
base = ["hier", "phidemo", "l1demo"]
cands = [t for t in range(n) if res["l1"][t]["success"] and not any(res[b][t]["success"] for b in base)]
agree = [t for t in cands if log["l1"][t]["success"] and not any(log[b][t]["success"] for b in base)]
print("LAPA wins in the re-run (local index):", cands, "| logged the same way:", agree)
geo = P["l1"]
out = dict(maze_map=geo["maze_map"], unit=geo["unit"], offset_x=geo["offset_x"], offset_y=geo["offset_y"])
meta = {}
for t in cands:
    x = d["data"][t]
    # the evaluator's goal is the last frame of the task window (goal_state_mode dataset_full), not the goal_xy column
    start = np.asarray(x["xy"][0], np.float32); goal = np.asarray(x["xy"][-1], np.float32)
    out[f"t{t}__start"] = start; out[f"t{t}__goal"] = goal
    for m in M:
        pos = P[m]["pos"][:, t]
        if res[m][t]["success"]:   # drawn up to the first recorded step within the success radius (goal_tol = 1.0);
            inside = np.linalg.norm(pos - goal, axis=1) <= 1.0          # the evaluator's step count starts 3 steps later
            T = int(np.argmax(inside)) + 1 if inside.any() else int(res[m][t]["steps"])
        else:
            T = 350
        p = np.concatenate([start[None], pos[:T]], 0)
        out[f"t{t}_{m}__path"] = p; out[f"t{t}_{m}__seg_end"] = np.arange(10, len(p), 10)
        meta[f"t{t}_{m}"] = dict(success=bool(res[m][t]["success"]), steps=int(res[m][t]["steps"]) if res[m][t]["success"] else 350,
                                 drawn_steps=T, logged_success=bool(log[m][t]["success"]))
np.savez(V / "ant_show.npz", meta=np.frombuffer(json.dumps(dict(meta=meta, agree=agree)).encode(), np.uint8), **out)
print("saved", len(cands), "tasks; maze unit", float(geo["unit"]), "offsets", float(geo["offset_x"]), float(geo["offset_y"]),
      "map", np.asarray(geo["maze_map"]).shape)
