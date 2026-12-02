"""VISUALIZATION ONLY. FourRoom X3_85 shard 0, H-JEPA checkpoint 42: compare the position-recording re-runs with the
study's logged results (success per task), and export the paths (pixel coordinates = image positions) of the tasks
on which LAPA (round 1 = Phi + adapted level 1, run tag both) succeeds and the offline planner and Phi from
demonstrations fail, together with the start frame and the goal position."""
import os
import json
from pathlib import Path
import numpy as np, torch
A = os.environ.get("LAPA_RELEASED_ROOT", "."); V = Path(os.environ.get("LAPA_VIZ_ROOT", ".") + "/fourroom")
d = torch.load(f"{A}/tasks/X3_85/shard_00.pt", map_location="cpu", weights_only=False)
M = ["hier", "phidemo", "both"]
rd = lambda f: {json.loads(l)["task"]: json.loads(l) for l in open(f) if l.strip()}  # noqa: E731
res = {m: rd(V / m / "X3_85_00" / "results.jsonl") for m in M}
log = {m: rd(f"{A}/runs_b/h42/{m}/X3_85_00/results.jsonl") for m in M}
pos = {m: np.load(V / m / "X3_85_00" / "positions.npz")["pos"] for m in M}
same = {m: sum(res[m][t]["success"] == log[m][t]["success"] for t in range(25)) for m in M}
print("re-run success equals the logged success on", same, "of 25 tasks; steps (T, envs):", {m: pos[m].shape for m in M})
cands = [t for t in range(25) if res["both"][t]["success"] and not res["hier"][t]["success"] and not res["phidemo"][t]["success"]]
print("tasks with LAPA success and offline/Phi-demo failure in the re-run:", cands,
      "| of these, logged the same way:", [t for t in cands if log["both"][t]["success"] and not log["hier"][t]["success"] and not log["phidemo"][t]["success"]])
out, meta = {}, {}
for t in cands:
    x = d["data"][t]; g = d["goal_steps"][t]
    start = x["xy"][0].numpy().astype(np.float32)
    out[f"t{t}__start_img"] = x["pixels"][0].permute(1, 2, 0).numpy()
    out[f"t{t}__goal_img"] = x["pixels"][g].permute(1, 2, 0).numpy()
    out[f"t{t}__goal_pos"] = x["xy"][g].numpy().astype(np.float32)
    for m in M:
        T = int(res[m][t]["steps"]) if res[m][t]["success"] else 240
        p = np.concatenate([start[None], pos[m][:T, t]], 0)
        out[f"t{t}_{m}__path"] = p
        out[f"t{t}_{m}__seg_end"] = np.arange(10, len(p), 10)
        meta[f"t{t}_{m}"] = dict(success=bool(res[m][t]["success"]), steps=T, logged_success=bool(log[m][t]["success"]))
np.savez(V / "fourroom_show.npz", meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **out)
print("saved", len(cands), "tasks")
