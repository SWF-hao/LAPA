#!/usr/bin/env python3
"""Pack the parts of the PointMaze dataset that the v1 tasks touch, for the v2 trials on server C (slow uplink).

Evaluation / practice tasks read the start frame (row) and the goal frame (row + G) of archived episodes, plus the small
index / state / action datasets. This script collects every (row, row + G) used by any v1 run in the backup and stores
the raw (still Blosc-compressed) pixel chunks of those rows together with the small datasets in one npz; unslim_pm.py
rebuilds a sparse pointmaze.h5 on the server (unwritten pixel chunks read as zeros and are never touched by those tasks).
Usage: python3 slim_pm.py OUT.npz
"""
import os
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

B = Path(os.environ.get("LAPA_ROOT", "."))
rows = set()
tasks = {}
for d in sorted((B / "runs/pointmaze/eval").iterdir()):
    f = d / "result.json"
    if d.name.startswith("._") or not f.exists():
        continue
    res = json.loads(f.read_text())
    G = int(res["summary"]["goal_offset"])
    key = (res["summary"].get("split"), G, res["summary"].get("eval_seed"), bool(res["summary"].get("nontrivial")))
    tasks[key] = len(res["records"])
    for r in res["records"]:
        rows.update((int(r["row"]), int(r["row"]) + G))
rows = np.array(sorted(rows), np.int64)
print("task sets:", len(tasks), "unique rows:", len(rows))
for k in sorted(tasks, key=str):
    print("  ", k, tasks[k])
out = {}
with h5py.File(B / "data/pointmaze/pointmaze.h5", "r") as h5:
    for k in ("action", "ep_len", "ep_offset", "id", "observation", "step_idx"):
        out[k] = h5[k][:]
    px = h5["pixels"]
    blobs, masks = [], []
    for r in rows:
        mask, raw = px.id.read_direct_chunk((int(r), 0, 0, 0))
        blobs.append(np.frombuffer(raw, np.uint8)); masks.append(mask)
    out.update(px_rows=rows, px_len=np.array([len(b) for b in blobs], np.int64), px_data=np.concatenate(blobs),
               px_mask=np.array(masks, np.int64), px_shape=np.array(px.shape, np.int64),
               attrs=np.array(json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in h5.attrs.items()})))
np.savez(sys.argv[1], **out)
print("wrote", sys.argv[1], "%.1f MB" % (Path(sys.argv[1]).stat().st_size / 2**20), "pixel bytes %.1f MB" % (len(out["px_data"]) / 2**20))
