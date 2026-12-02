#!/usr/bin/env python3
"""Small per-task metadata of every task set (start, evaluated goal, closed door, expert route) -> analysis/task_meta/<SET>.json
so that the analyses need not load the pixel task files. Usage: $PY task_meta.py [SET ...]"""
import os
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

A = Path(os.environ.get("LAPA_RELEASED_ROOT", "."))
sets = sys.argv[1:] or sorted(p.name for p in (A / "tasks").iterdir() if p.is_dir())
(A / "analysis" / "task_meta").mkdir(parents=True, exist_ok=True)
for s in sets:
    out = {}
    for f in sorted(glob.glob(f"{A}/tasks/{s}/shard_*.pt")):
        d = torch.load(f, weights_only=False)
        info = d["task_info"]["tasks"]
        out[Path(f).stem.split("_")[1]] = [
            dict(start=[float(v) for v in np.asarray(x["xy"][0])], goal=[float(v) for v in np.asarray(x["xy"][-1])],
                 door=int(np.asarray(x["closed_door_idx"])[0]), expert_len=int(len(x["action"])),
                 path_doors=list(t.get("segment_path_doors") or []), cross=int(t.get("segment_cross_n_rooms") or 0))
            for x, t in zip(d["data"], info)]
    (A / "analysis" / "task_meta" / f"{s}.json").write_text(json.dumps(out))
    print(s, {k: len(v) for k, v in out.items()}, flush=True)
