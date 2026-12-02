#!/usr/bin/env python3
"""Check that this server's LeWM (remapped ViT keys) encodes archived frames to the latents that v1 stored on server A:
z_t of the first segment of every episode of a v1 practice run = encoding of the archived start frame (row).
Usage (AIL_DOMAIN=pointmaze): python check_wm.py RUN [RUN ...]"""
import json
import sys

import h5py
import numpy as np
import torch

from ail_common import HDF5, RUNS, encode_frames, load_world_model

dev = torch.device("cuda")
wm = load_world_model(dev)
worst = 0.0
with h5py.File(HDF5, "r") as h5:
    for run in sys.argv[1:]:
        d = RUNS / "eval" / run
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)
        i, rows, ref = 0, [], []
        for rec in res["records"]:
            if rec["segments"]:
                rows.append(rec["row"]); ref.append(lat[i, 0])
            i += len(rec["segments"])
        img = np.stack([np.asarray(h5["pixels"][r], np.uint8) for r in rows])
        z = encode_frames(wm, img, dev).float().cpu().numpy()
        ref = np.stack(ref)
        rel = np.linalg.norm(z - ref, axis=1) / np.linalg.norm(ref, axis=1)
        worst = max(worst, float(rel.max()))
        print(run, "episodes", len(rows), "rel err mean %.2e max %.2e" % (rel.mean(), rel.max()), "|z| %.1f" % np.linalg.norm(ref, axis=1).mean(),
              "sq dist mean %.4f" % ((z - ref) ** 2).sum(1).mean())
print("CHECK_WM", "OK" if worst < 5e-3 else "MISMATCH", "worst rel err %.2e" % worst)
