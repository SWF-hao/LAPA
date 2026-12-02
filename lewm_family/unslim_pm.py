#!/usr/bin/env python3
"""Rebuild a sparse pointmaze.h5 from the npz written by analysis/slim_pm.py: all small datasets in full, and the pixel
chunks (one frame per chunk, Blosc) of the rows that the v1 tasks read; other pixel chunks stay unallocated.
Usage: python unslim_pm.py pointmaze_slim.npz pointmaze.h5"""
import json
import sys

import h5py
import hdf5plugin
import numpy as np

z = np.load(sys.argv[1], allow_pickle=False)
shape = tuple(int(x) for x in z["px_shape"])
with h5py.File(sys.argv[2], "w") as h5:
    for k, v in json.loads(str(z["attrs"])).items():
        h5.attrs[k] = v
    for k in ("action", "ep_len", "ep_offset", "id", "observation", "step_idx"):
        h5.create_dataset(k, data=z[k])
    px = h5.create_dataset("pixels", shape=shape, dtype=np.uint8, chunks=(1,) + shape[1:],
                           **hdf5plugin.Blosc(cname="zstd", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE))
    off = np.concatenate([[0], np.cumsum(z["px_len"])])
    data = z["px_data"]
    for i, r in enumerate(z["px_rows"]):
        px.id.write_direct_chunk((int(r), 0, 0, 0), data[off[i]:off[i + 1]].tobytes(), filter_mask=int(z["px_mask"][i]))
with h5py.File(sys.argv[2], "r") as h5:     # check: decoded frames are real images
    rows = z["px_rows"]
    fr = h5["pixels"][int(rows[0])]
    print("UNSLIM_DONE", h5["pixels"].shape, "rows", len(rows), "first frame mean %.1f std %.1f" % (fr.mean(), fr.std()),
          "attrs", dict(h5.attrs))
