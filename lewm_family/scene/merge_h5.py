#!/usr/bin/env python3
"""Merge swm-HDF5 shards (same schema) into one file; pixels are Blosc-LZ4 compressed (one chunk per frame,
as the swm writer), all other columns gzip-free. Group paths (e.g. privileged/block_0_pos) are kept, so the file
loads with stable_worldmodel's HDF5Dataset and with h5py by path. Deletes each shard after it is copied if --rm.
--copy-chunks copies the compressed pixel chunks as they are (h5py direct chunk I/O) with the first shard's filter
pipeline and chunk shape, instead of decompressing and re-encoding them as Blosc-LZ4: much faster, and it keeps the
shards' codec (e.g. zstd-9 for PointMaze). All shards must share that pipeline.
Usage: merge_h5.py --out scene_play.h5 shard_*.h5 [--rm] [--copy-chunks]"""
import argparse
import time
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--rm", action="store_true")
p.add_argument("--copy-chunks", action="store_true")
p.add_argument("shards", nargs="+")
a = p.parse_args()
shards = sorted(a.shards)
cols = []
with h5py.File(shards[0], "r") as f:
    f.visititems(lambda n, o: cols.append(n) if isinstance(o, h5py.Dataset) and n not in ("ep_len", "ep_offset") else None)
    epcols = [c for c in cols if c.startswith("ep_")]          # per-episode metadata (e.g. ep_task), concatenated
    cols = [c for c in cols if c not in epcols]
    spec = {c: (f[c].shape[1:], f[c].dtype) for c in cols}
    epspec = {c: (f[c].shape[1:], f[c].dtype) for c in epcols}
    attrs = dict(f.attrs)
    pix_dcpl = f["pixels"].id.get_create_plist() if a.copy_chunks else None
    pix_type = f["pixels"].id.get_type() if a.copy_chunks else None
t0 = time.time()
with h5py.File(a.out, "w") as g:
    for c, (shp, dt) in spec.items():
        if c == "pixels" and a.copy_chunks:
            space = h5py.h5s.create_simple((0, *shp), (h5py.h5s.UNLIMITED, *shp))
            h5py.h5d.create(g.id, b"pixels", pix_type, space, dcpl=pix_dcpl)
            continue
        kw = dict(chunks=(1, *shp), **hdf5plugin.Blosc(cname="lz4", clevel=5, shuffle=hdf5plugin.Blosc.SHUFFLE)) \
            if c == "pixels" else dict(chunks=True)
        g.create_dataset(c, shape=(0, *shp), maxshape=(None, *shp), dtype=dt, **kw)
    for c, (shp, dt) in epspec.items():
        g.create_dataset(c, shape=(0, *shp), maxshape=(None, *shp), dtype=dt)
    for k, v in attrs.items():
        if k != "task_file":
            g.attrs[k] = v
    g.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int32)
    g.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)
    ptr = 0
    for si, s in enumerate(shards):
        with h5py.File(s, "r") as f:
            L = f["ep_len"][:].astype(np.int64)
            n = int(L.sum())
            for c in cols:
                ds = g[c]
                ds.resize(ptr + n, axis=0)
                if c == "pixels" and a.copy_chunks:
                    sid, did, zeros = f[c].id, ds.id, (0,) * (len(ds.shape) - 1)
                    for i in range(n):
                        mask, chunk = sid.read_direct_chunk((i, *zeros))
                        did.write_direct_chunk((ptr + i, *zeros), chunk, mask)
                    continue
                for i in range(0, n, 2000):
                    ds[ptr + i:ptr + min(n, i + 2000)] = f[c][i:min(n, i + 2000)]
            m = g["ep_len"].shape[0]
            for c in epspec:
                g[c].resize(m + len(L), axis=0); g[c][m:] = f[c][:]
            g["ep_len"].resize(m + len(L), axis=0); g["ep_len"][m:] = L
            offs = ptr + np.concatenate([[0], np.cumsum(L)[:-1]])
            g["ep_offset"].resize(m + len(L), axis=0); g["ep_offset"][m:] = offs
            ptr += n
        if a.rm:
            Path(s).unlink()
        print(f"merged {si + 1}/{len(shards)} {s}: total rows {ptr}, {time.time() - t0:.0f}s", flush=True)
print("MERGE_DONE", a.out, ptr, flush=True)
