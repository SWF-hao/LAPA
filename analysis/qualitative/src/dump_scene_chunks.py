"""Dump raw (Blosc-compressed) pixel chunks of scene_play.h5 rows; decoded on server C with hdf5plugin (decode_chunks.py)."""
import os
import sys, h5py, numpy as np
rows = [int(r) for r in sys.argv[2].split(",")]
f = h5py.File(os.environ.get("LAPA_ROOT", ".") + "/data/scene/scene_play.h5", "r")
d = f["pixels"]
pl = d.id.get_create_plist()
fid, flags, cd, name = pl.get_filter(0)
out = {}
for r in rows:
    fm, b = d.id.read_direct_chunk((r, 0, 0, 0))
    assert fm == 0
    out[f"r{r}"] = np.frombuffer(b, np.uint8)
np.savez(sys.argv[1], rows=np.array(rows), filter_id=np.array(fid), cd=np.array(cd), **out)
print("dumped", len(rows), "rows")
