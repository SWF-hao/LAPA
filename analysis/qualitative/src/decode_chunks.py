"""Decode Blosc-compressed HDF5 chunks dumped by dump_scene_chunks.py (needs hdf5plugin). Returns {row: HxWx3 uint8}."""
import os, tempfile, h5py, hdf5plugin, numpy as np  # noqa: F401


def decode(npz_path):
    z = np.load(npz_path)
    rows = [int(r) for r in z["rows"]]
    tmp = tempfile.mktemp(suffix=".h5")
    with h5py.File(tmp, "w") as f:
        d = f.create_dataset("p", shape=(len(rows), 224, 224, 3), dtype=np.uint8, chunks=(1, 224, 224, 3),
                             compression=int(z["filter_id"]), compression_opts=tuple(int(c) for c in z["cd"]))
        for i, r in enumerate(rows):
            d.id.write_direct_chunk((i, 0, 0, 0), z[f"r{r}"].tobytes(), filter_mask=0)
    with h5py.File(tmp, "r") as f:
        arr = f["p"][:]
    os.remove(tmp)
    return {r: arr[i] for i, r in enumerate(rows)}
