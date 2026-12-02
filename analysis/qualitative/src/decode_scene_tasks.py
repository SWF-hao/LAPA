"""Decode the Blosc pixel chunks of scene_tasks_raw.npz (hdf5plugin) -> inputs/scene_tasks.npz with HxWx3 frames."""
import os, tempfile, numpy as np, h5py, hdf5plugin  # noqa: F401
H = os.path.expanduser(os.environ.get("LAPA_VIZ_ROOT", ".") + "/inputs")
z = np.load(f"{H}/scene_tasks_raw.npz"); out = {k: z[k] for k in z.files if not k.endswith("pixc")}
keys = [k for k in z.files if k.endswith("pixc")]
tmp = tempfile.mktemp(suffix=".h5")
with h5py.File(tmp, "w") as f:
    d = f.create_dataset("p", shape=(len(keys), 224, 224, 3), dtype=np.uint8, chunks=(1, 224, 224, 3),
                         compression=int(z["filter_id"]), compression_opts=tuple(int(c) for c in z["cd"]))
    for i, k in enumerate(keys):
        d.id.write_direct_chunk((i, 0, 0, 0), z[k].tobytes(), filter_mask=0)
with h5py.File(tmp, "r") as f:
    arr = f["p"][:]
os.remove(tmp)
for i, k in enumerate(keys):
    out[k[:-4] + "pix"] = arr[i]          # r..__pixc -> r..__pix, r..__g_pixc -> r..__g_pix
np.savez(f"{H}/scene_tasks.npz", **out); print("decoded", len(keys))
