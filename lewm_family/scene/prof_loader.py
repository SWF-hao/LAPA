import os
import sys, time, numpy as np, torch, h5py, hdf5plugin
sys.argv = ["x"]
sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/src/scene")
from train_lewm import Windows
from torch.utils.data import DataLoader
H5 = os.environ.get("LAPA_ROOT", ".") + "/data/libero/libero_goal.h5"
with h5py.File(H5, "r") as f:
    L, O = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
ds = Windows(H5, np.arange(len(L)), L, O, np.zeros(7), np.ones(7))
t = time.time()
for i in range(20): ds[np.random.randint(len(ds))]
print("single-sample read ms", (time.time() - t) / 20 * 1000)
for nw in (10, 24):
    dl = DataLoader(ds, batch_size=128, shuffle=True, num_workers=nw, drop_last=True, prefetch_factor=4, persistent_workers=False)
    it = iter(dl); next(it)
    t = time.time()
    for k in range(10): next(it)
    print("workers", nw, "sec/batch", (time.time() - t) / 10)
