import os
import json, glob, sys
import numpy as np, h5py, hdf5plugin
W = os.environ.get("LAPA_ROOT", ".")
tag = sys.argv[1] if len(sys.argv) > 1 else "ntflat"
f = h5py.File(f"{W}/data/scene/scene_play.h5", "r")
pos = f["privileged/block_0_pos"][:]; btn = f["button_states"][:]
drw = f["privileged/drawer_pos"][:].reshape(len(pos), -1)[:, 0]; win = f["privileged/window_pos"][:].reshape(len(pos), -1)[:, 0]
for G in (25, 50, 100, 150):
    rs = []
    for fn in glob.glob(f"{W}/runs/scene/eval/{tag}_G{G}_full_s*/result.json"):
        rs += json.load(open(fn))["records"]
    if not rs:
        continue
    kinds = {"cube": [], "drawer": [], "window": [], "button": []}
    nk = []
    for r in rs:
        a, b = r["row"], r["row"] + G
        k = []
        if np.linalg.norm(pos[b] - pos[a]) > 0.05: k.append("cube")
        if abs(drw[b] - drw[a]) > 0.05: k.append("drawer")
        if abs(win[b] - win[a]) > 0.05: k.append("window")
        if (btn[b] != btn[a]).any(): k.append("button")
        nk.append(len(k))
        for kk in k:
            kinds[kk].append(r["success"])
    print(f"{tag} G{G} n={len(rs)} success={np.mean([r['success'] for r in rs]):.3f} objects-changed mean={np.mean(nk):.2f}",
          {k: (len(v), round(float(np.mean(v)), 2) if v else None) for k, v in kinds.items()}, flush=True)
