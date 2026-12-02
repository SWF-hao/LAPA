"""Figure A inputs: start and goal images of task 0 (eval seed 111, longest G) per LeWM domain, and of task 0 of the
released-checkpoint task sets on server C. Writes out/taskA/<dom>_{start,goal}.png and out/taskA/meta.json."""
import os
import json, sys
from pathlib import Path
import h5py, hdf5plugin, numpy as np, torch  # noqa: F401
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decode_chunks import decode

V = Path(os.environ.get("LAPA_VIZ_ROOT", "."))
RR = Path(os.environ.get("LAPA_RELEASED_ROOT", "."))
LR = Path(os.environ.get("LAPA_ROOT", "."))
OUT = V / "out/taskA"
OUT.mkdir(parents=True, exist_ok=True)
# task 0 of eval seed 111 at the longest G, from the server A result.json records (row = ep_offset[episode] + start_step)
TASKS = {"pusht": dict(h5=RR / "home/pusht_expert_train.h5", row=1997067, ep=15971, st=3, G=150),
         "cube": dict(h5=LR / "data/cube/extracted/cube_single_expert.h5", row=1737859, ep=8646, st=13, G=150),
         "tworoom": dict(h5=LR / "data/tworoom/raw/tworoom.h5", row=123386, ep=1345, st=0, G=100),
         "pointmaze": dict(h5=LR / "data/pointmaze/pointmaze.h5", row=987651, ep=1971, st=180, G=150)}
meta = {}
for dom, t in TASKS.items():
    with h5py.File(t["h5"], "r") as f:
        off = int(f["ep_offset"][t["ep"]]); L = int(f["ep_len"][t["ep"]])
        assert off + t["st"] == t["row"], (dom, off, t)
        assert t["st"] + t["G"] < L, (dom, L)
        s = np.asarray(f["pixels"][t["row"]]); g = np.asarray(f["pixels"][t["row"] + t["G"]])
        extra = {}
        if "observation" in f and dom == "pointmaze":
            extra = dict(start_xy=f["observation"][t["row"]].tolist(), goal_xy=f["observation"][t["row"] + t["G"]].tolist())
    for k, im in (("start", s), ("goal", g)):
        Image.fromarray(im).save(OUT / f"{dom}_{k}.png")
    meta[dom] = dict(t, h5=str(t["h5"]), start_mean=float(s.mean()), goal_mean=float(g.mean()), shape=list(s.shape), **extra)
    print(dom, "ok", s.shape, "means", round(float(s.mean()), 1), round(float(g.mean()), 1), extra)
# Scene: archived frames decoded from the SSD's compressed chunks
fr = decode(V / "inputs/scene_taskA.npz")
for k, r in (("start", 1344607), ("goal", 1344757)):
    Image.fromarray(fr[r]).save(OUT / f"scene_{k}.png")
meta["scene"] = dict(row=1344607, ep=4467, st=40, G=150, start_mean=float(fr[1344607].mean()), goal_mean=float(fr[1344757].mean()))
print("scene ok", fr[1344607].shape)
# released checkpoints (H-JEPA / HWM): task 0 of the evaluation task sets; init = window[0], goal = window[-1]
for env in ("pusht", "ant", "cube"):
    d = torch.load(RR / f"tasks/{env}/E_all.pt", map_location="cpu", weights_only=False)
    x = d["data"][0]
    px = x["pixels"].permute(0, 2, 3, 1).numpy()
    s, g = px[0], px[-1]
    info = dict(ep=d["episodes_idx"][0], start=d["start_steps"][0], budget=d["eval_budget"], frames=len(px))
    if "goal" in x:
        gg = x["goal"].permute(0, 2, 3, 1).numpy()
        info["goal_col_equals_last"] = bool(np.array_equal(gg[0], g)), bool(np.array_equal(gg[-1], g))
        g = gg[0]
    for k, im in (("start", s), ("goal", g)):
        Image.fromarray(im).save(OUT / f"rel_{env}_{k}.png")
    meta[f"rel_{env}"] = dict(info, shape=list(s.shape))
    print("rel", env, info, s.shape)
json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
