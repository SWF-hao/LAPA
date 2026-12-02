"""Extract logged episodes (records, per-segment latents and executed plans) from the server A run backup."""
import os
import json, sys
import numpy as np
A = os.environ.get("LAPA_ROOT", ".") + "/runs"


def episode(dom, run, idx):
    d = f"{A}/{dom}/eval/{run}"
    r = json.load(open(f"{d}/result.json"))
    recs = r["records"]
    off = sum(len(recs[j]["segments"]) for j in range(idx))
    n = len(recs[idx]["segments"])
    Z = np.load(f"{d}/segment_latents.npy", mmap_mode="r")
    P = np.load(f"{d}/segment_plans.npy", mmap_mode="r")
    tot = sum(len(x["segments"]) for x in recs)
    assert Z.shape[0] == P.shape[0] == tot, (Z.shape, P.shape, tot)
    return dict(summary=r["summary"], record=recs[idx], z=np.array(Z[off:off + n]), plans=np.array(P[off:off + n]))


if __name__ == "__main__":
    out, spec = sys.argv[1], json.loads(sys.argv[2])   # spec: {name: [dom, run, idx]}
    arrs, meta = {}, {}
    for name, (dom, run, idx) in spec.items():
        e = episode(dom, run, idx)
        arrs[f"{name}__z"] = e["z"]; arrs[f"{name}__plans"] = e["plans"]
        meta[name] = dict(dom=dom, run=run, idx=idx, summary=e["summary"], record=e["record"])
        rec = e["record"]
        print(name, run, idx, "row", rec["row"], "success", rec["success"], "steps", rec["steps"], "segs", len(rec["segments"]),
              "z", e["z"].shape, e["z"].dtype, "plans", e["plans"].shape)
    np.savez(out, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrs)
