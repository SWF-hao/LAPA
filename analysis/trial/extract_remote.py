import os
import glob, json, re, sys
R = os.environ.get("LAPA_ROOT", ".") + "/runs/pointmaze"
out = {"eval": {}, "idem": {}}
for f in sorted(glob.glob(R + "/eval/h?_nt*_G*_full_s*/result.json")):
    res = json.load(open(f))
    segs = [s for r in res["records"] for s in r["segments"]]
    k0 = [s for s in segs if s.get("kstar") == 0]
    out["eval"][res["summary"]["name"]] = dict(
        succ=[int(r["success"]) for r in res["records"]], steps=[r["steps"] for r in res["records"]],
        segs=len(segs), kstar0=len(k0), keep_sub=sum(1 for s in k0 if s.get("handoff_keep_sub")),
        sub_steps=[s["sub_step"] for s in segs if s["full"] and not s["direct"]][:20000:7], handoff=res["summary"].get("handoff"),
        phi=res["summary"].get("phi"), sec=res["summary"]["sec"])
for f in sorted(glob.glob(R + "/idem/*/result.json")):
    res = json.load(open(f))
    out["idem"][res["summary"]["tag"]] = dict(summary=res["summary"],
        rows=[{k: r[k] for k in ("direct", "gap", "idem", "noise", "move", "cmd", "xy_move", "xy_idem", "xy_noise")} for r in res["rows"]])
json.dump(out, sys.stdout)
