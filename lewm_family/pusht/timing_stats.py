#!/usr/bin/env python3
"""Wall-clock per held-out episode and per replanning step for each planner (from result.json 'sec' and segment
counts), pooled over high-level and eval seeds; plus the total GPU-process hours of all evaluation runs.
Usage: python3 timing_stats.py -> runs/timing.json"""
import os
import json
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", ".") + "/runs")
SPEC = {"pusht": {"flat": ["flat"], "hier": ["hier", "h1_hier", "h2_hier"], "phi": ["hierPhi", "h1_hierPhi", "h2_hierPhi"],
                  "kappa": ["hierK1", "h1_hierK1", "h2_hierK1"]},
        "tworoom": {"flat": ["ntflat"], "hier": [f"h{h}_nthier" for h in range(3)], "phi": [f"h{h}_nthierPhi" for h in range(3)]},
        "cube": {"flat": ["ntflat"], "hier": ["nthier", "h1_nthier", "h2_nthier"], "phi": ["nthierPhi", "h1_nthierPhi", "h2_nthierPhi"]}}
out, total = {}, {}
for dom in ("pusht", "cube", "tworoom", "scene", "libero", "pointmaze"):
    E = W / dom / "eval"
    if not E.is_dir():
        continue
    secs = 0.0
    for f in E.glob("*/result.json"):
        try:
            secs += json.loads(f.read_text())["summary"].get("sec", 0.0)
        except Exception:
            pass
    total[dom] = secs / 3600
    for m, tags in SPEC.get(dom, {}).items():
        for G in (25, 50, 100, 150):
            sec, eps, segs = 0.0, 0, 0
            for t in tags:
                for s in (111, 123, 222, 333, 444):
                    f = E / f"{t}_G{G}_full_s{s}" / "result.json"
                    if f.exists():
                        r = json.loads(f.read_text())
                        sec += r["summary"]["sec"]
                        eps += len(r["records"])
                        segs += sum(len(x["segments"]) for x in r["records"])
            if eps:
                out[f"{dom}/{m}@G{G}"] = dict(sec_per_episode=sec / eps, sec_per_segment=sec / max(segs, 1), episodes=eps)
(W / "timing.json").write_text(json.dumps(dict(per_method=out, eval_hours=total), indent=1))
for k, v in out.items():
    print(f"{k:22s} {v['sec_per_episode']:7.1f} s/episode {v['sec_per_segment']:6.2f} s/segment (n={v['episodes']})")
print("eval process-hours:", {k: round(v) for k, v in total.items()})
