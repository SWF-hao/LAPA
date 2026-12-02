"""Data for the attribution scatter: (p, e) of every failed segment (m > tau) of round-0 practice, LeWM family, three
high-level seeds; same segments as the routing and Table v2-attr (fully executed, pursued a subgoal; practice runs
listed in <runs>/<dom>/route/h*_r0.json). Writes data/mechanism/attr_scatter.json."""
import os
import json
from pathlib import Path
import numpy as np

R = Path(os.environ.get("LAPA_ROOT", ".") + "/runs")
OUT = Path(__file__).resolve().parents[1] / "data" / "mechanism" / "attr_scatter.json"
TAU = 75.0
res = {}
for dom in ("pusht", "cube", "tworoom", "scene", "pointmaze"):
    pts, comp_by_seed = [], {}
    for h in (0, 1, 2):
        f = R / dom / "route" / f"h{h}_r0.json"
        r = json.loads(f.read_text())
        S = []
        for run in r["runs"]:
            for rec in json.loads((R / dom / "eval" / run / "result.json").read_text())["records"]:
                for s in rec["segments"]:
                    if s["full"] and not s["direct"] and s["miss"] > TAU:
                        S.append((s["planned_miss"], s["model_err"], s["miss"]))
        comp_by_seed[h] = sum(p > e for p, e, m in S) / len(S)
        pts += S
    P = np.array(pts)
    res[dom] = dict(n_failed=len(P), comp_share=float((P[:, 0] > P[:, 1]).mean()), comp_by_seed=comp_by_seed,
                    p=np.round(P[:, 0], 2).tolist(), e=np.round(P[:, 1], 2).tolist())
    print(dom, len(P), "competence share %.3f" % res[dom]["comp_share"], {k: round(v, 3) for k, v in comp_by_seed.items()})
OUT.write_text(json.dumps(res))
