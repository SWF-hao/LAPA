#!/usr/bin/env python3
"""Dump every routing decision (runs/<dom>/route/*.json) into runs/routes.json for the paper scripts:
{dom: {file stem: {fire_high, fire_low, competence_of_failures, dynamics_of_failures, segments, reached, rho_h, tau}}}
Usage: python3 export_routes.py"""
import os
import json
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", ".") + "/runs")
out = {}
for dom in ("pusht", "cube", "tworoom", "scene", "libero", "pointmaze"):
    d = W / dom / "route"
    if not d.is_dir():
        continue
    D = out[dom] = {}
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        if "fire_high" not in r:          # final*.json: planner components
            D[f.stem] = dict(phi=r.get("phi"), l1=r.get("l1"))
            continue
        D[f.stem] = {k: r.get(k) for k in ("fire_high", "fire_low", "competence_of_failures", "dynamics_of_failures",
                                           "segments", "reached", "competence", "dynamics", "rho_h", "rho_l", "tau")}
(W / "routes.json").write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out.items()})
