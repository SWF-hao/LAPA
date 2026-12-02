#!/usr/bin/env python3
"""Collect every post-hoc analysis for the ICML version into runs/analysis_post_icml.json (superset of
analysis_post.json: same keys for the development domains, plus the held-out domains and the new planners).
Key conventions: <analysis>_h<h> (held-out domains with the robot-initial-state shift: <analysis>_h<h>_rp),
attr_<method>_G<G>_h<h>[_rp], dagger_<pi>_h<h>[_rp], route_<round>_h<h>[_rp], route_tau<t>_h<h>[_rp].
Usage: python3 collect_post_icml.py"""
import os
import json
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", "."))
base = json.loads((W / "runs" / "analysis_post.json").read_text()) if (W / "runs" / "analysis_post.json").exists() else {}
out = {k: v for k, v in base.items()}
for dom in ("pusht", "cube", "tworoom", "scene", "libero", "pointmaze"):
    R, A = W / "runs" / dom, W / "runs" / dom / "analysis"
    D = out.setdefault(dom, {"missing": []})

    def put(key, f):
        if f.is_file():
            d = json.loads(f.read_text())
            if isinstance(d, dict):
                d.pop("runs", None)
            D[key] = d
    if (A / "attr").is_dir():
        for f in sorted((A / "attr").glob("h*_G*.json")):
            stem = f.stem                                     # h<h>[_rp]_<key>_G<G>
            parts = stem.split("_")
            hpart = parts[0] + ("_rp" if parts[1] == "rp" else "")
            rest = parts[2:] if parts[1] == "rp" else parts[1:]
            key, G = "_".join(rest[:-1]), rest[-1]
            put(f"attr_{key}_{G}_{hpart}", f)
    if (A / "dagger").is_dir():
        for f in sorted((A / "dagger").glob("rho5_h*.json")):    # rho5_h<h>_<pi>
            parts = f.stem.split("_")
            put(f"dagger_{parts[2]}_{parts[1]}_rho5", f)
        for f in sorted((A / "dagger").glob("h*.json")):          # h<h>[_rp]_<pi>, pi in pi0 pi1 pi2 pi_cx
            parts = f.stem.split("_")
            rp = parts[1] == "rp"
            hpart = parts[0] + ("_rp" if rp else "")
            put(f"dagger_{'_'.join(parts[2:] if rp else parts[1:])}_{hpart}", f)
    if (A / "route_tau").is_dir():
        for f in sorted((A / "route_tau").glob("*.json")):
            put(f"route_tau_file_{f.stem}", f)
    if dom in ("scene", "libero", "pointmaze"):
        for sk in ("", "_rp"):
            for h in (0, 1, 2):
                put(f"hl_expert_h{h}", A / f"hl_expert_landing_h{h}.json")
                put(f"xeval_phi_h{h}{sk}", A / f"xeval_phi_h{h}{sk}.json")
                put(f"model_err_h{h}{sk}", A / f"model_err_h{h}{sk}.json")
                put(f"landing_model_h{h}{sk}", A / f"landing_vs_model_h{h}{sk}.json")
                P = f"h{h}_{sk[1:]}"
                for r in ("r0", "r1"):
                    put(f"route_{r}_h{h}{sk}", R / "route" / f"{P}{r}.json")
    if (R / "route").is_dir():
        for f in sorted((R / "route").glob("*rho5*.json")):
            put(f"route_file_{f.stem}", f)
mech = W / "runs" / "mechanism.json"
if mech.exists():
    out["mechanism"] = json.loads(mech.read_text())
(W / "runs" / "analysis_post_icml.json").write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out.items() if isinstance(v, dict)})
