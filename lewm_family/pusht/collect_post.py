#!/usr/bin/env python3
"""Collect the post-hoc analyses written by plan_post.py (plus the routing decisions and the Cube ensemble pilot)
into one JSON for the paper scripts (Table I, Fig. 2a). Missing files are skipped and listed under "missing".
Usage: python3 collect_post.py --out runs/analysis_post.json
"""
import os
import argparse
import json
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", "."))
KEYS = ("hier", "phi", "phi_exp", "l1", "both", "ours1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(W / "runs" / "analysis_post.json"))
    a = ap.parse_args()
    out = {}
    for dom in ("pusht", "cube", "tworoom"):
        R = W / "runs" / dom
        A = R / "analysis"
        D = out[dom] = {"missing": []}

        def put(key, f, drop_runs=True):
            if not f.is_file():
                D["missing"].append(str(f.relative_to(W)))
                return
            d = json.loads(f.read_text())
            if drop_runs and isinstance(d, dict):
                d.pop("runs", None)
            D[key] = d

        for h in (0, 1, 2):
            put(f"hl_expert_h{h}", A / f"hl_expert_landing_h{h}.json")
            put(f"xeval_phi_h{h}", A / f"xeval_phi_h{h}.json")
            put(f"model_err_h{h}", A / f"model_err_h{h}.json")
            put(f"landing_model_h{h}", A / f"landing_vs_model_h{h}.json")
            for tau in (50, 100):
                put(f"route_tau{tau}_h{h}", A / "route_tau" / f"h{h}_r0_tau{tau}.json")
            for r in ("r0", "r1"):
                put(f"route_{r}_h{h}", R / "route" / f"h{h}_{r}.json")
            for k in KEYS:
                for G in (100, 150):
                    put(f"attr_{k}_G{G}_h{h}", A / "attr" / f"h{h}_{k}_G{G}.json")
            for j in ("pi0", "pi1", "pi2"):
                put(f"dagger_{j}_h{h}", A / "dagger" / f"h{h}_{j}.json")
        if dom == "cube":
            ens = {}
            for f in sorted((R / "eval").glob("ensSweep_*_G100_full_s*_train/result.json")):
                s = json.loads(f.read_text())["summary"]
                ens[f.parent.name] = {k: s[k] for k in ("success_rate", "episodes") if k in s}
            D["ens_pilot"] = ens
    # official HWM code on Diverse Maze: landing gap (hwm_landing.py) and failure attribution (src/maze/hwm_attr.py)
    M = out["maze"] = {"missing": []}
    for key, f in (("landing_official", "hwm_landing_official.json"), ("attr_medium", "hwm_attr_l1probe_medium.json"),
                   ("attr_hard", "hwm_attr_l1probe_hard.json"), ("probe_curve", "probe_curve/curves.json")):
        f = W / "runs" / "maze" / f
        if f.is_file():
            M[key] = json.loads(f.read_text())
        else:
            M["missing"].append(str(f.relative_to(W)))
    seg = W / "runs" / "seg_stats.json"
    if seg.is_file():
        for dom, d in json.loads(seg.read_text()).items():
            out[dom]["seg_stats"] = d
    Path(a.out).write_text(json.dumps(out, indent=1))
    for dom, D in out.items():
        print(dom, len(D) - 1, "entries; missing:", len(D["missing"]))


if __name__ == "__main__":
    main()
