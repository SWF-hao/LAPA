#!/usr/bin/env python3
"""Alg. 1 update after a practice round: for each level, refit on all practice so far if the latest routing decision
selects it, otherwise keep the model from the earlier round (or none). Writes final.json = {phi, l1[, phi3]} for
ail_run_b.py.
  --route-prev / --phi-prev / --l1-prev : decision and models of the previous round (omit for round 1)
  --route  : decision on the newest practice round (level-2/level-1 interface)
  --runs   : all practice runs so far (refit data)
Three-level models (--route3 = decision at the level-3/level-2 interface) use the same rule recursively: competence
failures at the top interface update level 3 (a level-3 landing model); dynamics failures there are the sub-hierarchy's
(levels 2 + 1), which is then routed by its own interface exactly like a two-level hierarchy (--route)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-seed", type=int, required=True)
    ap.add_argument("--model", default="hjepa_l2")
    ap.add_argument("--env", default="fourroom")
    ap.add_argument("--route", required=True)
    ap.add_argument("--route-prev", default=None)
    ap.add_argument("--phi-prev", default=None)
    ap.add_argument("--l1-prev", default=None)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--route3", default=None, help="three-level models: decision at the level-3/level-2 interface")
    ap.add_argument("--route3-prev", default=None)
    ap.add_argument("--phi3-prev", default=None)
    ap.add_argument("--name", required=True, help="output stem, e.g. runs/models/h42/r2")
    ap.add_argument("--out", required=True, help="final.json path")
    a = ap.parse_args()
    dec = json.loads(Path(a.route).read_text())
    prev = json.loads(Path(a.route_prev).read_text()) if a.route_prev else {}
    fin = {"phi": None, "l1": None, "route": a.route, "route_prev": a.route_prev}
    sub_ok, sub_prev = True, True          # two levels: the level-2/level-1 interface is the whole hierarchy
    if a.route3:
        d3 = json.loads(Path(a.route3).read_text())
        p3 = json.loads(Path(a.route3_prev).read_text()) if a.route3_prev else {}
        sub_ok, sub_prev = bool(d3["fire_low"]), bool(p3.get("fire_low", False))
        fin.update(phi3=None, route3=a.route3, route3_prev=a.route3_prev, sub_hierarchy_updated=sub_ok)
        if d3["fire_high"]:
            out = Path(a.name + "_phi3")
            if not (out / "phi.pt").exists():
                subprocess.run([sys.executable, str(HERE / "train_phi.py"), "--level", "3", "--runs", *a.runs,
                                "--out", str(out)], check=True)
            fin["phi3"] = str(out / "phi.pt")
        elif p3.get("fire_high") and a.phi3_prev:
            fin["phi3"] = a.phi3_prev
    if sub_ok and dec["fire_high"]:
        out = Path(a.name + "_phi")
        if not (out / "phi.pt").exists():
            subprocess.run([sys.executable, str(HERE / "train_phi.py"), "--runs", *a.runs, "--out", str(out)], check=True)
        fin["phi"] = str(out / "phi.pt")
    elif sub_prev and prev.get("fire_high") and a.phi_prev:
        fin["phi"] = a.phi_prev
    if sub_ok and dec["fire_low"]:
        out = Path(a.name + "_l1")
        if not (out / "level1.pt").exists():
            subprocess.run([sys.executable, str(HERE / "finetune_l1.py"), "--model-seed", str(a.model_seed),
                            "--model", a.model, "--env", a.env,
                            "--runs", *a.runs, "--demo", a.demo, "--out", str(out)], check=True)
        fin["l1"] = str(out / "level1.pt")
    elif sub_prev and prev.get("fire_low") and a.l1_prev:
        fin["l1"] = a.l1_prev
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(fin, indent=1))
    print("REFIT_DONE", json.dumps(fin), flush=True)


if __name__ == "__main__":
    main()
