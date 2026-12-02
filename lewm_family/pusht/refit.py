#!/usr/bin/env python3
"""Alg. 1, end of round 1: refit the level(s) that round-1 attribution selects on the aggregated R0+R1 data.

Levels selected only in round 0 keep their round-0 model; writes final.json with the planner's final components.
"""
import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--py", required=True)
    p.add_argument("--route0", required=True)
    p.add_argument("--route1", required=True)
    p.add_argument("--phi0", required=True)
    p.add_argument("--l10", required=True)
    p.add_argument("--runs0", nargs="+", required=True)
    p.add_argument("--runs1", nargs="+", required=True)
    p.add_argument("--phi-name", required=True)
    p.add_argument("--l1-name", required=True)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    r0, r1 = json.load(open(a.route0)), json.load(open(a.route1))
    phi = a.phi0 if r0["fire_high"] else None
    l1 = a.l10 if r0["fire_low"] else None
    runs = a.runs0 + a.runs1
    if r1["fire_high"]:
        subprocess.run([a.py, "train_phi.py", "--name", a.phi_name, "--hindsight", "--runs", *runs], check=True)
        phi = f"{a.runs_root}/phi/{a.phi_name}/phi.pt"
    if r1["fire_low"]:
        subprocess.run([a.py, "finetune_l1.py", "--name", a.l1_name, "--runs", *runs], check=True)
        l1 = f"{a.runs_root}/l1ft/{a.l1_name}"
    Path(a.out).write_text(json.dumps(dict(phi=phi, l1=l1, route0=r0, route1=r1), indent=1))
    print("final:", phi, l1, flush=True)


if __name__ == "__main__":
    main()
