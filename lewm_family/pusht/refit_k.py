#!/usr/bin/env python3
"""Alg. 1, end of round k >= 2: refit the level(s) that this round's attribution selects on all practice data so far.

Levels the round does not select keep the previous round's model (from --prev, a final*.json with "phi" and "l1",
either may be null). Writes --out with the planner's components after this round.
"""
import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--py", required=True)
    p.add_argument("--prev", required=True)
    p.add_argument("--route", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="all practice runs R0..Rk (aggregated, DAgger-style)")
    p.add_argument("--phi-name", required=True)
    p.add_argument("--l1-name", required=True)
    p.add_argument("--runs-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    prev, r = json.load(open(a.prev)), json.load(open(a.route))
    phi, l1 = prev.get("phi"), prev.get("l1")
    if r["fire_high"]:
        subprocess.run([a.py, "train_phi.py", "--name", a.phi_name, "--hindsight", "--runs", *a.runs], check=True)
        phi = f"{a.runs_root}/phi/{a.phi_name}/phi.pt"
    if r["fire_low"]:
        subprocess.run([a.py, "finetune_l1.py", "--name", a.l1_name, "--runs", *a.runs], check=True)
        l1 = f"{a.runs_root}/l1ft/{a.l1_name}"
    Path(a.out).write_text(json.dumps(dict(phi=phi, l1=l1, prev=a.prev, route=r, n_runs=len(a.runs)), indent=1))
    print("final:", phi, l1, flush=True)


if __name__ == "__main__":
    main()
