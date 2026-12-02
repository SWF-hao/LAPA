#!/usr/bin/env python3
"""Alg. 1 routing: classify one practice round's failed subgoal segments (Eq. 1) and pick the level(s) to update.

Same classification as analyze.py: fully executed segments that pursued a high-level subgoal (not the final goal);
reached if miss <= tau, else dynamics if model_err >= planned_miss, else competence.
Rule (fixed in the paper, Sec. IV): update the high level if competence failures >= rho_h of failed segments,
the low level if dynamics failures >= rho_l of failed segments; both can fire.
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--tau", type=float, default=75.0)
    p.add_argument("--rho-h", type=float, default=0.25)
    p.add_argument("--rho-l", type=float, default=0.5)
    p.add_argument("--out", required=True)
    p.add_argument("--rule", choices=["pe", "ptau"], default="pe",
                   help="pe: LAPA (competence if p > e); ptau: the planner's verdict alone (competence if p > tau)")
    a = p.parse_args()
    reach = comp = dyn = 0
    for r in a.runs:
        res = json.loads((Path(a.eval_dir) / r / "result.json").read_text())
        for rec in res["records"]:
            for s in rec["segments"]:
                if not s["full"] or s["direct"]:
                    continue
                if s["miss"] <= a.tau:
                    reach += 1
                elif (s["planned_miss"] <= a.tau) if a.rule == "ptau" else (s["model_err"] >= s["planned_miss"]):
                    dyn += 1
                else:
                    comp += 1
    fail = max(1, comp + dyn)
    dec = dict(runs=a.runs, rule=a.rule, tau=a.tau, rho_h=a.rho_h, rho_l=a.rho_l, segments=reach + comp + dyn,
               reached=reach, competence=comp, dynamics=dyn,
               competence_of_failures=comp / fail, dynamics_of_failures=dyn / fail,
               fire_high=comp / fail >= a.rho_h, fire_low=dyn / fail >= a.rho_l)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dec, indent=1))
    print(json.dumps({k: v for k, v in dec.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
