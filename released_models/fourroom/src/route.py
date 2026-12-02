#!/usr/bin/env python3
"""Failure attribution and Alg. 1 routing for the official H-JEPA, in the level-2 latent where subgoals live.

For every recorded segment that pursued a level-2 subgoal (the level-2 solve was not skipped) and ran its full 10 steps:
  miss  m = ||e2_reached - subgoal||^2
  planned miss  p = ||level-1 plan's predicted terminal (encoded to level 2) - subgoal||^2
  model error   e = ||level-1 plan's predicted terminal (encoded to level 2) - e2_reached||^2
reached if m <= tau, else dynamics failure if e >= p, else competence failure (as in the paper).
tau: the paper's tau = 75 is about a quarter of the median commanded subgoal step ||z_sub - z_t||^2 of the HWM-style
planner (Cube 297, TwoRoom 305, PointMaze 342; Push-T 97, Scene 136). H-JEPA's level-2 latent and its 10-step segments
have their own scale, so here tau = 0.25 x the median commanded level-2 step of the seed's round-0 practice, computed
once and then fixed (--tau-file); a segment "reaches" its subgoal if it closes at least ~3/4 of a typical step.
(Transferring tau by the unrelated-frame distance instead, 75/384 of it, would put tau above the no-motion error, so
every segment would count as reached; that value is stored for reference.)
Rule (unchanged): update the high level (Phi) if competence >= rho_H of failures, the low level if dynamics >= rho_L.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import load_segments, load_segments3, write_json  # noqa: E402

RATIO = 75.0 / 384.0
STEP_RATIO = 0.25


def unrelated_scale(e2, task, rng, n=20000):
    i, j = rng.integers(0, len(e2), n), rng.integers(0, len(e2), n)
    k = task[i] != task[j]
    return float(((e2[i[k]] - e2[j[k]]) ** 2).sum(-1).mean())


def classify(s, tau):
    sq = lambda x, y: ((x - y) ** 2).sum(-1)  # noqa: E731
    if "e3_1" in s:      # level-3/level-2 interface: the "low level" is the level-2 + level-1 sub-hierarchy
        return _classify(sq(s["e3_1"], s["sub3"]), sq(s["pred3"], s["sub3"]), sq(s["pred3"], s["e3_1"]), tau)
    return _classify(sq(s["e2_1"], s["sub"]), sq(s["pred2"], s["sub"]), sq(s["pred2"], s["e2_1"]), tau)


def _classify(m, p, e, tau):
    reached = m <= tau
    dyn = (~reached) & (e >= p)
    comp = (~reached) & (e < p)
    return reached, comp, dyn, m, p, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tau-file", default=None, help="json with 'tau' (fixed scale); created from these runs if absent")
    ap.add_argument("--rho-h", type=float, default=0.05)
    ap.add_argument("--rho-l", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=2, help="3: attribution at the level-3/level-2 interface")
    a = ap.parse_args()
    if a.level == 3:
        s = load_segments3(a.runs)
        ok = np.isfinite(s["pred3"]).all(-1) if len(s["task"]) else np.zeros(0, bool)
        s = {k: v[ok] for k, v in s.items()}
        s["e2_0"], s["sub"] = s["e3_0"], s["sub3"]          # tau / unrelated scale in the level-3 latent
    else:
        s = load_segments(a.runs)
    if a.tau_file and Path(a.tau_file).exists():
        tau = json.loads(Path(a.tau_file).read_text())["tau"]
    else:
        scale = unrelated_scale(s["e2_0"], s["run"] * 100000 + s["task"], np.random.default_rng(0))
        step = float(np.median(((s["sub"] - s["e2_0"]) ** 2).sum(-1)))
        tau = STEP_RATIO * step
        if a.tau_file:
            write_json(a.tau_file, dict(tau=tau, median_subgoal_step=step, step_ratio=STEP_RATIO,
                                        unrelated_sq_dist=scale, tau_by_unrelated_scale=RATIO * scale, runs=a.runs))
    dec = dict(runs=a.runs, tau=tau, rho_h=a.rho_h, rho_l=a.rho_l, level=a.level)
    for name, t in (("", tau), ("_tau_x0.67", tau * 2 / 3), ("_tau_x1.33", tau * 4 / 3)):
        r, c, d, m, p, e = classify(s, t)
        fail = max(1, int(c.sum() + d.sum()))
        dec.update({f"segments{name}": int(len(m)), f"reached{name}": int(r.sum()), f"competence{name}": int(c.sum()),
                    f"dynamics{name}": int(d.sum()), f"competence_of_failures{name}": float(c.sum() / fail),
                    f"dynamics_of_failures{name}": float(d.sum() / fail)})
    dec.update(fire_high=bool(dec["competence_of_failures"] >= a.rho_h),
               fire_low=bool(dec["dynamics_of_failures"] >= a.rho_l),
               median_miss=float(np.median(m)), median_planned=float(np.median(p)), median_model_err=float(np.median(e)))
    write_json(a.out, dec)
    print("ROUTE", json.dumps({k: v for k, v in dec.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
