#!/usr/bin/env python3
"""v2, review item 2: recompute every routing decision of the LeWM-family study under two attribution rules.

Rule A (v1, paper Eq. 2):   failed segment (m > tau) is 'competence' if p > e, else 'dynamics'.
Rule B (v2 candidate):      failed segment is a 'planned miss' if p > tau (the low-level planner's own prediction
                            already misses the subgoal by the reach criterion), else a 'model miss' (the planner
                            predicted to reach, p <= tau, but did not: its model was wrong, e >= (sqrt m - sqrt tau)^2).
Same segments as route.py: fully executed, pursued a high-level subgoal (not the goal).
Reads the server A backup: <runs>/<dom>/route/h*_r*.json (list of practice runs) and <runs>/<dom>/eval/<run>/result.json.
Usage: python3 attr_rules.py [--runs-root PATH] [--rho-h 0.05] [--rho-l 0.5]
Writes attr_rules.json next to this file.
"""
import os
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", default=os.environ.get("LAPA_ROOT", ".") + "/runs")
ap.add_argument("--rho-h", type=float, default=0.05)
ap.add_argument("--rho-l", type=float, default=0.5)
ap.add_argument("--taus", type=float, nargs="+", default=[50.0, 75.0, 100.0])
a = ap.parse_args()
R = Path(a.runs_root)
cache = {}


def segs(dom, run):
    k = (dom, run)
    if k not in cache:
        f = R / dom / "eval" / run / "result.json"
        out = []
        if f.exists():
            for rec in json.loads(f.read_text())["records"]:
                for s in rec["segments"]:
                    if s["full"] and not s["direct"]:
                        out.append((s["miss"], s["planned_miss"], s["model_err"]))
        cache[k] = out
    return cache[k]


def shares(S, tau):
    fail = [(m, p, e) for m, p, e in S if m > tau]
    n = max(1, len(fail))
    compA = sum(1 for m, p, e in fail if not e >= p)
    compB = sum(1 for m, p, e in fail if p > tau)
    # 2 x 2 detail: planner predicted a miss (p > tau) or not  x  plan deviation dominates (p > e) or not
    q = dict(pm_plan=sum(1 for m, p, e in fail if p > tau and p > e), pm_pred=sum(1 for m, p, e in fail if p > tau and e >= p),
             ps_plan=sum(1 for m, p, e in fail if p <= tau and p > e), ps_pred=sum(1 for m, p, e in fail if p <= tau and e >= p))
    return dict(segments=len(S), failed=len(fail), compA=compA / n, compB=compB / n, **{k: v / n for k, v in q.items()})


out, rows = {}, []
for dom in ("pusht", "cube", "tworoom", "scene", "pointmaze"):
    d = R / dom / "route"
    if not d.is_dir():
        continue
    for f in sorted(d.glob("h*_r*.json")):
        if f.name.startswith("._"):
            continue
        r = json.loads(f.read_text())
        if "fire_high" not in r:
            continue
        S = [x for run in r["runs"] for x in segs(dom, run)]
        if not S:
            continue
        res = {str(t): shares(S, t) for t in a.taus}
        s = res["75.0"]
        fa = (s["compA"] >= a.rho_h, 1 - s["compA"] >= a.rho_l)
        fb = (s["compB"] >= a.rho_h, 1 - s["compB"] >= a.rho_l)
        stable = all((res[str(t)]["compB"] >= a.rho_h, 1 - res[str(t)]["compB"] >= a.rho_l) == fb for t in a.taus)
        out[f"{dom}/{f.stem}"] = dict(v1_file=dict(comp=r["competence_of_failures"], rho_h=r["rho_h"], fire_high=r["fire_high"],
                                                   fire_low=r["fire_low"]), taus=res, fireA=fa, fireB=fb, B_stable_in_tau=stable)
        rows.append((dom, f.stem, s["segments"], s["failed"], s["compA"], s["compB"], fa, fb, stable, s))
(Path(__file__).parent / "attr_rules.json").write_text(json.dumps(out, indent=1))
lab = lambda x: {(True, True): "H+L", (True, False): "H", (False, True): "L", (False, False): "-"}[x]  # noqa: E731
print(f"rho_H={a.rho_h} rho_L={a.rho_l} tau=75; share = of failed segments")
print(f"{'cell':28s} {'segs':>6s} {'fail':>6s} | {'A comp%':>8s} {'B comp%':>8s} | {'A':>4s} {'B':>4s} same B@tau50-100 | "
      f"p>tau&p>e  p>tau&e>=p  p<=tau&p>e  p<=tau&e>=p")
for dom, stem, n, nf, ca, cb, fa, fb, st, s in rows:
    print(f"{dom + '/' + stem:28s} {n:6d} {nf:6d} | {100 * ca:8.1f} {100 * cb:8.1f} | {lab(fa):>4s} {lab(fb):>4s} "
          f"{'yes ' if fa == fb else 'NO  '} {'stable' if st else 'varies':6s}      | {100 * s['pm_plan']:8.1f} {100 * s['pm_pred']:10.1f} "
          f"{100 * s['ps_plan']:10.1f} {100 * s['ps_pred']:11.1f}")
same = sum(1 for r in rows if r[6] == r[7])
print(f"decisions identical under A and B: {same}/{len(rows)}")
