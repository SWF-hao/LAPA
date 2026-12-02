#!/usr/bin/env python3
"""Aggregate PushT flat/hierarchical runs and attribute segment failures.

Segment attribution (only segments that executed all 25 steps):
  reached     : miss <= tau                              (target reached in latent space)
  dynamics    : miss > tau and model_err >= planned_miss (low-level model was wrong)
  competence  : miss > tau and planned_miss > model_err  (model fine, planner could not reach target)
tau = 90th percentile of the latent goal distance at the moment of task success
(pooled over all runs), i.e. 'as close as a successful arrival'.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ail_common import RUNS, write_json


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def group_key(s: dict) -> str:
    """run name without its seed: flat_G25_full_s111 -> flat_G25_full, hier_G50_full_s1001_train -> hier_G50_full_train"""
    import re
    return re.sub(r"_s\d+", "", s["name"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--glob", default="*")
    p.add_argument("--out", type=Path, default=RUNS / "analysis" / "summary.json")
    p.add_argument("--tau", type=float, default=None, help="fixed 'reached' threshold (latent SSE)")
    a = p.parse_args()

    runs = []
    for f in sorted((RUNS / "eval").glob(f"{a.glob}/result.json")):
        if "smoke" in f.parent.name:
            continue
        runs.append(json.loads(f.read_text()))
    if not runs:
        raise SystemExit("no runs")

    succ_d = [seg["goal_lat_after"] for r in runs for rec in r["records"] for seg in rec["segments"] if seg["success_after"]]
    tau = a.tau if a.tau is not None else (float(np.percentile(succ_d, 90)) if succ_d else 5.0)

    groups = defaultdict(list)
    for r in runs:
        groups[group_key(r["summary"])].append(r)

    table = {}
    for g, rs in sorted(groups.items()):
        recs = [rec for r in rs for rec in r["records"]]
        k, n = sum(rec["success"] for rec in recs), len(recs)
        lo, hi = wilson(k, n)
        segs = [s for rec in recs for s in rec["segments"] if s["full"]]
        sub = [s for s in segs if not s["direct"]]
        cats = defaultdict(int)
        for s in sub:
            if s["miss"] <= tau:
                cats["reached"] += 1
            elif s["model_err"] >= s["planned_miss"]:
                cats["dynamics"] += 1
            else:
                cats["competence"] += 1
        nsub = max(1, len(sub))
        one_shot = [rec["segments"][0]["success_after"] for rec in recs if rec["segments"]]
        # threshold-free decomposition: share of the subgoal miss budget the planner itself predicted
        share = [s["planned_miss"] / max(1e-6, s["planned_miss"] + s["model_err"]) for s in sub]
        table[g] = dict(
            runs=len(rs), episodes=n, success=k / n, wilson95=[lo, hi],
            one_segment_success=float(np.mean(one_shot)) if one_shot else None,
            per_seed=[r["summary"]["success_rate"] for r in rs],
            segments_full=len(segs), subgoal_segments=len(sub),
            subgoal_reached=cats["reached"] / nsub, subgoal_fail_dynamics=cats["dynamics"] / nsub,
            subgoal_fail_competence=cats["competence"] / nsub,
            median_miss_subgoal=float(np.median([s["miss"] for s in sub])) if sub else None,
            median_planned_miss_subgoal=float(np.median([s["planned_miss"] for s in sub])) if sub else None,
            median_model_err_subgoal=float(np.median([s["model_err"] for s in sub])) if sub else None,
            median_model_err_all=float(np.median([s["model_err"] for s in segs])) if segs else None,
            mean_competence_share=float(np.mean(share)) if share else None,
        )
    write_json(a.out, dict(tau=tau, groups=table))
    print(f"tau (latent SSE at success, p90) = {tau:.3f}")
    hdr = (f"{'group':40s} {'n':>4s} {'succ':>6s} {'95%CI':>13s} {'subseg':>6s} {'reach':>6s} {'dyn':>6s} "
           f"{'comp':>6s} {'cShare':>6s} {'mMiss':>7s} {'mPlan':>7s} {'mModel':>7s}")
    print(hdr)
    for g, t in table.items():
        ci = f"[{t['wilson95'][0]:.2f},{t['wilson95'][1]:.2f}]"
        f = lambda x, w=7: f"{x:{w}.2f}" if isinstance(x, float) else f"{'-':>{w}s}"
        print(f"{g:40s} {t['episodes']:4d} {t['success']:6.3f} {ci:>13s} {t['subgoal_segments']:6d} "
              f"{t['subgoal_reached']:6.2f} {t['subgoal_fail_dynamics']:6.2f} {t['subgoal_fail_competence']:6.2f} "
              f"{f(t['mean_competence_share'], 6)} {f(t['median_miss_subgoal'])} "
              f"{f(t['median_planned_miss_subgoal'])} {f(t['median_model_err_subgoal'])}")


if __name__ == "__main__":
    main()
