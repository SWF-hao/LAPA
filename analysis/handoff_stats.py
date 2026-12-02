#!/usr/bin/env python3
"""v2, review item 1: how often does the v1 goal-substitution rule (send z_g when k* = 0) override a compensating command?

For every evaluation run of the LeWM-family study that planned through Phi (segments carry phi_land_*), count
  direct      segments where k* = 0, i.e. v1 sent the goal z_g instead of the optimised first subgoal
  override    of those, segments where Phi predicted the optimised subgoal to land strictly closer to the goal than
              the goal command itself (the v2 rule would have sent the subgoal: Prop. 3's compensating command)
and the Phi-predicted squared distances to the goal of both commands (medians over the override segments).
Usage: python3 handoff_stats.py [--runs-root PATH] [--dom pointmaze ...]
"""
import os
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", default=os.environ.get("LAPA_ROOT", ".") + "/runs")
ap.add_argument("--dom", nargs="+", default=["pusht", "tworoom", "pointmaze", "cube", "scene"])
a = ap.parse_args()
R = Path(a.runs_root)
out = {}
for dom in a.dom:
    agg = defaultdict(lambda: dict(runs=0, eps=0, succ=0, segs=0, direct=0, over=0, margin=[], d_sub=[], d_dir=[], last_over=0, last=0))
    for d in sorted((R / dom / "eval").iterdir()):
        if d.name.startswith("._") or not (d / "result.json").exists():
            continue
        m = re.match(r"(?:h\d+_)?(.+?)_G(\d+)_", d.name)
        if not m or d.name.endswith("_train"):
            continue                                   # evaluation runs only
        res = json.loads((d / "result.json").read_text())
        if not any("phi_land_direct_goal" in s for rec in res["records"][:3] for s in rec["segments"]):
            continue
        g = agg[(m.group(1), int(m.group(2)))]
        g["runs"] += 1
        for rec in res["records"]:
            g["eps"] += 1
            g["succ"] += bool(rec["success"])
            for i, s in enumerate(rec["segments"]):
                if "phi_land_direct_goal" not in s:
                    continue
                g["segs"] += 1
                if s.get("kstar") == 0:
                    g["direct"] += 1
                    ov = s["phi_land_sub_goal"] < s["phi_land_direct_goal"]
                    g["over"] += ov
                    if ov:
                        g["d_sub"].append(s["phi_land_sub_goal"]); g["d_dir"].append(s["phi_land_direct_goal"])
                        g["margin"].append(s["phi_land_direct_goal"] - s["phi_land_sub_goal"])
    out[dom] = {}
    print(f"== {dom}")
    print(f"{'planner':22s} {'G':>4s} {'runs':>4s} {'succ%':>6s} {'segs':>7s} {'k*=0 %':>7s} {'override % of k*=0':>19s} {'% of all':>8s} | "
          f"Phi-pred dist^2 to goal: sub / goal cmd (median, override segs)")
    for (cond, G), g in sorted(agg.items()):
        if not g["segs"]:
            continue
        d = g["direct"]
        row = dict(runs=g["runs"], success=g["succ"] / max(1, g["eps"]), segs=g["segs"], direct=d / g["segs"],
                   override_of_direct=g["over"] / max(1, d), override_of_all=g["over"] / g["segs"],
                   med_sub=median(g["d_sub"]) if g["d_sub"] else None, med_dir=median(g["d_dir"]) if g["d_dir"] else None)
        out[dom][f"{cond}_G{G}"] = row
        print(f"{cond:22s} {G:4d} {g['runs']:4d} {100 * row['success']:6.1f} {g['segs']:7d} {100 * row['direct']:7.1f} "
              f"{100 * row['override_of_direct']:19.1f} {100 * row['override_of_all']:8.1f} | "
              + (f"{row['med_sub']:.1f} / {row['med_dir']:.1f}" if g["d_sub"] else "-"))
(Path(__file__).parent / "handoff_stats.json").write_text(json.dumps(out, indent=1))
