#!/usr/bin/env python3
"""How does a variant change the high level's subgoal choice?  Per non-direct segment:
sub_step (||subgoal - z_t||^2), realised progress (goal distance before - after),
miss, and how often the planner hands off directly to the goal."""
from __future__ import annotations

import argparse
import json

import numpy as np

from ail_common import RUNS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", required=True)
    p.add_argument("--G", type=int, nargs="+", default=[100, 150])
    p.add_argument("--seeds", type=int, nargs="+", default=[111, 123, 222])
    a = p.parse_args()
    print(f"{'group':22s} {'G':>4s} {'segs':>5s} {'direct%':>7s} {'subStep':>8s} {'progress':>8s} "
          f"{'prog/seg(all)':>13s} {'miss':>7s} {'k*mean':>6s}")
    for G in a.G:
        for g in a.groups:
            segs = []
            for s in a.seeds:
                f = RUNS / "eval" / f"{g}_G{G}_full_s{s}" / "result.json"
                if f.is_file():
                    segs += [x for r in json.loads(f.read_text())["records"] for x in r["segments"] if x["full"]]
            if not segs:
                continue
            sub = [x for x in segs if not x["direct"]]
            med = lambda k, xs: float(np.median([x[k] for x in xs])) if xs else float("nan")
            prog = [x["goal_lat_before"] - x["goal_lat_after"] for x in sub]
            prog_all = [x["goal_lat_before"] - x["goal_lat_after"] for x in segs]
            print(f"{g:22s} {G:4d} {len(segs):5d} {100 * (1 - len(sub) / len(segs)):7.1f} {med('sub_step', sub):8.1f} "
                  f"{np.median(prog) if prog else float('nan'):8.1f} {np.median(prog_all):13.1f} {med('miss', sub):7.1f} "
                  f"{np.mean([x.get('kstar', 0) for x in segs]):6.2f}")


if __name__ == "__main__":
    main()
