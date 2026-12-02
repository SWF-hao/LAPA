#!/usr/bin/env python3
"""Figures for the preliminary PushT results: success vs goal distance (Wilson 95% CI)
and the subgoal-segment failure attribution per method."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ail_common import RUNS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, default=RUNS / "analysis" / "summary.json")
    p.add_argument("--methods", nargs="+", default=["flat", "flatH20", "hier"])
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--out", type=Path, default=RUNS / "analysis" / "fig_success_vs_G.png")
    p.add_argument("--attr-G", type=int, nargs="+", default=[50, 100, 150])
    p.add_argument("--attr-methods", nargs="+", default=None)
    p.add_argument("--attr-labels", nargs="+", default=None, help="short bar labels, same order as --attr-methods")
    a = p.parse_args()
    s = json.loads(a.summary.read_text())["groups"]
    labels = a.labels or a.methods
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for m, lab in zip(a.methods, labels):
        xs, ys, lo, hi = [], [], [], []
        for G in (25, 50, 100, 150):
            g = s.get(f"{m}_G{G}_full")
            if g is None:
                continue
            xs.append(G); ys.append(g["success"]); lo.append(g["wilson95"][0]); hi.append(g["wilson95"][1])
        if xs:
            ys, lo, hi = map(np.asarray, (ys, lo, hi))
            ax[0].errorbar(xs, ys, yerr=[ys - lo, hi - ys], marker="o", capsize=3, label=lab)
    ax[0].set_xlabel("goal offset G (steps); budget = 2G")
    ax[0].set_ylabel("success rate (150 held-out episodes, Wilson 95% CI)")
    ax[0].set_ylim(0, 1); ax[0].grid(alpha=.3); ax[0].legend()
    # attribution of subgoal segments (hierarchical methods only)
    names, R, D, C = [], [], [], []
    attr = [(m, l) for m, l in zip(a.methods, labels) if a.attr_methods is None or m in a.attr_methods]
    if a.attr_methods and a.attr_labels:
        attr = list(zip(a.attr_methods, a.attr_labels))
    for G in a.attr_G:
        for m, lab in attr:
            g = s.get(f"{m}_G{G}_full")
            if g is None or g["subgoal_segments"] == 0:
                continue
            names.append(f"{lab}\nG={G}"); R.append(g["subgoal_reached"]); D.append(g["subgoal_fail_dynamics"])
            C.append(g["subgoal_fail_competence"])
    if names:
        x = np.arange(len(names))
        ax[1].bar(x, R, label="reached", color="#4c9f70")
        ax[1].bar(x, D, bottom=R, label="miss: dynamics error", color="#e0a030")
        ax[1].bar(x, C, bottom=np.add(R, D), label="miss: competence (planner shortfall)", color="#c0504d")
        ax[1].set_xticks(x); ax[1].set_xticklabels(names, fontsize=8)
        ax[1].set_ylabel("fraction of subgoal segments"); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 1)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
