#!/usr/bin/env python3
"""Appendix mechanism figure: attribution at a glance. Every failed segment of round-0 practice (three high-level
seeds; same segments as the routing and Table v2-attr) as a point (planned miss p, model error e); below the diagonal
the plan already misses the subgoal (competence -> Phi), above it the model mispredicts the landing (dynamics -> low
level). Data: analysis/qualitative/data/mechanism/attr_scatter.json (src/attr_scatter_data.py).
Usage: python3 -s make_fig_attrscatter.py -> fig_attrscatter.pdf / .png
"""
import json
from pathlib import Path

import numpy as np

import lecun_style as ls

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "analysis" / "qualitative" / "data" / "mechanism" / "attr_scatter.json"
DOMS = [("pusht", "Push-T", "both levels"), ("cube", "Cube", "low level"), ("tworoom", "TwoRoom", "both levels"),
        ("scene", r"Scene$^\dagger$", "low level"), ("pointmaze", r"PointMaze$^\dagger$", r"$\Phi$")]


def main():
    ls.setup(7.0)
    import matplotlib.pyplot as plt
    D = json.loads(DATA.read_text())
    fig, axs = plt.subplots(1, 5, figsize=(6.75, 1.78), sharex=True, sharey=True)
    lo, hi = 0.3, 2000.0
    rng = np.random.default_rng(0)
    for ax, (key, name, upd) in zip(axs, DOMS):
        d = D[key]
        p = np.clip(np.array(d["p"]), lo, hi); e = np.clip(np.array(d["e"]), lo, hi)
        comp = p > e
        order = rng.permutation(len(p))                      # no colour drawn systematically on top
        cols = np.where(comp[order], ls.BLUE, ls.ORANGE)
        ax.scatter(p[order], e[order], s=1.1, c=cols, alpha=0.35, linewidths=0, rasterized=True)
        ax.plot([lo, hi], [lo, hi], color=ls.INK2, lw=0.7)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xticks([1, 10, 100, 1000]); ax.set_yticks([1, 10, 100, 1000])
        ax.set_xticklabels(["1", "10", "100", "1000"]); ax.set_yticklabels(["1", "10", "100", "1000"])
        ax.tick_params(labelsize=5.8)
        share = 100 * d["comp_share"]
        ax.set_title(name, fontsize=7.0, pad=12)
        ax.text(0.5, 1.025, f"competence {share:.0f}% $\\rightarrow$ {upd}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=5.7, color=ls.INK2)
        ax.text(0.30, 0.04, "competence", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.6,
                color=ls.BLUE)
        ax.text(0.05, 0.95, "dynamics", transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color=ls.ORANGE_D)
        ax.set_xlabel("planned miss $p$", fontsize=6.2)
    axs[0].set_ylabel("model error $e$", fontsize=6.2)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.2, top=0.8, wspace=0.12)
    ls.save(fig, HERE, "fig_attrscatter")
    print("fig_attrscatter written")


if __name__ == "__main__":
    main()
