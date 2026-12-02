#!/usr/bin/env python3
"""Fig. 3 (ICML): the signatures of Proposition 3 in the real planners (Push-T, G = 150, three high-level seeds x
5 eval seeds pooled). Panels: (a) median commanded subgoal distance ||z_sub - z_t||^2 over segments that pursued a
subgoal, (b) mean latent progress toward the goal per segment, (c) held-out success.
Inputs: data/mechanism.json (server src/pusht/mech_stats.py) and data/analysis_multiseed.json (stats.py).
Emphasis form: the agent-data landing model in the accent blue, every other planner in the de-emphasis gray;
values are direct-labelled in ink. Usage: python3 -s make_fig_mechanism.py -> fig_mechanism.pdf / .png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ACCENT, DEEMPH = "#2a78d6", "#c3c2b7"
DOM, G = "pusht", 150
ROWS = [("HWM-style", "hier"), ("+ miss penalty $\\kappa$", "kappa"), ("+ relabelled $f_H$", "relabel"),
        ("+ $\\Phi$, demonstrator data", "phi_exp"), ("+ $\\Phi$, agent data (ours)", "phi")]
MECH = json.loads((OUT / "data" / "mechanism.json").read_text())
MS = json.loads((OUT / "data" / "analysis_multiseed.json").read_text())


def value(key, metric):
    if metric == "success":
        v = MS[DOM]["success"].get(f"{key}@G{G}")
        return None if v is None or len(v["per_h"]) < 3 else 100 * v["mean_over_h"]
    v = MECH.get(f"{DOM}/{key}@G{G}")
    return None if v is None else v[metric]


PANELS = [("(a) Commanded subgoal distance", "sub_step_median", "median squared latent distance", "{:.0f}"),
          ("(b) Progress per segment", "progress_mean", "mean latent progress to goal", "{:.1f}"),
          ("(c) Success", "success", "held-out success, $G=150$ (%)", "{:.1f}")]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.55), sharey=True,
                             gridspec_kw=dict(wspace=0.12, left=0.185, right=0.985, top=0.80, bottom=0.25))
    ys = list(range(len(ROWS)))[::-1]
    for ax, (title, metric, xlabel, fmt) in zip(axes, PANELS):
        vals = [value(k, metric) for _, k in ROWS]
        vmax = max(v for v in vals if v is not None)
        for y, (lab, key), v in zip(ys, ROWS, vals):
            if v is None:
                ax.text(0.01 * vmax, y, "pending", va="center", ha="left", fontsize=6, color=MUTED)
                continue
            ax.barh(y, v, height=0.62, color=ACCENT if key == "phi" else DEEMPH, edgecolor="none")
            ax.text(v + 0.02 * vmax, y, fmt.format(v), va="center", ha="left", fontsize=6.3,
                    color=INK if key == "phi" else INK2, fontweight="bold" if key == "phi" else "normal")
        ax.set_xlim(0, vmax * 1.22)
        ax.set_xlabel(xlabel, color=INK2)
        ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=4)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=2, color=AXIS, labelcolor=INK2)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for lab, _ in ROWS], color=INK)
    fig.savefig(OUT / "fig_mechanism.pdf")
    fig.savefig(OUT / "fig_mechanism.png", dpi=220)
    for (lab, key) in ROWS:
        print(f"{key:8s}", [value(key, m) for _, m, _, _ in PANELS])


if __name__ == "__main__":
    main()
