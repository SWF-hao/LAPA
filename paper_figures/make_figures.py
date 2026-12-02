#!/usr/bin/env python3
"""Fig. 2 of the ICML version: (a) failure attribution of the HWM-style planner and of the final Alg. 1 planner in
every domain, (b) success over rounds of LAPA (Alg. 1) (development domains; hollow = round-0 levels refit on as much
round-0 data), (c) Cube low-level DAgger matrix.
Inputs: data/analysis_post_icml.json (server collect_post_icml.py) and data/analysis_multiseed.json (stats.py).
Colour jobs: reached = de-emphasis gray, competence = categorical slot 1 (blue), dynamics = slot 2 (orange) - the
same two hues mark the high and the low level everywhere in the paper; domains in (b) use slots 1-3 (validated
all-pairs, light mode) and are direct-labelled. Usage: python3 -s make_figures.py -> fig_results.pdf / .png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
})
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY = "#d9d7cf"
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
POST = json.loads((OUT / "data" / "analysis_post_icml.json").read_text()) \
    if (OUT / "data" / "analysis_post_icml.json").exists() else json.loads((OUT / "data" / "analysis_post.json").read_text())
MS = json.loads((OUT / "data" / "analysis_multiseed.json").read_text())
HS = (0, 1, 2)
# (a) rows: (group label, domain, G, [(row label, attr key)])
METHOD = "LAPA"   # method name in the labels; keep in sync with \lapa in main.tex
ATTR_ROWS = [
    ("Push-T", "pusht", 150, [("HWM-style", "hier"), ("+ $\\Phi$ (agent)", "phi"), ("+ low level", "l1"), (f"{METHOD}, round 2", "ours1")]),
    ("Cube", "cube", 150, [("HWM-style", "hier"), ("+ low level (round 1)", "l1"), (f"{METHOD}, round 2", "ours1")]),
    ("TwoRoom", "tworoom", 100, [("HWM-style", "hier"), ("+ both (round 1)", "both"), (f"{METHOD}, round 2", "round2b")]),
    ("Scene", "scene", 150, [("HWM-style", "hier"), (f"{METHOD}, round 2", "ours1")]),
    ("PointMaze", "pointmaze", 150, [("HWM-style", "hier"), (f"{METHOD}, round 2", "ours1")]),
]


def attr(dom, key, G):
    tot = dict(reached=0, competence=0, dynamics=0)
    for h in HS:
        d = POST.get(dom, {}).get(f"attr_{key}_G{G}_h{h}")
        if d is None:
            continue
        for k in tot:
            tot[k] += d[k]
    n = sum(tot.values())
    return None if not n else (tot["reached"] / n, tot["competence"] / n, tot["dynamics"] / n)


def success(dom, key, G):
    v = MS.get(dom, {}).get("success", {}).get(f"{key}@G{G}")
    return None if v is None or (len(v["per_h"]) < 3 and key != "flat") else (100 * v["mean_over_h"], 100 * v["std_over_h"])


def panel_attribution(ax):
    y, ticks, labels, heads = 0.0, [], [], []
    for group, dom, G, rows in ATTR_ROWS:
        got = [(lab, attr(dom, k, G)) for lab, k in rows]
        got = [(lab, a) for lab, a in got if a is not None]
        if not got:
            continue
        heads.append((y - 0.72, f"{group} (G = {G})"))
        for lab, (reach, comp, dyn) in got:
            left = 0.0
            for frac, color in ((reach, GRAY), (comp, BLUE), (dyn, ORANGE)):
                ax.barh(y, frac, left=left, height=0.7, color=color, edgecolor="white", linewidth=0.9)
                left += frac
            for frac, x0 in ((comp, reach), (dyn, reach + comp)):
                if frac >= 0.09:
                    ax.text(x0 + frac / 2, y, f"{100 * frac:.0f}%", ha="center", va="center", color="white",
                            fontsize=5.6, fontweight="bold")
            ticks.append(y)
            labels.append(lab)
            y += 0.95
        y += 0.85
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, color=INK)
    ax.set_ylim(y - 0.85 - 0.4, -1.2)
    for yh, g in heads:
        ax.text(-0.012, yh, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.6,
                fontweight="bold", color=INK)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"], color=INK2)
    ax.set_xlabel("share of executed subgoal segments", color=INK2)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=2, color=AXIS)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(handles=[Patch(color=GRAY, label="reached"), Patch(color=BLUE, label="competence failure"),
                       Patch(color=ORANGE, label="dynamics failure")], loc="lower left", bbox_to_anchor=(-0.005, 1.0),
              ncol=3, frameon=False, handlelength=1.0, handleheight=0.9, columnspacing=1.0, handletextpad=0.4,
              borderaxespad=0.2)
    ax.set_title("(a) Why do subgoal segments fail?", loc="left", color=INK, pad=14, fontweight="bold")


ROUNDS = [("Push-T", "pusht", 150, ["hier", "round1", "round2", "round3", "round4"], BLUE),
          ("Cube", "cube", 150, ["hier", "round1", "round2", "round3", "round4"], ORANGE),
          ("TwoRoom", "tworoom", 100, ["hier", "round1", "round2", "round3"], AQUA)]


def panel_rounds(ax):
    for name, dom, G, keys, c in ROUNDS:
        pts = [(k, success(dom, key, G)) for k, key in enumerate(keys)]
        pts = [(k, v) for k, v in pts if v is not None]
        if not pts:
            continue
        xs, ys, sd = [k for k, _ in pts], [v[0] for _, v in pts], [v[1] / 3 ** 0.5 for _, v in pts]   # s.e. over 3 seeds
        ax.plot(xs, ys, color=c, lw=1.4, solid_capstyle="round", zorder=2)
        ax.vlines(xs, [a - e for a, e in zip(ys, sd)], [a + e for a, e in zip(ys, sd)], color=c, lw=0.8, zorder=2)
        ax.scatter(xs, ys, s=16, color=c, edgecolor="white", linewidth=0.8, zorder=3)
        ctrl = success(dom, "ctrl2x", G)
        if ctrl is not None:
            ax.scatter([2], [ctrl[0]], s=16, facecolor="white", edgecolor=c, linewidth=1.0, zorder=4)
        ax.text(xs[-1] + 0.12, ys[-1], f"{name}\n(G={G})", color=INK2, fontsize=5.8, va="center", ha="left")
    ax.set_xlim(-0.3, 5.0)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100%"], color=INK2)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", "1", "2", "3", "4"], color=INK2)
    ax.set_xlabel(f"practice rounds of {METHOD}", color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, color=AXIS, pad=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.legend(handles=[plt.Line2D([], [], color=INK2, marker="o", markersize=3.5, markerfacecolor="white", lw=0,
                                  label="2$\\times$ round-0 data (no re-collection)")],
              loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.1, fontsize=5.6)
    ax.set_title("(b) Success over rounds", loc="left", color=INK, pad=14, fontweight="bold")


def dagger(dom):
    M = np.full((3, 4), np.nan)
    for i in range(3):
        for j, pi in enumerate(("expert", "pi0", "pi1", "pi2")):
            vals = []
            for h in HS:
                pre = "" if h == 0 else f"h{h}_"
                wm = ["base", f"{pre}l1ft_r0", f"h{h}_l1ft_r01"][i]
                d = POST.get(dom, {}).get(f"dagger_{'pi0' if pi == 'expert' else pi}_h{h}")
                if d is None or wm not in d:
                    continue
                vals.append(d[wm]["expert_heldout_median" if pi == "expert" else "agent_heldout_median"])
            if vals:
                M[i, j] = float(np.mean(vals))
    return M


def panel_dagger(ax, M, title):
    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    ax.imshow(np.nan_to_num(M, nan=0.0), cmap=cmap, vmin=0, vmax=max(260.0, float(np.nanmax(M))), aspect="auto")
    own = {(0, 1), (1, 2), (2, 3)}
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color=MUTED)
                continue
            ax.text(j, i, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 110 else INK, fontweight="bold" if (i, j) in own else "normal")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["demo", r"$\pi_0$", r"$\pi_1$", r"$\pi_2$"], color=INK)
    ax.set_yticks(range(3))
    ax.set_yticklabels([r"$M_0$ offline", r"$M_1$ + $\pi_0$ data", r"$M_2$ + $\pi_{0,1}$ data"], color=INK)
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel(r"segments of planner $\pi_k$ (uses $M_k$)", color=INK2)
    ax.set_title(title, loc="left", color=INK, pad=14, fontweight="bold")


def main():
    fig = plt.figure(figsize=(7.16, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 0.95, 0.95], wspace=0.5, left=0.165, right=0.985, top=0.86, bottom=0.15)
    panel_attribution(fig.add_subplot(gs[0]))
    panel_rounds(fig.add_subplot(gs[1]))
    panel_dagger(fig.add_subplot(gs[2]), dagger("cube"), "(c) Cube: model error")
    fig.savefig(OUT / "fig_results.pdf")
    fig.savefig(OUT / "fig_results.png", dpi=220)
    print("wrote fig_results")


if __name__ == "__main__":
    main()
