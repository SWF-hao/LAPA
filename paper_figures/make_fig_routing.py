#!/usr/bin/env python3
"""Fig. (appendix / main): does attribution predict when planning through Phi helps?
x: competence failures as a share of the failed subgoal segments of round-0 practice (tau = 75, mean over the three
   high-level seeds; routes.json); y: success gain of Phi over the HWM-style hierarchy at the domain's longest goal
   offset (task-level paired difference, bootstrap 95% CI; analysis_multiseed.json). One point per domain (and the
   weak-controller Push-T); development domains filled, held-out domains hollow; the vertical line is rho_H = 5%.
Usage: python3 -s make_fig_routing.py -> fig_routing.pdf / .png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})
INK, INK2, MUTED, GRID, AXIS, BLUE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6"
MS = json.loads((OUT / "data" / "analysis_multiseed.json").read_text())
ROUTES = json.loads((OUT / "data" / "routes.json").read_text())
# (label, route domain, route stem pattern, stats domain, base method, Phi method, G, held_out)
POINTS = [("Push-T", "pusht", "h{h}_r0", "pusht", "hier", "phi", 150, False),
          ("Push-T, weak CEM", "pusht_low", None, "pusht", "low_hier", "low_phi_low", 150, False),
          ("Cube", "cube", "h{h}_r0", "cube", "hier", "phi", 150, False),
          ("TwoRoom", "tworoom", "h{h}_r0", "tworoom", "hier", "phi", 100, False),
          ("Scene", "scene", "h{h}_r0", "scene", "hier", "phi", 150, True),
          ("PointMaze", "pointmaze", "h{h}_r0", "pointmaze", "hier", "phi", 150, True)]
# label text and offset (points) per domain, placed by hand so that no label crosses an error bar
LABEL_POS = {"Push-T": ("Push-T (G={G})", -5, 2, "right", "bottom"),
             "Push-T, weak CEM": ("Push-T, weak CEM (G={G})", 8, 25, "right", "bottom"),
             "Cube": ("Cube (G={G})", 5, -7, "left", "top"),
             "TwoRoom": ("TwoRoom (G={G})", 5, -6, "left", "top"),
             "Scene": ("Scene (G={G})", 5, 1, "left", "bottom"),
             "PointMaze": ("PointMaze (G={G})", -7, 0, "right", "center")}
WEAK_SHARE = [0.677, 0.686, 0.663]   # weak-controller round-0 practice (route.py, tau = 75; see text_numbers.txt)


def share(rdom, pat):
    if rdom == "pusht_low":
        return sum(WEAK_SHARE) / 3
    vals = [ROUTES.get(rdom, {}).get(pat.format(h=h), {}).get("competence_of_failures") for h in (0, 1, 2)]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if len(vals) == 3 else None


def gain(dom, a, b, G):
    c = MS.get(dom, {}).get("compare", {}).get(f"{b}_vs_{a}@G{G}")
    return None if c is None else (100 * c["pooled"]["diff"], 100 * c["pooled"]["ci"][0], 100 * c["pooled"]["ci"][1])


def main():
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.2)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=0)
    ax.axvline(5, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    ax.text(5.6, 0.97, r"$\rho_H=5\%$", transform=ax.get_xaxis_transform(), color=INK2, fontsize=6, va="top")
    for lab, rdom, pat, dom, a, b, G, held in POINTS:
        x, g = share(rdom, pat), gain(dom, a, b, G)
        if x is None or g is None:
            continue
        x *= 100
        ax.vlines(x, g[1], g[2], color=BLUE, lw=0.9, zorder=2)
        ax.scatter([x], [g[0]], s=22, zorder=3, color="white" if held else BLUE, edgecolor=BLUE, linewidth=1.1)
        text, dx, dy, ha, va = LABEL_POS.get(lab, (f"{lab} (G={G})", 5, 2, "left", "bottom"))
        ax.annotate(text.format(G=G), (x, g[0]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=5.8, color=INK2, ha=ha, va=va, linespacing=1.0)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_ylim(top=max(ax.get_ylim()[1], 20.5))   # room for the weak-controller label above its bar
    ax.set_xlim(-0.5, 100)
    ax.set_xticks([0, 1, 5, 10, 25, 50, 100])
    ax.set_xticklabels(["0", "1", "5", "10", "25", "50", "100%"])
    ax.set_xlabel("competence failures, share of failed segments (round 0)", color=INK2)
    ax.set_ylabel("success gain of $\\Phi$ (points)", color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, color=AXIS, labelcolor=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    fig.savefig(OUT / "fig_routing.pdf")
    fig.savefig(OUT / "fig_routing.png", dpi=220)
    for lab, rdom, pat, dom, a, b, G, held in POINTS:
        print(lab, share(rdom, pat), gain(dom, a, b, G))


if __name__ == "__main__":
    main()
