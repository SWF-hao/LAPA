"""Shared drawing helpers for the qualitative appendix figures (make_fig_showcase*.py).
PointMaze maps are drawn in maze coordinates over the rendered view (interior cells 1..6, y up), walls from OGBench's
maze_map; latent subgoals / predicted landings are drawn at the grid position whose rendered frame has the nearest
latent, and only if that frame lies within tau of the latent."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import lecun_style as ls

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "analysis" / "qualitative" / "data"
WALL, CELL = "#cfcfcf", "#f1f1f1"
GRAY_D = "#5f5f5f"
NAMES = {"flat": "Flat CEM", "hier": "HWM-style (offline)", "kappa": r"+ miss penalty $\kappa$",
         "relabel": r"+ relabelled $f_H$", "phidemo": r"+ $\Phi$ from demos", "l1demo": "+ low level from demos",
         "r1": r"$\bf{LAPA}$", "r2": r"$\bf{LAPA}$, round 2"}   # the paper's showcases use one round of LAPA


def geometry():
    return json.loads((DATA / "pm_episodes.json").read_text())["geometry"]


def draw_maze(ax, geo):
    from matplotlib.patches import Rectangle
    mm, u, ox, oy = np.array(geo["maze_map"]), geo["unit"], geo["offset_x"], geo["offset_y"]
    for i in range(mm.shape[0]):
        for j in range(mm.shape[1]):
            x, y = j * u - ox, i * u - oy
            kw = dict(facecolor=WALL, edgecolor="none") if mm[i, j] else dict(facecolor="none", edgecolor=CELL, lw=0.5)
            ax.add_patch(Rectangle((x - u / 2, y - u / 2), u, u, zorder=1 if mm[i, j] else 0, **kw))
    lo, hi = 1 * u - ox - u / 2, 6 * u - ox + u / 2
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color(ls.SPINE)


def draw_ends(ax, ep, small=False):
    from matplotlib.patches import Circle
    s, g = ep["start"], ep["goal"]
    ms = 0.6 if small else 1.0
    ax.scatter([s[0]], [s[1]], marker="s", s=26 * ms, facecolors="white", edgecolors=ls.INK, linewidths=0.9 * ms, zorder=6)
    ax.add_patch(Circle((g[0], g[1]), 1.0, facecolor="none", edgecolor=ls.INK, lw=0.6 * ms, ls=(0, (2, 1.5)), zorder=6))
    ax.scatter([g[0]], [g[1]], marker="*", s=48 * ms, color=ls.INK, edgecolors="white", linewidths=0.3, zorder=7)


def draw_episode(ax, ep, color, tau=75.0, planned=True, numbers=False, small=False):
    path, land = np.array(ep["path"]), np.array(ep["landing"])
    ax.plot(path[:, 0], path[:, 1], color=color, lw=0.8 if small else 1.1, alpha=0.9, zorder=3, solid_capstyle="round")
    if planned and "planned" in ep:
        for p, q, d in zip(ep["planned"], land, ep["planned_d"]):
            if d > tau:
                continue
            ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.6, ls=(0, (1.2, 1.4)), zorder=3)
            ax.scatter([p[0]], [p[1]], s=22, facecolors="white", edgecolors=color, linewidths=0.9, zorder=4)
    ax.scatter(land[:, 0], land[:, 1], s=6 if small else 11, color=color, edgecolors="white", linewidths=0.4, zorder=5)
    if numbers:
        for k, q in enumerate(land):
            ax.annotate(str(k + 1), q, xytext=(3.2, 2.2), textcoords="offset points", fontsize=5.6, color=color, zorder=8)
    draw_ends(ax, ep, small)


def add_img(fig, W, H, x, y, s, im, label=None, below=None, color=None):
    ax = fig.add_axes([x / W, y / H, s / W, s / H])
    ax.imshow(im, interpolation="antialiased")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.9 if color else 0.4); sp.set_color(color or ls.GRAY_L)
    if label:
        fig.text((x + s / 2) / W, (y + s + 0.035) / H, label, ha="center", va="bottom", fontsize=5.9, color=ls.INK2)
    if below:
        fig.text((x + s / 2) / W, (y - 0.035) / H, below, ha="center", va="top", fontsize=5.9, color=color or ls.INK2)
    return ax


def img(path):
    return np.asarray(Image.open(path).convert("RGB"))


def legend_handles(planned_label):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="s", ls="none", mfc="white", mec=ls.INK, ms=4.2, mew=0.9, label="start"),
            Line2D([], [], marker="*", ls="none", color=ls.INK, ms=6.5, label="goal"),
            Line2D([], [], color=GRAY_D, lw=1.0, label="path"),
            Line2D([], [], marker="o", ls="none", color=GRAY_D, mec="white", mew=0.4, ms=3.6, label="landing of a segment"),
            Line2D([], [], marker="o", ls="none", mfc="white", mec=GRAY_D, mew=0.9, ms=4.6, label=planned_label),
            Line2D([], [], color=GRAY_D, lw=0.6, ls=(0, (1.2, 1.4)), label="miss")]
