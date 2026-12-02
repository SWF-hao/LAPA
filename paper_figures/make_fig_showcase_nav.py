#!/usr/bin/env python3
"""Appendix figure: typical held-out navigation tasks in the other domains, LAPA (one round of practice) against the
other planners; paths drawn in pixel coordinates over the rendered start frame (the agent's position is the image
position in both environments).
TwoRoom (LeWM family, high-level seed 0, G = 100, evaluation seed 123, task 11): exact replays of the study's logged
episodes. FourRoom, three rooms behind a closed door (released H-JEPA, first checkpoint, task set X3_85): episodes of
the same tasks, models, seeds and settings re-run on the study's server with the agent position recorded
(visualization only). Data: analysis/qualitative/data/showcase3.
Usage: python3 -s make_fig_showcase_nav.py -> fig_showcase_nav.pdf / .png
"""
import json

import numpy as np

import lecun_style as ls
from qual_common import DATA, GRAY_D, NAMES, HERE, draw_maze, img

SC = DATA / "showcase3"


def frame_ax(fig, W, H, x, y, s, bg, crop=None):
    ax = fig.add_axes([x / W, y / H, s / W, s / H])
    ax.imshow(bg, interpolation="antialiased", alpha=0.75)
    ax.set_xticks([]); ax.set_yticks([])
    if crop:
        ax.set_xlim(crop[0], crop[1]); ax.set_ylim(crop[3], crop[2])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color(ls.SPINE)
    return ax


def draw_path(ax, path, seg_end, goal, color, small=False, success_r=None, numbers=False):
    from matplotlib.patches import Circle
    path = np.asarray(path)
    ax.plot(path[:, 0], path[:, 1], color=color, lw=0.8 if small else 1.2, alpha=0.95, zorder=3, solid_capstyle="round")
    if seg_end is not None and len(seg_end):
        land = path[np.asarray(seg_end)]
        ax.scatter(land[:, 0], land[:, 1], s=6 if small else 11, color=color, edgecolors="white", linewidths=0.4, zorder=5)
        if numbers:
            for k, q in enumerate(land):
                ax.annotate(str(k + 1), q, xytext=(3.0, 2.0), textcoords="offset points", fontsize=5.4, color=color,
                            zorder=8)
    ms = 0.6 if small else 1.0
    ax.scatter([path[0, 0]], [path[0, 1]], marker="s", s=26 * ms, facecolors="white", edgecolors=ls.INK,
               linewidths=0.9 * ms, zorder=6)
    if success_r:
        ax.add_patch(Circle((goal[0], goal[1]), success_r, facecolor="none", edgecolor=ls.INK, lw=0.6 * ms,
                            ls=(0, (2, 1.5)), zorder=6))
    ax.scatter([goal[0]], [goal[1]], marker="*", s=48 * ms, color=ls.INK, edgecolors="white", linewidths=0.3, zorder=7)


def block(fig, W, H, top, title, eps, bg, others, success_r=None, steps_fmt=None, crop=None):
    big, small, gs = 1.75, 0.80, 0.11
    fig.text(0.02 / W, (top - 0.12) / H, title, fontsize=7.4, fontweight="bold", color=ls.INK, va="baseline")
    y = top - 0.58 - big
    xa, xb = 0.12, 0.12 + big + 0.22
    xc = xb + big + 0.42
    for x, key, color in [(xa, "hier", GRAY_D), (xb, "r1", ls.BLUE)]:
        e = eps[key]
        ax = frame_ax(fig, W, H, x, y, big, bg, crop)
        draw_path(ax, e["path"], e.get("seg_end"), e["goal"], color, success_r=success_r, numbers=(key == "r1"))
        lab = "(a) " if key == "hier" else "(b) "
        sub = f"reaches the goal in {e['steps']} steps" if e["success"] else f"does not reach the goal ({e['budget']} steps)"
        fig.text((x + big / 2) / W, (y + big + 0.17) / H, lab + NAMES[key], ha="center", va="baseline", fontsize=7.0,
                 color=ls.INK)
        fig.text((x + big / 2) / W, (y + big + 0.05) / H, sub, ha="center", va="baseline", fontsize=6.0,
                 color=ls.BLUE if key == "r1" else ls.INK2)
    fig.text((xc + small + gs / 2) / W, (y + big + 0.17) / H, "(c) the other planners", ha="center", va="baseline",
             fontsize=7.0, color=ls.INK)
    for n, key in enumerate(others):
        r, c = divmod(n, 2)
        x = xc + c * (small + gs)
        yy = y + (1 - r) * (small + 0.13) + (big - 2 * small - 0.13)
        ax = frame_ax(fig, W, H, x, yy, small, bg, crop)
        e = eps[key]
        draw_path(ax, e["path"], e.get("seg_end"), e["goal"], GRAY_D, small=True, success_r=success_r)
        fig.text((x + small / 2) / W, (yy + small + 0.03) / H, NAMES[key], ha="center", va="bottom", fontsize=5.7,
                 color=ls.INK2)
    return y


def block_map(fig, W, H, top, title, eps, geo, others, success_r=None):
    """Like block(), on a schematic maze in world coordinates (AntMaze's observations are egocentric)."""
    big, small, gs = 1.75, 0.80, 0.11
    fig.text(0.02 / W, (top - 0.12) / H, title, fontsize=7.4, fontweight="bold", color=ls.INK, va="baseline")
    y = top - 0.58 - big
    xa, xb = 0.12, 0.12 + big + 0.22
    xc = xb + big + 0.42
    for x, key, color in [(xa, "hier", GRAY_D), (xb, "r1", ls.BLUE)]:
        e = eps[key]
        ax = fig.add_axes([x / W, y / H, big / W, big / H]); draw_maze(ax, geo)
        draw_path(ax, e["path"], e.get("seg_end"), e["goal"], color, numbers=False, success_r=success_r)
        lab = "(a) " if key == "hier" else "(b) "
        sub = f"reaches the goal in {e['steps']} steps" if e["success"] else f"does not reach the goal ({e['budget']} steps)"
        fig.text((x + big / 2) / W, (y + big + 0.17) / H, lab + NAMES[key], ha="center", va="baseline", fontsize=7.0,
                 color=ls.INK)
        fig.text((x + big / 2) / W, (y + big + 0.05) / H, sub, ha="center", va="baseline", fontsize=6.0,
                 color=ls.BLUE if key == "r1" else ls.INK2)
    fig.text((xc + small + gs / 2) / W, (y + big + 0.17) / H, "(c) the other planners", ha="center", va="baseline",
             fontsize=7.0, color=ls.INK)
    for n, key in enumerate(others):
        r, c = divmod(n, 2)
        x = xc + c * (small + gs)
        yy = y + (1 - r) * (small + 0.13) + (big - 2 * small - 0.13)
        ax = fig.add_axes([x / W, yy / H, small / W, small / H]); draw_maze(ax, geo)
        e = eps[key]
        draw_path(ax, e["path"], e.get("seg_end"), e["goal"], GRAY_D, small=True, success_r=success_r)
        fig.text((x + small / 2) / W, (yy + small + 0.03) / H, NAMES[key], ha="center", va="bottom", fontsize=5.7,
                 color=ls.INK2)
    return y


def load_ant():
    f = SC / "antmaze.npz"
    if not f.exists():
        return None, None
    z = np.load(f); meta = json.loads((SC / "antmaze.json").read_text())
    eps = {k: dict(path=z[f"{k}__path"], seg_end=z[f"{k}__seg_end"], goal=z["goal_pos"], success=r["success"],
                   steps=r["steps"], budget=meta["budget"]) for k, r in meta["report"].items()}
    geo = dict(maze_map=z["maze_map"].tolist(), unit=float(z["unit"]), offset_x=float(z["offset_x"]),
               offset_y=float(z["offset_y"]))
    return eps, geo


def load_tworoom():
    z = np.load(SC / "tworoom.npz"); meta = json.loads((SC / "tworoom.json").read_text())
    eps = {}
    for k, r in meta["report"].items():
        assert r["exact"] and r["success"] == (k == "r1"), k
        eps[k] = dict(path=z[f"{k}__path"], seg_end=z[f"{k}__seg_end"], goal=z["goal_pos"], success=r["success"],
                      steps=r["steps"], budget=200)
    return eps, img(SC / "tworoom_start.png")


def load_fourroom():
    f = SC / "fourroom.npz"
    if not f.exists():
        return None, None
    z = np.load(f); meta = json.loads((SC / "fourroom.json").read_text())
    eps = {}
    for k, r in meta["report"].items():
        eps[k] = dict(path=z[f"{k}__path"], seg_end=z[f"{k}__seg_end"] if f"{k}__seg_end" in z else None,
                      goal=z["goal_pos"], success=r["success"], steps=r["steps"], budget=meta["budget"])
    return eps, img(SC / "fourroom_start.png")


def main():
    ls.setup(7.0)
    import matplotlib.pyplot as plt
    tr, tr_bg = load_tworoom()
    fr, fr_bg = load_fourroom()
    an, an_geo = load_ant()
    W = 6.75
    H = 2.75 + (2.5 if fr is not None else 0) + (2.5 if an is not None else 0)
    fig = plt.figure(figsize=(W, H))
    y = block(fig, W, H, H - 0.03, "TwoRoom", tr, tr_bg, ["flat", "kappa", "relabel", "phidemo"], success_r=16)
    if fr is not None:
        y = block(fig, W, H, y - 0.22, "FourRoom, three rooms (released H-JEPA)", fr, fr_bg,
                  [k for k in ("phidemo",) if k in fr])
    if an is not None:
        block_map(fig, W, H, y - 0.22, "AntMaze (released H-JEPA)", an, an_geo,
                  [k for k in ("phidemo", "l1demo") if k in an], success_r=1.0)
    ls.save(fig, HERE, "fig_showcase_nav")
    print("fig_showcase_nav written", "with FourRoom" if fr is not None else "(TwoRoom only)")


if __name__ == "__main__":
    main()
