#!/usr/bin/env python3
"""Appendix figure: typical held-out tasks after one round of LAPA, against every other planner (high-level seed 0,
G = 150), all episodes replayed exactly from their logged executed actions.
Top, PointMaze (evaluation seed 222, task 24): (a) offline HWM-style hierarchy and (b) LAPA round 1 with path, segment
landings and where the planner expected each segment to end (offline: the subgoal; LAPA: Phi's prediction for the
command it sends), (c) the four other planners' paths. Bottom, Push-T (evaluation seed 222, task 47): frames after
every segment for the offline hierarchy and LAPA round 1, the goal image, and the other planners at the end of the
budget. Data: analysis/qualitative/data/showcase2 (src/prep_showcase2.py).
Usage: python3 -s make_fig_showcase.py -> fig_showcase.pdf / .png
"""
import json

import lecun_style as ls
from qual_common import DATA, GRAY_D, NAMES, HERE, add_img, draw_episode, draw_maze, geometry, img, legend_handles

SC = DATA / "showcase2"


def main():
    ls.setup(7.0)
    import matplotlib.pyplot as plt
    geo = geometry()
    pm = json.loads((SC / "pm_round1.json").read_text()); E, tau = pm["episodes"], pm["tau"]
    for k, e in E.items():
        assert e["exact"] and e["success"] == (k == "r1"), k
    pt = json.loads((SC / "pusht.json").read_text())["round1"]["report"]
    for k in ("hier", "r1", "flat", "kappa", "relabel", "phidemo"):
        assert pt[k]["exact"] and pt[k]["success"] == (k == "r1"), k

    W, H = 6.75, 5.80
    fig = plt.figure(figsize=(W, H))
    top = H - 0.03
    fig.text(0.02 / W, (top - 0.12) / H, "PointMaze$^\\dagger$", fontsize=7.4, fontweight="bold", color=ls.INK,
             va="baseline")
    big, small, gs = 1.95, 0.905, 0.13
    y_map = top - 0.62 - big
    xa, xb = 0.12, 0.12 + big + 0.22
    xc = xb + big + 0.42
    for x, key, color, sub in [(xa, "hier", GRAY_D, "does not reach the goal (300 steps)"),
                               (xb, "r1", ls.BLUE, f"reaches the goal in {E['r1']['steps']} steps")]:
        ax = fig.add_axes([x / W, y_map / H, big / W, big / H])
        draw_maze(ax, geo)
        draw_episode(ax, E[key], color, tau, planned=True, numbers=(key == "r1"))
        lab = "(a) " if key == "hier" else "(b) "
        fig.text((x + big / 2) / W, (y_map + big + 0.19) / H, lab + NAMES[key], ha="center", va="baseline",
                 fontsize=7.2, color=ls.INK)
        fig.text((x + big / 2) / W, (y_map + big + 0.065) / H, sub, ha="center", va="baseline", fontsize=6.2,
                 color=ls.BLUE if key == "r1" else ls.INK2)
    fig.text((xc + small + gs / 2) / W, (y_map + big + 0.19) / H, "(c) the other planners", ha="center",
             va="baseline", fontsize=7.2, color=ls.INK)
    for n, key in enumerate(["flat", "kappa", "relabel", "phidemo"]):
        r, c = divmod(n, 2)
        x = xc + c * (small + gs)
        y = y_map + (1 - r) * (small + 0.13)
        ax = fig.add_axes([x / W, y / H, small / W, small / H])
        draw_maze(ax, geo)
        draw_episode(ax, E[key], GRAY_D, tau, planned=False, small=True)
        fig.text((x + small / 2) / W, (y + small + 0.03) / H, NAMES[key], ha="center", va="bottom", fontsize=5.9,
                 color=ls.INK2)
    fig.legend(handles=legend_handles("planned end: subgoal (a), $\\Phi$'s prediction (b)"), loc="upper center",
               bbox_to_anchor=(0.5, (y_map - 0.03) / H), ncol=6, fontsize=5.9, handletextpad=0.35,
               columnspacing=0.9, frameon=False)

    top2 = y_map - 0.36
    fig.text(0.02 / W, (top2 - 0.12) / H, "Push-T", fontsize=7.4, fontweight="bold", color=ls.INK, va="baseline")
    f, ga, lab_w = 0.6, 0.15, 0.98
    x0 = 0.05 + lab_w
    nseg = pt["r1"]["n_frames"]
    cols = ["start"] + [f"after segment {k + 1}" for k in range(nseg)] + ["end of budget"]
    y_r1 = top2 - 0.36 - f
    y_r2 = y_r1 - f - 0.2
    y_r3 = y_r2 - f - 0.30
    rows = [(y_r1, "hier", [img(SC / "pt_round1_start.png")] + [img(SC / f"pt_round1_hier_seg{k + 1}.png") for k in range(nseg)]
             + [img(SC / "pt_round1_hier_final.png")]),
            (y_r2, "r1", [img(SC / "pt_round1_start.png")] + [img(SC / f"pt_round1_r1_seg{k + 1}.png") for k in range(nseg)])]
    for y, key, frames in rows:
        fig.text((0.05 + lab_w - 0.06) / W, (y + f / 2) / H, NAMES[key], ha="right", va="center", fontsize=6.6,
                 color=ls.BLUE if key == "r1" else ls.INK)
        for j, fr in enumerate(frames):
            x = x0 + j * (f + ga)
            last = j == len(frames) - 1
            below = None
            if last:
                below = "fails (300 steps)" if key == "hier" else f"goal reached ({pt['r1']['steps']} steps)"
            add_img(fig, W, H, x, y, f, fr, label=cols[j] if key == "hier" else None, below=below,
                    color=(ls.BLUE if key == "r1" else None) if last else None)
            if j > 0:
                fig.text((x - ga / 2) / W, (y + f / 2) / H, "→", ha="center", va="center", fontsize=8,
                         color=ls.MUTED)
    xg = x0 + len(cols) * (f + ga) + 0.04
    add_img(fig, W, H, xg, (y_r1 + y_r2) / 2, f, img(SC / "pt_round1_goal.png"), label="goal image")
    fig.text((0.05 + lab_w - 0.06) / W, (y_r3 + f / 2) / H, "the other planners\nat the end of\nthe budget", ha="right",
             va="center", fontsize=6.3, color=ls.INK2, linespacing=1.1)
    for j, key in enumerate(["flat", "kappa", "relabel", "phidemo"]):
        x = x0 + (j + 1) * (f + ga)
        add_img(fig, W, H, x, y_r3, f, img(SC / f"pt_round1_{key}_final.png"), below=NAMES[key])
    ls.save(fig, HERE, "fig_showcase")
    print("fig_showcase written")


if __name__ == "__main__":
    main()
