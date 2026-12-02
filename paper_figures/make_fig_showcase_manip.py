#!/usr/bin/env python3
"""Appendix figure: typical held-out manipulation tasks in the other domains (Cube, Scene; LeWM family, high-level
seed 0, G = 150): frames after every segment for the offline hierarchy and LAPA (one round of practice), the goal
image, and the other planners at the end of the budget. Episodes re-run on the same tasks with the study's models,
seeds and settings on a second server (visualization only; Cube and Scene cannot be replayed across simulator builds).
Data: analysis/qualitative/data/showcase3/{cube,scene}.json + frames (src/prep_showcase3.py).
Usage: python3 -s make_fig_showcase_manip.py -> fig_showcase_manip.pdf / .png
"""
import json

import lecun_style as ls
from qual_common import DATA, NAMES, HERE, add_img, img

SC = DATA / "showcase3"
DOMS = [("cube", "Cube"), ("scene", r"Scene$^\dagger$")]


def block(fig, W, H, top, dom, title):
    meta = json.loads((SC / f"{dom}.json").read_text())
    rep = meta["report"]
    nseg = rep["r1"]["n_frames"]
    f, ga, lab_w = 0.6, 0.15, 0.98
    x0 = 0.05 + lab_w
    fig.text(0.02 / W, (top - 0.12) / H, title, fontsize=7.4, fontweight="bold", color=ls.INK, va="baseline")
    cols = ["start"] + [f"after segment {k + 1}" for k in range(nseg)] + ["end of budget"]
    y1 = top - 0.36 - f
    y2 = y1 - f - 0.2
    y3 = y2 - f - 0.30
    rows = [(y1, "hier", [img(SC / f"{dom}_start.png")] + [img(SC / f"{dom}_hier_seg{k + 1}.png") for k in range(nseg)]
             + [img(SC / f"{dom}_hier_final.png")]),
            (y2, "r1", [img(SC / f"{dom}_start.png")] + [img(SC / f"{dom}_r1_seg{k + 1}.png") for k in range(nseg)])]
    for y, key, frames in rows:
        fig.text((0.05 + lab_w - 0.06) / W, (y + f / 2) / H, NAMES[key], ha="right", va="center", fontsize=6.6,
                 color=ls.BLUE if key == "r1" else ls.INK)
        for j, fr in enumerate(frames):
            x = x0 + j * (f + ga)
            last = j == len(frames) - 1
            below = None
            if last:
                below = "fails (300 steps)" if key == "hier" else f"goal reached ({rep['r1']['steps']} steps)"
            add_img(fig, W, H, x, y, f, fr, label=cols[j] if key == "hier" else None, below=below,
                    color=(ls.BLUE if key == "r1" else None) if last else None)
            if j > 0:
                fig.text((x - ga / 2) / W, (y + f / 2) / H, "→", ha="center", va="center", fontsize=8,
                         color=ls.MUTED)
    xg = x0 + len(cols) * (f + ga) + 0.04
    add_img(fig, W, H, xg, (y1 + y2) / 2, f, img(SC / f"{dom}_goal.png"), label="goal image")
    others = [k for k in ("flat", "kappa", "relabel", "phidemo") if k in rep]
    fig.text((0.05 + lab_w - 0.06) / W, (y3 + f / 2) / H, "the other planners\nat the end of\nthe budget", ha="right",
             va="center", fontsize=6.3, color=ls.INK2, linespacing=1.1)
    for j, key in enumerate(others):
        add_img(fig, W, H, x0 + (j + 1) * (f + ga), y3, f, img(SC / f"{dom}_{key}_final.png"), below=NAMES[key])
    return y3 - 0.25


def main():
    ls.setup(7.0)
    import matplotlib.pyplot as plt
    doms = [(d, t) for d, t in DOMS if (SC / f"{d}.json").exists()]
    W, H = 6.75, 2.97 * len(doms) + 0.05
    fig = plt.figure(figsize=(W, H))
    top = H - 0.03
    for d, t in doms:
        top = block(fig, W, H, top, d, t)
    ls.save(fig, HERE, "fig_showcase_manip")
    print("fig_showcase_manip written:", [d for d, _ in doms])


if __name__ == "__main__":
    main()
