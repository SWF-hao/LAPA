#!/usr/bin/env python3
"""Appendix figure: two failed segments of the offline HWM-style hierarchy, as attribution reads them (the tasks of the
task-overview figure, G = 150): segment start, subgoal and the low-level model's predicted landing (nearest offline
training frames), actual landing. Push-T: a competence failure (p > e); Cube: a dynamics failure (e > p; re-run on
server C, see analysis/qualitative/SELECTION_RULES.md). Data: analysis/qualitative/data/segments (prep_fig_inputs.py).
Usage: python3 -s make_fig_attrseg.py -> fig_attrseg.pdf / .png
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import lecun_style as ls

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "analysis" / "qualitative" / "data" / "segments"


def img_ax(fig, rect_in, W, H, im, label=None, note=None):
    x, y, w, h = rect_in
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.imshow(im, interpolation="antialiased")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4); sp.set_color(ls.GRAY_L)
    if label:
        fig.text((x + w / 2) / W, (y + h + 0.05) / H, label, ha="center", va="bottom", fontsize=6.3, color=ls.INK)
    if note:
        fig.text((x + w / 2) / W, (y - 0.04) / H, note, ha="center", va="top", fontsize=5.8, color=ls.MUTED)


def main():
    ls.setup(7.0)
    import matplotlib.pyplot as plt
    seg = json.loads((DATA / "segments.json").read_text())
    W, H = 6.75, 1.62
    fig = plt.figure(figsize=(W, H))
    s_im, g_im, g_strip = 0.74, 0.055, 0.32
    strip_w = 4 * s_im + 3 * g_im
    xs0 = (W - 2 * strip_w - g_strip) / 2
    y_im = 0.30
    cols = [("start", "segment start"), ("subgoal", "subgoal"), ("predicted", "predicted landing"),
            ("landing", "actual landing")]
    strips = [("pusht_comp", "(a) Push-T: competence ($p>e$)"),
              ("cube_dyn", "(b) Cube: dynamics ($e>p$)")]
    for t, (name, title) in enumerate(strips):
        r = seg[name]
        xs = xs0 + t * (strip_w + g_strip)
        fig.text((xs + strip_w / 2) / W, (y_im + s_im + 0.22) / H, title, ha="center", va="baseline", fontsize=7.2,
                 color=ls.INK)
        for j, (key, lab) in enumerate(cols):
            im = np.asarray(Image.open(DATA / f"{name}_{key}.png").convert("RGB"))
            note = f"$d={r['d_nn'][key]:.0f}$" if key in ("subgoal", "predicted") else None
            img_ax(fig, (xs + j * (s_im + g_im), y_im, s_im, s_im), W, H, im, label=lab, note=note)
        fig.text((xs + strip_w / 2) / W, 0.05 / H,
                 f"$p={r['p']:.0f}$ (planned miss),  $e={r['e']:.0f}$ (model error),  $m={r['m']:.0f}$ (miss)",
                 ha="center", va="baseline", fontsize=6.3, color=ls.INK2)
    ls.save(fig, HERE, "fig_attrseg")
    print("fig_attrseg written")


if __name__ == "__main__":
    main()
