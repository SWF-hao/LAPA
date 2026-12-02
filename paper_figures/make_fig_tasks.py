#!/usr/bin/env python3
"""Appendix figure: one task of every task set, as the planner receives it (start image, goal image).
Top row: the HWM-style hierarchies on LeWM, the first held-out task (evaluation seed 111, task 0) at the longest goal
offset, i.e. a task every method was evaluated on (archived dataset frames; Scene decoded from the archive's
compressed chunks). Bottom row: the released H-JEPA / HWM checkpoints, the first task of each task set (frames of
the task files the runs used). Selection rule: analysis/qualitative/SELECTION_RULES.md (A1, A2); extraction:
analysis/qualitative/src/taskframes.py (+ server B for FourRoom). Style: lecun_style.py.
Usage: python3 -s make_fig_tasks.py -> fig_tasks.pdf / .png
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

import lecun_style as ls

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "analysis" / "qualitative" / "data" / "tasks"

ROWS = [
    ("HWM-style hierarchies on LeWM", [
        ("pusht", "Push-T", r"$G=150$"), ("cube", "Cube", r"$G=150$"), ("tworoom", "TwoRoom", r"$G=100$"),
        ("scene", r"Scene$^\dagger$", r"$G=150$"), ("pointmaze", r"PointMaze$^\dagger$", r"$G=150$")]),
    ("Released H-JEPA and HWM checkpoints", [
        ("rel_fourroom_E75", "FourRoom, two rooms", r"$G=75$"), ("rel_fourroom_X3_85", "FourRoom, three rooms", r"$G=85$"),
        ("rel_pusht", "Push-T", r"$G=75$"), ("rel_ant", "AntMaze", r"$G=72$"), ("rel_cube", "Cube", r"$G=20$")]),
]


def main():
    ls.setup(7.0)
    import matplotlib.pyplot as plt
    W, H = 6.75, 2.47
    fig = plt.figure(figsize=(W, H))
    margin, gap_task, gap_img = 0.02, 0.13, 0.035
    tw = (W - 2 * margin - 4 * gap_task) / 5
    s = (tw - gap_img) / 2                      # image side (inches)
    head_h, name_h, lab_h = 0.17, 0.27, 0.13
    row_h = head_h + name_h + s + lab_h
    for r, (heading, tasks) in enumerate(ROWS):
        top = H - 0.02 - r * (row_h + 0.06)
        fig.text(margin / W, (top - 0.11) / H, heading, ha="left", va="baseline", fontsize=7.4, fontweight="bold",
                 color=ls.INK)
        y_img = top - head_h - name_h - s
        for t, (key, name, sub) in enumerate(tasks):
            x0 = margin + t * (tw + gap_task)
            fig.text((x0 + tw / 2) / W, (top - head_h - 0.115) / H, name, ha="center", va="baseline", fontsize=7.0,
                     color=ls.INK)
            if sub:
                fig.text((x0 + tw / 2) / W, (top - head_h - 0.235) / H, sub, ha="center", va="baseline",
                         fontsize=6.2, color=ls.INK2)
            for j, which in enumerate(("start", "goal")):
                im = np.asarray(Image.open(DATA / f"{key}_{which}.png").convert("RGB"))
                ax = fig.add_axes([(x0 + j * (s + gap_img)) / W, y_img / H, s / W, s / H])
                ax.imshow(im, interpolation="nearest" if im.shape[0] < 100 else "antialiased")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(0.4); sp.set_color(ls.GRAY_L)
                fig.text((x0 + j * (s + gap_img) + s / 2) / W, (y_img - 0.105) / H, which, ha="center",
                         va="baseline", fontsize=6.0, color=ls.MUTED)
    ls.save(fig, HERE, "fig_tasks")
    meta = json.loads((DATA / "meta.json").read_text())
    print("fig_tasks written;", len(meta), "task sets from meta.json + FourRoom from server B")


if __name__ == "__main__":
    main()
