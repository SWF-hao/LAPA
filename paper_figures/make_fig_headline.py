#!/usr/bin/env python3
"""Fig. 1 (headline result, column width): success of the offline hierarchy, of planning through Phi learned from 100k
demonstrator transitions or from round-0 agent practice, and of LAPA (Alg. 1) after two rounds, for six settings of
Table 2 (three HWM-style hierarchies on LeWM, two released H-JEPA task sets, one released HWM task set).
Bars: mean over three seeds (released models: three checkpoints); whiskers: +- one standard error over them; the number
above each LAPA bar is its gain over the offline hierarchy in points (as HWM's Fig. 1 annotates its gains).
Inputs: data/analysis_multiseed.json (LeWM family) and data/analysis_released.json (released checkpoints), the same
numbers as Table 2. Style: lecun_style.py.
Usage: python3 -s make_fig_headline.py -> fig_headline.pdf / .png
"""
import json
import math
from pathlib import Path

import lecun_style as ls
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
ls.setup(7.0)
KINDS = ["offline", "demo", "agent", "method"]
LABELS = ["offline hierarchy", "$\\Phi$ from demonstrator data", "$\\Phi$ from agent practice",
          f"{ls.METHOD}, two rounds"]
MS = json.loads((OUT / "data" / "analysis_multiseed.json").read_text())
REL = json.loads((OUT / "data" / "analysis_released.json").read_text())

# (x label, family, source, key, [offline, phi demo, phi agent, round 2] keys)
SETTINGS = [
    ("Push-T", "lewm", "pusht", 150, ["hier", "phi_exp", "phi", "round2"]),
    ("TwoRoom", "lewm", "tworoom", 100, ["hier", "phi_exp", "phi", "round2"]),
    ("PointMaze$^\\dagger$", "lewm", "pointmaze", 150, ["hier", "phi_exp", "phi", "round2"]),
    ("2 rooms", "rel", "fourroom_hjepa_l2", "E75", ["hier", "phidemo", "phi", "r2"]),
    ("3 rooms", "rel", "fourroom_hjepa_l2", "X3_85", ["hier", "phidemo", "phi", "r2"]),
    ("2 rooms,\n120 steps", "rel", "fourroom_hwm_l2", "E75b120", ["hier", "phidemo", "phi", "r2"]),
]
FAMILIES = [("HWM-style on LeWM", 0, 2), ("H-JEPA, FourRoom", 3, 4), ("HWM,\nFourRoom", 5, 5)]


def stats(vals):
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return m, sd / math.sqrt(len(vals))


def values(fam, src, key, keys):
    out = []
    for k in keys:
        if fam == "lewm":
            v = MS[src]["success"][f"{k}@G{key}"]
            out.append(stats([100 * v["per_h"][h]["rate"] for h in sorted(v["per_h"])]))
        else:
            ps = REL[src][key]["per_seed"][k]
            out.append(stats([ps[h] for h in ("h42", "h43", "h44")]))
    return out


def main():
    fig, ax = plt.subplots(figsize=(3.3, 2.32))
    fig.subplots_adjust(left=0.125, right=0.985, top=0.795, bottom=0.255)
    slot, width = 0.2, 0.18
    for i, (lab, fam, src, key, keys) in enumerate(SETTINGS):
        vals = values(fam, src, key, keys)
        for j, ((m, se), kind) in enumerate(zip(vals, KINDS)):
            x = i + (j - 1.5) * slot
            ax.bar(x, m, width=width, zorder=2, **ls.bar_style(kind))
            ax.errorbar(x, m, yerr=se, fmt="none", ecolor=ls.INK2, elinewidth=0.6, capsize=1.3, capthick=0.6,
                        zorder=3)
        m0, (m3, se3) = vals[0][0], vals[3]
        ax.text(i + 1.5 * slot, m3 + se3 + 2.0, f"+{m3 - m0:.0f}", ha="center", va="bottom", fontsize=6.0,
                fontweight="bold", color=ls.INK)
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels([s[0] for s in SETTINGS], linespacing=1.0, fontsize=5.9)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.52, len(SETTINGS) - 0.48)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("success rate (%)")
    ls.hgrid(ax)
    # family labels under the tick labels, each under a thin rule spanning its settings (HWM's Fig. 1)
    for name, a, b in FAMILIES:
        y = -0.215
        ax.plot([a - 0.42, b + 0.42], [y, y], transform=ax.get_xaxis_transform(), color=ls.SPINE, lw=0.6,
                clip_on=False)
        ax.text((a + b) / 2, y - 0.025, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6.0, fontweight="bold", color=ls.INK, linespacing=1.0)
    handles = [Patch(label=l, **ls.bar_style(k)) for k, l in zip(KINDS, LABELS)]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, handlelength=1.3,
              handleheight=0.9, columnspacing=1.0)
    ls.save(fig, OUT, "fig_headline")
    for (lab, fam, src, key, keys) in SETTINGS:
        print(lab.replace("\n", " "), [f"{m:.1f}+-{se:.1f}" for m, se in values(fam, src, key, keys)])


if __name__ == "__main__":
    main()
