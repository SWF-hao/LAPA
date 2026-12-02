#!/usr/bin/env python3
"""Tables of the official two-level H-JEPA study (FourRoom) from data/analysis_hjepa.json (stats_hjepa.py).
Writes table_hjepa.tex (main text) and table_hjepa_full.tex (appendix: per-seed success and paired differences)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "data" / "analysis_hjepa.json").read_text())
SETS = [("E75", "2 rooms"), ("E75b120", "2 rooms"), ("X3_85", "3 rooms")]
ALL_ROWS = [("flat", "Flat planner (level 1 only)"), ("hier", "Official H-JEPA"),
        ("phidemo", r"\quad + $\Phi$ on demonstrator data"), ("l1demo", r"\quad + level 1 on demonstrator data"),
        ("phi", r"\quad + $\Phi$ (agent practice)"), ("l1", r"\quad + level 1 (agent practice)"),
        ("both", r"\lapa{}, round 1 (both levels)"), ("cx", r"\quad control: $2\times$ round-0 data"),
        ("r2", r"\lapa{}, round 2")]
ROWS = [r for r in ALL_ROWS if r[0] not in ("flat", "l1demo")]


def cell(s, c, bold=False):
    r = R[s]
    if c not in r["succ"]:
        return "--"
    v = f"{r['succ'][c]:.1f}"
    if bold:
        v = rf"\textbf{{{v}}}"
    k = f"{c}-hier"
    if k in r["cmp"] and r["cmp"][k]["p"] < 0.05:
        v += "$^{+}$" if r["cmp"][k]["diff"] > 0 else "$^{-}$"
    if c == "r2" and "r2-cx" in r["cmp"] and r["cmp"]["r2-cx"]["p"] < 0.05 and r["cmp"]["r2-cx"]["diff"] > 0:
        v += "$^{*}$"
    return v


best = {s: max(R[s]["succ"], key=R[s]["succ"].get) for s, _ in SETS}
lines = [r"\begin{tabular}{lccc}", r"\toprule", " & ".join(["Planner"] + [n for _, n in SETS]) + r" \\",
         " & ".join([""] + [r"\scriptsize budget 210", r"\scriptsize budget 120", r"\scriptsize budget 240"]) + r" \\", r"\midrule"]
for c, name in ROWS:
    lines.append(" & ".join([name] + [cell(s, c, c == best[s]) for s, _ in SETS]) + r" \\")
    if c in ("hier", "l1", "cx"):
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "table_hjepa.tex").write_text("\n".join(lines) + "\n")

# appendix: per seed success and paired differences with CI
L = [r"\begin{tabular}{llccccc}", r"\toprule",
     r"Tasks & Planner & seed 42 & seed 43 & seed 44 & mean & $\Delta$ vs.\ official [95\% CI] \\", r"\midrule"]
FULL = [("E75", "2 rooms, 210"), ("E75b120", "2 rooms, 120"), ("X3_85", "3 rooms, 240"), ("X2_90", r"2 rooms$^\dagger$, 250")]
for s, n in FULL:
    first = True
    for c, name in ALL_ROWS:
        if c not in R[s]["succ"]:
            continue
        ps = R[s]["per_seed"][c]
        k = f"{c}-hier"
        if k in R[s]["cmp"]:
            m = R[s]["cmp"][k]
            p = m["p"]
            ptxt = r"$p{<}10^{-4}$" if p < 1e-4 else (r"$p{<}0.001$" if p < 0.001 else f"$p{{=}}{p:.3f}$")
            d = f"${m['diff']:+.1f}$ [${m['ci'][0]:+.1f}$, ${m['ci'][1]:+.1f}$], {ptxt}"
        else:
            d = ""
        L.append(" & ".join([n if first else "", name.replace(r"\quad ", "")] +
                            [f"{ps.get(h, float('nan')):.0f}" for h in ("h42", "h43", "h44")] + [f"{R[s]['succ'][c]:.1f}", d]) + r" \\")
        first = False
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
(HERE / "table_hjepa_full.tex").write_text("\n".join(L) + "\n")
print(open(HERE / "table_hjepa.tex").read())
