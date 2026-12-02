#!/usr/bin/env python3
"""LaTeX tables of the v2 checks (App. 'Checks of the assumptions'), from the json files in this folder.
Writes ../paper/figures/table_v2_{gap,attr,drift}.tex. Usage: python3 make_v2_tables.py"""
import json
from pathlib import Path
from statistics import mean

H = Path(__file__).parent
OUT = H.parent / "paper" / "figures"
NAME = {"pusht": "Push-T", "cube": "Cube", "tworoom": "TwoRoom", "scene": "Scene$^\\dagger$", "pointmaze": "PointMaze$^\\dagger$"}
DOMS = ["pusht", "cube", "tworoom", "scene", "pointmaze"]

# ---- systematic part of the landing error (Lemma: gap^2 >= l - held-out error of Phi)
g = json.loads((H / "gap_bound.json").read_text())
rows = []
for d in DOMS:
    c = [g[f"{d}/h{h}"] for h in (0, 1, 2) if f"{d}/h{h}" in g]
    l, e = mean(x["l"] for x in c), mean(x["phi"] for x in c)
    sh = [100 * x["share"] for x in c]
    rows.append(f"{NAME[d]} & {l:.0f} & {e:.0f} & {l - e:.0f} & {min(sh):.0f}--{max(sh):.0f} \\\\")
(OUT / "table_v2_gap.tex").write_text("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n & $\\ell$ & held-out error of $\\Phi$ & lower bound on $\\mathbb E\\lVert\\Delta\\rVert^2$ & share of $\\ell$ (\\%)\\\\\n\\midrule\n"
                                     + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- failed segments of round-0 practice: planner's verdict (p <= tau) x dominant deviation (p > e)
a = json.loads((H / "attr_rules.json").read_text())
rows = []
for d in DOMS:
    c = [a[f"{d}/h{h}_r0"]["taus"]["75.0"] for h in (0, 1, 2)]
    f = lambda k: f"{100 * mean(x[k] for x in c):.1f}"  # noqa: E731
    A = [100 * x["compA"] for x in c]
    B = [100 * x["compB"] for x in c]
    rows.append(f"{NAME[d]} & {f('pm_plan')} & {f('pm_pred')} & {f('ps_plan')} & {f('ps_pred')} & {min(A):.1f}--{max(A):.1f} & {min(B):.1f}--{max(B):.1f} \\\\")
(OUT / "table_v2_attr.tex").write_text(
    "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & \\multicolumn{2}{c}{predicted to miss ($p>\\tau$)} & \\multicolumn{2}{c}{predicted to reach ($p\\le\\tau$)} & \\multicolumn{2}{c}{share over seeds}\\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n & $p>e$ & $e\\ge p$ & $p>e$ & $e\\ge p$ & $p>e$ (\\lapa{}) & $p>\\tau$\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- drift: the round-0 landing model on segments of the original (M0) and of the adapted (M1) low level
dr = json.loads((H / "drift.json").read_text()) if (H / "drift.json").exists() else {}
for extra in ("drift_tworoom.json",):
    if (H / extra).exists():
        dr.update(json.loads((H / extra).read_text()))
rows = []
for d in ("pusht", "tworoom", "cube", "scene"):
    c0 = [dr[f"{d}/h{h}/M0"] for h in (0, 1, 2) if f"{d}/h{h}/M0" in dr]
    c1 = [dr[f"{d}/h{h}/M1"] for h in (0, 1, 2) if f"{d}/h{h}/M1" in dr]
    if not c0 or not c1:
        continue
    m = lambda c, k: mean(x[k] for x in c)  # noqa: E731
    rows.append(f"{NAME[d]} & {m(c0, 'l'):.0f} & {m(c0, 'phi0'):.0f} & {m(c1, 'l'):.0f} & {m(c1, 'phi0'):.0f} & {m(c1, 'oracle_test'):.0f} & {m(c1, 'phi0_test'):.0f} \\\\")
(OUT / "table_v2_drift.tex").write_text(
    "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & \\multicolumn{2}{c}{segments of $M_0$} & \\multicolumn{2}{c}{segments of $M_1$} & \\multicolumn{2}{c}{$M_1$, held-out half}\\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n & $\\ell$ & $\\Phi_{r0}$ & $\\ell$ & $\\Phi_{r0}$ & $\\Phi$ fit on $M_1$ & $\\Phi_{r0}$\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("tables written:", [p.name for p in sorted(OUT.glob('table_v2_*.tex'))])

# ---- PointMaze trial (trial/v2_trial.json from trial/v2_trial.py): hand-off rule, no pseudo-labels, replicate noise
tr = H / "trial" / "v2_trial.json"
if tr.exists():
    t = json.loads(tr.read_text())
    C, Mn = t["compare"], t["means"]
    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    pv = lambda p: ("$<$0.001" if p < 1e-3 else f"{p:.3f}")  # noqa: E731
    def d(key):
        c = C[key]
        return f"{100 * c['diff']:+.1f} [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}] & {pv(c['p'])}"
    rows = []
    for G in ("25", "50", "100", "150", "all"):
        hs = [v for k, v in t["handoff"].items() if k.endswith(f"/G{G}")]
        chg = f"{100 * sum(v['keep'] for v in hs) / sum(v['segs'] for v in hs):.1f}" if hs else "--"
        lab = f"$G{{=}}{G}$" if G != "all" else "pooled"
        a = pc(C[f"v2verify-v1rep/{G}"]["a"]); b = pc(C[f"v2verify-v1rep/{G}"]["b"]); o = pc(C[f"v1rep-v1orig/{G}"]["a"])
        nh = pc(C[f"v2nohind-v1rep/{G}"]["b"])
        rows.append(f"{lab} & {a} & {b} & {chg} & {d(f'v2verify-v1rep/{G}')} & {nh} & {d(f'v2nohind-v1rep/{G}')} \\\\")
    (OUT / "table_v2_handoff.tex").write_text(
        "\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n & v1 rule & \\multicolumn{4}{c}{$\\Phi$-verified hand-off (models 0--2)} & \\multicolumn{3}{c}{no pseudo-labels (model 0)}\\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-9}\n & success & success & changed & $\\Delta$ [95\\% CI] & $p$ & success & $\\Delta$ [95\\% CI] & $p$\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    rows = []
    for tag, lab in (("h0_idem_G50_s1001", "round 0, $G{=}50$"), ("h0_idem_G100_s1001", "round 0, $G{=}100$"),
                     ("h0_idemPhi_G50_s1001", "with $\\Phi$, $G{=}50$"), ("h0_idemPhi_G100_s1001", "with $\\Phi$, $G{=}100$")):
        r = t["idem"].get(tag)
        if not r:
            continue
        rows.append(f"{lab} & {r['n']} & {r['gap_med']:.0f} & {r['gap_mean']:.0f} & {100 * r['gap_le']:.0f} & {r['idem_med']:.2f} & {r['idem_mean']:.0f} & {100 * r['idem_le']:.0f} "
                    f"& {r['noise_med']:.2f} & {r['noise_mean']:.0f} & {100 * r['noise_le']:.0f} \\\\")
    (OUT / "table_v2_idem.tex").write_text(
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}\n\\toprule\n & & \\multicolumn{3}{c}{subgoal $c$: $\\lVert y-c\\rVert^2$} & \\multicolumn{3}{c}{re-commanded landing: $\\lVert y'-y\\rVert^2$} & \\multicolumn{3}{c}{same command again: $\\lVert y''-y\\rVert^2$}\\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\nplanner & segments & median & mean & $\\le\\tau$ (\\%) & median & mean & $\\le\\tau$ (\\%) & median & mean & $\\le\\tau$ (\\%)\\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print("trial tables written")
