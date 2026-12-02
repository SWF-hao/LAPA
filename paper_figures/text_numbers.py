#!/usr/bin/env python3
"""Every number quoted in the text of Sec. V, computed from data/analysis_multiseed.json (stats.py) and
data/analysis_post.json (collect_post.py on the server). Writes data/text_numbers.txt; the text must match it.
Usage: python3 -s text_numbers.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MS = json.loads((HERE / "data" / "analysis_multiseed.json").read_text())
_pi = HERE / "data" / "analysis_post_icml.json"
P = json.loads((_pi if _pi.exists() else HERE / "data" / "analysis_post.json").read_text())
P["libero_rp"] = {k[:-3]: v for k, v in P.get("libero", {}).items() if k.endswith("_rp")}
HS = (0, 1, 2)
out = []


def say(*a):
    out.append(" ".join(str(x) for x in a))


DOM = None


def pre(h):
    if DOM in ("scene", "libero", "pointmaze"):
        return f"h{h}_"
    if DOM == "libero_rp":
        return f"h{h}_rp"
    return "" if h == 0 else f"h{h}_"


def succ(dom, m, G):
    v = MS.get(dom, {}).get("success", {}).get(f"{m}@G{G}")
    return None if v is None else f"{100 * v['mean_over_h']:.1f} (sd {100 * v['std_over_h']:.1f}, seeds {len(v['per_h'])})"


def cmp(dom, a, b, G):
    c = MS.get(dom, {}).get("compare", {}).get(f"{b}_vs_{a}@G{G}")
    if c is None:
        return None
    q = c["pooled"]
    ph = " ".join(f"h{h}:{100 * x['diff']:+.1f}" for h, x in c["per_h"].items())
    return (f"{100 * q['diff']:+.1f} [{100 * q['ci'][0]:+.1f}, {100 * q['ci'][1]:+.1f}] p={q['p']:.2g} "
            f"holm={q.get('p_holm', float('nan')):.2g} tasks={q['n']} | per-seed {ph}")


for dom in [d for d in ("pusht", "cube", "tworoom", "scene", "pointmaze", "libero") if d in P or d in MS]:
    DOM = dom
    D = P.get(dom, {})
    say(f"===================== {dom}")
    # ---- H1
    rows = {}
    for h in HS:
        hl, xe, me = D.get(f"hl_expert_h{h}"), D.get(f"xeval_phi_h{h}"), D.get(f"model_err_h{h}")
        if hl is None or xe is None:
            continue
        r = xe["rows"]
        rows[h] = dict(demo=hl["heldout_split"]["hl_mean"], demo_med=hl["heldout_split"]["hl_median"],
                       agent=r["hwm_subgoal"]["mean"], agent_med=r["hwm_subgoal"]["median"], stay=r["stay"]["mean"],
                       phi=r[f"{pre(h)}phi_r0"]["mean"], phix=r[f"{pre(h)}phiExp_n100k"]["mean"])
        if me is not None:
            rows[h].update(ll_demo=me["base"]["expert_heldout_mean"], ll_agent=me["base"]["agent_heldout_mean"],
                           ll_adapt=me[f"{pre(h)}l1ft_r0"]["agent_heldout_mean"],
                           ll_adapt_demo=me["l1ft_expert_only"]["agent_heldout_mean"])
    if rows:
        say("H1 seeds", sorted(rows))
        for k in ("demo", "agent", "stay", "phix", "phi", "ll_demo", "ll_agent", "ll_adapt_demo", "ll_adapt"):
            v = [x[k] for x in rows.values() if k in x]
            if v:
                say(f"  {k:14s} mean {np.mean(v):7.1f}  per-seed {[round(x, 1) for x in v]}")
        rat = [x["agent"] / x["demo"] for x in rows.values()]
        ratm = [x["agent_med"] / x["demo_med"] for x in rows.values()]
        say(f"  ratio agent/demo (means) {np.mean([x['agent'] for x in rows.values()]) / np.mean([x['demo'] for x in rows.values()]):.1f}x "
            f"per-seed {[round(x, 1) for x in rat]}; medians {np.mean(ratm):.0f}x per-seed {[round(x) for x in ratm]}")
        llr = [x["ll_agent"] / x["ll_demo"] for x in rows.values() if "ll_agent" in x]
        if llr:
            say(f"  low-level ratio agent/demo {np.mean(llr):.1f}x per-seed {[round(x, 1) for x in llr]}")
    # ---- success and comparisons
    Gs = sorted({int(k.split("@G")[1]) for k in MS.get(dom, {}).get("success", {})})
    for m in ("flat", "hier", "phi_exp", "phi_n150", "phi_n300", "phi", "phi_single", "phi_nohind", "phi_direct", "kappa",
              "relabel", "l1_exp", "l1", "flat_l1_exp", "flat_l1", "both", "round1", "ctrl2x", "round2", "round3", "round4",
              "l1_round2", "l1_round3", "l1_round4", "phi_round3", "phi_round4", "low_flat", "low_hier", "low_phi_low",
              "low_phi_full", "phi_low_full"):
        line = [f"{G}:{succ(dom, m, G)}" for G in Gs if succ(dom, m, G)]
        if line:
            say(f"  success {m:12s}", " | ".join(line))
    pairs = sorted({tuple(k.split("@")[0].split("_vs_")[::-1]) for k in MS.get(dom, {}).get("compare", {})})
    for a, b in pairs:
        for G in Gs:
            c = cmp(dom, a, b, G)
            if c:
                say(f"  {b:>8s} vs {a:<8s} G{G:<3d} {c}")
    for k, v in sorted(MS.get(dom, {}).get("compare_allG", {}).items()):
        say(f"  pooled-over-G {k:22s} tasks={v['n']:4d} {100 * v['diff']:+5.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] p={v['p']:.2g}")
    # ---- routing
    shares = []
    for h in HS:
        for key in (f"route_r0_h{h}", f"route_r1_h{h}", f"route_tau50_h{h}", f"route_tau100_h{h}"):
            d = D.get(key)
            if d:
                shares.append(d["competence_of_failures"])
                say(f"  route {key:16s} competence {100 * d['competence_of_failures']:.1f}% high={d['fire_high']} low={d['fire_low']}")
    if shares:
        say(f"  competence share of failures: min {100 * min(shares):.1f}% max {100 * max(shares):.1f}%")
    # ---- segment medians (averaged over seeds)
    seg = D.get("seg_stats", {})
    for m in ("hier", "phi_exp", "phi", "l1", "both", "ours1"):
        for G in (50, 100, 150):
            v = [seg.get(f"{m}@G{G}@h{h}") for h in HS]
            v = [x for x in v if x]
            if v:
                f = lambda k: np.mean([x[k] for x in v if x.get(k) is not None])
                say(f"  seg {m:8s} G{G:<3d} seeds {len(v)} planned_miss {f('planned_miss'):6.1f} model_err {f('model_err'):6.1f} "
                    f"miss {f('miss'):6.1f} sub_step {f('sub_step'):6.1f} progress {f('progress'):5.1f}")
    # ---- attribution shares at the longest attribution G
    for m in ("hier", "phi_exp", "phi", "l1", "both", "ours1"):
        for G in (50, 100, 150):
            tot = dict(reached=0, competence=0, dynamics=0)
            for h in HS:
                d = D.get(f"attr_{m}_G{G}_h{h}")
                if d:
                    for k in tot:
                        tot[k] += d[k]
            n = sum(tot.values())
            if n:
                say(f"  attr {m:8s} G{G:<3d} reached {100 * tot['reached'] / n:5.1f}% competence {100 * tot['competence'] / n:5.1f}% "
                    f"dynamics {100 * tot['dynamics'] / n:5.1f}% (of failures: competence "
                    f"{100 * tot['competence'] / max(1, tot['competence'] + tot['dynamics']):.1f}%)")
    # ---- DAgger matrix (medians averaged over seeds)
    for j in ("pi0", "pi1", "pi2"):
        vals = {}
        for h in HS:
            d = D.get(f"dagger_{j}_h{h}")
            if not d:
                continue
            for i, wm in enumerate(["base", f"{pre(h)}l1ft_r0", f"h{h}_l1ft_r01"]):
                if wm in d:
                    vals.setdefault(f"M{i}", []).append((d[wm]["agent_heldout_median"], d[wm]["expert_heldout_median"]))
        if vals:
            say(f"  dagger {j}: " + "  ".join(f"{k}: agent {np.mean([a for a, _ in v]):.1f} expert {np.mean([e for _, e in v]):.1f} (n={len(v)})"
                                             for k, v in sorted(vals.items())))
    if dom == "cube" and D.get("ens_pilot"):
        say("  ensemble pilot", json.dumps(D["ens_pilot"]))
    # ---- does Phi predict the landing better than the low level's own model? (same segments as Table I)
    lm = [D.get(f"landing_model_h{h}") for h in HS]
    lm = [x for x in lm if x]
    if lm:
        say(f"  landing prediction error (mean over {len(lm)} seeds): " + "  ".join(
            f"{k} {np.mean([x[k]['mean'] for x in lm]):.1f}" for k in ("subgoal", "low_level_model", "phi")))

# ---- official HWM code on Diverse Maze (src/maze): landing gap and failure attribution, positions in maze cells
M = P.get("maze", {})
if M:
    say("===================== maze (official HWM)")
    pc = M.get("probe_curve", {}).get("finetune_pred_val_l2_0_l2_locations_loss")
    if pc:   # per-coordinate MSE of the high level's location prediction on held-out demonstrator data, t macro-steps
        mse1 = dict(pc)[1.0]
        say(f"  high level on demonstrator data, 1 macro-step: RMS {np.sqrt(2 * mse1):.3f} cells (squared {2 * mse1:.3f})")
    for lvl in ("medium", "hard"):
        L = M.get("landing_official", {}).get(lvl)
        if L:
            say(f"  {lvl}: success {L['success_rate']:.3f}; agent lands {L['landing_err_one_macro_step']['rmse']:.3f} cells RMS "
                f"(squared {L['landing_err_one_macro_step']['rmse'] ** 2:.3f}) from its subgoal; prober error "
                f"{L['probe_err_current_state']['mean']:.3f} cells (mean)")
        A = M.get(f"attr_{lvl}")
        if A:
            (_, a), = A.items()
            say(f"  {lvl} attribution: segments {a['segments']}; medians miss {a['miss']['median']:.3f}, planned miss "
                f"{a['planned_miss']['median']:.3f}, model error {a['model_err']['median']:.3f} cells^2; level-1 prober "
                f"error at plan start {np.sqrt(a['l1_probe_err_at_plan_start']['mean']):.3f} cells RMS; competence share "
                f"median {a['competence_share']['median']:.2f}")
            for t in ("tau0.5", "tau0.75", "tau1.0"):
                x = a[t]
                n = x["reached"] + x["competence"] + x["dynamics"]
                say(f"    {t}: reached {100 * x['reached'] / n:.1f}%  competence share of failures "
                    f"{100 * x['competence_of_failures']:.1f}%")

(HERE / "data" / "text_numbers.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
