#!/usr/bin/env python3
"""Success rates and paired tests for the ICML 2027 version, from per-episode outcomes.

Input: data/outcomes.json, written on the server by src/pusht/export_outcomes.py ({dom: {run: [[row, success], ...]}}),
and data/routes.json (src/pusht/export_routes.py) for the routed round-1 planner of the held-out domains.
Unit of analysis = task (goal offset G, eval seed, start row): 5 eval seeds x 50 = 250 tasks per cell, identical for
all methods. A method's outcome on a task is its success averaged over the high-level seeds it was run with (flat CEM
has no high level). For a comparison, the per-task difference is averaged over the high-level seeds both methods
have; we report its mean, a bootstrap 95% CI over tasks, and a two-sided sign-flip permutation test over tasks.
Writes data/analysis_multiseed.json (read by make_tables.py, make_figures.py, text_numbers.py).
Alg. 1 under the routing rule of the paper (rho_H = 5%, rho_L = 50%; fixed on Push-T, Cube, TwoRoom):
  Push-T  both levels in every round   round1 = hierL1ftPhi, round2..4 = ours1..ours3, ctrl2x
  Cube    low level in rounds 1-2; rounds 3-4 per routing  round1 = hierL1ft, round2 = ours1, round3/4 = ours2b/ours3b
  TwoRoom both levels                  round1 = hierL1ftPhi, round2 = ours1b, round3 = ours2b, ctrl2x = ctrl2xb
  Scene / PointMaze (held out)         round1 = whatever round-0 routing selected, round2 = ours1, ctrl2x
  (LIBERO-Goal is not analysed: every planner is at the floor there; see the appendix)
Usage: python3 -s stats.py
"""
import json
import math
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SEEDS = [111, 123, 222, 333, 444]
HS = [0, 1, 2]
N_PERM = 200_000
N_BOOT = 20_000
DOMS = ["pusht", "cube", "tworoom", "scene", "pointmaze"]
GS_DOM = {"pusht": [25, 50, 100, 150], "cube": [25, 50, 100, 150], "tworoom": [25, 50, 100],
          "scene": [25, 50, 100, 150], "pointmaze": [25, 50, 100, 150], "libero": [25, 50, 100],
          "libero_rp": [25, 50, 100]}
ROUTES = json.loads((DATA / "routes.json").read_text()) if (DATA / "routes.json").exists() else {}


def routed_round1(dom, h, prefix):
    """Tag of the planner Alg. 1 selects after round 0 (held-out domains), from the exported route decision."""
    r = ROUTES.get(dom.replace("_rp", ""), {}).get(f"{prefix}r0")
    if r is None:
        return None
    if r["fire_high"] and r["fire_low"]:
        return "hierL1ftPhi"
    return "hierL1ft" if r["fire_low"] else ("hierPhi" if r["fire_high"] else "hier")


def tags(dom: str, h: int) -> dict:
    """Method key -> (run-name prefix, controller) for high-level seed h; controller 'full' or 'low' (weak CEM)."""
    t = {}
    if dom in ("scene", "pointmaze", "libero", "libero_rp"):
        sk = "rp" if dom == "libero_rp" else ""
        P = f"h{h}_{sk}"
        flat = f"{sk}ntflat"
        t = dict(flat=flat, hier=f"{P}nthier", phi=f"{P}nthierPhi", l1=f"{P}nthierL1ft", both=f"{P}nthierL1ftPhi",
                 flat_l1=f"{P}ntflatL1ft", round2=f"{P}ntours1")
        if not sk:
            t.update(phi_exp=f"{P}nthierPhiExp", l1_exp=f"{P}nthierL1ftExp", kappa=f"{P}nthierK1",
                     relabel=f"{P}nthierRelabel", ctrl2x=f"{P}ntctrl2x")
        r1 = routed_round1(dom, h, P)
        if r1:
            t["round1"] = f"{P}nt{r1}"
        return {k: (v, "full") for k, v in t.items()}
    if dom == "tworoom":
        p = f"h{h}_nt"
        t = dict(flat="ntflat", hier=f"{p}hier", phi_exp=f"{p}hierPhiExp", phi=f"{p}hierPhi", l1=f"{p}hierL1ft",
                 both=f"{p}hierL1ftPhi", l1_exp=f"{p}hierL1ftExp", round1=f"{p}hierL1ftPhi", round2=f"{p}ours1b",
                 round3=f"{p}ours2b", ctrl2x=f"{p}ctrl2xb", kappa=f"{p}hierK1", relabel=f"{p}hierRelabel",
                 l1_round2=f"{p}ours1", l1_ctrl2x=f"{p}ctrl2x")
        return {k: (v, "full") for k, v in t.items()}
    nt = "nt" if dom == "cube" else ""
    if h == 0:
        t = (dict(flat="flat", hier="hier", phi_exp="hierPhiExp100k", phi="hierPhi", l1="hierL1ft", l1_exp="hierL1ftExp",
                  both="hierL1ftPhi0", kappa="hierK1") if dom == "pusht" else
             dict(flat="ntflat", flat_l1="ntflatL1ft", flat_l1_exp="ntflatL1ftExp", hier="nthier", phi_exp="nthierPhiExp100k",
                  phi="nthierPhi", l1="nthierL1ft", both="nthierL1ftPhi0"))
    else:
        p = f"h{h}_{nt}"
        t = dict(flat=f"{nt}flat", hier=f"{p}hier", phi_exp=f"{p}hierPhiExp", phi=f"{p}hierPhi", l1=f"{p}hierL1ft",
                 both=f"{p}hierL1ftPhi")
        if dom == "pusht":
            t["l1_exp"] = f"{p}hierL1ftExp"
            t["kappa"] = f"{p}hierK1"
        else:
            t["flat_l1"] = f"{p}flatL1ft"
            t["flat_l1_exp"] = "ntflatL1ftExp"
    t["ctrl2x"] = f"h{h}_{nt}ctrl2x"
    if dom == "pusht":
        t.update(round1=t["both"], round2=f"h{h}_ours1", round3=f"h{h}_ours2", round4=f"h{h}_ours3",
                 relabel=f"h{h}_hierRelabel", phi_n150=f"h{h}_hierPhiN150", phi_n300=f"h{h}_hierPhiN300",
                 phi_single=f"h{h}_hierPhiAblSingle", phi_nohind=f"h{h}_hierPhiAblNoHind",
                 phi_direct=f"h{h}_hierPhiAblDirect", phi_low_full=f"h{h}_hierPhiLow")
        out = {k: (v, "full") for k, v in t.items()}
        out.update(low_flat=("lowflat", "low"), low_hier=(f"h{h}_lowhier", "low"),
                   low_phi_low=(f"h{h}_lowhierPhiLow", "low"), low_phi_full=(f"h{h}_lowhierPhiFull", "low"))
        return out
    t.update(kappa=f"h{h}_nthierK1", relabel=f"h{h}_nthierRelabel")                 # Cube baselines (plan_icml_b4)
    t.update(round1=t["l1"], round2=f"h{h}_ntours1", round3=f"h{h}_ntours2b", round4=f"h{h}_ntours3b",
             l1_round3=f"h{h}_ntours2", l1_round4=f"h{h}_ntours3", phi_round3=f"h{h}_ntours2Phi",
             phi_round4=f"h{h}_ntours3Phi")
    return {k: (v, "full") for k, v in t.items()}


PAIRS = [("flat", "hier"), ("hier", "phi"), ("hier", "phi_exp"), ("phi_exp", "phi"), ("hier", "l1"), ("hier", "both"),
         ("relabel", "round1"), ("kappa", "round1"),
         ("l1", "both"), ("phi", "both"), ("hier", "kappa"), ("hier", "relabel"), ("relabel", "phi"), ("kappa", "phi"),
         ("hier", "round1"), ("hier", "round2"), ("round1", "round2"), ("ctrl2x", "round2"), ("round1", "ctrl2x"),
         ("round2", "round3"), ("round3", "round4"), ("round2", "round4"), ("hier", "round3"), ("hier", "round4"),
         ("hier", "l1_exp"), ("l1_exp", "l1"), ("flat", "flat_l1")]
EXTRA = {"pusht": [("hier", "phi_n150"), ("hier", "phi_n300"), ("phi_n150", "phi"), ("phi_n300", "phi"),
                   ("phi", "phi_single"), ("phi", "phi_nohind"), ("phi", "phi_direct"), ("hier", "phi_single"),
                   ("hier", "phi_nohind"), ("hier", "phi_direct"),
                   ("low_hier", "low_phi_low"), ("low_hier", "low_phi_full"), ("low_phi_full", "low_phi_low"),
                   ("hier", "phi_low_full"), ("phi_low_full", "phi"), ("low_flat", "low_hier"), ("low_hier", "hier")],
         "cube": [("flat_l1_exp", "flat_l1"), ("flat", "flat_l1_exp"), ("l1_round3", "phi_round3"),
                  ("l1_round4", "phi_round4"), ("l1_round3", "round3"), ("l1_round4", "round4")],
         "tworoom": [("l1", "both"), ("l1_round2", "round2"), ("l1_ctrl2x", "l1_round2")],
         "scene": [], "pointmaze": [], "libero": [], "libero_rp": []}


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def key_rng(dom: str, key: str):
    """Random stream seeded by the comparison's name, so adding or removing other comparisons leaves its CI and p fixed."""
    return np.random.default_rng(zlib.crc32(f"{dom}/{key}".encode()))


def perm_p(d: np.ndarray, rng) -> float:
    """Two-sided sign-flip permutation p-value for mean(d) = 0."""
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    obs = abs(d.sum()) - 1e-9
    hits = 0
    for start in range(0, N_PERM, 20_000):
        k = min(20_000, N_PERM - start)
        signs = rng.integers(0, 2, size=(k, len(d)), dtype=np.int8) * 2 - 1
        hits += int((np.abs(signs @ d) >= obs).sum())
    return (hits + 1) / (N_PERM + 1)


def main() -> None:
    O = json.loads((DATA / "outcomes.json").read_text())
    out = {}
    for dom in DOMS:
        src = "libero" if dom == "libero_rp" else dom
        if src not in O:
            continue
        runs = O[src]
        GS = GS_DOM[dom]
        D = out[dom] = {"success": {}, "compare": {}}

        def get(method, h, G, s):
            tc = tags(dom, h).get(method)
            if tc is None:
                return None
            r = runs.get(f"{tc[0]}_G{G}_{tc[1]}_s{s}")
            return None if r is None else {row: y for row, y in r}

        def seed_dependent(method):
            return len({tags(dom, h).get(method) for h in HS}) > 1

        methods = sorted({m for h in HS for m in tags(dom, h)})
        for m in methods:
            hs = HS if seed_dependent(m) else [0]
            for G in GS:
                per_h = {}
                for h in hs:
                    got = [x for x in (get(m, h, G, s) for s in SEEDS) if x is not None]
                    if got:
                        ys = [y for x in got for y in x.values()]
                        per_h[h] = dict(rate=sum(ys) / len(ys), n=len(ys), seeds=len(got))
                if per_h:
                    rates = [v["rate"] for v in per_h.values()]
                    D["success"][f"{m}@G{G}"] = dict(mean_over_h=sum(rates) / len(rates),
                                                     std_over_h=float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
                                                     per_h=per_h)
        for ma, mb in PAIRS + EXTRA[dom]:
            pooled_G = []
            for G in GS:
                task_d, task_a, task_b, per_h = [], [], [], {}
                hs_pair = HS if (seed_dependent(ma) or seed_dependent(mb)) else [0]
                for s in SEEDS:
                    by_task = {}
                    for h in hs_pair:
                        xa, xb = get(ma, h, G, s), get(mb, h, G, s)
                        if xa is None or xb is None:
                            continue
                        if set(xa) != set(xb):
                            raise SystemExit(f"task mismatch {dom} {ma}/{mb} h{h} G{G} s{s}")
                        for row in xa:
                            by_task.setdefault(row, []).append((xa[row], xb[row]))
                            ph = per_h.setdefault(h, [0, 0, 0, 0])
                            ph[0] += 1
                            ph[1] += xa[row]
                            ph[2] += xb[row]
                            ph.append((xa[row], xb[row]))
                    for row, pairs in by_task.items():
                        task_a.append(np.mean([p[0] for p in pairs]))
                        task_b.append(np.mean([p[1] for p in pairs]))
                        task_d.append(task_b[-1] - task_a[-1])
                if not task_d:
                    continue
                pooled_G += task_d
                d = np.array(task_d)
                rng = key_rng(dom, f"{mb}_vs_{ma}@G{G}")
                boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
                ph_out = {}
                for h, v in per_h.items():
                    pairs = v[4:]
                    bw = sum(1 for x, y in pairs if y > x)
                    aw = sum(1 for x, y in pairs if x > y)
                    ph_out[h] = dict(n=v[0], diff=(v[2] - v[1]) / v[0], p_mcnemar=mcnemar(bw, aw))
                D["compare"][f"{mb}_vs_{ma}@G{G}"] = dict(
                    pooled=dict(n=len(d), a=float(np.mean(task_a)), b=float(np.mean(task_b)), diff=float(d.mean()),
                                ci=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))], p=perm_p(d, rng)),
                    per_h=ph_out)
            if pooled_G:
                d = np.array(pooled_G)
                rng = key_rng(dom, f"{mb}_vs_{ma}")
                boots = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
                D.setdefault("compare_allG", {})[f"{mb}_vs_{ma}"] = dict(
                    n=len(d), diff=float(d.mean()), ci=[float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                    p=perm_p(d, rng))
        keys = sorted(D["compare"], key=lambda k: D["compare"][k]["pooled"]["p"])
        m, running = len(keys), 0.0
        for i, k in enumerate(keys):
            running = max(running, min(1.0, (m - i) * D["compare"][k]["pooled"]["p"]))
            D["compare"][k]["pooled"]["p_holm"] = running
        D["n_tests"] = m
    (DATA / "analysis_multiseed.json").write_text(json.dumps(out, indent=1))
    for dom in out:
        print(f"===== {dom}: success (mean over high-level seeds) [per seed rate/n]")
        for k, v in out[dom]["success"].items():
            ph = " ".join(f"h{h}:{x['rate']:.3f}/{x['n']}" for h, x in v["per_h"].items())
            print(f"  {k:22s} {100 * v['mean_over_h']:5.1f} +- {100 * v['std_over_h']:4.1f}   [{ph}]")
        print(f"===== {dom}: paired comparisons over tasks (diff in points, 95% CI, permutation p; per-seed diff)")
        for k, v in out[dom]["compare"].items():
            p = v["pooled"]
            ph = " ".join(f"h{h}:{100 * x['diff']:+.1f}" for h, x in v["per_h"].items())
            print(f"  {k:30s} tasks={p['n']:3d} {100 * p['diff']:+6.1f} [{100 * p['ci'][0]:+.1f},{100 * p['ci'][1]:+.1f}] "
                  f"p={p['p']:.2g} holm={p.get('p_holm', float('nan')):.2g}   {ph}")
        for k, v in out[dom].get("compare_allG", {}).items():
            print(f"  ALL-G {k:24s} tasks={v['n']:4d} {100 * v['diff']:+6.1f} [{100 * v['ci'][0]:+.1f},{100 * v['ci'][1]:+.1f}] p={v['p']:.2g}")


if __name__ == "__main__":
    main()
