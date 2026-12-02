#!/usr/bin/env python3
"""Aggregate the multi-seed study: success per method x G (3 high-level seeds x 5 eval seeds x 50 episodes),
pooled paired tests (exact McNemar on discordant episode pairs, bootstrap 95% CI of the difference), and the
per-seed differences, plus Alg. 1 routing decisions and landing errors.

Episodes are paired by (high-level seed, G, eval seed, episode index): every method sees the same start/goal and
CEM random stream for a given eval seed. Missing runs are reported, never imputed.
Usage: python3 analyze_multiseed.py --out summary.json
"""
import os
import argparse
import json
import math
import random
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", "."))
GS = [25, 50, 100, 150]
SEEDS = [111, 123, 222, 333, 444]
HS = [0, 1, 2]


def tags(dom: str, h: int) -> dict:
    nt = "nt" if dom == "cube" else ""
    if h == 0:
        t = (dict(flat="flat", hier="hier", phi_exp="hierPhiExp100k", phi="hierPhi", l1="hierL1ft", l1_exp="hierL1ftExp",
                  both="hierL1ftPhi0") if dom == "pusht" else
             dict(flat="ntflat", flat_l1="ntflatL1ft", flat_l1_exp="ntflatL1ftExp", hier="nthier", phi_exp="nthierPhiExp100k",
                  phi="nthierPhi", l1="nthierL1ft", both="nthierL1ftPhi0"))
    else:
        p = f"h{h}_{nt}"
        t = dict(flat=f"{nt}flat", hier=f"{p}hier", phi_exp=f"{p}hierPhiExp", phi=f"{p}hierPhi", l1=f"{p}hierL1ft",
                 both=f"{p}hierL1ftPhi")
        if dom == "pusht":
            t["l1_exp"] = f"{p}hierL1ftExp"
        else:
            t["flat_l1"] = f"{p}flatL1ft"
            t["flat_l1_exp"] = "ntflatL1ftExp"
    t["ours1"] = f"h{h}_{nt}ours1"
    t["ctrl2x"] = f"h{h}_{nt}ctrl2x"  # round-0 levels refit on 2x round-0 data (no re-collection; plan_ctrl.py)
    return t


def outcomes(dom, tag, G, s):
    f = W / "runs" / dom / "eval" / f"{tag}_G{G}_full_s{s}" / "result.json"
    if not f.is_file():
        return None
    return [int(bool(r["success"])) for r in json.loads(f.read_text())["records"]]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(pairs):
    """pairs: list of (a, b) success indicators -> diff (b - a), CI, p."""
    n = len(pairs)
    if n == 0:
        return None
    d = [y - x for x, y in pairs]
    rng = random.Random(0)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    b = sum(1 for x, y in pairs if y > x)
    c = sum(1 for x, y in pairs if x > y)
    return dict(n=n, a=sum(x for x, _ in pairs) / n, b=sum(y for _, y in pairs) / n, diff=sum(d) / n,
                ci=[boots[50], boots[1949]], p=mcnemar(b, c), b_wins=b, a_wins=c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(W / "runs" / "analysis_multiseed.json"))
    a = ap.parse_args()
    out = {}
    for dom in ("pusht", "cube"):
        D = out[dom] = {"success": {}, "compare": {}, "routing": {}}
        methods = sorted({m for h in HS for m in tags(dom, h)})
        for m in methods:
            for G in GS:
                per_h = {}
                for h in HS:
                    tg = tags(dom, h).get(m)
                    if tg is None:
                        continue
                    xs = [outcomes(dom, tg, G, s) for s in SEEDS]
                    got = [x for x in xs if x is not None]
                    if got:
                        flat = [v for x in got for v in x]
                        per_h[h] = dict(rate=sum(flat) / len(flat), n=len(flat), seeds=len(got))
                if per_h:
                    rates = [v["rate"] for v in per_h.values()]
                    mu = sum(rates) / len(rates)
                    sd = math.sqrt(sum((r - mu) ** 2 for r in rates) / (len(rates) - 1)) if len(rates) > 1 else 0.0
                    D["success"][f"{m}@G{G}"] = dict(mean_over_h=mu, std_over_h=sd, per_h=per_h)
        pairs_to_test = [("flat", "hier"), ("hier", "phi"), ("hier", "phi_exp"), ("phi_exp", "phi"), ("hier", "l1"),
                         ("hier", "both"), ("l1", "both"), ("phi", "both"), ("hier", "ours1"), ("both", "ours1"),
                         ("l1", "ours1"), ("ctrl2x", "ours1"), ("both", "ctrl2x"), ("l1", "ctrl2x"),
                         ("hier", "ctrl2x")]
        if dom == "pusht":
            pairs_to_test += [("hier", "l1_exp"), ("l1_exp", "l1")]
        else:
            pairs_to_test += [("flat", "flat_l1"), ("flat_l1_exp", "flat_l1"), ("flat", "flat_l1_exp")]
        for ma, mb in pairs_to_test:
            for G in GS:
                pooled, per_h = [], {}
                for h in HS:
                    t = tags(dom, h)
                    if ma not in t or mb not in t:
                        continue
                    ph = []
                    for s in SEEDS:
                        xa, xb = outcomes(dom, t[ma], G, s), outcomes(dom, t[mb], G, s)
                        if xa is None or xb is None or len(xa) != len(xb):
                            continue
                        ph += list(zip(xa, xb))
                    if ph:
                        per_h[h] = compare(ph)
                        pooled += ph
                if pooled:
                    D["compare"][f"{mb}_vs_{ma}@G{G}"] = dict(pooled=compare(pooled), per_h=per_h)
        for h in HS:
            for r in ("r0", "r1"):
                f = W / "runs" / dom / "route" / f"h{h}_{r}.json"
                if f.is_file():
                    d = json.loads(f.read_text())
                    D["routing"][f"h{h}_{r}"] = {k: d[k] for k in ("competence_of_failures", "dynamics_of_failures",
                                                                   "fire_high", "fire_low", "segments")}
            f = W / "runs" / dom / "route" / f"h{h}_final.json"
            if f.is_file():
                d = json.loads(f.read_text())
                D["routing"][f"h{h}_final"] = dict(phi=d.get("phi"), l1=d.get("l1"))
    Path(a.out).write_text(json.dumps(out, indent=1))
    for dom in out:
        print(f"===== {dom}: success (mean over high-level seeds; per seed in brackets; n episodes per seed)")
        for k, v in out[dom]["success"].items():
            ph = " ".join(f"h{h}:{x['rate']:.3f}/{x['n']}" for h, x in v["per_h"].items())
            print(f"  {k:22s} {v['mean_over_h']:.3f} +- {v['std_over_h']:.3f}   [{ph}]")
        print(f"===== {dom}: pooled paired comparisons (diff in points, 95% CI, exact McNemar p)")
        for k, v in out[dom]["compare"].items():
            p = v["pooled"]
            ph = " ".join(f"h{h}:{100 * x['diff']:+.1f}" for h, x in v["per_h"].items())
            print(f"  {k:26s} n={p['n']:4d} {100 * p['diff']:+6.1f} [{100 * p['ci'][0]:+.1f},{100 * p['ci'][1]:+.1f}] "
                  f"p={p['p']:.2g}   per-seed {ph}")
        print(f"===== {dom}: routing", json.dumps(out[dom]["routing"]))


if __name__ == "__main__":
    main()
