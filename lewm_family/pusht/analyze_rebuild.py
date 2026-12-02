#!/usr/bin/env python3
"""Analysis of the rebuild (App. K).

Tasks: a held-out task is (G, eval seed, episode index); every method sees the same tasks (sample_eval_starts is
deterministic in G and the eval seed). For each high-level seed h the per-task success is 0/1; per task we average over
the seeds that ran it, and a paired difference A - B is the mean over tasks of that per-task difference.
Uncertainty: 95% bootstrap CI over tasks (10k resamples) and a two-sided sign-flip permutation test over tasks (10k);
per-seed differences are reported too (stability across high-level seeds).

Exp. 1: nthierPhi (Phi fit to real landings) vs nthierPhiModel (Phi fit to the low level's predicted landings, same
segments/commands, same model and budget); also both vs nthier (offline). Landing-prediction error of both on the
held-out practice segments (seed 1005) from the Phi reports.
Exp. 2: policies lapa / ptau / Lonly after the same two-round budget; decisions per seed; paired differences.
"""
import argparse
import json
from pathlib import Path

import numpy as np

RAW = {}
DOMS = ["pusht", "cube", "tworoom", "scene", "pointmaze"]
GS = {"tworoom": [25, 50, 100]}
SEEDS = [111, 123, 222, 333, 444]
POLS = ["lapa", "ptau", "Lonly"]


def load_tag(R, tag):
    f = R / "eval" / tag / "result.json"
    if not f.exists():
        return None
    return np.array([float(r["success"]) for r in json.loads(f.read_text())["records"]])


def method_tasks(R, h, tagfn, gs):
    """{(G, s): success array} for one seed, or None if any run is missing."""
    out = {}
    for G in gs:
        for s in SEEDS:
            x = load_tag(R, tagfn(G, s))
            if x is None:
                return None
            out[(G, s)] = x
    return out


def flat(d, gs):
    return np.concatenate([d[(G, s)] for G in gs for s in SEEDS])


def paired(a, b, rng):
    """a, b: (n_seeds, n_tasks) arrays (NaN where a seed is missing)."""
    d = np.nanmean(a, 0) - np.nanmean(b, 0)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    obs = d.mean()
    flips = np.array([(d * rng.choice([-1, 1], n)).mean() for _ in range(10000)])
    p = (np.sum(np.abs(flips) >= abs(obs) - 1e-12) + 1) / (len(flips) + 1)
    if np.all(d == 0):
        p = 1.0
    per_seed = [float(np.mean(a[i] - b[i])) for i in range(a.shape[0]) if not (np.isnan(a[i]).any() or np.isnan(b[i]).any())]
    RAW.setdefault("last", d)
    RAW["last"] = d
    return dict(diff=100 * float(obs), ci=[100 * float(np.percentile(boots, 2.5)), 100 * float(np.percentile(boots, 97.5))],
                p=float(p), n_tasks=int(n), per_seed=[100 * x for x in per_seed])


def stack(per_seed, gs):
    rows = [flat(x, gs) if x is not None else None for x in per_seed]
    n = next((len(r) for r in rows if r is not None), 0)
    return np.array([r if r is not None else np.full(n, np.nan) for r in rows]) if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="rebuild_results.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for dom in DOMS:
        R = Path(a.root) / "runs" / dom
        if not R.exists():
            continue
        gs = GS.get(dom, [25, 50, 100, 150])
        D = dict(exp1={}, exp2={}, landing={}, decisions={})
        M = {}
        for name, fn in [("offline", lambda h: (lambda G, s: f"h{h}_nthier_G{G}_full_s{s}")),
                         ("phi_real", lambda h: (lambda G, s: f"h{h}_nthierPhi_G{G}_full_s{s}")),
                         ("phi_model", lambda h: (lambda G, s: f"h{h}_nthierPhiModel_G{G}_full_s{s}"))]:
            M[name] = [method_tasks(R, h, fn(h), gs) for h in (0, 1, 2)]
        keys = {}
        for pol in POLS:
            ks = []
            for h in (0, 1, 2):
                f = R / "review" / f"h{h}_{pol}_final.json"
                ks.append(json.loads(f.read_text())["key"] if f.exists() else None)
            keys[pol] = ks
            M[pol] = [method_tasks(R, h, (lambda G, s, h=h, k=k: f"h{h}_ntrv_{k}_G{G}_full_s{s}"), gs) if k else None
                      for h, k in zip((0, 1, 2), ks)]
        D["decisions"] = keys
        S = {k: stack(v, gs) for k, v in M.items()}
        D["success"] = {k: (None if v is None else dict(mean=100 * float(np.nanmean(v)),
                                                         per_seed=[100 * float(np.nanmean(r)) for r in v],
                                                         per_G={G: 100 * float(np.nanmean(np.stack([flat(x, [G]) for x in M[k] if x is not None])))
                                                                for G in gs} if any(x is not None for x in M[k]) else None))
                        for k, v in S.items()}
        for A, B in [("phi_real", "phi_model"), ("phi_real", "offline"), ("phi_model", "offline")]:
            if S[A] is not None and S[B] is not None:
                D["exp1"][f"{A}-{B}"] = paired(S[A], S[B], rng)
        for A, B in [("lapa", "ptau"), ("lapa", "Lonly"), ("ptau", "Lonly"),
                     ("lapa", "offline")]:
            if S[A] is not None and S[B] is not None:
                D["exp2"][f"{A}-{B}"] = paired(S[A], S[B], rng)
                RAW.setdefault(f"{A}-{B}", {})[dom] = RAW["last"]
        for h in (0, 1, 2):
            for nm in ("phi_r0", "phiModel_r0"):
                f = R / "phi" / f"h{h}_{nm}" / "report.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    D["landing"][f"h{h}_{nm}"] = {k: r.get(k) for k in ("xeval_n", "xeval_err_phi", "xeval_err_hwm",
                                                                        "xeval_err_phi_median", "xeval_err_hwm_median")}
        res[dom] = D
    # pooled over domains (exp. 2): per-task differences of all domains together, each domain's tasks once
    # domains weighted equally: mean of per-domain mean differences; bootstrap resamples tasks within each domain,
    # sign-flip test flips tasks within each domain
    pooled = {}
    for k, per in RAW.items():
        if k == "last" or len(per) < 2:
            continue
        ds = list(per.values())
        obs = np.mean([d.mean() for d in ds])
        boots = [np.mean([d[rng.integers(0, len(d), len(d))].mean() for d in ds]) for _ in range(5000)]
        flips = [np.mean([(d * rng.choice([-1, 1], len(d))).mean() for d in ds]) for _ in range(5000)]
        p = (np.sum(np.abs(flips) >= abs(obs) - 1e-12) + 1) / (len(flips) + 1)
        pooled[k] = dict(domains=list(per), diff=100 * float(obs), ci=[100 * float(np.percentile(boots, 2.5)),
                         100 * float(np.percentile(boots, 97.5))], p=float(p))
    res["_pooled"] = pooled
    for k, v in pooled.items():
        print(f"POOLED {k:14s} {v['diff']:+6.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] p={v['p']:.3g} over {v['domains']}")
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    for dom, D in res.items():
        if dom.startswith("_"):
            continue
        print(f"== {dom}: decisions {D['decisions']}")
        for k, v in D["success"].items():
            if v:
                print(f"   {k:10s} {v['mean']:5.1f}  per seed {[round(x, 1) for x in v['per_seed']]}")
        for k, v in {**D["exp1"], **D["exp2"]}.items():
            print(f"   {k:18s} {v['diff']:+6.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}] p={v['p']:.3g}  seeds {[round(x, 1) for x in v['per_seed']]}")
        for k, v in D["landing"].items():
            print(f"   landing {k:16s} {v}")


if __name__ == "__main__":
    main()
