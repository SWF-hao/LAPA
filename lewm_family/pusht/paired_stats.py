#!/usr/bin/env python3
"""Paired comparison of two methods on identical held-out episodes
(same eval seed + index => same start, goal and CEM noise stream):
exact McNemar p-value on discordant pairs and a bootstrap CI of the success difference."""
from __future__ import annotations

import argparse
import json
from math import comb

import numpy as np

from ail_common import RUNS


def outcomes(prefix: str, G: int, seeds) -> dict:
    out = {}
    for s in seeds:
        f = RUNS / "eval" / f"{prefix}_G{G}_full_s{s}" / "result.json"
        if not f.is_file():
            continue
        for r in json.loads(f.read_text())["records"]:
            out[(s, r["index"])] = bool(r["success"])
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--G", type=int, nargs="+", default=[25, 50, 100, 150])
    p.add_argument("--seeds", type=int, nargs="+", default=[111, 123, 222])
    a = p.parse_args()
    rng = np.random.default_rng(0)
    for G in a.G:
        A, B = outcomes(a.a, G, a.seeds), outcomes(a.b, G, a.seeds)
        keys = sorted(set(A) & set(B))
        if not keys:
            continue
        x = np.array([A[k] for k in keys], float)
        y = np.array([B[k] for k in keys], float)
        b = int(((x == 0) & (y == 1)).sum())   # b wins
        c = int(((x == 1) & (y == 0)).sum())   # a wins
        boots = [y[i].mean() - x[i].mean() for i in (rng.integers(0, len(keys), len(keys)) for _ in range(5000))]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"G={G:3d} n={len(keys):3d}  {a.a}={x.mean():.3f}  {a.b}={y.mean():.3f}  "
              f"diff={y.mean() - x.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  discordant {a.b}>{a.a}:{b} {a.a}>{a.b}:{c}  "
              f"McNemar p={mcnemar_exact(b, c):.4f}")


if __name__ == "__main__":
    main()
