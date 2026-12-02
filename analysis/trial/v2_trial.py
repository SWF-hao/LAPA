#!/usr/bin/env python3
"""v2 PointMaze trial: paired comparisons on the same tasks (same eval seeds -> same start/goal pairs), per goal offset
and pooled; sign test on discordant tasks, bootstrap 95% CI over tasks. Also the original v1 runs (server A backup) of the
same planner, the hand-off override counts and the re-command (idempotence) test.
Inputs: v2_trial_raw.json (extract_remote.py on server C); v1 runs from the backup. Output: v2_trial.json + printed tables.
Usage: python3 v2_trial.py [seeds=0]"""
import os
import json
import re
import sys
from math import comb
from pathlib import Path

import numpy as np

H = Path(__file__).parent
kw = dict(a.split("=", 1) for a in sys.argv[1:])
SEEDS = [int(x) for x in kw.get("seeds", "0").split(",")]
BK = Path(os.environ.get("LAPA_ROOT", ".") + "/runs/pointmaze/eval")
GS, ES = [25, 50, 100, 150], [111, 123, 222, 333, 444]
raw = json.loads((H / "v2_trial_raw.json").read_text())
E = raw["eval"]


def v1orig(h, G, s):
    f = BK / f"h{h}_nthierPhi_G{G}_full_s{s}" / "result.json"
    return [int(r["success"]) for r in json.loads(f.read_text())["records"]] if f.exists() else None


def outcomes(cond, h, G):
    """success vector over the 250 tasks (5 eval seeds x 50) of goal offset G, or None if incomplete"""
    v = []
    for s in ES:
        x = v1orig(h, G, s) if cond == "v1orig" else (E.get(f"h{h}_nt{cond}_G{G}_full_s{s}") or {}).get("succ")
        if x is None:
            return None
        v += x
    return np.array(v, float)


def sign_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def compare(a, b, rng):
    d = b - a
    up, dn = int(((b == 1) & (a == 0)).sum()), int(((a == 1) & (b == 0)).sum())
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return dict(n=len(d), a=float(a.mean()), b=float(b.mean()), diff=float(d.mean()), up=up, down=dn, p=sign_p(up, dn),
                lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


rng = np.random.default_rng(0)
res = {"compare": {}, "means": {}, "handoff": {}, "idem": {}}
pairs = [("v1rep", "v2verify"), ("v1rep", "v2nohind"), ("v1orig", "v1rep"), ("v1orig", "v2verify")]
print("success (%) per goal offset, mean over tasks; seeds", SEEDS)
for cond in ("v1orig", "v1rep", "v2verify", "v2nohind"):
    row = {}
    for G in GS:
        v = [x for x in (outcomes(cond, h, G) for h in SEEDS) if x is not None]
        if v:
            row[G] = float(np.concatenate(v).mean())
    res["means"][cond] = row
    print(f"  {cond:9s} " + "  ".join(f"G{G}: {100 * row[G]:5.1f}" if G in row else f"G{G}:   -  " for G in GS))
print("\npaired differences (B - A, points), sign test on discordant tasks, bootstrap 95% CI")
for A, B in pairs:
    for G in GS + ["all"]:
        gl = GS if G == "all" else [G]
        va, vb, used = [], [], []
        for h in SEEDS:              # seeds on which both conditions are complete for every offset in gl
            xs, ys = [outcomes(A, h, g) for g in gl], [outcomes(B, h, g) for g in gl]
            if all(x is not None for x in xs + ys):
                va += xs; vb += ys; used.append(h)
        if not va:
            continue
        c = compare(np.concatenate(va), np.concatenate(vb), rng)
        c["seeds"] = used
        res["compare"][f"{B}-{A}/{G}"] = c
        print(f"  {B:9s} - {A:7s} G{str(G):4s} seeds {c['seeds']} n={c['n']:4d}  {100 * c['a']:5.1f} -> {100 * c['b']:5.1f}  {100 * c['diff']:+5.1f} "
              f"[{100 * c['lo']:+5.1f}, {100 * c['hi']:+5.1f}]  +{c['up']}/-{c['down']}  p={c['p']:.3f}")
print("\nhand-off (k*=0) segments in the v2verify runs: the goal command replaced by the optimised subgoal")
for h in SEEDS:
    for G in GS:
        rr = [E.get(f"h{h}_ntv2verify_G{G}_full_s{s}") for s in ES]
        if not all(rr):
            continue
        segs, k0, keep = (sum(r[k] for r in rr) for k in ("segs", "kstar0", "keep_sub"))
        res["handoff"][f"h{h}/G{G}"] = dict(segs=segs, kstar0=k0, keep=keep)
        print(f"  h{h} G{G:3d}: segments {segs:5d}, k*=0 {100 * k0 / segs:5.1f}%, subgoal kept in {100 * keep / max(1, k0):5.1f}% of them "
              f"({100 * keep / segs:4.1f}% of all segments)")
print("\nre-command test (subgoal segments; squared latent distance, tau = 75; maze units in brackets)")
print("  run                     segs |  |y-c|^2 (HWM)   |y'-y|^2 (re-command landing)   |y''-y|^2 (same command again) | <=tau: HWM  recmd  again")
for tag, d in sorted(raw["idem"].items()):
    R = [r for r in d["rows"] if not r["direct"]]
    a = lambda k: np.array([r[k] for r in R])  # noqa: E731
    g, i, n = a("gap"), a("idem"), a("noise")
    xi, xn, xm = a("xy_idem"), a("xy_noise"), a("xy_move")
    res["idem"][tag] = dict(n=len(R), gap_med=float(np.median(g)), gap_mean=float(g.mean()), idem_med=float(np.median(i)),
                            idem_mean=float(i.mean()), noise_med=float(np.median(n)), noise_mean=float(n.mean()),
                            gap_le=float((g <= 75).mean()), idem_le=float((i <= 75).mean()), noise_le=float((n <= 75).mean()),
                            xy_idem_med=float(np.median(xi)), xy_noise_med=float(np.median(xn)), xy_move_med=float(np.median(xm)),
                            idem_vs_noise_med_ratio=float(np.median(i) / max(1e-9, np.median(n))))
    r = res["idem"][tag]
    print(f"  {tag:22s} {len(R):5d} | med {r['gap_med']:6.1f} mean {r['gap_mean']:6.1f} | med {r['idem_med']:5.2f} mean {r['idem_mean']:5.1f} "
          f"[{r['xy_idem_med']:.2f}] | med {r['noise_med']:5.2f} mean {r['noise_mean']:5.1f} [{r['xy_noise_med']:.2f}] | "
          f"{100 * r['gap_le']:4.0f}%  {100 * r['idem_le']:4.0f}%  {100 * r['noise_le']:4.0f}%   (move {r['xy_move_med']:.2f})")
(H / "v2_trial.json").write_text(json.dumps(res, indent=1))
