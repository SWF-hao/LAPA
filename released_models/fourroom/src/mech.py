#!/usr/bin/env python3
"""Mechanism table of the agent-in-the-loop study on the official H-JEPA (level-2 latent, 10-step segments).

For each model seed and condition, over the segments recorded in the evaluation runs of one task set:
  reach     share of segments that land within tau of the commanded subgoal (tau of the seed, models/h*/tau.json)
  comp/dyn  competence / dynamics share of the failed segments (the rule of route.py)
  miss, plan, model   medians of m = ||landing - subgoal||^2, p = ||level-1 plan's prediction - subgoal||^2,
                      e = ||level-1 plan's prediction - landing||^2
  cmd, got  median commanded step ||subgoal - start||^2 and achieved step ||landing - start||^2
  landing error of three high-level assumptions, mean (median) of ||assumed landing - landing||^2:
     raw     the subgoal itself (the official planner assumes the low level reaches it)
     Phi_a   Phi trained on the agent's own round-0 practice (other tasks than the evaluated ones)
     Phi_d   Phi trained on demonstrator transitions
Usage: $PY mech.py [SET] [BASE]     SET default E75; BASE runs_b (batched runner) or runs (per-task runner)
"""
import os
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hj_common import load_segments  # noqa: E402
from phi_model import load_phi  # noqa: E402
from route import classify  # noqa: E402

A = os.environ.get("LAPA_RELEASED_ROOT", ".")
SET = sys.argv[1] if len(sys.argv) > 1 else "E75"
BASE = sys.argv[2] if len(sys.argv) > 2 else "runs_b"
PHIS = (("Phi_a", "r0_phi"), ("Phi_d", "demo_phi"))
sq = lambda x, y: ((x - y) ** 2).sum(-1)  # noqa: E731


def land_err(phi, s):
    z0, zt, zr = (torch.tensor(s[k], dtype=torch.float32) for k in ("e2_0", "sub", "e2_1"))
    with torch.no_grad():
        pr = torch.cat([phi.land(z0[i:i + 4096], zt[i:i + 4096])[0] for i in range(0, len(z0), 4096)])
    return (pr - zr).pow(2).sum(-1).numpy()


rows, out = [], {}
for h in (42, 43, 44):
    M = f"{A}/runs/models/h{h}"
    tau = json.load(open(f"{M}/tau.json"))["tau"]
    phis = {n: load_phi(f"{M}/{d}/phi.pt", "cpu") for n, d in PHIS if Path(f"{M}/{d}/phi.pt").exists()}
    conds = sorted({f.split("/")[-3] for f in glob.glob(f"{A}/{BASE}/h{h}/*/{SET}_*/DONE")})
    for c in conds:
        runs = sorted(str(Path(f).parent) for f in glob.glob(f"{A}/{BASE}/h{h}/{c}/{SET}_*/DONE"))
        s = load_segments(runs)
        if not len(s["task"]):
            continue
        r, comp, dyn, m, p, e = classify(s, tau)
        fail = max(1, int(comp.sum() + dyn.sum()))
        d = dict(seed=h, cond=c, shards=len(runs), segments=int(len(m)), tau=tau, reach=float(r.mean()),
                 comp_of_fail=float(comp.sum() / fail), dyn_of_fail=float(dyn.sum() / fail),
                 med_miss=float(np.median(m)), med_plan=float(np.median(p)), med_model=float(np.median(e)),
                 med_cmd=float(np.median(sq(s["sub"], s["e2_0"]))), med_got=float(np.median(sq(s["e2_1"], s["e2_0"]))),
                 err_raw=float(m.mean()), err_raw_med=float(np.median(m)),
                 err_stay=float(sq(s["e2_0"], s["e2_1"]).mean()))
        for n, phi in phis.items():
            er = land_err(phi, s)
            d[f"err_{n}"], d[f"err_{n}_med"] = float(er.mean()), float(np.median(er))
        rows.append(d)
print(f"set {SET}, base {BASE}")
hdr = ("seed cond shards segs reach% comp% dyn% | med miss plan model | med cmd got | err raw (med) | Phi_a (med) | "
       "Phi_d (med) | stay")
print(hdr)
for d in rows:
    f = lambda k: f"{d[k]:.2f}" if k in d else "  - "  # noqa: E731
    print(f"h{d['seed']} {d['cond']:8s} {d['shards']} {d['segments']:5d} {100 * d['reach']:5.1f} "
          f"{100 * d['comp_of_fail']:5.1f} {100 * d['dyn_of_fail']:5.1f} | {f('med_miss')} {f('med_plan')} {f('med_model')} | "
          f"{f('med_cmd')} {f('med_got')} | {f('err_raw')} ({f('err_raw_med')}) | {f('err_Phi_a')} ({f('err_Phi_a_med')}) | "
          f"{f('err_Phi_d')} ({f('err_Phi_d_med')}) | {f('err_stay')}")
Path(f"{A}/analysis").mkdir(exist_ok=True)
Path(f"{A}/analysis/mech_{SET}_{BASE}.json").write_text(json.dumps(rows, indent=1))
