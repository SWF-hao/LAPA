#!/usr/bin/env python3
"""v2, review item 7: how much does the landing kernel change when the low level is adapted?

Phi_r0 is fit on round-0 practice, i.e. on segments executed by the ORIGINAL low-level model M0. v1 deploys it together
with the adapted model M1 ('both'). Here, with the HWM-style planner in both cases (no Phi in the loop, so the command
distribution differs only through the visited states), on held-out evaluation tasks:
  M0 segments  = runs '<P>hier' / '<P>nthier'        (planner HWM, low level M0)
  M1 segments  = runs '<P>hierL1ft' / '<P>nthierL1ft' (planner HWM, low level M1 = adapted on round 0)
For both sets: landing error of the HWM assumption (l = |z_real - sub|^2), of Phi_r0, and - on a held-out half of the
tasks - of an 'oracle' Phi fit on the other half of the SAME set (what a landing model of the current controller can
reach with that much data). drift = (Phi_r0 error on M1 segments) - (oracle error on M1 segments), in units of l.
Usage: python3 drift.py [--dom pusht tworoom ...] [--steps 3000] [--members 1]
"""
import os
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lewm_family" / "pusht"))
from phi_model import PhiEnsemble  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs-root", default=os.environ.get("LAPA_ROOT", ".") + "/runs")
ap.add_argument("--dom", nargs="+", default=["pusht", "tworoom", "cube", "scene"])
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--members", type=int, default=1)
a = ap.parse_args()
R = Path(a.runs_root)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
NT = {"pusht": "", "tworoom": "nt", "cube": "nt", "scene": "nt"}
NOPREFIX_H0 = {"pusht", "cube"}                       # seed 0 runs carry no 'h0_' prefix in these domains


def load_phi(path):
    ck = torch.load(path, map_location="cpu")
    m = PhiEnsemble(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval()


def segs(dom, stem):
    Z0, ZT, ZR, ep = [], [], [], []
    for d in sorted((R / dom / "eval").glob(f"{stem}_G*_full_s*")):
        if d.name.startswith("._") or d.name.endswith("_train") or not re.fullmatch(re.escape(stem) + r"_G\d+_full_s\d+", d.name):
            continue
        res = json.loads((d / "result.json").read_text())
        lat = np.load(d / "segment_latents.npy").astype(np.float32)
        flat = [(ei, s) for ei, rec in enumerate(res["records"]) for s in rec["segments"]]
        assert len(flat) == len(lat), d
        for (ei, s), l in zip(flat, lat):
            if s["full"] and not s["direct"]:
                Z0.append(l[0]); ZT.append(l[1]); ZR.append(l[2]); ep.append(hash((d.name, ei)) % 2)
    if not Z0:
        return None
    return tuple(torch.tensor(np.stack(x), device=dev) for x in (Z0, ZT, ZR)) + (np.asarray(ep),)


def err(model, z0, zt, zr):
    with torch.no_grad():
        pr = torch.cat([model(z0[i:i + 8192], zt[i:i + 8192]).mean(0) for i in range(0, len(z0), 8192)])
    return float((pr - zr).pow(2).sum(-1).mean())


def fit(z0, zt, zr, seed=0):
    torch.manual_seed(seed)
    m = PhiEnsemble(n=a.members).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    for _ in range(a.steps):
        loss = 0.0
        for k in range(a.members):
            i = torch.randint(0, len(z0), (512,), device=dev)
            loss = loss + (m.members[k](z0[i], zt[i]) - zr[i]).pow(2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m.eval()


out = {}
print(f"device {dev}; oracle Phi: {a.members} member(s), {a.steps} steps, fit on half of the tasks of the same run set (no hindsight)")
print(f"{'cell':14s} {'set':3s} {'segs':>6s} | {'l (HWM)':>8s} {'Phi_r0':>8s} | test half: {'HWM':>7s} {'Phi_r0':>7s} {'oracle':>7s} | Phi_r0/l  oracle/l  drift/l")
for dom in a.dom:
    for h in (0, 1, 2):
        P = "" if (h == 0 and dom in NOPREFIX_H0) else f"h{h}_"
        pp = R / dom / "phi" / (("phi_r0" if (h == 0 and (R / dom / "phi" / "phi_r0").exists()) else f"h{h}_phi_r0")) / "phi.pt"
        if not pp.exists():
            continue
        phi0 = load_phi(pp)
        t0 = time.time()
        for name, stem in (("M0", f"{P}{NT[dom]}hier"), ("M1", f"{P}{NT[dom]}hierL1ft")):
            S = segs(dom, stem)
            if S is None:
                continue
            z0, zt, zr, ep = S
            tr, te = torch.tensor(np.flatnonzero(ep == 0), device=dev), torch.tensor(np.flatnonzero(ep == 1), device=dev)
            l_all = float((zt - zr).pow(2).sum(-1).mean())
            e0_all = err(phi0, z0, zt, zr)
            orc = fit(z0[tr], zt[tr], zr[tr])
            l_te = float((zt[te] - zr[te]).pow(2).sum(-1).mean())
            e0_te, eo_te = err(phi0, z0[te], zt[te], zr[te]), err(orc, z0[te], zt[te], zr[te])
            out[f"{dom}/h{h}/{name}"] = dict(segments=len(z0), l=l_all, phi0=e0_all, l_test=l_te, phi0_test=e0_te, oracle_test=eo_te)
            print(f"{dom + '/h' + str(h):14s} {name:3s} {len(z0):6d} | {l_all:8.1f} {e0_all:8.1f} |            {l_te:7.1f} {e0_te:7.1f} {eo_te:7.1f} | "
                  f"{e0_te / l_te:7.2f}  {eo_te / l_te:7.2f}  {(e0_te - eo_te) / l_te:+7.2f}   ({time.time() - t0:.0f}s)", flush=True)
(Path(__file__).parent / "drift.json").write_text(json.dumps(out, indent=1))
