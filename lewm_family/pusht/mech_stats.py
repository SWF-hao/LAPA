#!/usr/bin/env python3
"""Mechanism statistics per planner (paper Prop. 3 signatures), pooled over high-level seeds and the 5 eval seeds:
commanded subgoal distance ||z_sub - z_t||^2 (segments that pursued a subgoal), latent progress toward the goal per
segment (||z_t - z_g||^2 - ||z_real - z_g||^2, all segments), miss on subgoal segments, share of segments that
command the goal directly, and segments per episode. Writes runs/mechanism.json.
Usage: python3 mech_stats.py"""
import os
import json
from pathlib import Path

import numpy as np

W = Path(os.environ.get("LAPA_ROOT", ".") + "/runs")
SEEDS = (111, 123, 222, 333, 444)
SPEC = {   # dom: {method: [tag for h0, h1, h2]}, G list
    "pusht": ({"hier": ["hier", "h1_hier", "h2_hier"], "phi": ["hierPhi", "h1_hierPhi", "h2_hierPhi"],
               "kappa": ["hierK1", "h1_hierK1", "h2_hierK1"], "relabel": [f"h{h}_hierRelabel" for h in range(3)],
               "phi_exp": ["hierPhiExp100k", "h1_hierPhiExp", "h2_hierPhiExp"],
               "round2": [f"h{h}_ours1" for h in range(3)]}, (100, 150)),
    "tworoom": ({m: [f"h{h}_nt{t}" for h in range(3)] for m, t in
                 dict(hier="hier", phi="hierPhi", kappa="hierK1", relabel="hierRelabel", phi_exp="hierPhiExp",
                      both="hierL1ftPhi").items()}, (50, 100)),
    "cube": ({"hier": ["nthier", "h1_nthier", "h2_nthier"], "phi": ["nthierPhi", "h1_nthierPhi", "h2_nthierPhi"],
              "l1": ["nthierL1ft", "h1_nthierL1ft", "h2_nthierL1ft"], "kappa": [f"h{h}_nthierK1" for h in range(3)],
              "relabel": [f"h{h}_nthierRelabel" for h in range(3)]}, (100, 150)),
    "scene": ({m: [f"h{h}_nt{t}" for h in range(3)] for m, t in
               dict(hier="hier", phi="hierPhi", kappa="hierK1", relabel="hierRelabel", phi_exp="hierPhiExp",
                    both="hierL1ftPhi", l1="hierL1ft", round2="ours1").items()}, (100, 150)),
    "libero": ({m: [f"h{h}_nt{t}" for h in range(3)] for m, t in
                dict(hier="hier", phi="hierPhi", kappa="hierK1", relabel="hierRelabel", phi_exp="hierPhiExp",
                     both="hierL1ftPhi", l1="hierL1ft", round2="ours1").items()}, (50, 100)),
    "pointmaze": ({m: [f"h{h}_nt{t}" for h in range(3)] for m, t in
                   dict(hier="hier", phi="hierPhi", kappa="hierK1", relabel="hierRelabel", phi_exp="hierPhiExp",
                        both="hierL1ftPhi", l1="hierL1ft", round2="ours1").items()}, (100, 150)),
}
out = {}
for dom, (methods, Gs) in SPEC.items():
    for G in Gs:
        for m, tags in methods.items():
            step, prog, miss, direct, nseg = [], [], [], [], []
            for tag in tags:
                for s in SEEDS:
                    f = W / dom / "eval" / f"{tag}_G{G}_full_s{s}" / "result.json"
                    if not f.exists():
                        continue
                    for rec in json.loads(f.read_text())["records"]:
                        nseg.append(len(rec["segments"]))
                        for sg in rec["segments"]:
                            prog.append(sg["goal_lat_before"] - sg["goal_lat_after"])
                            direct.append(bool(sg["direct"]))
                            if not sg["direct"] and "sub_step" in sg:
                                step.append(sg["sub_step"])
                                if sg["full"]:
                                    miss.append(sg["miss"])
            if not prog:
                continue
            out[f"{dom}/{m}@G{G}"] = dict(
                n_segments=len(prog), sub_step_median=float(np.median(step)) if step else None,
                sub_step_mean=float(np.mean(step)) if step else None,
                progress_mean=float(np.mean(prog)), progress_median=float(np.median(prog)),
                miss_median=float(np.median(miss)) if miss else None, direct_share=float(np.mean(direct)),
                segments_per_episode=float(np.mean(nseg)),
                sub_step_hist=np.histogram(np.clip(step, 0, 600), bins=30, range=(0, 600))[0].tolist() if step else None)
(W / "mechanism.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:28s} n={v['n_segments']:6d} step_med={v['sub_step_median'] or 0:7.1f} prog_mean={v['progress_mean']:7.2f} "
          f"miss_med={v['miss_median'] or 0:7.1f} direct={v['direct_share']:.2f} seg/ep={v['segments_per_episode']:.1f}")
