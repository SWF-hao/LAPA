#!/usr/bin/env python3
"""v2, review item 6: the measured landing error l = E|z_real - sub|^2 is mean gap^2 + conditional variance.
For ANY predictor Phi(z, sub), E tr Cov(z'|z,sub) <= E|z_real - Phi|^2, hence  E|Delta|^2 >= l - E|z_real - Phi|^2.
From the held-out practice episodes of every round-0 landing model (report.json of train_phi.py): l, the held-out error
of Phi, and the resulting lower bound on the mean (systematic) gap, absolute and as a share of l.
Usage: python3 gap_bound.py"""
import os
import json
from pathlib import Path

R = Path(os.environ.get("LAPA_ROOT", ".") + "/runs")
out = {}
print(f"{'domain':10s} {'seed':4s} {'n_val':>6s} {'l (HWM)':>9s} {'Phi err':>8s} {'gap^2 >=':>9s} {'share of l':>10s}   stay")
for dom in ("pusht", "cube", "tworoom", "scene", "pointmaze"):
    for h in (0, 1, 2):
        for name in (f"h{h}_phi_r0", "phi_r0" if h == 0 else None):
            f = R / dom / "phi" / str(name) / "report.json"
            if name and f.exists():
                r = json.loads(f.read_text())
                l, e = r["val_landing_err_hwm"], r["val_landing_err_phi"]
                out[f"{dom}/h{h}"] = dict(n_val=r["n_val"], l=l, phi=e, gap_lb=l - e, share=1 - e / l, stay=r["val_landing_err_stay"])
                print(f"{dom:10s} h{h:<3d} {r['n_val']:6d} {l:9.1f} {e:8.1f} {l - e:9.1f} {100 * (1 - e / l):9.1f}%   {r['val_landing_err_stay']:.1f}")
                break
Path("gap_bound.json").write_text(json.dumps(out, indent=1))
