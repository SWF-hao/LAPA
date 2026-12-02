#!/usr/bin/env python3
"""Quick monitor: success rate (%) per method x G over the 5 eval seeds, averaged over the high-level seeds that exist.
Usage: icml_summary.py <dom> <method-tag-without-h-prefix> ... (e.g. pusht hier hierPhi hierRelabel lowhier)
Tags are looked up as h{h}_<tag> for h=1,2 and, for h=0, both h0_<tag> and <tag>; '@low' suffix -> _low_ runs."""
import os
import json
import sys
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", ".") + "/runs")
dom, tags = sys.argv[1], sys.argv[2:]
GS = [25, 50, 100, 150]
for t in tags:
    low = "low" if t.endswith("@low") else "full"
    t = t.replace("@low", "")
    row = []
    for G in GS:
        per_h = []
        for h in (0, 1, 2):
            cands = [f"h{h}_{t}"] + ([t] if h == 0 else [])
            for c in cands:
                ys = []
                for s in (111, 123, 222, 333, 444):
                    f = W / dom / "eval" / f"{c}_G{G}_{low}_s{s}" / "result.json"
                    if f.exists():
                        ys += [r["success"] for r in json.loads(f.read_text())["records"]]
                if ys:
                    per_h.append((h, 100 * sum(ys) / len(ys), len(ys)))
                    break
        if per_h:
            m = sum(p[1] for p in per_h) / len(per_h)
            row.append(f"G{G}: {m:5.1f} [" + " ".join(f"h{h}:{v:.0f}/{n}" for h, v, n in per_h) + "]")
        else:
            row.append(f"G{G}:   --  ")
    print(f"{t + ('@low' if low == 'low' else ''):22s} " + "  ".join(row))
