#!/usr/bin/env python3
"""Dump per-episode outcomes of every held-out evaluation run (runs/<dom>/eval/*_full_s<seed>, practice runs excluded)
into one compact JSON {dom: {run: [[start_row, success], ...]}} for offline statistics (paper figures/stats.py).
Usage: python3 export_outcomes.py --out runs/outcomes.json
"""
import os
import argparse
import json
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", "."))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(W / "runs" / "outcomes.json"))
    a = ap.parse_args()
    out = {}
    for dom in ("pusht", "cube", "tworoom", "scene", "libero", "pointmaze"):
        if not (W / "runs" / dom / "eval").is_dir():
            continue
        D = out[dom] = {}
        files = sorted(set((W / "runs" / dom / "eval").glob("*_full_s*/result.json")) |
                       set((W / "runs" / dom / "eval").glob("*_low_s*/result.json")))   # weak-controller runs (ICML b1)
        for f in files:
            if f.parent.name.endswith("_train"):
                continue
            recs = json.loads(f.read_text())["records"]
            D[f.parent.name] = [[int(r["row"]), int(bool(r["success"]))] for r in recs]
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print({d: len(v) for d, v in out.items()})


if __name__ == "__main__":
    main()
