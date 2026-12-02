#!/usr/bin/env python3
"""Split one task file (official payload: dict with a per-task list "data" and per-task arrays/lists such as
"episodes_idx") into shards of n tasks: split_tasks.py IN.pt OUTDIR n [--skip-official OFFICIAL.pt]
--skip-official drops tasks whose (episode, start step) also occur in the official evaluation file."""
import argparse
from pathlib import Path

import numpy as np
import torch


def key_of(task, ep):
    st = task.get("start_step", task.get("step_idx", task.get("start_idx", None)))
    st = int(np.asarray(st).reshape(-1)[0]) if st is not None else None
    return (int(ep), st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("outdir")
    ap.add_argument("n", type=int)
    ap.add_argument("--skip-official", default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    a = ap.parse_args()
    p = torch.load(a.inp, map_location="cpu", weights_only=False)
    N = len(p["data"])
    eps = list(p.get("episodes_idx") or range(N))
    keep = list(range(N))
    if a.skip_official:
        o = torch.load(a.skip_official, map_location="cpu", weights_only=False)
        oeps = list(o.get("episodes_idx") or range(len(o["data"])))
        off = {key_of(t, e) for t, e in zip(o["data"], oeps)}
        keep = [i for i in keep if key_of(p["data"][i], eps[i]) not in off]
        print("dropped", N - len(keep), "tasks shared with the official file")
    per = {k: v for k, v in p.items() if isinstance(v, (list, tuple, np.ndarray, torch.Tensor)) and len(v) == N}
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    ns = len(keep) // a.n if a.max_shards is None else min(a.max_shards, len(keep) // a.n)
    for s in range(ns):
        idx = keep[s * a.n:(s + 1) * a.n]
        q = dict(p)
        for k, v in per.items():
            q[k] = [v[i] for i in idx] if isinstance(v, (list, tuple)) else v[idx]
        torch.save(q, out / f"shard_{s:02d}.pt")
    print("SPLIT_DONE", a.inp, "->", ns, "shards of", a.n, "keys", sorted(per))


if __name__ == "__main__":
    main()
