#!/usr/bin/env python3
"""Segment-level medians on held-out runs (stdlib only), per domain x method x G x high-level seed:
miss m, planned miss p, model error e, competence share p/(p+e), subgoal step ||z_sub - z_t||^2 and progress toward
the goal, over fully executed segments that pursued a high-level subgoal (not the goal itself).
Writes runs/seg_stats.json; collect_post.py copies it into analysis_post.json.
Usage: python3 seg_stats.py
"""
import os
import json
import statistics
from pathlib import Path

W = Path(os.environ.get("LAPA_ROOT", "."))
SEEDS = [111, 123, 222, 333, 444]


def tags(dom, h):
    if dom == "tworoom":
        p = f"h{h}_nt"
        return {k: p + v for k, v in dict(hier="hier", phi_exp="hierPhiExp", phi="hierPhi", l1="hierL1ft", both="hierL1ftPhi",
                                          ours1="ours1", ours2="ours2", ours3="ours3", ctrl2x="ctrl2x").items()}
    nt = "nt" if dom == "cube" else ""
    if h == 0:
        t = (dict(hier="hier", phi_exp="hierPhiExp100k", phi="hierPhi", l1="hierL1ft", both="hierL1ftPhi0") if dom == "pusht"
             else dict(hier="nthier", phi_exp="nthierPhiExp100k", phi="nthierPhi", l1="nthierL1ft", both="nthierL1ftPhi0"))
    else:
        p = f"h{h}_{nt}"
        t = dict(hier=f"{p}hier", phi_exp=f"{p}hierPhiExp", phi=f"{p}hierPhi", l1=f"{p}hierL1ft", both=f"{p}hierL1ftPhi")
    for k in ("ours1", "ours2", "ours3", "ctrl2x"):
        t[k] = f"h{h}_{nt}{k}"
    return t


def med(xs):
    return statistics.median(xs) if xs else None


def main() -> None:
    out = {}
    for dom in ("pusht", "cube", "tworoom"):
        D = out[dom] = {}
        for h in (0, 1, 2):
            for key, tag in tags(dom, h).items():
                for G in (25, 50, 100, 150):
                    segs = []
                    for s in SEEDS:
                        f = W / "runs" / dom / "eval" / f"{tag}_G{G}_full_s{s}" / "result.json"
                        if f.is_file():
                            segs += [x for r in json.loads(f.read_text())["records"] for x in r["segments"]
                                     if x["full"] and not x["direct"]]
                    if not segs:
                        continue
                    pm = [x["planned_miss"] for x in segs]
                    me = [x["model_err"] for x in segs]
                    D[f"{key}@G{G}@h{h}"] = dict(
                        n=len(segs), miss=med([x["miss"] for x in segs]), planned_miss=med(pm), model_err=med(me),
                        comp_share=med([p / (p + e) if p + e > 0 else 0.5 for p, e in zip(pm, me)]),
                        sub_step=med([x["sub_step"] for x in segs if "sub_step" in x]),
                        progress=med([x["goal_lat_before"] - x["goal_lat_after"] for x in segs if "goal_lat_before" in x]))
    (W / "runs" / "seg_stats.json").write_text(json.dumps(out, indent=1))
    print({d: len(v) for d, v in out.items()})


if __name__ == "__main__":
    main()
