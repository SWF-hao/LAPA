#!/usr/bin/env python3
"""Failure attribution (Eq. 1) in the OFFICIAL HWM implementation on Diverse Maze, from its saved MPC results.

Requires a run in which the level-1 planner decoded its plan with a trained level-1 location prober
(src/maze/hmpc_l1probe.sh). Positions are maze coordinates (one cell = 1.0), read out by HWM's own probers.
At every high-level replanning step i (every `replan` env steps; macro step = `skip` env steps):
  sub  = the high level's first subgoal, decoded (pred_locations_l2[i][1])
  term = the low level's predicted position after `skip` steps of its plan toward sub (pred_locations[i][skip])
  real = where the agent is `skip` steps later (locations[i + skip]); the low level replans in between
miss m = |real - sub|^2, planned miss p = |term - sub|^2, model error e = |real - term|^2 (squared, as in the paper).
A segment is reached if sqrt(m) <= tau cells; a missed one is a competence failure if p > e, else a dynamics failure.
Also reported: e4 = |locations[i + replan] - pred_locations[i][replan]|^2, the error over the executed part of the plan.
"""
import argparse
import json

import numpy as np
import torch


def summarize(x):
    x = np.asarray(x, dtype=float)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x))) if len(x) else dict(n=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--skip", type=int, default=10)
    p.add_argument("--replan", type=int, default=4)
    p.add_argument("--tau", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = {}
    for path in a.results:
        r = torch.load(path, map_location="cpu", weights_only=False)
        loc = torch.stack(r.locations).numpy()                 # (T, B, 2): position after each env step
        rew = torch.stack(r.reward_history).numpy()            # (T, B)
        T1 = len(r.pred_locations_l2)
        B = loc.shape[1]
        term_step = np.full(B, rew.shape[0])
        for b in range(B):
            hit = np.nonzero(rew[:, b] > 0)[0]
            if len(hit):
                term_step[b] = hit[0]
        M, P, E, E4, probe0 = [], [], [], [], []
        for i in range(0, T1, a.replan):
            if i + a.skip >= len(loc):
                break
            l2 = r.pred_locations_l2[i].numpy()                # (H2 + 1, B, 2)
            l1 = r.pred_locations[i].numpy()                   # (H1 + 1, B, 2)
            if l1.shape[0] <= a.skip:
                continue
            for b in range(B):
                if i + a.skip > term_step[b]:
                    continue
                sub, term, real = l2[1, b], l1[a.skip, b], loc[i + a.skip, b]
                M.append(float(((real - sub) ** 2).sum()))
                P.append(float(((term - sub) ** 2).sum()))
                E.append(float(((real - term) ** 2).sum()))
                E4.append(float(((loc[i + a.replan, b] - l1[a.replan, b]) ** 2).sum()))
                probe0.append(float(((l1[0, b] - loc[i, b]) ** 2).sum()))
        M, P, E = map(np.asarray, (M, P, E))
        res = dict(segments=len(M), miss=summarize(M), planned_miss=summarize(P), model_err=summarize(E),
                   model_err_executed=summarize(E4), l1_probe_err_at_plan_start=summarize(probe0),
                   competence_share=summarize(P / np.maximum(P + E, 1e-12)))
        for tau in a.tau:
            missed = M > tau ** 2
            comp = int((missed & (P > E)).sum())
            dyn = int((missed & (P <= E)).sum())
            res[f"tau{tau}"] = dict(reached=int((~missed).sum()), competence=comp, dynamics=dyn,
                                    competence_of_failures=comp / max(1, comp + dyn))
        out[path] = res
        print(path.split("/")[-1], json.dumps({k: v for k, v in res.items() if k.startswith("tau") or k == "segments"}))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
