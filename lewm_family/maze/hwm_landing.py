#!/usr/bin/env python3
"""Competence gap in the OFFICIAL HWM implementation (Diverse Maze), from its saved MPC results.

At every high-level replanning step i (official protocol: replan every 4 steps, macro step = 10 env steps),
the high level's subgoal is the first step of its plan; the official code logs the plan decoded to maze xy by its
own location prober (pred_locations_l2[i][1]). We compare it with where the agent actually is one macro step later
(locations[i + 10]) and, for attribution, with the low-level plan's own predicted position after 10 steps
(pred_locations[i][10]). Only segments that end before the episode succeeds are used.
Units: maze coordinates (one cell = 1.0).
"""
import os
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("LAPA_ROOT", ".") + "/external/HWM_PLDM")


def stats(x):
    x = np.asarray(x)
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), rmse=float(np.sqrt((x ** 2).mean())))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--skip", type=int, default=10)
    p.add_argument("--replan", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = {}
    for path in a.results:
        r = torch.load(path, map_location="cpu", weights_only=False)
        loc = torch.stack(r.locations).numpy()                        # (T+1, B, 2), loc[k] = after k steps
        rew = torch.stack(r.reward_history).numpy()                   # (T, B)
        T1 = len(r.pred_locations_l2)                                 # stage-1 (hierarchical) steps
        B = loc.shape[1]
        term = np.full(B, rew.shape[0])
        for b in range(B):
            hit = np.nonzero(rew[:, b] > 0)[0]
            if len(hit):
                term[b] = hit[0]
        land, probe0, plan_miss, plan_miss10, model4 = [], [], [], [], []
        for i in range(0, T1, a.replan):
            if i + a.skip > T1:
                break
            l2 = r.pred_locations_l2[i].numpy()                        # (plan+1, B, 2)
            l1 = r.pred_locations[i].numpy()                           # (11, B, 2) low-level plan positions
            for b in range(B):
                if i + a.skip > term[b]:
                    continue
                sub = l2[1, b]
                land.append(np.linalg.norm(loc[i + a.skip, b] - sub))
                probe0.append(np.linalg.norm(loc[i, b] - l2[0, b]))
                plan_miss.append(np.linalg.norm(l1[min(a.skip, l1.shape[0] - 1), b] - sub))
                model4.append(np.linalg.norm(loc[i + a.replan, b] - l1[a.replan, b]))
        out[path.split("_")[-1]] = dict(
            envs=B, stage1_steps=T1, success_rate=float((term < rew.shape[0]).mean()),
            landing_err_one_macro_step=stats(land), probe_err_current_state=stats(probe0),
            low_level_planned_miss=stats(plan_miss), low_level_model_err_4_steps=stats(model4))
        print(path.split("_")[-1], json.dumps(out[path.split("_")[-1]], indent=1), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
