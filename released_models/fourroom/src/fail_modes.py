#!/usr/bin/env python3
"""Failure modes in physical units, from the decoded positions of xy_probe.py (224 x 224 FourRoom, speed 2.5 px/step:
an expert covers 25 px per 10-step segment). Per condition of one task set:
  pace      median displacement per segment (px), all recorded segments
  cmd       median distance of the commanded subgoal from the segment start (px)
  miss      median distance between landing and commanded subgoal (px)
  slow      share of segments that move less than 10 px (stalled)
and for the failed tasks: median final distance to the goal (px), share that end in the goal room, share that end
within 30 px of the closed door, share stalled at the end (less than 15 px net over the last 5 segments).
Usage: $PY fail_modes.py [SET] [BASE] [--tasks]     (--tasks: one line per task)
"""
import os
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geom import DOOR_XY as DOOR, STRATA, stratum  # noqa: E402

A = Path(os.environ.get("LAPA_RELEASED_ROOT", ".") + "/analysis/xy")
args = [x for x in sys.argv[1:] if not x.startswith("--")]
SET = args[0] if args else "E75"
BASE = args[1] if len(args) > 1 else "runs_b"
PER_TASK = "--tasks" in sys.argv
room = lambda p: (p[..., 0] > 112).astype(int) + 2 * (p[..., 1] > 112).astype(int)  # noqa: E731


def load(h, c):
    out = {}
    for f in sorted(glob.glob(f"{A}/{BASE}/h{h}/{c}/{SET}_*.npz")):
        z = np.load(f)
        k = Path(f).stem
        for j, t in enumerate(z["tasks"]):
            m = z["task"] == t
            o = np.argsort(z["t"][m])
            out[(h, k, int(t))] = dict(ok=bool(z["success"][j]), steps=float(z["steps"][j]), start=z["start"][j], goal=z["goal"][j],
                                       door=int(z["door"][j]), t=z["t"][m][o], xy0=z["xy0"][m][o], xy1=z["xy1"][m][o],
                                       sub=z["sub_xy"][m][o], hs=z["has_sub"][m][o],
                                       stratum=stratum(z["start"][j], z["goal"][j], int(z["door"][j]))[0])
    return out


def summarize(name, T):
    if not T:
        return
    d = np.concatenate([np.linalg.norm(v["xy1"] - v["xy0"], axis=-1) for v in T.values() if len(v["t"])])
    hs = np.concatenate([v["hs"] for v in T.values() if len(v["t"])])
    cmd = np.concatenate([np.linalg.norm(v["sub"] - v["xy0"], axis=-1) for v in T.values() if len(v["t"])])[hs]
    miss = np.concatenate([np.linalg.norm(v["sub"] - v["xy1"], axis=-1) for v in T.values() if len(v["t"])])[hs]
    fails = [v for v in T.values() if not v["ok"] and len(v["t"])]
    fd = np.array([np.linalg.norm(v["xy1"][-1] - v["goal"]) for v in fails])
    in_room = np.array([room(v["xy1"][-1]) == room(v["goal"]) for v in fails])
    at_door = np.array([np.linalg.norm(v["xy1"][-1] - DOOR[v["door"]]) < 30 for v in fails if v["door"] >= 0])   # of fails with a closed door
    stall = np.array([np.linalg.norm(v["xy1"][-1] - v["xy0"][max(0, len(v["t"]) - 5)]) < 15 for v in fails])
    near = np.array([np.mean(np.linalg.norm(v["xy1"] - DOOR[v["door"]], axis=-1) < 30) for v in T.values()
                     if len(v["t"]) and v["door"] >= 0] or [np.nan])
    f = lambda x: f"{np.median(x):5.1f}" if len(x) else "    -"  # noqa: E731
    g = lambda x: f"{100 * np.mean(x):4.0f}%" if len(x) else "    -"  # noqa: E731
    print(f"{name:14s} n={len(T):3d} succ {np.mean([v['ok'] for v in T.values()]):.2f} | pace {f(d)} cmd {f(cmd)} miss {f(miss)} "
          f"slow {g(d < 10)} neardoor {100 * near.mean():4.1f}% | fails {len(fails):3d}: final dist {f(fd)} goal-room {g(in_room)} "
          f"closed-door {g(at_door)} stalled {g(stall)}")


conds = sorted({Path(f).parent.name for f in glob.glob(f"{A}/{BASE}/h*/*/{SET}_*.npz")})
print(f"set {SET}, base {BASE}")
for c in conds:
    allT = {}
    for h in (42, 43, 44):
        T = load(h, c)
        allT.update(T)
        summarize(f"{c} h{h}", T)
    for st in STRATA:
        summarize(f"{c} {st}", {k: v for k, v in allT.items() if v["stratum"] == st})
    if PER_TASK:
        for k, v in sorted(allT.items()):
            if not len(v["t"]):
                continue
            path = np.linalg.norm(v["xy1"] - v["xy0"], axis=-1)
            print(f"   {c} {k} ok={int(v['ok'])} steps={v['steps']:.0f} start-goal {np.linalg.norm(v['start'] - v['goal']):.0f}px "
                  f"final dist {np.linalg.norm(v['xy1'][-1] - v['goal']):.0f} min dist "
                  f"{np.linalg.norm(v['xy1'] - v['goal'], axis=-1).min():.0f} path {path.sum():.0f}px in {10 * len(path)} steps "
                  f"rooms {''.join(str(r) for r in room(np.concatenate([v['xy0'][:1], v['xy1']])))} goal room {room(v['goal'])} "
                  f"closed door {('top', 'bottom', 'left', 'right', 'none')[v['door']]} {v['stratum']} near-door "
                  f"{(100 * np.mean(np.linalg.norm(v['xy1'] - DOOR[v['door']], axis=-1) < 30) if v['door'] >= 0 else 0):.0f}%")
