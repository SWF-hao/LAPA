#!/usr/bin/env python3
"""Run a planner command with the components that Alg. 1 selected.

  dyncmd.py --route r0.json --phi PHI --l1 L1DIR -- <cmd...>   adds --phi / --wm-dir per the round's routing
  dyncmd.py --final final.json -- <cmd...>                      adds the final Phi / low level (null = unused)
"""
import argparse
import json
import os
import shlex


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--route")
    p.add_argument("--phi")
    p.add_argument("--l1")
    p.add_argument("--final")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    extra = []
    if a.route:
        d = json.load(open(a.route))
        if d["fire_high"]:
            extra += ["--phi", a.phi]
        if d["fire_low"]:
            extra += ["--wm-dir", a.l1]
    if a.final:
        d = json.load(open(a.final))
        if d.get("phi"):
            extra += ["--phi", d["phi"]]
        if d.get("l1"):
            extra += ["--wm-dir", d["l1"]]
    full = cmd + extra
    print("exec:", " ".join(shlex.quote(x) for x in full), flush=True)
    os.execvp(full[0], full)


if __name__ == "__main__":
    main()
