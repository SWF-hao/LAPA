#!/usr/bin/env python3
"""GPU-process hours per DAG runner: sum over finished jobs that were launched on a GPU (launch ... gpu=<int>) of the
duration in their 'done <job> <sec>s' event (failed attempts are not counted). Usage: gpu_hours.py <logs dir>"""
import re
import sys
from pathlib import Path

logs = Path(sys.argv[1])
tot = {}
for f in sorted(logs.glob("dag_*/dag.log")):
    gpu, sec = {}, {}
    for line in f.read_text().splitlines():
        m = re.match(r"\S+ launch (\S+) gpu=(\S+)", line)
        if m:
            gpu[m.group(1)] = m.group(2) != "None"
        m = re.match(r"\S+ done (\S+) (\d+)s", line)
        if m:
            sec[m.group(1)] = int(m.group(2))
    h = sum(s for n, s in sec.items() if gpu.get(n)) / 3600
    tot[f.parent.name] = (h, sum(1 for n in sec if gpu.get(n)))
for k, (h, n) in sorted(tot.items(), key=lambda x: -x[1][0]):
    print(f"{k:32s} {h:8.0f} h  ({n} GPU jobs)")
print(f"{'total':32s} {sum(h for h, _ in tot.values()):8.0f} h")
