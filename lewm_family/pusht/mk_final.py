#!/usr/bin/env python3
"""Write a final*.json (planner components) from a route decision: if the route fires the high level, Phi is trained
(hindsight, 5 members) on the given practice runs, or reused if that Phi already exists; the low level is the given
existing model (which was trained on exactly these runs). Usage: mk_final.py ROUTE L1_DIR PHI_NAME OUT RUNS..."""
import json
import subprocess
import sys

from ail_common import RUNS

route, l1, phi_name, out = sys.argv[1:5]
runs = sys.argv[5:]
d = json.load(open(route))
phi = None
if d["fire_high"]:
    p = RUNS / "phi" / phi_name / "phi.pt"
    if not p.exists():
        subprocess.run([sys.executable, "train_phi.py", "--name", phi_name, "--hindsight", "--runs", *runs], check=True)
    phi = str(p)
json.dump(dict(phi=phi, l1=l1, route=d), open(out, "w"), indent=1)
print("final:", phi, l1, flush=True)
