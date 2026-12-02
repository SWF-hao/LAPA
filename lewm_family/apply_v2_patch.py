#!/usr/bin/env python3
"""Turn a copy of the v1 LeWM-family source (src/pusht) into the v2 source. Every edit is an exact, single replacement.

v2 changes:
  ail_common.py          ROOT can be set with AIL_ROOT (v2 runs live in their own tree, v1 is never written)
  hplan.py               --handoff verify: when the best plan arrives within one segment (k* = 0), the goal is one more
                         candidate command; the planner sends whichever of {optimised first subgoal, goal} Phi predicts
                         to land closer to the goal (item 1: keeps the compensating command of Prop. 3). Without Phi
                         (round 0) the rule is the v1 rule.
  run_eval_pointmaze.py  --handoff
  train_phi.py           --hind-weight w: loss weight of the hindsight pseudo-labels (1 = v1, 0 = real pairs only; item 3)
Usage: python3 apply_v2_patch.py <src/pusht dir>
"""
import os
import sys
from pathlib import Path

D = Path(sys.argv[1])


def sub(name, old, new):
    p = D / name
    s = p.read_text()
    assert s.count(old) == 1, (name, s.count(old), old[:60])
    p.write_text(s.replace(old, new))


sub("ail_common.py", 'ROOT = Path(os.environ.get("LAPA_ROOT", "."))',
    'ROOT = Path(os.environ.get("AIL_ROOT", os.environ.get("LAPA_ROOT", ".")))')
sub("hplan.py", "phi=None, phi_pess=0.0, phi_direct=False, step_fn=pusht_step, inverse_fn=pusht_inverse):",
    'phi=None, phi_pess=0.0, phi_direct=False, step_fn=pusht_step, inverse_fn=pusht_inverse, handoff="v1"):')
sub("hplan.py", """                if phi_direct and info["phi_land_direct_goal"] <= hcost:
                    direct = True
""", """                if phi_direct and info["phi_land_direct_goal"] <= hcost:
                    direct = True
                if handoff == "verify" and kstar == 0:
                    # v2: the goal is one more candidate command; send the one Phi predicts to land closer to the goal
                    direct = info["phi_land_direct_goal"] <= info["phi_land_sub_goal"]
                    info["handoff_keep_sub"] = not direct
""")
sub("run_eval_pointmaze.py", '    p.add_argument("--tag", default="")\n',
    '    p.add_argument("--tag", default="")\n'
    '    p.add_argument("--handoff", choices=["v1", "verify"], default="v1",\n'
    '                   help="verify (v2): at k*=0 send the goal only if Phi predicts it lands at least as close as the subgoal")\n')
sub("run_eval_pointmaze.py", "                                   step_fn=step_fn, inverse_fn=inverse)\n",
    "                                   step_fn=step_fn, inverse_fn=inverse, handoff=a.handoff)\n")
sub("run_eval_pointmaze.py", "maze=a.maze, render=render_mode, project=True,",
    "maze=a.maze, render=render_mode, project=True, handoff=a.handoff,")
sub("train_phi.py", '    p.add_argument("--hindsight", action="store_true")\n',
    '    p.add_argument("--hindsight", action="store_true")\n'
    '    p.add_argument("--hind-weight", type=float, default=1.0, help="loss weight of hindsight pseudo-labels (v1: 1)")\n')
sub("train_phi.py", "    Z0, ZT, ZR = (torch.tensor(x, device=dev) for x in (z0, zt, zr))\n",
    "    Z0, ZT, ZR = (torch.tensor(x, device=dev) for x in (z0, zt, zr))\n"
    "    W = torch.where(torch.tensor(src, device=dev) == 1, float(a.hind_weight), 1.0)   # 1 for executed pairs\n")
sub("train_phi.py", "            loss = loss + (model.members[m](Z0[i], ZT[i]) - ZR[i]).pow(2).sum(-1).mean()\n",
    "            loss = loss + (W[i] * (model.members[m](Z0[i], ZT[i]) - ZR[i]).pow(2).sum(-1)).sum() / W[i].sum()\n")
print("v2 patch applied to", D)
