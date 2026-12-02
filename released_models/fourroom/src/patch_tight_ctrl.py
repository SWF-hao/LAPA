"""Add phidemo / l1 controls on E75b120 to plan_c.py (run in $AIL/src)."""
import shutil

p = "plan_c.py"
shutil.copy(p, "plan_c.py.bak_1800")
s = open(p).read()
old = "    for s in TIGHT:\n        for c in TIGHT_CONDS:\n"
new = ("    # 18:00 UTC: E75b120 is the only 3-seed significant gain (phi +57/-26, both +59/-26): add its controls\n"
       "    #   phidemo (Phi from demonstrator data: does the agent's own data matter?) and l1 (low level only)\n"
       "    for c, pr in ((\"phidemo\", 1.8), (\"l1\", 2.2)):\n"
       "        for k in range(4):\n"
       "            run(h, c, \"E75b120\", k, conds[c][0], conds[c][1], pr)\n"
       + old)
assert s.count(old) == 1 and "phidemo\", 1.8" not in s
open(p, "w").write(s.replace(old, new))
print("patched")
