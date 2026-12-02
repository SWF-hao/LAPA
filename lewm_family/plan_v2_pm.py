#!/usr/bin/env python3
"""v2 trial on PointMaze (LeWM family, server C, tree $LAPA_ROOT; v1 trees are never written).

Same tasks, seeds, models and commands as the v1 study (plan_icml_newdom.py); only the listed switch differs.
  v1rep           hier + Phi_r0 (v1 weights), v1 hand-off: replication of v1 'nthierPhi' on this server (paired control)
  v2verify        hier + Phi_r0 (v1 weights), Phi-verified hand-off (review item 1)
  v2nohind        hier + Phi_r0 refit WITHOUT hindsight pseudo-labels, v1 hand-off (review item 3)
  v2nohindverify  both changes
  idem            re-command test of the hindsight assumption (idem_test.py), planner of round 0
Usage: python3 plan_v2_pm.py [seeds=0,1,2] [conds=v1rep,v2verify,v2nohind] [per_gpu=3] > ../../plan_v2_pm.json
"""
import os
import json
import sys

kw = dict(a.split("=", 1) for a in sys.argv[1:])
SEEDS = [int(x) for x in kw.get("seeds", "0").split(",")]
CONDS = kw.get("conds", "v1rep,v2verify,v2nohind").split(",")
CONDS_REST = kw.get("conds_rest", ",".join(CONDS)).split(",")   # conditions for the seeds after the first
V = os.environ.get("LAPA_ROOT", ".")
SRC, R, D = f"{V}/src/pusht", f"{V}/runs/pointmaze", f"{V}/data/pointmaze"
PY = os.environ.get("LAPA_ROOT", ".") + "/envs/ail/bin/python"
ENV = {"AIL_ROOT": V, "AIL_DOMAIN": "pointmaze", "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
       "OPENBLAS_NUM_THREADS": "2"}
PRE = f"export MUJOCO_EGL_DEVICE_ID=${{CUDA_VISIBLE_DEVICES:-0}} && cd {SRC} && "
GS, PG, EVAL_SEEDS = [25, 50, 100, 150], [50, 100, 150], [111, 123, 222, 333, 444]
GPRIO = {25: 0.0, 50: 0.1, 100: 0.2, 150: 0.3}          # short runs first: early signal
CPRIO = {"v1rep": 1, "v2verify": 1, "v2nohind": 2, "v2nohindverify": 3}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, mem=4000):
    jobs.append(dict(name=name, cmd=PRE + cmd, deps=list(deps), gpu=gpu, done=done, prio=prio, env=ENV, mem_mb=mem))
    return name


j_un = job("pm:unslim", f"{PY} unslim_pm.py {D}/pointmaze_slim.npz {D}/pointmaze.h5 && touch {D}/UNSLIM_DONE", gpu=False,
           done=f"{D}/UNSLIM_DONE", prio=0)
for h in SEEDS:
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    PHI0, PHINH = f"{R}/phi/h{h}_phi_r0/phi.pt", f"{R}/phi/h{h}_phi_r0_nohind/phi.pt"
    r0s = " ".join(f"h{h}_hier_G{G}_full_s{s}_train" for G in PG for s in (1001, 1002, 1003, 1004))
    # uploaded v1 files (rsync renames a file into place when it is complete): wait for them instead of failing
    j_hl = job(f"pm:h{h}:wait_hl", f"until [ -f {HL} ]; do sleep 20; done", gpu=False, done=HL, prio=0)
    j_p0 = job(f"pm:h{h}:wait_phi0", f"until [ -f {PHI0} ]; do sleep 20; done", gpu=False, done=PHI0, prio=0)
    j_r0 = job(f"pm:h{h}:wait_r0", "until " + " && ".join(f"[ -f {R}/eval/{t}/segment_latents.npy ]" for t in r0s.split())
               + "; do sleep 20; done && touch " + f"{R}/eval/h{h}_r0_uploaded", gpu=False, done=f"{R}/eval/h{h}_r0_uploaded", prio=0)
    conds = CONDS if h == SEEDS[0] else CONDS_REST
    off = 0.0 if h == SEEDS[0] else 3.0                 # the first seed completes before the others start
    j_nh = None
    if any("nohind" in c for c in conds):
        j_nh = job(f"pm:h{h}:phi_nohind", f"{PY} train_phi.py --name h{h}_phi_r0_nohind --runs {r0s}", [j_r0], done=PHINH, prio=0.5 + off)
    flags = {"v1rep": (f"--hl {HL} --phi {PHI0}", [j_un, j_hl, j_p0]),
             "v2verify": (f"--hl {HL} --phi {PHI0} --handoff verify", [j_un, j_hl, j_p0]),
             "v2nohind": (f"--hl {HL} --phi {PHINH}", [j_un, j_hl, j_nh]),
             "v2nohindverify": (f"--hl {HL} --phi {PHINH} --handoff verify", [j_un, j_hl, j_nh])}
    for c in conds:
        f, deps = flags[c]
        for G in GS:
            for s in EVAL_SEEDS:
                t = f"h{h}_nt{c}_G{G}_full_s{s}"
                job(f"pm:{t}", f"{PY} run_eval_pointmaze.py --mode hier --goal-offset {G} --episodes 50 --eval-seed {s} "
                    f"--nontrivial {f} --tag {t}", deps, done=f"{R}/eval/{t}/result.json", prio=CPRIO[c] + GPRIO[G] + off + 0.01 * h)
    if h == SEEDS[0]:
        for tag, extra, dp in (("idem", "", [j_un, j_hl]), ("idemPhi", f" --phi {PHI0}", [j_un, j_hl, j_p0])):
            for G in (50, 100):
                t = f"h{h}_{tag}_G{G}_s1001"
                job(f"pm:{t}", f"{PY} idem_test.py --hl {HL}{extra} --goal-offset {G} --eval-seed 1001 --episodes 30 --tag {t}",
                    dp, done=f"{R}/idem/{t}/result.json", prio=0.9)
print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4, 5, 6], per_gpu=int(kw.get("per_gpu", 3)), cpu_slots=4, min_free_mb=6000,
                      log_dir=f"{V}/logs/dag_v2_pm"), indent=1))
