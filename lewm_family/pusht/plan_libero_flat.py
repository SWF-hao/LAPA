#!/usr/bin/env python3
"""Re-run LIBERO flat CEM with the executed-action projection (the first ntflat runs predate it).
Usage: python3 plan_libero_flat.py > ../../logs/plan_libero_flat.json && python3 dag.py ../../logs/plan_libero_flat.json"""
import os
import json
W = os.environ.get("LAPA_ROOT", ".")
PY = os.environ.get("LEWM_PY", "python")
ENV = {"AIL_DOMAIN": "libero", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
jobs = []
for G in (25, 50, 100):
    for s in (111, 123, 222, 333, 444):
        t = f"ntflat_G{G}_full_s{s}"
        jobs.append(dict(name=f"lflat:{t}", cmd=f"cd {W}/src/pusht && {PY} run_eval_libero.py --mode flat --goal-offset {G} "
                         f"--episodes 50 --eval-seed {s} --nontrivial --tag {t}", deps=[], gpu=True,
                         done=f"{W}/runs/libero/eval/{t}/result.json", prio=1, env=ENV))
print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=1, max_gpu_procs=13, cpu_slots=2,
                      log_dir=f"{W}/logs/dag_libero_flat"), indent=1))
