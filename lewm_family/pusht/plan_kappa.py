#!/usr/bin/env python3
"""Penalizing predicted misses (kappa) on Push-T for all three high-level seeds (the paper's negative result for H2 was
seed 0 only). Per seed h: kappa trained on that seed's 600 round-0 practice episodes (same recipe as kappa_r1 of seed 0:
hindsight pairs, 5 members, 4k steps), planner = HWM-style hierarchy + kappa penalty with the weight chosen on training
tasks for seed 0 (lambda = 0.3, reused unchanged). Held-out evaluation at G in {100, 150} on the 5 eval seeds.
Tags: seed 0 hierK1_G<G>_full_s<seed> (s111/123/222 exist), seeds 1-2 h<h>_hierK1_G<G>_full_s<seed>.
Low priority: runs in the GPU slots the other runners leave free (max_gpu_procs).
Usage: python3 plan_kappa.py > plan_kappa.json; python3 dag.py plan_kappa.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/pusht"
PY = os.environ.get("LEWM_PY", "python")
ENV = {"AIL_DOMAIN": "pusht", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
EVAL_SEEDS = [111, 123, 222, 333, 444]
LAMBDA = 0.3
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=list(deps), gpu=gpu, done=done, prio=prio, env=ENV))
    return name


for h in (0, 1, 2):
    pre = "" if h == 0 else f"h{h}_"
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    if h == 0:
        K, deps = f"{R}/kappa/kappa_r1/kappa.pt", []
    else:
        name = f"h{h}_kappa_r0"
        K = f"{R}/kappa/{name}/kappa.pt"
        runs = " ".join(f"{pre}hier_G{G}_full_s{s}_train" for G in (50, 100, 150) for s in (1001, 1002, 1003, 1004))
        deps = [job(f"pusht:{name}", f"{PY} train_kappa.py --name {name} --hindsight --runs {runs}", done=K, prio=1)]
    for G in (150, 100):
        for s in EVAL_SEEDS:
            tag = f"{'' if h == 0 else f'h{h}_'}hierK1_G{G}_full_s{s}"
            job(f"pusht:{tag}", f"{PY} run_eval.py --mode hier --goal-offset {G} --episodes 50 --eval-seed {s} "
                f"--hl {HL} --kappa {K} --kappa-weight {LAMBDA} --tag {tag}", deps, done=f"{R}/eval/{tag}/result.json",
                prio=2)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=4, max_gpu_procs=11, cpu_slots=4,
                      log_dir=f"{W}/logs/dag_kappa"), indent=1))
