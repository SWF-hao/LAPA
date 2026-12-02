#!/usr/bin/env python3
"""Data efficiency of Phi on Push-T (how much practice is needed?), per high-level seed h:
Phi from the first 150 or 300 of the 600 round-0 practice episodes (1 or 2 of the 4 practice seeds per G in
{50, 100, 150}), evaluated like hierPhi (Phi from all 600) on the held-out tasks at G in {100, 150}.
Low priority: runs in the GPU slots the other runners leave free (max_gpu_procs).
Usage: python3 plan_phi_eff.py > plan_phi_eff.json; python3 dag.py plan_phi_eff.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/pusht"
PY = os.environ.get("LEWM_PY", "python")
ENV = {"AIL_DOMAIN": "pusht", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
EVAL_SEEDS = [111, 123, 222, 333, 444]
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=list(deps), gpu=gpu, done=done, prio=prio, env=ENV))
    return name


for h in (0, 1, 2):
    pre = "" if h == 0 else f"h{h}_"
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    for n, seeds in ((150, [1001]), (300, [1001, 1002])):
        runs = " ".join(f"{pre}hier_G{G}_full_s{s}_train" for G in (50, 100, 150) for s in seeds)
        name = f"h{h}_phi_r0_n{n}"
        PHI = f"{R}/phi/{name}/phi.pt"
        j = job(f"pusht:{name}", f"{PY} train_phi.py --name {name} --hindsight --runs {runs}", done=PHI, prio=1)
        for G in (150, 100):
            for s in EVAL_SEEDS:
                tag = f"h{h}_hierPhiN{n}_G{G}_full_s{s}"
                job(f"pusht:{tag}", f"{PY} run_eval.py --mode hier --goal-offset {G} --episodes 50 --eval-seed {s} "
                    f"--hl {HL} --phi {PHI} --tag {tag}", [j], done=f"{R}/eval/{tag}/result.json", prio=2)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=4, max_gpu_procs=11, cpu_slots=4,
                      log_dir=f"{W}/logs/dag_phi_eff"), indent=1))
