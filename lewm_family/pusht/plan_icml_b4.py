#!/usr/bin/env python3
"""ICML extension, batch 4: complete the baseline columns of the main table.
  Cube: miss penalty kappa (lambda = 0.3) and relabelled high level, three seeds, all G (non-trivial tasks).
  Push-T: kappa at G in {25, 50} (the paper's kappa runs covered G = 100, 150).
Usage: python3 plan_icml_b4.py > ../../logs/plan_icml_b4.json && python3 dag.py ../../logs/plan_icml_b4.json"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
SEEDS = [111, 123, 222, 333, 444]
TH = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, env=None):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done, prio=prio, env=env))
    return name


# Cube
R, PY = f"{W}/runs/cube", f"{W}/envs/ail/bin/python"
ENV = {"AIL_DOMAIN": "cube", "MUJOCO_GL": "egl", **TH}
for h in (0, 1, 2):
    pre = "" if h == 0 else f"h{h}_"
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    r0 = " ".join(f"{pre}hier_G{G}_full_s{s}_train" for G in (50, 100, 150) for s in (1001, 1002, 1003, 1004))
    K = f"{R}/kappa/h{h}_kappa_r0/kappa.pt"
    jk = job(f"b4:cube:h{h}:kappa", f"{PY} train_kappa.py --name h{h}_kappa_r0 --hindsight --runs {r0}", done=K, prio=0, env=ENV)
    RL = f"{R}/hl/h{h}_hlRelabel_r0/hl_final.pt"
    jr = job(f"b4:cube:h{h}:relabel", f"{PY} train_hl_relabel.py --name h{h}_hlRelabel_r0 --hl {HL} --runs {r0} --seed {h}",
             done=f"{R}/hl/h{h}_hlRelabel_r0/report.json", prio=0, env=ENV)
    for G in (150, 100, 50, 25):
        for s in SEEDS:
            for tag, flags, dep in ((f"h{h}_nthierK1", f"--hl {HL} --kappa {K} --kappa-weight 0.3", jk),
                                    (f"h{h}_nthierRelabel", f"--hl {RL}", jr)):
                t = f"{tag}_G{G}_full_s{s}"
                job(f"b4:cube:{t}", f"{PY} run_eval_cube.py --mode hier --goal-offset {G} --episodes 50 --eval-seed {s} "
                    f"--min-move 0.05 {flags} --tag {t}", [dep], done=f"{R}/eval/{t}/result.json",
                    prio=2 if G >= 100 else 3, env=ENV)
# Push-T kappa at short offsets
R, PY = f"{W}/runs/pusht", os.environ.get("LEWM_PY", "python")
ENV = {"AIL_DOMAIN": "pusht", **TH}
for h in (0, 1, 2):
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    K = f"{R}/kappa/kappa_r1/kappa.pt" if h == 0 else f"{R}/kappa/h{h}_kappa_r0/kappa.pt"
    for G in (25, 50):
        for s in SEEDS:
            t = f"{'' if h == 0 else f'h{h}_'}hierK1_G{G}_full_s{s}"
            job(f"b4:pusht:{t}", f"{PY} run_eval.py --mode hier --goal-offset {G} --episodes 50 --eval-seed {s} --hl {HL} "
                f"--kappa {K} --kappa-weight 0.3 --tag {t}", done=f"{R}/eval/{t}/result.json", prio=4, env=ENV)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=2, max_gpu_procs=12, cpu_slots=4,
                      log_dir=f"{W}/logs/dag_icml_b4"), indent=1))
