#!/usr/bin/env python3
"""TwoRoom, stage A: encode the dataset with the frozen LeWM-TwoRoom encoder (8 shards), train three HWM-style
high levels (seeds 0-2), and run a small pilot (flat and hierarchical planners, 50 held-out tasks per G) to choose
the goal offsets and the non-trivial-task filter before the full study.
Usage: python3 plan_tworoom_setup.py <min_move_px> > plan.json; python3 dag.py plan.json
"""
import os
import json
import sys

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/tworoom"
D = f"{W}/data/tworoom"
PY = os.environ.get("LEWM_PY", "python")
ENV = {"AIL_DOMAIN": "tworoom", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
MM = float(sys.argv[1]) if len(sys.argv) > 1 else 32.0
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=list(deps), gpu=gpu, done=done, prio=prio, env=ENV))
    return name


shards = [job(f"tworoom:encode{k}", f"{PY} encode_cache.py --shard {k} --nshards 8 --out {D}/cache/shard_{k}.npz",
              done=f"{D}/cache/shard_{k}.npz", prio=0) for k in range(8)]
hls = []
for h in (0, 1, 2):
    name = "hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}"
    hls.append(job(f"tworoom:train_hl_h{h}", f"{PY} train_hl.py --name {name} --seed {h} --steps 10000 && "
                   f"cp {R}/hl/{name}/hl.pt {R}/hl/{name}/hl_final.pt", shards, done=f"{R}/hl/{name}/hl_final.pt", prio=1))
HL = f"{R}/hl/hl_k5_u8_m3/hl_final.pt"
for G in (25, 50, 100):
    for mode, deps in (("flat", shards[:1]), ("hier", hls[:1])):
        tag = f"pilot_{mode}_G{G}_full_s111"
        job(f"tworoom:{tag}", f"{PY} run_eval_tworoom.py --mode {mode} --goal-offset {G} --episodes 50 --eval-seed 111 "
            f"--min-move {MM} " + (f"--hl {HL} " if mode == "hier" else "") + f"--tag {tag}",
            deps, done=f"{R}/eval/{tag}/result.json", prio=2)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=2, max_gpu_procs=14, cpu_slots=4,
                      log_dir=f"{W}/logs/dag_tworoom_setup"), indent=1))
