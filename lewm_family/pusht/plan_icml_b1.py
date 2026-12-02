#!/usr/bin/env python3
"""ICML extension, batch 1 (Push-T, three high-level seeds, same 250 held-out tasks per G as the paper).

(A) Relabelled high level (HIRO-style): f_H fine-tuned on round-0 practice segments (z_t, enc(a*)) -> z_real;
    the planner commands and predicts with it (no Phi).            eval tag h{h}_hierRelabel, G in {25,50,100,150}
(B) Controller strength: the same hierarchy with a weak low-level CEM (50 samples, 10 iters, 5 elites).
    Round-0 practice with the weak controller (600 episodes) -> Phi_low. Transfer matrix
    {Phi_low, Phi_full} x {weak, full controller}.                 tags h{h}_lowhier*, h{h}_hierPhiLow, lowflat
(C) Phi ablations on the round-0 data: one member, no hindsight pairs, direct (non-residual) prediction.
                                                                   tags h{h}_hierPhiAbl{Single,NoHind,Direct}
Usage: python3 plan_icml_b1.py > ../../logs/plan_icml_b1.json && python3 dag.py ../../logs/plan_icml_b1.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/pusht"
PY = os.environ.get("LEWM_PY", "python")
ENV = {"AIL_DOMAIN": "pusht", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
EVAL_SEEDS = [111, 123, 222, 333, 444]
PRACTICE_G = [50, 100, 150]
R0_SEEDS = [1001, 1002, 1003, 1004]
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=ENV))
    return name


def evals(tagbase, flags, deps, Gs, low="full", mode="hier", prio=5):
    for G in Gs:
        for s in EVAL_SEEDS:
            tag = f"{tagbase}_G{G}_{low}_s{s}"
            job(f"b1:{tag}", f"{PY} run_eval.py --mode {mode} --low {low} --goal-offset {G} --episodes 50 "
                f"--eval-seed {s} {flags} --tag {tag}", deps, done=f"{R}/eval/{tag}/result.json", prio=prio)


evals("lowflat", "", [], PRACTICE_G, low="low", mode="flat", prio=6)
for h in (0, 1, 2):
    hlname = "hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}"
    HL = f"{R}/hl/{hlname}/hl_final.pt"
    pre = "" if h == 0 else f"h{h}_"
    r0 = " ".join(f"{pre}hier_G{G}_full_s{s}_train" for G in PRACTICE_G for s in R0_SEEDS)
    PHI0 = f"{R}/phi/{pre}phi_r0/phi.pt"

    # (A) relabelled high level
    RL = f"{R}/hl/h{h}_hlRelabel_r0/hl_final.pt"
    j_rl = job(f"b1:h{h}:relabel", f"{PY} train_hl_relabel.py --name h{h}_hlRelabel_r0 --hl {HL} --runs {r0} --seed {h}",
               done=f"{R}/hl/h{h}_hlRelabel_r0/report.json", prio=0)
    evals(f"h{h}_hierRelabel", f"--hl {RL}", [j_rl], [25, 50, 100, 150], prio=2)

    # (B) controller strength
    low_r0 = [f"h{h}_lowhier_G{G}_low_s{s}_train" for G in PRACTICE_G for s in R0_SEEDS]
    j_p = []
    for tag, (G, s) in zip(low_r0, [(G, s) for G in PRACTICE_G for s in R0_SEEDS]):
        j_p.append(job(f"b1:{tag}", f"{PY} run_eval.py --mode hier --low low --split train --goal-offset {G} --episodes 50 "
                       f"--eval-seed {s} --hl {HL} --tag {tag}", done=f"{R}/eval/{tag}/result.json", prio=1))
    PHIL = f"{R}/phi/h{h}_phi_low_r0/phi.pt"
    j_phil = job(f"b1:h{h}:phi_low", f"{PY} train_phi.py --name h{h}_phi_low_r0 --hindsight --runs {' '.join(low_r0)}",
                 j_p, done=PHIL, prio=1)
    evals(f"h{h}_lowhier", f"--hl {HL}", [], PRACTICE_G, low="low", prio=3)
    evals(f"h{h}_lowhierPhiLow", f"--hl {HL} --phi {PHIL}", [j_phil], PRACTICE_G, low="low", prio=3)
    evals(f"h{h}_lowhierPhiFull", f"--hl {HL} --phi {PHI0}", [], PRACTICE_G, low="low", prio=3)
    evals(f"h{h}_hierPhiLow", f"--hl {HL} --phi {PHIL}", [j_phil], PRACTICE_G, prio=4)

    # (C) Phi ablations
    for key, flags in (("Single", "--hindsight --members 1"), ("NoHind", ""), ("Direct", "--hindsight --no-residual")):
        P = f"{R}/phi/h{h}_phiAbl{key}/phi.pt"
        j = job(f"b1:h{h}:phiAbl{key}", f"{PY} train_phi.py --name h{h}_phiAbl{key} {flags} --seed {h} --runs {r0}",
                done=P, prio=0)
        evals(f"h{h}_hierPhiAbl{key}", f"--hl {HL} --phi {P}", [j], [100, 150], prio=5)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=6, cpu_slots=8, log_dir=f"{W}/logs/dag_icml_b1"), indent=1))
