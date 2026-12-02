#!/usr/bin/env python3
"""ICML extension, batch 3 (Cube, three high-level seeds): Alg. 1 rounds 3-4 under the re-set rule rho_H = 5%.

Rounds 1-2 are unchanged on Cube (competence share 0.6-3.5% < 5%: low level only). From round 3 on, the low level has
improved and competence failures reach 4.6-14.6% of failures, so the rule also refits Phi:
  round 3 ("ours2b"): attribution of R2 with rho_H = 0.05; if it fires the high level, Phi is trained on R0..R2 and
                      added to the existing round-3 low level (l1ft_r012, same data); otherwise ours2b = ours2.
  round 4 ("ours3b"): practice R3b with the round-3 planner (re-collected only if it changed), attribution, refit of
                      the selected levels on R0..R2 + R3b.
Counterfactual for H3 at every round: the existing round-k planner + Phi on the same data (h{h}_ntours{k}Phi).
Usage: python3 plan_icml_b3_cube.py > ../../logs/plan_icml_b3.json && python3 dag.py ../../logs/plan_icml_b3.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/cube"
PY = f"{W}/envs/ail/bin/python"
EV = "run_eval_cube.py"
ENV = {"AIL_DOMAIN": "cube", "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
GS = [25, 50, 100, 150]
PRACTICE_G = [50, 100, 150]
EVAL_SEEDS = [111, 123, 222, 333, 444]
RHO = 0.05
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=ENV))
    return name


def evals(tag, final, HL, deps, prio):
    for G in GS:
        for s in EVAL_SEEDS:
            t = f"{tag}_G{G}_full_s{s}"
            job(f"b3:{t}", f"{PY} dyncmd.py --final {final} -- {PY} {EV} --mode hier --goal-offset {G} --episodes 50 "
                f"--eval-seed {s} --min-move 0.05 --hl {HL} --tag {t}", deps, done=f"{R}/eval/{t}/result.json",
                prio=prio if G >= 100 else prio + 1)


def ptags(h, k, suffix=""):
    pre = "" if h == 0 else f"h{h}_"
    seeds = [1001 + 100 * k + i for i in range(4)]
    if k == 0:
        return [f"{pre}hier_G{G}_full_s{s}_train" for G in PRACTICE_G for s in seeds]
    return [f"h{h}_r{k}{suffix}_G{G}_full_s{s}_train" for G in PRACTICE_G for s in seeds]


open_mk = f"{W}/src/pusht/mk_final.py"
for h in (0, 1, 2):
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    R012 = " ".join(ptags(h, 0) + ptags(h, 1) + ptags(h, 2))
    R0123 = " ".join(ptags(h, 0) + ptags(h, 1) + ptags(h, 2) + ptags(h, 3))
    # counterfactual: existing round-3 / round-4 planners + Phi on the same data
    for k, runs, l1 in ((2, R012, f"{R}/l1ft/h{h}_l1ft_r012"), (3, R0123, f"{R}/l1ft/h{h}_l1ft_r0123")):
        sfx = "".join(str(i) for i in range(k + 1))
        P = f"{R}/phi/h{h}_phi_r{sfx}/phi.pt"
        jp = job(f"b3:h{h}:phi_r{sfx}", f"{PY} train_phi.py --name h{h}_phi_r{sfx} --hindsight --runs {runs}", done=P, prio=0)
        F = f"{R}/route/h{h}_final{k}_plusphi.json"
        jf = job(f"b3:h{h}:final{k}_plusphi", f"python3 -c \"import json;json.dump(dict(phi='{P}',l1='{l1}'),open('{F}','w'))\"",
                 [jp], gpu=False, done=F, prio=0)
        evals(f"h{h}_ntours{k}Phi", F, HL, [jf], 2)
    # rule-consistent round 3 under rho_H = 5%
    ROUTE2 = f"{R}/route/h{h}_r2_rho5.json"
    jr2 = job(f"b3:h{h}:route_r2", f"{PY} route.py --eval-dir {R}/eval --runs {' '.join(ptags(h, 2))} --rho-h {RHO} --out {ROUTE2}",
              gpu=False, done=ROUTE2, prio=0)
    F2B = f"{R}/route/h{h}_final2_rho5.json"
    jf2 = job(f"b3:h{h}:final2b", f"{PY} {open_mk} {ROUTE2} {R}/l1ft/h{h}_l1ft_r012 h{h}_phi_r012 {F2B} {R012}",
              [jr2, f"b3:h{h}:phi_r012"], done=F2B, prio=0)
    evals(f"h{h}_ntours2b", F2B, HL, [jf2], 3)
    # round-3 practice with the round-3 planner of the new rule, then attribution and refit on R0..R2 + R3b
    r3b = ptags(h, 3, "b")
    jp3 = [job(f"b3:{t}", f"{PY} dyncmd.py --final {F2B} -- {PY} {EV} --mode hier --split train --goal-offset {G} "
               f"--episodes 50 --eval-seed {s} --hl {HL} --tag {t}", [jf2], done=f"{R}/eval/{t}/result.json", prio=1)
           for t, (G, s) in zip(r3b, [(G, 1301 + i) for G in PRACTICE_G for i in range(4)])]
    ROUTE3 = f"{R}/route/h{h}_r3b_rho5.json"
    jr3 = job(f"b3:h{h}:route_r3", f"{PY} route.py --eval-dir {R}/eval --runs {' '.join(r3b)} --rho-h {RHO} --out {ROUTE3}",
              jp3, gpu=False, done=ROUTE3, prio=1)
    F3B = f"{R}/route/h{h}_final3_rho5.json"
    allr = " ".join(ptags(h, 0) + ptags(h, 1) + ptags(h, 2) + r3b)
    jf3 = job(f"b3:h{h}:refit3", f"{PY} refit_k.py --py {PY} --prev {F2B} --route {ROUTE3} --runs {allr} "
              f"--phi-name h{h}_phi_r0123b --l1-name h{h}_l1ft_r0123b --runs-root {R} --out {F3B}", [jr3], done=F3B, prio=1)
    evals(f"h{h}_ntours3b", F3B, HL, [jf3], 3)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=3, max_gpu_procs=11, cpu_slots=6,
                      log_dir=f"{W}/logs/dag_icml_b3"), indent=1))
