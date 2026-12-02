#!/usr/bin/env python3
"""Build the job DAG for the multi-seed simulation study (paper Sec. V).

Per domain (Push-T, Cube) and high-level seed h in {0, 1, 2}:
  train f_H (h > 0) -> round-0 practice with the HWM planner (600 train-split episodes)
  -> Phi from agent data, Phi from 100k demonstrator pairs, low level adapted on agent data
  -> Alg. 1 routing on round 0 -> round-1 practice with the routed planner -> routing on round 1
  -> refit the selected level(s) on R0+R1 -> final planner ("ours1").
Held-out evaluation: each method x G in {25, 50, 100, 150} x eval seeds {111, 123, 222, 333, 444}, 50 episodes each.
Runs that already exist (h = 0, eval seeds 111/123/222) are skipped by dag.py.
Usage: python3 plan_multiseed.py > plan.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
EVAL_SEEDS = [111, 123, 222, 333, 444]
GS = [25, 50, 100, 150]
PRACTICE_G = [50, 100, 150]
R0_SEEDS = [1001, 1002, 1003, 1004]
R1_SEEDS = [1101, 1102, 1103, 1104]
THREADS = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
DOMS = {
    "pusht": dict(py=os.environ.get("LEWM_PY", "python"), ev="run_eval.py", nt="", mm="",
                  env={"AIL_DOMAIN": "pusht", **THREADS}, hl_args="--steps 30000 --stop-at 8000"),
    "cube": dict(py=f"{W}/envs/ail/bin/python", ev="run_eval_cube.py", nt="nt", mm=" --min-move 0.05",
                 env={"AIL_DOMAIN": "cube", "MUJOCO_GL": "egl", **THREADS}, hl_args="--steps 10000"),
}
# tags already used for h = 0 (keeps old and new eval seeds in the same analysis group)
H0_TAGS = {
    "pusht": dict(hier="hier", hierPhiExp="hierPhiExp100k", hierPhi="hierPhi", hierL1ft="hierL1ft",
                  hierL1ftPhi="hierL1ftPhi0", hierL1ftExp="hierL1ftExp"),
    "cube": dict(hier="nthier", hierPhiExp="nthierPhiExp100k", hierPhi="nthierPhi", hierL1ft="nthierL1ft",
                 hierL1ftPhi="nthierL1ftPhi0", flatL1ft="ntflatL1ft"),
}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, env=None):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=env or {}))
    return name


for dom, c in DOMS.items():
    R = f"{W}/runs/{dom}"
    py, ev, nt, mm, env = c["py"], c["ev"], c["nt"], c["mm"], c["env"]

    def evals(tagbase, mode, flags, deps, prio):
        for G in GS:
            for s in EVAL_SEEDS:
                tag = f"{tagbase}_G{G}_full_s{s}"
                job(f"{dom}:{tag}", f"{py} {ev} --mode {mode} --goal-offset {G} --episodes 50 --eval-seed {s}{mm} {flags} --tag {tag}",
                    deps, done=f"{R}/eval/{tag}/result.json", prio=prio, env=env)

    evals(f"{nt}flat", "flat", "", [], 6)
    if dom == "cube":
        evals("ntflatL1ftExp", "flat", f"--wm-dir {R}/l1ft/l1ft_expert_only", [], 6)
    for h in (0, 1, 2):
        hlname = "hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}"
        HL = f"{R}/hl/{hlname}/hl_final.pt"
        pre = "" if h == 0 else f"h{h}_"
        j_hl = None
        if h > 0:
            j_hl = job(f"{dom}:h{h}:train_hl",
                       f"{py} train_hl.py --name {hlname} --seed {h} {c['hl_args']} && cp {R}/hl/{hlname}/hl.pt {HL}",
                       done=HL, prio=0, env=env)
        r0 = [f"{pre}hier_G{G}_full_s{s}_train" for G in PRACTICE_G for s in R0_SEEDS]
        j_r0 = []
        if h > 0:
            for tag, (G, s) in zip(r0, [(G, s) for G in PRACTICE_G for s in R0_SEEDS]):
                j_r0.append(job(f"{dom}:{tag}", f"{py} {ev} --mode hier --split train --goal-offset {G} --episodes 50 --eval-seed {s} --hl {HL} --tag {tag}",
                                [j_hl], done=f"{R}/eval/{tag}/result.json", prio=1, env=env))
        r0s = " ".join(r0)
        PHI0, PHIX, L10 = f"{R}/phi/{pre}phi_r0/phi.pt", f"{R}/phi/{pre}phiExp_n100k/phi.pt", f"{R}/l1ft/{pre}l1ft_r0"
        j_phi = j_phix = j_l1 = None
        if h > 0:
            j_phi = job(f"{dom}:h{h}:phi_r0", f"{py} train_phi.py --name h{h}_phi_r0 --hindsight --runs {r0s}",
                        j_r0, done=PHI0, prio=2, env=env)
            j_phix = job(f"{dom}:h{h}:phiExp", f"{py} train_phi.py --name h{h}_phiExp_n100k --hindsight --source expert --n-expert 100000 --hl {HL}",
                         [j_hl], done=PHIX, prio=2, env=env)
            j_l1 = job(f"{dom}:h{h}:l1ft_r0", f"{py} finetune_l1.py --name h{h}_l1ft_r0 --runs {r0s}",
                       j_r0, done=f"{L10}/weights.pt", prio=2, env=env)
        ROUTE0 = f"{R}/route/h{h}_r0.json"
        j_route0 = job(f"{dom}:h{h}:route_r0", f"{py} route.py --eval-dir {R}/eval --runs {r0s} --out {ROUTE0}",
                       j_r0, gpu=False, done=ROUTE0, prio=2, env=env)
        tagname = (lambda m: H0_TAGS[dom][m]) if h == 0 else (lambda m, h=h: f"h{h}_{nt}{m}")
        evals(tagname("hier"), "hier", f"--hl {HL}", [j_hl], 4)
        evals(tagname("hierPhiExp"), "hier", f"--hl {HL} --phi {PHIX}", [j_hl, j_phix], 4)
        evals(tagname("hierPhi"), "hier", f"--hl {HL} --phi {PHI0}", [j_hl, j_phi], 4)
        evals(tagname("hierL1ft"), "hier", f"--hl {HL} --wm-dir {L10}", [j_hl, j_l1], 4)
        evals(tagname("hierL1ftPhi"), "hier", f"--hl {HL} --wm-dir {L10} --phi {PHI0}", [j_hl, j_l1, j_phi], 4)
        if dom == "pusht":
            evals(tagname("hierL1ftExp"), "hier", f"--hl {HL} --wm-dir {R}/l1ft/l1ft_expert_only", [j_hl], 5)
        else:
            evals(tagname("flatL1ft"), "flat", f"--wm-dir {L10}", [j_l1], 5)
        r1 = [f"h{h}_r1_G{G}_full_s{s}_train" for G in PRACTICE_G for s in R1_SEEDS]
        j_r1 = []
        for tag, (G, s) in zip(r1, [(G, s) for G in PRACTICE_G for s in R1_SEEDS]):
            j_r1.append(job(f"{dom}:{tag}",
                            f"{py} dyncmd.py --route {ROUTE0} --phi {PHI0} --l1 {L10} -- {py} {ev} --mode hier --split train "
                            f"--goal-offset {G} --episodes 50 --eval-seed {s} --hl {HL} --tag {tag}",
                            [j_route0, j_phi, j_l1], done=f"{R}/eval/{tag}/result.json", prio=3, env=env))
        r1s = " ".join(r1)
        ROUTE1, FINAL = f"{R}/route/h{h}_r1.json", f"{R}/route/h{h}_final.json"
        j_route1 = job(f"{dom}:h{h}:route_r1", f"{py} route.py --eval-dir {R}/eval --runs {r1s} --out {ROUTE1}",
                       j_r1, gpu=False, done=ROUTE1, prio=3, env=env)
        j_refit = job(f"{dom}:h{h}:refit",
                      f"{py} refit.py --py {py} --route0 {ROUTE0} --route1 {ROUTE1} --phi0 {PHI0} --l10 {L10} --runs0 {r0s} "
                      f"--runs1 {r1s} --phi-name h{h}_phi_r01 --l1-name h{h}_l1ft_r01 --runs-root {R} --out {FINAL}",
                      [j_route1], done=FINAL, prio=3, env=env)
        for G in GS:
            for s in EVAL_SEEDS:
                tag = f"h{h}_{nt}ours1_G{G}_full_s{s}"
                job(f"{dom}:{tag}", f"{py} dyncmd.py --final {FINAL} -- {py} {ev} --mode hier --goal-offset {G} --episodes 50 "
                    f"--eval-seed {s}{mm} --hl {HL} --tag {tag}", [j_hl, j_refit], done=f"{R}/eval/{tag}/result.json", prio=4, env=env)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=6, cpu_slots=8, log_dir=f"{W}/logs/dag_multiseed"), indent=1))
