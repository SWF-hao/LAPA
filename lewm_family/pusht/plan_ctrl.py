#!/usr/bin/env python3
"""DAgger control for Alg. 1 round 2 (H4): same amount of practice data, but all of it collected by the round-0 planner.

Per domain and high-level seed h: 600 more round-0 practice episodes (train split, eval seeds 1005-1008, the same
HWM-style planner and settings as R0), then refit the level(s) that round-0 routing selected on R0 + R0' (1,200
episodes, as many as R0 + R1 behind "ours1"), then evaluate on the held-out tasks exactly like ours1 (tag ctrl2x).
ours1 vs. ctrl2x separates re-collection by the current planner from the amount of data.
refit.py is reused with --route1 = the round-0 routing file, so it refits the round-0 levels on R0 + R0'.
Usage: python3 plan_ctrl.py > plan_ctrl.json; python3 dag.py plan_ctrl.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
EVAL_SEEDS = [111, 123, 222, 333, 444]
GS = [25, 50, 100, 150]
PRACTICE_G = [50, 100, 150]
R0_SEEDS = [1001, 1002, 1003, 1004]
R0X_SEEDS = [1005, 1006, 1007, 1008]
THREADS = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
DOMS = {
    "pusht": dict(py=os.environ.get("LEWM_PY", "python"), ev="run_eval.py", nt="", mm="",
                  env={"AIL_DOMAIN": "pusht", **THREADS}),
    "cube": dict(py=f"{W}/envs/ail/bin/python", ev="run_eval_cube.py", nt="nt", mm=" --min-move 0.05",
                 env={"AIL_DOMAIN": "cube", "MUJOCO_GL": "egl", **THREADS}),
}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, env=None):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=env or {}))
    return name


for dom, c in DOMS.items():
    R = f"{W}/runs/{dom}"
    py, ev, nt, mm, env = c["py"], c["ev"], c["nt"], c["mm"], c["env"]
    for h in (0, 1, 2):
        HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
        pre = "" if h == 0 else f"h{h}_"
        r0 = [f"{pre}hier_G{G}_full_s{s}_train" for G in PRACTICE_G for s in R0_SEEDS]
        r0x = [f"{pre}hier_G{G}_full_s{s}_train" for G in PRACTICE_G for s in R0X_SEEDS]
        j_r0x = [job(f"{dom}:{tag}", f"{py} {ev} --mode hier --split train --goal-offset {G} --episodes 50 --eval-seed {s} "
                     f"--hl {HL} --tag {tag}", done=f"{R}/eval/{tag}/result.json", prio=1, env=env)
                 for tag, (G, s) in zip(r0x, [(G, s) for G in PRACTICE_G for s in R0X_SEEDS])]
        ROUTE0, FINAL = f"{R}/route/h{h}_r0.json", f"{R}/route/h{h}_final_ctrl2x.json"
        j_refit = job(f"{dom}:h{h}:refit_ctrl2x",
                      f"{py} refit.py --py {py} --route0 {ROUTE0} --route1 {ROUTE0} --phi0 {R}/phi/{pre}phi_r0/phi.pt "
                      f"--l10 {R}/l1ft/{pre}l1ft_r0 --runs0 {' '.join(r0)} --runs1 {' '.join(r0x)} "
                      f"--phi-name h{h}_phi_r00x --l1-name h{h}_l1ft_r00x --runs-root {R} --out {FINAL}",
                      j_r0x, done=FINAL, prio=2, env=env)
        for G in GS:
            for s in EVAL_SEEDS:
                tag = f"h{h}_{nt}ctrl2x_G{G}_full_s{s}"
                job(f"{dom}:{tag}", f"{py} dyncmd.py --final {FINAL} -- {py} {ev} --mode hier --goal-offset {G} --episodes 50 "
                    f"--eval-seed {s}{mm} --hl {HL} --tag {tag}", [j_refit], done=f"{R}/eval/{tag}/result.json",
                    prio=3 if G >= 100 else 4, env=env)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=4, cpu_slots=8, log_dir=f"{W}/logs/dag_ctrl"), indent=1))
