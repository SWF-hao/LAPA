#!/usr/bin/env python3
"""Further rounds of Alg. 1 (practice rounds 2 and 3) for the iteration curve.

Round k >= 2, per domain and high-level seed h: 600 train-split practice episodes with the planner left by round k-1
(round 1's is route/h{h}_final.json, evaluated as "ours1"), attribution and routing of those segments, refit of the
selected level(s) on all practice data R0..Rk (unselected levels keep their model), and held-out evaluation exactly
like ours1 (tag ours{k}). Practice eval seeds: round k uses 1001 + 100k .. 1004 + 100k.
Usage: python3 plan_rounds.py [max_round] > plan_rounds.json; python3 dag.py plan_rounds.json
"""
import os
import json
import sys

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
EVAL_SEEDS = [111, 123, 222, 333, 444]
GS = [25, 50, 100, 150]
PRACTICE_G = [50, 100, 150]
MAX_ROUND = int(sys.argv[1]) if len(sys.argv) > 1 else 3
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


def practice_tags(h, k):
    pre = "" if h == 0 else f"h{h}_"
    seeds = [1001 + 100 * k + i for i in range(4)]
    if k == 0:
        return [f"{pre}hier_G{G}_full_s{s}_train" for G in PRACTICE_G for s in seeds]
    return [f"h{h}_r{k}_G{G}_full_s{s}_train" for G in PRACTICE_G for s in seeds]


for dom, c in DOMS.items():
    R = f"{W}/runs/{dom}"
    py, ev, nt, mm, env = c["py"], c["ev"], c["nt"], c["mm"], c["env"]
    for h in (0, 1, 2):
        HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
        prev_final, j_prev = f"{R}/route/h{h}_final.json", None
        for k in range(2, MAX_ROUND + 1):
            tags = practice_tags(h, k)
            j_prac = [job(f"{dom}:{tag}", f"{py} dyncmd.py --final {prev_final} -- {py} {ev} --mode hier --split train "
                          f"--goal-offset {G} --episodes 50 --eval-seed {s} --hl {HL} --tag {tag}",
                          [j_prev], done=f"{R}/eval/{tag}/result.json", prio=1, env=env)
                      for tag, (G, s) in zip(tags, [(G, 1001 + 100 * k + i) for G in PRACTICE_G for i in range(4)])]
            ROUTE = f"{R}/route/h{h}_r{k}.json"
            j_route = job(f"{dom}:h{h}:route_r{k}", f"{py} route.py --eval-dir {R}/eval --runs {' '.join(tags)} --out {ROUTE}",
                          j_prac, gpu=False, done=ROUTE, prio=1, env=env)
            all_runs = [t for kk in range(k + 1) for t in practice_tags(h, kk)]
            FINAL = f"{R}/route/h{h}_final{k}.json"
            suffix = "".join(str(kk) for kk in range(k + 1))
            j_refit = job(f"{dom}:h{h}:refit_r{k}",
                          f"{py} refit_k.py --py {py} --prev {prev_final} --route {ROUTE} --runs {' '.join(all_runs)} "
                          f"--phi-name h{h}_phi_r{suffix} --l1-name h{h}_l1ft_r{suffix} --runs-root {R} --out {FINAL}",
                          [j_route], done=FINAL, prio=1, env=env)
            for G in GS:
                for s in EVAL_SEEDS:
                    tag = f"h{h}_{nt}ours{k}_G{G}_full_s{s}"
                    job(f"{dom}:{tag}", f"{py} dyncmd.py --final {FINAL} -- {py} {ev} --mode hier --goal-offset {G} "
                        f"--episodes 50 --eval-seed {s}{mm} --hl {HL} --tag {tag}", [j_refit],
                        done=f"{R}/eval/{tag}/result.json", prio=2 if G >= 100 else 3, env=env)
            prev_final, j_prev = FINAL, j_refit

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=6, max_gpu_procs=12, cpu_slots=8,
                      log_dir=f"{W}/logs/dag_rounds"), indent=1))
