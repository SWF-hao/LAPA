#!/usr/bin/env python3
"""Plan of the agent-in-the-loop study on the official FourRoom H-JEPA (two levels), three official model seeds.

Task sets (fresh tasks from the official generator; eval tasks are never used for practice):
  E75  : 2 room crossings, expert offset 75 steps, budget 210 (the official task distribution)   4 shards x 25
  E100 : 3 room crossings (a closed door forces a detour), offset 100, budget 280                  4 shards x 25
  P75 / P100 : practice tasks of the same two distributions, shards 0-3 round 0, 4-7 extra round-0 data for the
               re-collection control, 8-11 round 1                                                12 shards x 25
Per model seed h:
  round 0   official planner: held-out evaluation (hier) and practice r0 (+ r0x)
  updates   Phi on agent data (r0) / on 100k demonstrator pairs; level-1 adaptation on agent data / on demonstrator data;
            both levels (agent data); routing of r0 practice (rho_H = 5%, rho_L = 50%) -> round-1 planner (final_r1)
  round 1   practice r1 with the routed planner -> routing -> refit on r0 + r1 -> round 2 (final_r2)
  control   the round-1 levels refit on r0 + r0x (as much round-0 data, no re-collection) -> final_cx
  flat      the official flat LeWM (fourroom_lewm, same seed) on the evaluation sets
Usage: python3 plan_study.py > plan_study.json; python3 dag.py plan_study.json
"""
import os
import json

A = os.environ.get("LAPA_RELEASED_ROOT", ".")
SRC = f"{A}/src"
R = f"{A}/runs"
ENV = f"source {A}/env.sh && cd $REPO/h_jepa && "
PY = "$PY -u"
SETS = {"E75": 210, "E100": 280, "P75": 210, "P100": 280}
LEWM = {42: os.environ.get("LAPA_RELEASED_ROOT", ".") + "/dl/fourroom_lewm/seed42/fourroom_lewm_object.ckpt",
        43: os.environ.get("LAPA_RELEASED_ROOT", ".") + "/dl/fourroom_lewm/seed43/fourroom_lewm_object.ckpt",
        44: os.environ.get("LAPA_RELEASED_ROOT", ".") + "/dl/fourroom_lewm/seed44/fourroom_lewm_object.ckpt"}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=ENV + cmd, deps=list(deps), gpu=gpu, done=done, prio=prio))
    return name


def task(s, k):
    return f"{A}/tasks/{s}/shard_{k:02d}.pt"


def gen(s, k):
    return f"gen:{s}:{k}"     # produced by the generation runner (plan_gen.json); done file = the task file


def run(h, cond, s, k, extra, deps, prio):
    if s == "E100" and cond != "hier":
        prio += 5          # E100 is at the floor (0-3%) for the official planner: run its evaluations last
    out = f"{R}/h{h}/{cond}/{s}_{k:02d}"
    return job(f"h{h}:{cond}:{s}:{k}", f"{PY} {SRC}/ail_run.py --tasks {task(s, k)} --seed-model {h} --budget {SETS[s]} "
               f"--solver-seed {42 + 25 * k} --out {out} {extra}", deps, True, f"{out}/DONE", prio), out


# ------------------------------------------------------------------ demonstrator data (shared by the three seeds)
DEMO = f"{A}/demo"
dshards = []
for k in range(4):
    dshards.append(job(f"demo:train:{k}", f"{PY} {SRC}/demo_pairs.py --h5 {A}/dl/fourroom_tp35_d1.h5 --model-seeds 42 43 44 "
                       f"--n 100000 --per-episode 100 --shard {k} --n-shards 4 --out {DEMO}/train_s{k}_{{seed}}.npz",
                       [], True, f"{DEMO}/train_s{k}_44.npz", 2))
for h in (42, 43, 44):
    job(f"demo:train:merge:{h}", f"python3 {SRC}/merge_demo.py {DEMO}/train_{h}.npz " +
        " ".join(f"{DEMO}/train_s{k}_{h}.npz" for k in range(4)), dshards, False, f"{DEMO}/train_{h}.npz", 2)
HO = f"{A}/demo_heldout"
job("demo:heldout:collect", f"cd $REPO/scripts/data && {PY} collect_fourroom_distractors.py --config-name fourroom_tp35_d1_val "
    f"dataset_name=fourroom_heldout_demo cache_dir={HO} seed=777 num_traj=100 num_transitions=null",
    [], False, f"{HO}/fourroom_heldout_demo.h5", 3)
job("demo:heldout", f"{PY} {SRC}/demo_pairs.py --h5 {HO}/fourroom_heldout_demo.h5 --model-seeds 42 43 44 --n 10000 "
    f"--per-episode 100 --out {DEMO}/heldout_{{seed}}.npz", ["demo:heldout:collect"], True, f"{DEMO}/heldout_44.npz", 3)

# ------------------------------------------------------------------ per model seed
for h in (42, 43, 44):
    M = f"{R}/models/h{h}"
    dtrain = f"{DEMO}/train_{h}.npz"
    ev = {}
    r0, r0x, r1 = [], [], []
    for s in ("E75", "E100"):
        for k in range(4):
            n, o = run(h, "hier", s, k, "", [gen(s, k)], 1)
            ev.setdefault("hier", []).append(n)
    for s in ("P75", "P100"):
        for k in range(4):
            r0.append(run(h, "r0", s, k, "", [gen(s, k)], 1)[1])
        for k in range(4, 8):
            r0x.append(run(h, "r0x", s, k, "", [gen(s, k)], 2)[1])
    r0_jobs = [f"h{h}:r0:{s}:{k}" for s in ("P75", "P100") for k in range(4)]
    r0x_jobs = [f"h{h}:r0x:{s}:{k}" for s in ("P75", "P100") for k in range(4, 8)]
    job(f"h{h}:route_r0", f"{PY} {SRC}/route.py --runs {' '.join(r0)} --tau-file {M}/tau.json --out {M}/route_r0.json",
        r0_jobs, False, f"{M}/route_r0.json", 1)
    job(f"h{h}:phi_r0", f"{PY} {SRC}/train_phi.py --runs {' '.join(r0)} --out {M}/r0_phi", r0_jobs, True,
        f"{M}/r0_phi/phi.pt", 1)
    job(f"h{h}:l1_r0", f"{PY} {SRC}/finetune_l1.py --model-seed {h} --runs {' '.join(r0)} --demo {dtrain} --out {M}/r0_l1",
        r0_jobs + [f"demo:train:merge:{h}"], True, f"{M}/r0_l1/level1.pt", 1)
    job(f"h{h}:phi_demo", f"{PY} {SRC}/train_phi.py --demo {dtrain} --out {M}/demo_phi", [f"demo:train:merge:{h}"], True,
        f"{M}/demo_phi/phi.pt", 3)
    job(f"h{h}:l1_demo", f"{PY} {SRC}/finetune_l1.py --model-seed {h} --source demo --demo {dtrain} --out {M}/demo_l1",
        [f"demo:train:merge:{h}"], True, f"{M}/demo_l1/level1.pt", 3)
    conds = {"phi": (f"--phi {M}/r0_phi/phi.pt", [f"h{h}:phi_r0"], 2),
             "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"h{h}:l1_r0"], 2),
             "both": (f"--phi {M}/r0_phi/phi.pt --l1 {M}/r0_l1/level1.pt", [f"h{h}:phi_r0", f"h{h}:l1_r0"], 2),
             "phidemo": (f"--phi {M}/demo_phi/phi.pt", [f"h{h}:phi_demo"], 4),
             "l1demo": (f"--l1 {M}/demo_l1/level1.pt", [f"h{h}:l1_demo"], 4)}
    for c, (extra, deps, pr) in conds.items():
        for s in ("E75", "E100"):
            for k in range(4):
                run(h, c, s, k, extra, deps + [gen(s, k)], pr)
    # Alg. 1 round 1 (routed): models from round 0 as selected by route_r0
    job(f"h{h}:final_r1", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r0.json --runs {' '.join(r0)} "
        f"--demo {dtrain} --name {M}/r0 --out {M}/final_r1.json",
        [f"h{h}:route_r0", f"h{h}:phi_r0", f"h{h}:l1_r0"], False, f"{M}/final_r1.json", 2)
    for s in ("P75", "P100"):
        for k in range(8, 12):
            r1.append(run(h, "r1", s, k, f"--final {M}/final_r1.json", [f"h{h}:final_r1", gen(s, k)], 2)[1])
    r1_jobs = [f"h{h}:r1:{s}:{k}" for s in ("P75", "P100") for k in range(8, 12)]
    job(f"h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json --out {M}/route_r1.json",
        r1_jobs + [f"h{h}:route_r0"], False, f"{M}/route_r1.json", 2)
    job(f"h{h}:final_r2", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r1.json --route-prev {M}/route_r0.json "
        f"--phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt --runs {' '.join(r0 + r1)} --demo {dtrain} "
        f"--name {M}/r01 --out {M}/final_r2.json", [f"h{h}:route_r1", f"h{h}:final_r1"], True, f"{M}/final_r2.json", 2)
    job(f"h{h}:final_cx", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r0.json --runs {' '.join(r0 + r0x)} "
        f"--demo {dtrain} --name {M}/r00x --out {M}/final_cx.json", [f"h{h}:route_r0"] + r0x_jobs +
        [f"demo:train:merge:{h}"], True, f"{M}/final_cx.json", 3)
    for c, fin, dep, pr in (("r2", "final_r2", f"h{h}:final_r2", 2), ("cx", "final_cx", f"h{h}:final_cx", 3)):
        for s in ("E75", "E100"):
            for k in range(4):
                run(h, c, s, k, f"--final {M}/{fin}.json", [dep, gen(s, k)], pr)
    # flat LeWM (official flat planner and checkpoint of the same seed)
    for s in ("E75", "E100"):
        for k in range(4):
            out = f"{R}/h{h}/flat/{s}_{k:02d}"
            job(f"h{h}:flat:{s}:{k}", f"{PY} eval.py --config-name fourroom_flat eval.num_eval=25 eval.eval_budget={SETS[s]} "
                f"policy={LEWM[h]} load_eval_trajs_path={task(s, k)} output.dir={out} solver.seed={42 + 25 * k}",
                [gen(s, k)], True, f"{out}/metrics.yaml", 4 if s == "E75" else 9)

# generation jobs run in another runner (plan_gen.json): here they only wait for the task file (atomic mv)
for s, n in (("E75", 4), ("E100", 4), ("P75", 12), ("P100", 12)):
    for k in range(n):
        jobs.append(dict(name=gen(s, k), cmd=f"until [ -f {task(s, k)} ]; do sleep 30; done", deps=[], gpu=False,
                         done=task(s, k), prio=0))
print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4], per_gpu=5, cpu_slots=48, log_dir=f"{A}/logs/dag_study"), indent=1))
