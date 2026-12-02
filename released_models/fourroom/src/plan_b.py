#!/usr/bin/env python3
"""Plan v2 of the agent-in-the-loop study on the official FourRoom H-JEPA: batched runner (ail_run_b.py, one World
of 25 tasks per shard, the official eval.chunk_size=25 mode), evaluation on E75 (the official task distribution).

Reused from plan v1 (runs/): round-0 practice r0 (P75/P100 shards 0-3, per-task runner, same planner), the extra
round-0 practice r0x of seed 42, and the models trained on them (runs/models/h*/).
Per model seed h (42, 43, 44), evaluation = 100 held-out E75 tasks, all conditions on the same tasks and solver seeds:
  hier     official planner                                  phi      + Phi trained on the agent's round-0 practice
  phidemo  + Phi trained on 100k demonstrator transitions    l1       + level-1 model adapted on agent data
  both     Phi + level-1 (agent data)                        l1demo   + level-1 adapted on demonstrator data
  r2       Alg. 1 after a second practice round (r1) with the routed round-1 planner
  cx       control: the round-1 levels refit on r0 + r0x (as much round-0 data, no re-collection)
  flat     official flat LeWM
Usage: python3 plan_b.py > ../plan_b.json; python3 dag.py ../plan_b.json
"""
import os
import json

A = os.environ.get("LAPA_RELEASED_ROOT", ".")
SRC, R, RB, DEMO = f"{A}/src", f"{A}/runs", f"{A}/runs_b", f"{A}/demo"
ENV = f"source {A}/env.sh && cd $REPO/h_jepa && "
PY = "$PY -u"
SETS = {"E75": 210, "E100": 280, "P75": 210, "P100": 280}
SB = 5
LEWM = {h: f"{A}/dl/fourroom_lewm/seed{h}/fourroom_lewm_object.ckpt" for h in (42, 43, 44)}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=ENV + cmd, deps=list(deps), gpu=gpu, done=done, prio=prio))
    return name


def run(h, cond, s, k, extra, deps, prio):
    out = f"{RB}/h{h}/{cond}/{s}_{k:02d}"
    job(f"h{h}:{cond}:{s}:{k}", f"{PY} {SRC}/ail_run_b.py --tasks {A}/tasks/{s}/shard_{k:02d}.pt --seed-model {h} "
        f"--budget {SETS[s]} --solver-seed {42 + 25 * k} --solver-batch {SB} --out {out} {extra}", deps, True,
        f"{out}/DONE", prio)
    return out


for h in (42, 43, 44):
    M = f"{R}/models/h{h}"
    dtrain = f"{DEMO}/train_{h}.npz"
    r0 = [f"{R}/h{h}/r0/{s}_{k:02d}" for s in ("P75", "P100") for k in range(4)]
    job(f"h{h}:route_r0", f"{PY} {SRC}/route.py --runs {' '.join(r0)} --tau-file {M}/tau.json --out {M}/route_r0.json",
        [], False, f"{M}/route_r0.json", 0)
    job(f"h{h}:phi_r0", f"{PY} {SRC}/train_phi.py --runs {' '.join(r0)} --out {M}/r0_phi", [], True, f"{M}/r0_phi/phi.pt", 0)
    job(f"h{h}:l1_r0", f"{PY} {SRC}/finetune_l1.py --model-seed {h} --runs {' '.join(r0)} --demo {dtrain} --out {M}/r0_l1",
        [], True, f"{M}/r0_l1/level1.pt", 0)
    job(f"h{h}:phi_demo", f"{PY} {SRC}/train_phi.py --demo {dtrain} --out {M}/demo_phi", [], True, f"{M}/demo_phi/phi.pt", 0)
    job(f"h{h}:l1_demo", f"{PY} {SRC}/finetune_l1.py --model-seed {h} --source demo --demo {dtrain} --out {M}/demo_l1",
        [], True, f"{M}/demo_l1/level1.pt", 0)
    job(f"h{h}:final_r1", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r0.json --runs {' '.join(r0)} "
        f"--demo {dtrain} --name {M}/r0 --out {M}/final_r1.json",
        [f"h{h}:route_r0", f"h{h}:phi_r0", f"h{h}:l1_r0"], False, f"{M}/final_r1.json", 0)
    conds = {"hier": ("", [], 1),
             "phi": (f"--phi {M}/r0_phi/phi.pt", [f"h{h}:phi_r0"], 1),
             "phidemo": (f"--phi {M}/demo_phi/phi.pt", [f"h{h}:phi_demo"], 2),
             "both": (f"--phi {M}/r0_phi/phi.pt --l1 {M}/r0_l1/level1.pt", [f"h{h}:phi_r0", f"h{h}:l1_r0"], 3),
             "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"h{h}:l1_r0"], 3),
             "l1demo": (f"--l1 {M}/demo_l1/level1.pt", [f"h{h}:l1_demo"], 6)}
    for c, (extra, deps, pr) in conds.items():
        for k in range(4):
            run(h, c, "E75", k, extra, deps, pr)
    # round 1 practice with the routed planner -> routing -> refit on r0 + r1 -> round 2
    r1 = [run(h, "r1", s, k, f"--final {M}/final_r1.json", [f"h{h}:final_r1"], 4) for s in ("P75", "P100") for k in range(8, 12)]
    r1_jobs = [f"h{h}:r1:{s}:{k}" for s in ("P75", "P100") for k in range(8, 12)]
    job(f"h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json --out {M}/route_r1.json",
        r1_jobs + [f"h{h}:route_r0"], False, f"{M}/route_r1.json", 4)
    job(f"h{h}:final_r2", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r1.json --route-prev {M}/route_r0.json "
        f"--phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt --runs {' '.join(r0 + r1)} --demo {dtrain} "
        f"--name {M}/r01 --out {M}/final_r2.json", [f"h{h}:route_r1", f"h{h}:final_r1"], True, f"{M}/final_r2.json", 4)
    # re-collection control: as much extra round-0 data instead of round-1 data
    if h == 42:
        r0x, r0x_jobs = [f"{R}/h{h}/r0x/{s}_{k:02d}" for s in ("P75", "P100") for k in range(4, 8)], []
    else:
        r0x = [run(h, "r0x", s, k, "", [], 5) for s in ("P75", "P100") for k in range(4, 8)]
        r0x_jobs = [f"h{h}:r0x:{s}:{k}" for s in ("P75", "P100") for k in range(4, 8)]
    job(f"h{h}:final_cx", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r0.json --runs {' '.join(r0 + r0x)} "
        f"--demo {dtrain} --name {M}/r00x --out {M}/final_cx.json", [f"h{h}:route_r0"] + r0x_jobs, True,
        f"{M}/final_cx.json", 5)
    for c, fin, pr in (("r2", "final_r2", 4), ("cx", "final_cx", 5)):
        for k in range(4):
            run(h, c, "E75", k, f"--final {M}/{fin}.json", [f"h{h}:{fin}"], pr)
    for k in range(4):
        out = f"{RB}/h{h}/flat/E75_{k:02d}"
        job(f"h{h}:flat:E75:{k}", f"{PY} eval.py --config-name fourroom_flat eval.num_eval=25 eval.chunk_size=null "
            f"solver.batch_size=5 eval.eval_budget=210 policy={LEWM[h]} load_eval_trajs_path={A}/tasks/E75/shard_{k:02d}.pt "
            f"output.dir={out} solver.seed={42 + 25 * k}", [], True, f"{out}/metrics.yaml", 7)
print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4], per_gpu=1, cpu_slots=8, log_dir=f"{A}/logs/dag_b"), indent=1))
