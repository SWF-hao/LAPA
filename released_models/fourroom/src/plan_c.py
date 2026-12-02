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
Plan c = plan v2 plus a difficulty ladder between the official distribution and the floor set E100:
  X2_90  2 room crossings, expert offset 90, budget 250      X3_85  3 crossings (closed door), offset 85, budget 240
  (budget = 2.8 x offset rounded to 10, as for E75 and E100), 100 held-out tasks each, never used for practice;
  E100 (3 crossings, offset 100, budget 280) is probed again with the batched runner (seed 42, shard 0).
Budget variants of E75 (E75b120 / b150 / b180: budget 1.6x / 2.0x / 2.4x the expert offset, same tasks): hier, phi, both.
Priorities are in PRIO below (lower runs first); the runner (dag2.py) re-reads the plan when it changes.
Usage: python3 plan_c.py > ../plan_c.json.tmp && mv ../plan_c.json.tmp ../plan_c.json; python3 dag2.py ../plan_c.json
"""
import os
import json

A = os.environ.get("LAPA_RELEASED_ROOT", ".")
SRC, R, RB, DEMO = f"{A}/src", f"{A}/runs", f"{A}/runs_b", f"{A}/demo"
ENV = f"source {A}/env.sh && cd $REPO/h_jepa && "
PY = "$PY -u"
SETS = {"E75": 210, "E100": 280, "P75": 210, "P100": 280, "X3_85": 240, "X2_90": 250,
        "E75b120": 120, "E75b150": 150, "E75b180": 180}
# budget variants of E75: the same 100 held-out tasks and solver seeds, step budget 1.6x / 2.0x / 2.4x the expert offset
# instead of the official 2.8x (the planner's horizon schedule follows the budget, so these are real runs, not truncations)
TASKS = {"E75b120": "E75", "E75b150": "E75", "E75b180": "E75"}
TIGHT = ("E75b120", "E75b150", "E75b180")
TIGHT_CONDS = ("hier", "phi", "both")
TPRIO = {"E75b120": 1.3}   # budget 120 = one planning horizon: the probe shows the largest gain there, run it early
# difficulty ladder. Probe of X3_85 (seed 42, shard 0, 25 tasks): official 24% -> + Phi 56% (+8/-0), so X3_85 runs with
# the official distribution (all three seeds, 100 tasks), with the same conditions; X2_90 waits for its probe
LADDER = {"X3_85": ("hier", "phi", "both", "phidemo", "l1"), "X2_90": ("hier", "phi")}
LPRIO = {"X3_85": {"hier": 1, "phi": 1, "both": 1.2, "phidemo": 2, "l1": 3}, "X2_90": {"hier": 3.5, "phi": 3.5}}
# lower runs first; "probe" = seed 42, shard 0 of the ladder sets (a first look at the harder distributions)
# "both" (Phi + level 1) is what Alg. 1 selects after round 0 for all three seeds (both levels fire): it runs before the controls
PRIO = {"seedprobe": 0.8, "probe": 0.9, "probe100": 0.95, "hier": 1, "phi": 1, "both": 1.5, "phidemo": 2.5, "l1": 3, "tight": 3.4,
        "r1": 4, "r2": 4, "r0x": 5, "cx": 5, "l1demo": 6, "flat": 7}
SB = 5
LEWM = {h: f"{A}/dl/fourroom_lewm/seed{h}/fourroom_lewm_object.ckpt" for h in (42, 43, 44)}
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=ENV + cmd, deps=list(deps), gpu=gpu, done=done, prio=prio))
    return name


def run(h, cond, s, k, extra, deps, prio):
    out = f"{RB}/h{h}/{cond}/{s}_{k:02d}"
    job(f"h{h}:{cond}:{s}:{k}", f"{PY} {SRC}/ail_run_b.py --tasks {A}/tasks/{TASKS.get(s, s)}/shard_{k:02d}.pt --seed-model {h} "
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
    conds = {"hier": ("", []),
             "phi": (f"--phi {M}/r0_phi/phi.pt", [f"h{h}:phi_r0"]),
             "phidemo": (f"--phi {M}/demo_phi/phi.pt", [f"h{h}:phi_demo"]),
             "both": (f"--phi {M}/r0_phi/phi.pt --l1 {M}/r0_l1/level1.pt", [f"h{h}:phi_r0", f"h{h}:l1_r0"]),
             "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"h{h}:l1_r0"]),
             "l1demo": (f"--l1 {M}/demo_l1/level1.pt", [f"h{h}:l1_demo"])}
    for c, (extra, deps) in conds.items():
        for k in range(4):
            run(h, c, "E75", k, extra, deps, PRIO[c])
    # difficulty ladder: official planner vs + Phi (agent data) on the harder held-out sets
    for s, cs in LADDER.items():
        for c in cs:
            extra, deps = conds[c]
            for k in range(4):
                first = k == 0 and ((c in ("hier", "phi") and (h == 42 or s == "X3_85")) or (h == 42 and s == "X3_85"))   # first look per seed; all conditions for h42 on the detour set
                run(h, c, s, k, extra, deps + [f"gen:{s}:{k}"],
                    (PRIO["probe"] if h == 42 else PRIO["seedprobe"]) if first else LPRIO[s][c])
    if h == 42:
        for c in ("hier", "phi"):
            run(h, c, "E100", 0, conds[c][0], conds[c][1], PRIO["probe100"])
    # tight step budgets on the official tasks: official planner vs + Phi vs Phi + level 1 (the Alg. 1 output)
    # 18:00 UTC: E75b120 is the only 3-seed significant gain (phi +57/-26, both +59/-26): add its controls
    #   phidemo (Phi from demonstrator data: does the agent's own data matter?) and l1 (low level only)
    for c, pr in (("phidemo", 1.8), ("l1", 2.2)):
        for k in range(4):
            run(h, c, "E75b120", k, conds[c][0], conds[c][1], pr)
    for s in TIGHT:
        for c in TIGHT_CONDS:
            extra, deps = conds[c]
            for k in range(4):
                run(h, c, s, k, extra, deps, PRIO["probe"] if (h == 42 and k == 0) else TPRIO.get(s, PRIO["tight"]))
    # round 1 practice with the routed planner -> routing -> refit on r0 + r1 -> round 2
    r1 = [run(h, "r1", s, k, f"--final {M}/final_r1.json", [f"h{h}:final_r1"], PRIO["r1"]) for s in ("P75", "P100") for k in range(8, 12)]
    r1_jobs = [f"h{h}:r1:{s}:{k}" for s in ("P75", "P100") for k in range(8, 12)]
    job(f"h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json --out {M}/route_r1.json",
        r1_jobs + [f"h{h}:route_r0"], False, f"{M}/route_r1.json", PRIO["r1"])
    job(f"h{h}:final_r2", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r1.json --route-prev {M}/route_r0.json "
        f"--phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt --runs {' '.join(r0 + r1)} --demo {dtrain} "
        f"--name {M}/r01 --out {M}/final_r2.json", [f"h{h}:route_r1", f"h{h}:final_r1"], True, f"{M}/final_r2.json", PRIO["r1"])
    # re-collection control: as much extra round-0 data instead of round-1 data
    if h == 42:
        r0x, r0x_jobs = [f"{R}/h{h}/r0x/{s}_{k:02d}" for s in ("P75", "P100") for k in range(4, 8)], []
    else:
        r0x = [run(h, "r0x", s, k, "", [], PRIO["r0x"]) for s in ("P75", "P100") for k in range(4, 8)]
        r0x_jobs = [f"h{h}:r0x:{s}:{k}" for s in ("P75", "P100") for k in range(4, 8)]
    job(f"h{h}:final_cx", f"{PY} {SRC}/refit.py --model-seed {h} --route {M}/route_r0.json --runs {' '.join(r0 + r0x)} "
        f"--demo {dtrain} --name {M}/r00x --out {M}/final_cx.json", [f"h{h}:route_r0"] + r0x_jobs, True,
        f"{M}/final_cx.json", PRIO["r0x"])
    for c, fin, pr in (("r2", "final_r2", PRIO["r2"]), ("cx", "final_cx", PRIO["cx"])):
        for k in range(4):
            run(h, c, "E75", k, f"--final {M}/{fin}.json", [f"h{h}:{fin}"], pr)
            run(h, c, "X3_85", k, f"--final {M}/{fin}.json", [f"h{h}:{fin}", f"gen:X3_85:{k}"], pr)
    for k in range(4):
        out = f"{RB}/h{h}/flat/E75_{k:02d}"
        job(f"h{h}:flat:E75:{k}", f"{PY} eval.py --config-name fourroom_flat eval.num_eval=25 +eval.chunk_size=25 "
            f"solver.batch_size=5 eval.eval_budget=210 policy={LEWM[h]} load_eval_trajs_path={A}/tasks/E75/shard_{k:02d}.pt "
            f"output.dir={out} solver.seed={42 + 25 * k}", [], True, f"{out}/metrics.yaml", PRIO["flat"])
for s in LADDER:      # task files come from gen_tasks.sh (CPU, started by hand): these jobs only wait for them
    for k in range(4):
        f = f"{A}/tasks/{s}/shard_{k:02d}.pt"
        jobs.append(dict(name=f"gen:{s}:{k}", cmd=f"until [ -f {f} ]; do sleep 30; done", deps=[], gpu=False, done=f, prio=0))
# 11:00 UTC: Phi alone does not replicate on X3_85 for h43/h44 (their round-0 failures are 80% dynamics, Alg. 1 output = both);
# the decisive test of the routing is both / l1 on those seeds: run their shard 0 first
BOOST = {f"h{h}:{c}:X3_85:0" for h in (43, 44) for c in ("both", "l1")}
# 11:50 UTC: both does not fix X3_85 on h43/h44 either (16%/12%); adapted L1 shifts their residual failures to competence
# (comp 19 -> 53%, 18 -> 62%) -> the Alg. 1 answer is round 2: run the h43/h44 r1 -> r2 chain and r2 X3_85 shard 0 next
BOOST2 = {f"h{h}:{x}" for h in (43, 44) for x in [f"r1:{s}:{k}" for s in ("P75", "P100") for k in range(8, 12)]
          + ["route_r1", "final_r2", "r2:X3_85:0"]}
for j in jobs:
    if j["name"] in BOOST:
        j["prio"] = 0.7
    elif j["name"] in BOOST2:
        j["prio"] = 0.75
for j in jobs:        # free GPU memory needed to launch (other users share the cards): Phi planners 14.5 GB, others 10.4 GB
    if j["gpu"]:
        c = j["cmd"]
        j["mem_mb"] = 6000 if "ail_run_b.py" not in c and "eval.py" not in c else (
            15500 if ("--phi" in c or "--final" in c or "eval.py" in c) else 11500)
print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4], per_gpu=1, cpu_slots=8, min_free_mb=15500,
                      log_dir=f"{A}/logs/dag_c"), indent=1))
