#!/usr/bin/env python3
"""Plan for one more released model family on FourRoom (default: HWM two-level, `hwm_l2`): the same tasks, budgets,
solver seeds, practice tasks and conditions as the H-JEPA study (plan_c.py), with the batched runner throughout.

Per model seed h (42, 43, 44):
  demo     100k demonstrator windows of the training data and 10k of the held-out demonstrations, encoded by this model
  r0       round-0 practice: P75 + P100 shards 0-3 (200 episodes) with the official planner
  route_r0 / phi_r0 / l1_r0 / phi_demo / final_r1     attribution (tau fixed from r0), Phi, level-1 adaptation, routing
  evals    hier, phi, l1, both, phidemo on E75 (official distribution), X3_85 (3 rooms, closed door), E75b120 (budget 120)
  r1       round-1 practice with the routed planner (P75 + P100 shards 8-11) -> route_r1 -> final_r2 -> r2 evals
  r0x      as much extra round-0 practice (shards 4-7) -> final_cx (round-1 levels refit on r0 + r0x) -> cx evals
Usage: python3 plan_fam.py [MODEL] > ../plan_<MODEL>.json.tmp && mv ../plan_<MODEL>.json.tmp ../plan_<MODEL>.json
       python3 dag2.py ../plan_<MODEL>.json      (tmux)
"""
import os
import json
import sys

ARGS = [x for x in sys.argv[1:] if "=" not in x]
OPTS = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
MODEL = ARGS[0] if ARGS else "hwm_l2"
DEPTH = [m for m in OPTS.get("depth", "").split(",") if m]      # e.g. depth=hjepa_l3,hwm_l3 (three-level models)
DEPTH_STAGE = OPTS.get("depth_stage", "probe")                   # probe: seed 42, first shard of X3_85 and E75b120
TAG = MODEL.replace("_l2", "")                     # hwm
A = os.environ.get("LAPA_RELEASED_ROOT", ".")
SRC = f"{A}/src"
R, RB, DEMO = f"{A}/runs_{TAG}", f"{A}/runs_{TAG}_b", f"{A}/demo_{TAG}"
ENV = f"source {A}/env.sh && cd $REPO/h_jepa && "
PY = "$PY -u"
FAM = f"--model {MODEL} --env fourroom"
SETS = {"E75": 210, "P75": 210, "P100": 280, "X3_85": 240, "E75b120": 120}
TASKS = {"E75b120": "E75"}
SB = 5
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, mem=6000):
    jobs.append(dict(name=name, cmd=ENV + cmd, deps=list(deps), gpu=gpu, done=done, prio=prio, mem_mb=mem if gpu else 0))
    return name


def run(h, cond, s, k, extra, deps, prio):
    out = f"{RB}/h{h}/{cond}/{s}_{k:02d}"
    heavy = "--phi" in extra or "--final" in extra
    job(f"h{h}:{cond}:{s}:{k}", f"{PY} {SRC}/ail_run_b.py {FAM} --tasks {A}/tasks/{TASKS.get(s, s)}/shard_{k:02d}.pt "
        f"--seed-model {h} --budget {SETS[s]} --solver-seed {42 + 25 * k} --solver-batch {SB} --out {out} {extra}",
        deps, True, f"{out}/DONE", prio, 15500 if heavy else 11500)
    return out


# demonstrator windows (all seeds in one pass per shard), as for H-JEPA
for k in range(4):
    job(f"demo:train:{k}", f"{PY} {SRC}/demo_pairs.py {FAM} --h5 {A}/dl/fourroom_tp35_d1.h5 --model-seeds 42 43 44 "
        f"--n 100000 --per-episode 100 --shard {k} --n-shards 4 --out {DEMO}/train_s{k}_{{seed}}.npz",
        [], True, f"{DEMO}/train_s{k}_44.npz", 0)
for h in (42, 43, 44):
    job(f"demo:train:merge:{h}", f"{PY} {SRC}/merge_demo.py {DEMO}/train_{h}.npz " +
        " ".join(f"{DEMO}/train_s{k}_{h}.npz" for k in range(4)), [f"demo:train:{k}" for k in range(4)], False,
        f"{DEMO}/train_{h}.npz", 0)
job("demo:heldout", f"{PY} {SRC}/demo_pairs.py {FAM} --h5 {A}/demo_heldout/fourroom_heldout_demo.h5 --model-seeds 42 43 44 "
    f"--n 10000 --per-episode 100 --out {DEMO}/heldout_{{seed}}.npz", [], True, f"{DEMO}/heldout_44.npz", 3)

PR = {"r0": -0.1, "hier": 1, "phi": 1.2, "both": 1.2, "l1": 1.3, "r1": 1.5, "r2": 2, "phidemo": 2.5, "tight": 3,
      "r0x": 4, "cx": 4.5}
for h in (42, 43, 44):
    M = f"{R}/models/h{h}"
    dtrain = f"{DEMO}/train_{h}.npz"
    r0 = [run(h, "r0", s, k, "", [], PR["r0"]) for s in ("P75", "P100") for k in range(4)]
    r0j = [f"h{h}:r0:{s}:{k}" for s in ("P75", "P100") for k in range(4)]
    job(f"h{h}:route_r0", f"{PY} {SRC}/route.py --runs {' '.join(r0)} --tau-file {M}/tau.json --out {M}/route_r0.json",
        r0j, False, f"{M}/route_r0.json", 0)
    job(f"h{h}:phi_r0", f"{PY} {SRC}/train_phi.py --runs {' '.join(r0)} --out {M}/r0_phi", r0j, True, f"{M}/r0_phi/phi.pt", 0)
    job(f"h{h}:l1_r0", f"{PY} {SRC}/finetune_l1.py {FAM} --model-seed {h} --runs {' '.join(r0)} --demo {dtrain} "
        f"--out {M}/r0_l1", r0j + [f"demo:train:merge:{h}"], True, f"{M}/r0_l1/level1.pt", 0)
    job(f"h{h}:phi_demo", f"{PY} {SRC}/train_phi.py --demo {dtrain} --out {M}/demo_phi", [f"demo:train:merge:{h}"], True,
        f"{M}/demo_phi/phi.pt", 0)
    job(f"h{h}:final_r1", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r0.json --runs {' '.join(r0)} "
        f"--demo {dtrain} --name {M}/r0 --out {M}/final_r1.json",
        [f"h{h}:route_r0", f"h{h}:phi_r0", f"h{h}:l1_r0"], False, f"{M}/final_r1.json", 0)
    conds = {"hier": ("", []),
             "phi": (f"--phi {M}/r0_phi/phi.pt", [f"h{h}:phi_r0"]),
             "phidemo": (f"--phi {M}/demo_phi/phi.pt", [f"h{h}:phi_demo"]),
             "both": (f"--phi {M}/r0_phi/phi.pt --l1 {M}/r0_l1/level1.pt", [f"h{h}:phi_r0", f"h{h}:l1_r0"]),
             "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"h{h}:l1_r0"])}
    for s in ("E75", "X3_85", "E75b120"):
        for c, (extra, deps) in conds.items():
            for k in range(4):
                run(h, c, s, k, extra, deps, PR["tight"] if s == "E75b120" else PR[c])
    # round 1 with the routed planner -> round 2
    r1 = [run(h, "r1", s, k, f"--final {M}/final_r1.json", [f"h{h}:final_r1"], PR["r1"]) for s in ("P75", "P100")
          for k in range(8, 12)]
    r1j = [f"h{h}:r1:{s}:{k}" for s in ("P75", "P100") for k in range(8, 12)]
    job(f"h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json --out {M}/route_r1.json",
        r1j + [f"h{h}:route_r0"], False, f"{M}/route_r1.json", PR["r1"])
    job(f"h{h}:final_r2", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r1.json "
        f"--route-prev {M}/route_r0.json --phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt "
        f"--runs {' '.join(r0 + r1)} --demo {dtrain} --name {M}/r01 --out {M}/final_r2.json",
        [f"h{h}:route_r1", f"h{h}:final_r1"], True, f"{M}/final_r2.json", PR["r1"])
    # re-collection control: as much extra round-0 data
    r0x = [run(h, "r0x", s, k, "", [], PR["r0x"]) for s in ("P75", "P100") for k in range(4, 8)]
    r0xj = [f"h{h}:r0x:{s}:{k}" for s in ("P75", "P100") for k in range(4, 8)]
    job(f"h{h}:final_cx", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r0.json "
        f"--runs {' '.join(r0 + r0x)} --demo {dtrain} --name {M}/r00x --out {M}/final_cx.json",
        [f"h{h}:route_r0"] + r0xj, True, f"{M}/final_cx.json", PR["r0x"])
    for c, fin in (("r2", "final_r2"), ("cx", "final_cx")):
        for s in ("E75", "X3_85", "E75b120"):
            for k in range(4):
                run(h, c, s, k, f"--final {M}/{fin}.json", [f"h{h}:{fin}"], PR["tight"] + 0.5 if s == "E75b120" else PR[c])
# ------------------------------------------------------------------ H-JEPA (plan_c study): complete Table 2's b120 row
# Round 2 (r2), its data control (cx) and the flat LeWM at budget 120 on the E75 tasks, with the models plan_c already
# trained; same commands as plan_c.py (outputs in runs_b, exported by export_hjepa.py). Run by this runner so that two
# runners never put two two-level jobs on one 24 GB card. Names start with "hj:" (the HWM jobs use "h42:...").
if not (DEPTH and DEPTH_STAGE == "full"):
    LEWM = {h: f"{A}/dl/fourroom_lewm/seed{h}/fourroom_lewm_object.ckpt" for h in (42, 43, 44)}
    for h in (42, 43, 44):
        MH = f"{A}/runs/models/h{h}"
        for c, fin in (("r2", "final_r2"), ("cx", "final_cx")):
            for k in range(4):
                out = f"{A}/runs_b/h{h}/{c}/E75b120_{k:02d}"
                job(f"hj:h{h}:{c}:E75b120:{k}", f"{PY} {SRC}/ail_run_b.py --tasks {A}/tasks/E75/shard_{k:02d}.pt "
                    f"--seed-model {h} --budget 120 --solver-seed {42 + 25 * k} --solver-batch {SB} --out {out} "
                    f"--final {MH}/{fin}.json", [], True, f"{out}/DONE", 1.25, 15500)
        for k in range(4):
            out = f"{A}/runs_b/h{h}/flat/E75b120_{k:02d}"
            job(f"hj:h{h}:flat:E75b120:{k}", f"{PY} eval.py --config-name fourroom_flat eval.num_eval=25 +eval.chunk_size=25 "
                f"solver.batch_size=5 eval.eval_budget=120 policy={LEWM[h]} load_eval_trajs_path={A}/tasks/E75/shard_{k:02d}.pt "
                f"output.dir={out} solver.seed={42 + 25 * k}", [], True, f"{out}/metrics.yaml", 1.25, 11500)
        # 11-12 13:45: the flat LeWM on the three-room tasks (budget 240) for Table 2's Flat column, after the HWM r2 evals
        for k in range(4):
            out = f"{A}/runs_b/h{h}/flat/X3_85_{k:02d}"
            job(f"hj:h{h}:flat:X3_85:{k}", f"{PY} eval.py --config-name fourroom_flat eval.num_eval=25 +eval.chunk_size=25 "
                f"solver.batch_size=5 eval.eval_budget=240 policy={LEWM[h]} load_eval_trajs_path={A}/tasks/X3_85/shard_{k:02d}.pt "
                f"output.dir={out} solver.seed={42 + 25 * k}", [], True, f"{out}/metrics.yaml", 2.05, 11500)

# ------------------------------------------------------------------ depth study (three-level released models)
# probe: seed 42, hier on the first shard of X3_85 and E75b120 (inside the main plan).
# full: a SEPARATE plan (only these jobs) for a second runner (logs/dag_depth): three-level jobs need ~1-3 GB, so one
#       of them per GPU runs beside the main runner's two-level job (24 GB cards); sets with headroom only
#       (probe h42: X3_85 hier 84% / 80%, E75b120 48% / 80% for H-JEPA-3 / HWM-3; E75 official 96-99%).
#       Same protocol as Push-T: round-0 practice (P75 + P100 shards 0-3), attribution at both interfaces, Phi3, Phi,
#       level-1 adaptation, recursive routing; evaluation of hier / phi3 / phi / l1 / routed.
DSETS = ("X3_85", "E75b120")
if DEPTH and DEPTH_STAGE == "full":
    jobs = []
DPR = {"r0": 0, "hier": 1, "routed": 1.5, "phi3": 2, "phi": 2.5, "l1": 2.5, "r1": 2.6, "r2": 2.7, "r0x": 3, "cx": 3.1}
for mi, M3 in enumerate(DEPTH):
    T3 = M3.replace("_l3", "3")                                   # hjepa3 / hwm3
    RB3, R3, DEMO3 = f"{A}/runs_{T3}_b", f"{A}/runs_{T3}", f"{A}/demo_{T3}"
    FAM3 = f"--model {M3} --env fourroom"
    po = 0.01 * mi

    def run3(h, cond, s_, k, extra, deps, prio):
        out = f"{RB3}/h{h}/{cond}/{s_}_{k:02d}"
        job(f"{T3}:h{h}:{cond}:{s_}:{k}", f"{PY} {SRC}/ail_run_b.py {FAM3} --tasks {A}/tasks/{TASKS.get(s_, s_)}/shard_{k:02d}.pt "
            f"--seed-model {h} --budget {SETS[s_]} --solver-seed {42 + 25 * k} --solver-batch {SB} --out {out} {extra}",
            deps, True, f"{out}/DONE", prio + po, 4000)
        return out

    if DEPTH_STAGE != "full":
        for s_ in DSETS:
            run3(42, "hier", s_, 0, "", [], -1)
        continue
    for k in range(4):
        job(f"{T3}:demo:train:{k}", f"{PY} {SRC}/demo_pairs.py {FAM3} --h5 {A}/dl/fourroom_tp35_d1.h5 --model-seeds 42 43 44 "
            f"--n 100000 --per-episode 100 --shard {k} --n-shards 4 --out {DEMO3}/train_s{k}_{{seed}}.npz",
            [], True, f"{DEMO3}/train_s{k}_44.npz", 0.5 + po, 6000)
    for h in (42, 43, 44):
        job(f"{T3}:demo:train:merge:{h}", f"{PY} {SRC}/merge_demo.py {DEMO3}/train_{h}.npz " +
            " ".join(f"{DEMO3}/train_s{k}_{h}.npz" for k in range(4)), [f"{T3}:demo:train:{k}" for k in range(4)], False,
            f"{DEMO3}/train_{h}.npz", 0.5)
    for h in (42, 43, 44):
        M = f"{R3}/models/h{h}"
        dtrain = f"{DEMO3}/train_{h}.npz"
        r0 = [run3(h, "r0", s_, k, "", [], DPR["r0"]) for s_ in ("P75", "P100") for k in range(4)]
        r0j = [f"{T3}:h{h}:r0:{s_}:{k}" for s_ in ("P75", "P100") for k in range(4)]
        job(f"{T3}:h{h}:route_r0", f"{PY} {SRC}/route.py --runs {' '.join(r0)} --tau-file {M}/tau.json "
            f"--out {M}/route_r0.json", r0j, False, f"{M}/route_r0.json", 0)
        job(f"{T3}:h{h}:route3_r0", f"{PY} {SRC}/route.py --level 3 --runs {' '.join(r0)} --tau-file {M}/tau3.json "
            f"--out {M}/route3_r0.json", r0j, False, f"{M}/route3_r0.json", 0)
        job(f"{T3}:h{h}:phi_r0", f"{PY} {SRC}/train_phi.py --runs {' '.join(r0)} --out {M}/r0_phi", r0j, True,
            f"{M}/r0_phi/phi.pt", 0, 6000)
        job(f"{T3}:h{h}:phi3_r0", f"{PY} {SRC}/train_phi.py --level 3 --runs {' '.join(r0)} --out {M}/r0_phi3", r0j, True,
            f"{M}/r0_phi3/phi.pt", 0, 6000)
        job(f"{T3}:h{h}:l1_r0", f"{PY} {SRC}/finetune_l1.py {FAM3} --model-seed {h} --runs {' '.join(r0)} --demo {dtrain} "
            f"--out {M}/r0_l1", r0j + [f"{T3}:demo:train:merge:{h}"], True, f"{M}/r0_l1/level1.pt", 0, 6000)
        job(f"{T3}:h{h}:final_r1", f"{PY} {SRC}/refit.py {FAM3} --model-seed {h} --route {M}/route_r0.json "
            f"--route3 {M}/route3_r0.json --runs {' '.join(r0)} --demo {dtrain} --name {M}/r0 --out {M}/final_r1.json",
            [f"{T3}:h{h}:{j}" for j in ("route_r0", "route3_r0", "phi_r0", "phi3_r0", "l1_r0")], False,
            f"{M}/final_r1.json", 0)
        conds = {"hier": ("", []),
                 "routed": (f"--final {M}/final_r1.json", [f"{T3}:h{h}:final_r1"]),
                 "phi3": (f"--phi3 {M}/r0_phi3/phi.pt", [f"{T3}:h{h}:phi3_r0"]),
                 "phi": (f"--phi {M}/r0_phi/phi.pt", [f"{T3}:h{h}:phi_r0"]),
                 "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"{T3}:h{h}:l1_r0"])}
        for c, (extra, deps) in conds.items():
            for s_ in DSETS:
                for k in range(4):
                    run3(h, c, s_, k, extra, deps, DPR[c])
        # Alg. 1 round 2 (practice shards 8-11 with the routed planner, attribution at both interfaces, recursive refit)
        # and the re-collection control (shards 4-7 of round-0 practice), exactly as for Push-T on server C (added 11-12)
        r1 = [run3(h, "r1", s_, k, f"--final {M}/final_r1.json", [f"{T3}:h{h}:final_r1"], DPR["r1"])
              for s_ in ("P75", "P100") for k in range(8, 12)]
        r1j = [f"{T3}:h{h}:r1:{s_}:{k}" for s_ in ("P75", "P100") for k in range(8, 12)]
        job(f"{T3}:h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json "
            f"--out {M}/route_r1.json", r1j + [f"{T3}:h{h}:route_r0"], False, f"{M}/route_r1.json", DPR["r1"])
        job(f"{T3}:h{h}:route3_r1", f"{PY} {SRC}/route.py --level 3 --runs {' '.join(r1)} --tau-file {M}/tau3.json "
            f"--out {M}/route3_r1.json", r1j + [f"{T3}:h{h}:route3_r0"], False, f"{M}/route3_r1.json", DPR["r1"])
        job(f"{T3}:h{h}:final_r2", f"{PY} {SRC}/refit.py {FAM3} --model-seed {h} --route {M}/route_r1.json "
            f"--route-prev {M}/route_r0.json --phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt "
            f"--route3 {M}/route3_r1.json --route3-prev {M}/route3_r0.json --phi3-prev {M}/r0_phi3/phi.pt "
            f"--runs {' '.join(r0 + r1)} --demo {dtrain} --name {M}/r01 --out {M}/final_r2.json",
            [f"{T3}:h{h}:route_r1", f"{T3}:h{h}:route3_r1", f"{T3}:h{h}:final_r1"], True, f"{M}/final_r2.json",
            DPR["r1"], 6000)
        r0x = [run3(h, "r0x", s_, k, "", [], DPR["r0x"]) for s_ in ("P75", "P100") for k in range(4, 8)]
        r0xj = [f"{T3}:h{h}:r0x:{s_}:{k}" for s_ in ("P75", "P100") for k in range(4, 8)]
        job(f"{T3}:h{h}:final_cx", f"{PY} {SRC}/refit.py {FAM3} --model-seed {h} --route {M}/route_r0.json "
            f"--route3 {M}/route3_r0.json --runs {' '.join(r0 + r0x)} --demo {dtrain} --name {M}/r00x "
            f"--out {M}/final_cx.json", [f"{T3}:h{h}:route_r0", f"{T3}:h{h}:route3_r0"] + r0xj, True,
            f"{M}/final_cx.json", DPR["r0x"], 6000)
        for c, fin in (("r2", "final_r2"), ("cx", "final_cx")):
            for s_ in DSETS:
                for k in range(4):
                    run3(h, c, s_, k, f"--final {M}/{fin}.json", [f"{T3}:h{h}:{fin}"], DPR[c])

if DEPTH and DEPTH_STAGE == "full":
    print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4], per_gpu=1, cpu_slots=4, min_free_mb=4000,
                          log_dir=f"{A}/logs/dag_depth"), indent=1))
else:
    print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4], per_gpu=1, cpu_slots=8, min_free_mb=15500,
                          log_dir=f"{A}/logs/dag_{TAG}"), indent=1))
