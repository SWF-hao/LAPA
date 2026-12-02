#!/usr/bin/env python3
"""Job plan (server C) for one environment and one or more released two-level model families, same conditions as on FourRoom.

Usage: python3 plan_env.py ENV[,ENV...] MODEL [MODEL ...] [depth=ENV:MODEL3,...] [depth_stage=smoke|full]
            > ../plan_env_jobs.json.tmp && mv ../plan_env_jobs.json.tmp ../plan_env_jobs.json
       (several environments: one plan, environment k's priorities shifted by ENV_SHIFT[k])
Depth study (three-level released models, e.g. depth=pusht:hjepa_l3,pusht:hwm_l3): round-0 practice with the official
3-level planner; attribution at both interfaces (route.py --level 3 for level 3/level 2); level-3 Phi, level-2 Phi,
level-1 adaptation and the recursive Alg. 1 routing (refit.py --route3); evaluation of hier / phi3 / phi / l1 / routed.
depth_stage=smoke adds only seed 42's first hier evaluation shard of each depth cell (reproduction check).
Per model and seed h: demonstrator windows; round-0 practice (official planner); attribution (tau from round 0), Phi,
level-1 adaptation, routing; evaluation of hier / phi / phidemo / l1 / l1demo / both / flat (released flat LeWM);
round-1 practice with the routed planner -> round 2; extra round-0 practice -> refit control (cx).
"""
import os
import json
import sys

ENVS = sys.argv[1].split(",")
OPTS = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
MODELS = [x for x in sys.argv[2:] if "=" not in x] or ["hjepa_l2", "hwm_l2"]
DEPTH = [tuple(x.split(":")) for x in OPTS.get("depth", "").split(",") if x]
DEPTH_STAGE = OPTS.get("depth_stage", "full")
ENV_SHIFT = {"pusht": 0, "ant": 5, "cube": 10}
GS = os.environ.get("LAPA_RELEASED_ROOT", ".")
SRC, H = f"{GS}/src", f"{GS}/home"
ENV = f"source {GS}/env.sh && cd $REPO/h_jepa && "
PY = "$PY -u"
# per environment: eval budget, practice shards per round (25 tasks each), demonstrator files, solver batch, GPU memory
CFGS = {
    "pusht": dict(budget=90, per_round=16, train_h5="pusht_expert_train.h5", heldout_h5="pusht_expert_val.h5",
                  sb=25, mem=30000, mem_phi=42000, flat="pusht_flat"),
    "cube": dict(budget=30, per_round=24, train_h5="cube_single_expert_train.h5", heldout_h5="cube_single_expert_val.h5",
                 sb=25, mem=30000, mem_phi=42000, flat="cube_flat"),
    "ant": dict(budget=350, per_round=8, train_h5="visual_antmaze_medium_explore_stitch_train.h5",
                heldout_h5="visual_antmaze_medium_stitch_val.h5", sb=25, mem=20000, mem_phi=30000, flat="ant_flat"),
}
SEEDS = (42, 43, 44)
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, mem=8000):
    jobs.append(dict(name=name, cmd=ENV + cmd, deps=list(deps), gpu=gpu, done=done, prio=prio, mem_mb=mem if gpu else 0))
    return name


PRIO = {"r0": 0, "hier": 1, "phi": 1.2, "both": 1.2, "l1": 1.3, "r1": 1.5, "r2": 2, "phidemo": 2.5, "flat": 3,
        "l1demo": 3.5, "r0x": 4, "cx": 4.5}
# 11-12: on AntMaze and Cube the controls (demonstrator-data updates, the data control, the flat planner) run after the
# decisive conditions of BOTH environments; whether a cell enters Table 2 is known before its controls are spent
CTRL, CTRL_LATE = {"phidemo", "l1demo", "r0x", "cx", "flat"}, {"ant": 20, "cube": 20}
# 11-12 13:00: cells already shown in Table 2 get their controls (and the shared flat planner) right away, before the
# next environment's decisive conditions; the other cells' controls stay deferred
CTRL_NOW = {"ant_hjepa_l2", "cube_hwm_l2", "cube_hjepa_l2"}   # cube_hwm_l2 entered Table 2 at 15:00 UTC

for ENVN in ENVS:
  CFG = CFGS[ENVN]
  B, PR_N, SB = CFG["budget"], CFG["per_round"], CFG["sb"]
  R0, R0X, R1 = list(range(0, PR_N)), list(range(PR_N, 2 * PR_N)), list(range(2 * PR_N, 3 * PR_N))
  TW = f"{ENVN}:tasks"           # waits for the task files (generated on CPU by prep_data.sh / gen_ant.sh)
  last = f"{GS}/tasks/{ENVN}/P/shard_{3 * PR_N - 1:02d}.pt"
  job(TW, f"until [ -f {last} -a -f {GS}/tasks/{ENVN}/E/shard_03.pt ]; do sleep 60; done", [], False, last, -1)
  def P(c, T=""):
      now = T in CTRL_NOW or (c == "flat" and any(x.startswith(ENVN + "_") for x in CTRL_NOW))   # flat is shared
      return PRIO[c] + (CTRL_LATE.get(ENVN, 0) if c in CTRL and not now else 0)

  for mi, MODEL in enumerate(MODELS):
      T = f"{ENVN}_{MODEL}"
      RR, DEMO = f"{GS}/runs/{T}", f"{GS}/demo/{T}"
      FAM = f"--model {MODEL} --env {ENVN}"
      po = 0.01 * mi + ENV_SHIFT[ENVN]                 # families interleaved; environments in ENV_SHIFT order

      def run(h, cond, s, k, extra, deps, prio):
          out = f"{RR}/h{h}/{cond}/{s}_{k:02d}"
          heavy = "--phi" in extra or "--final" in extra
          job(f"{T}:h{h}:{cond}:{s}:{k}", f"{PY} {SRC}/ail_run_b.py {FAM} --tasks {GS}/tasks/{ENVN}/{s}/shard_{k:02d}.pt "
              f"--seed-model {h} --budget {B} --solver-seed {42 + 25 * k} --solver-batch {SB} --out {out} {extra}",
              list(deps) + [TW], True, f"{out}/DONE", prio + po, CFG["mem_phi"] if heavy else CFG["mem"])
          return out

      for k in range(4):
          job(f"{T}:demo:train:{k}", f"{PY} {SRC}/demo_pairs.py {FAM} --h5 {H}/{CFG['train_h5']} --model-seeds 42 43 44 "
              f"--n 100000 --per-episode 30 --shard {k} --n-shards 4 --out {DEMO}/train_s{k}_{{seed}}.npz",
              [TW], True, f"{DEMO}/train_s{k}_44.npz", 0.5 + po)
      for h in SEEDS:
          job(f"{T}:demo:train:merge:{h}", f"{PY} {SRC}/merge_demo.py {DEMO}/train_{h}.npz " +
              " ".join(f"{DEMO}/train_s{k}_{h}.npz" for k in range(4)), [f"{T}:demo:train:{k}" for k in range(4)], False,
              f"{DEMO}/train_{h}.npz", 0.5)
      job(f"{T}:demo:heldout", f"{PY} {SRC}/demo_pairs.py {FAM} --h5 {H}/{CFG['heldout_h5']} --model-seeds 42 43 44 "
          f"--n 10000 --per-episode 200 --out {DEMO}/heldout_{{seed}}.npz", [TW], True, f"{DEMO}/heldout_44.npz", 3 + po)

      for h in SEEDS:
          M = f"{RR}/models/h{h}"
          dtrain = f"{DEMO}/train_{h}.npz"
          r0 = [run(h, "r0", "P", k, "", [], PRIO["r0"]) for k in R0]
          r0j = [f"{T}:h{h}:r0:P:{k}" for k in R0]
          job(f"{T}:h{h}:route_r0", f"{PY} {SRC}/route.py --runs {' '.join(r0)} --tau-file {M}/tau.json "
              f"--out {M}/route_r0.json", r0j, False, f"{M}/route_r0.json", 0)
          job(f"{T}:h{h}:phi_r0", f"{PY} {SRC}/train_phi.py --runs {' '.join(r0)} --out {M}/r0_phi", r0j, True,
              f"{M}/r0_phi/phi.pt", 0)
          job(f"{T}:h{h}:l1_r0", f"{PY} {SRC}/finetune_l1.py {FAM} --model-seed {h} --runs {' '.join(r0)} --demo {dtrain} "
              f"--out {M}/r0_l1", r0j + [f"{T}:demo:train:merge:{h}"], True, f"{M}/r0_l1/level1.pt", 0)
          job(f"{T}:h{h}:phi_demo", f"{PY} {SRC}/train_phi.py --demo {dtrain} --out {M}/demo_phi",
              [f"{T}:demo:train:merge:{h}"], True, f"{M}/demo_phi/phi.pt", 0)
          job(f"{T}:h{h}:l1_demo", f"{PY} {SRC}/finetune_l1.py {FAM} --model-seed {h} --source demo --demo {dtrain} "
              f"--out {M}/demo_l1", [f"{T}:demo:train:merge:{h}"], True, f"{M}/demo_l1/level1.pt", 0)
          job(f"{T}:h{h}:final_r1", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r0.json "
              f"--runs {' '.join(r0)} --demo {dtrain} --name {M}/r0 --out {M}/final_r1.json",
              [f"{T}:h{h}:route_r0", f"{T}:h{h}:phi_r0", f"{T}:h{h}:l1_r0"], False, f"{M}/final_r1.json", 0)
          conds = {"hier": ("", []),
                   "phi": (f"--phi {M}/r0_phi/phi.pt", [f"{T}:h{h}:phi_r0"]),
                   "phidemo": (f"--phi {M}/demo_phi/phi.pt", [f"{T}:h{h}:phi_demo"]),
                   "both": (f"--phi {M}/r0_phi/phi.pt --l1 {M}/r0_l1/level1.pt", [f"{T}:h{h}:phi_r0", f"{T}:h{h}:l1_r0"]),
                   "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"{T}:h{h}:l1_r0"]),
                   "l1demo": (f"--l1 {M}/demo_l1/level1.pt", [f"{T}:h{h}:l1_demo"])}
          for c, (extra, deps) in conds.items():
              for k in range(4):
                  run(h, c, "E", k, extra, deps, P(c, T))
          if mi == 0:   # the released flat LeWM (same for both families): once per seed
              for k in range(4):
                  out = f"{GS}/runs/{ENVN}_flat/h{h}/flat/E_{k:02d}"
                  job(f"{ENVN}_flat:h{h}:E:{k}", f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} eval.py --config-name {CFG['flat']} eval.num_eval=25 "
                      f"+eval.chunk_size=25 solver.batch_size=25 eval.eval_budget={B} "
                      f"policy={H}/ckpts/{ENVN}/{ENVN}_lewm/seed{h}/{ENVN}_lewm_object.ckpt "
                      f"load_eval_trajs_path={GS}/tasks/{ENVN}/E/shard_{k:02d}.pt output.dir={out} seed={h} "
                      f"solver.seed={42 + 25 * k}", [TW], True, f"{out}/metrics.yaml", P("flat", T) + ENV_SHIFT[ENVN], 70000)   # flat LeWM CEM: ~64 GB per job (nvidia-smi 11-12); OOM beside a 2-level job
          r1 = [run(h, "r1", "P", k, f"--final {M}/final_r1.json", [f"{T}:h{h}:final_r1"], PRIO["r1"]) for k in R1]
          r1j = [f"{T}:h{h}:r1:P:{k}" for k in R1]
          job(f"{T}:h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json "
              f"--out {M}/route_r1.json", r1j + [f"{T}:h{h}:route_r0"], False, f"{M}/route_r1.json", PRIO["r1"])
          job(f"{T}:h{h}:final_r2", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r1.json "
              f"--route-prev {M}/route_r0.json --phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt "
              f"--runs {' '.join(r0 + r1)} --demo {dtrain} --name {M}/r01 --out {M}/final_r2.json",
              [f"{T}:h{h}:route_r1", f"{T}:h{h}:final_r1"], True, f"{M}/final_r2.json", PRIO["r1"])
          r0x = [run(h, "r0x", "P", k, "", [], P("r0x", T)) for k in R0X]
          r0xj = [f"{T}:h{h}:r0x:P:{k}" for k in R0X]
          job(f"{T}:h{h}:final_cx", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r0.json "
              f"--runs {' '.join(r0 + r0x)} --demo {dtrain} --name {M}/r00x --out {M}/final_cx.json",
              [f"{T}:h{h}:route_r0"] + r0xj, True, f"{M}/final_cx.json", P("r0x", T))
          for c, fin in (("r2", "final_r2"), ("cx", "final_cx")):
              for k in range(4):
                  run(h, c, "E", k, f"--final {M}/{fin}.json", [f"{T}:h{h}:{fin}"], P(c, T))
# ------------------------------------------------------------------ depth study (three-level released models)
# after the two-level cells' l1 evaluations (1.3), before their round-1 practice (1.5); jobs are short (~3 min, ~7 GB)
DPRIO = {"r0": 1.35, "hier": 1.35, "phi3": 1.4, "routed": 1.4, "phi": 1.4, "l1": 1.4,
         "r1": 1.45, "r2": 1.45, "r0x": 1.46, "cx": 1.46}
DMEM, DMEM_PHI = 12000, 16000
# 11-12 13:40: depth cells of later environments run after that environment's decisive two-level conditions (AntMaze: after
# Cube's, whose priorities are 10-12); entries may carry their own stage, e.g. ant:hjepa_l3:smoke
DSHIFT = {"pusht": 0, "ant": 13, "cube": 13}
DMEMS = {"pusht": (DMEM, DMEM_PHI), "ant": (24000, 32000)}
for ENTRY in DEPTH:
    ENVN, MODEL = ENTRY[0], ENTRY[1]
    STAGE = ENTRY[2] if len(ENTRY) > 2 else DEPTH_STAGE
    DM, DMP = DMEMS.get(ENVN, (DMEM, DMEM_PHI))
    CFG = CFGS[ENVN]
    B, PR_N, SB = CFG["budget"], CFG["per_round"], CFG["sb"]
    R0 = list(range(0, PR_N))
    TW = f"{ENVN}:tasks"
    T = f"{ENVN}_{MODEL}"
    RR, DEMO = f"{GS}/runs/{T}", f"{GS}/demo/{T}"
    FAM = f"--model {MODEL} --env {ENVN}"
    po = 0.01 * (MODEL.startswith("hwm"))

    def drun(h, cond, s, k, extra, deps, prio):
        out = f"{RR}/h{h}/{cond}/{s}_{k:02d}"
        heavy = "--phi" in extra or "--final" in extra
        job(f"{T}:h{h}:{cond}:{s}:{k}", f"{PY} {SRC}/ail_run_b.py {FAM} --tasks {GS}/tasks/{ENVN}/{s}/shard_{k:02d}.pt "
            f"--seed-model {h} --budget {B} --solver-seed {42 + 25 * k} --solver-batch {SB} --out {out} {extra}",
            list(deps) + [TW], True, f"{out}/DONE", prio + po + (DSHIFT.get(ENVN, 0) if prio >= 0 else 0),
            DMP if heavy else DM)
        return out

    if STAGE == "smoke":
        drun(42, "hier", "E", 0, "", [], -1)
        continue
    for k in range(4):
        job(f"{T}:demo:train:{k}", f"{PY} {SRC}/demo_pairs.py {FAM} --h5 {H}/{CFG['train_h5']} --model-seeds 42 43 44 "
            f"--n 100000 --per-episode 30 --shard {k} --n-shards 4 --out {DEMO}/train_s{k}_{{seed}}.npz",
            [TW], True, f"{DEMO}/train_s{k}_44.npz", DPRIO["r0"] + po + DSHIFT.get(ENVN, 0))
    for h in SEEDS:
        job(f"{T}:demo:train:merge:{h}", f"{PY} {SRC}/merge_demo.py {DEMO}/train_{h}.npz " +
            " ".join(f"{DEMO}/train_s{k}_{h}.npz" for k in range(4)), [f"{T}:demo:train:{k}" for k in range(4)], False,
            f"{DEMO}/train_{h}.npz", DPRIO["r0"])
    for h in SEEDS:
        M = f"{RR}/models/h{h}"
        dtrain = f"{DEMO}/train_{h}.npz"
        r0 = [drun(h, "r0", "P", k, "", [], DPRIO["r0"]) for k in R0]
        r0j = [f"{T}:h{h}:r0:P:{k}" for k in R0]
        job(f"{T}:h{h}:route_r0", f"{PY} {SRC}/route.py --runs {' '.join(r0)} --tau-file {M}/tau.json "
            f"--out {M}/route_r0.json", r0j, False, f"{M}/route_r0.json", 0)
        job(f"{T}:h{h}:route3_r0", f"{PY} {SRC}/route.py --level 3 --runs {' '.join(r0)} --tau-file {M}/tau3.json "
            f"--out {M}/route3_r0.json", r0j, False, f"{M}/route3_r0.json", 0)
        job(f"{T}:h{h}:phi_r0", f"{PY} {SRC}/train_phi.py --runs {' '.join(r0)} --out {M}/r0_phi", r0j, True,
            f"{M}/r0_phi/phi.pt", 0)
        job(f"{T}:h{h}:phi3_r0", f"{PY} {SRC}/train_phi.py --level 3 --runs {' '.join(r0)} --out {M}/r0_phi3", r0j, True,
            f"{M}/r0_phi3/phi.pt", 0)
        job(f"{T}:h{h}:l1_r0", f"{PY} {SRC}/finetune_l1.py {FAM} --model-seed {h} --runs {' '.join(r0)} --demo {dtrain} "
            f"--out {M}/r0_l1", r0j + [f"{T}:demo:train:merge:{h}"], True, f"{M}/r0_l1/level1.pt", 0)
        job(f"{T}:h{h}:final_r1", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r0.json "
            f"--route3 {M}/route3_r0.json --runs {' '.join(r0)} --demo {dtrain} --name {M}/r0 --out {M}/final_r1.json",
            [f"{T}:h{h}:{j}" for j in ("route_r0", "route3_r0", "phi_r0", "phi3_r0", "l1_r0")], False,
            f"{M}/final_r1.json", 0)
        conds = {"hier": ("", []),
                 "phi3": (f"--phi3 {M}/r0_phi3/phi.pt", [f"{T}:h{h}:phi3_r0"]),
                 "phi": (f"--phi {M}/r0_phi/phi.pt", [f"{T}:h{h}:phi_r0"]),
                 "l1": (f"--l1 {M}/r0_l1/level1.pt", [f"{T}:h{h}:l1_r0"]),
                 "routed": (f"--final {M}/final_r1.json", [f"{T}:h{h}:final_r1"])}
        for c, (extra, deps) in conds.items():
            for k in range(4):
                drun(h, c, "E", k, extra, deps, DPRIO[c])
        # Alg. 1 round 2 and the re-collection control, exactly as for the two-level cells
        R0X, R1 = list(range(PR_N, 2 * PR_N)), list(range(2 * PR_N, 3 * PR_N))
        r1 = [drun(h, "r1", "P", k, f"--final {M}/final_r1.json", [f"{T}:h{h}:final_r1"], DPRIO["r1"]) for k in R1]
        r1j = [f"{T}:h{h}:r1:P:{k}" for k in R1]
        job(f"{T}:h{h}:route_r1", f"{PY} {SRC}/route.py --runs {' '.join(r1)} --tau-file {M}/tau.json "
            f"--out {M}/route_r1.json", r1j + [f"{T}:h{h}:route_r0"], False, f"{M}/route_r1.json", DPRIO["r1"])
        job(f"{T}:h{h}:route3_r1", f"{PY} {SRC}/route.py --level 3 --runs {' '.join(r1)} --tau-file {M}/tau3.json "
            f"--out {M}/route3_r1.json", r1j + [f"{T}:h{h}:route3_r0"], False, f"{M}/route3_r1.json", DPRIO["r1"])
        job(f"{T}:h{h}:final_r2", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r1.json "
            f"--route-prev {M}/route_r0.json --phi-prev {M}/r0_phi/phi.pt --l1-prev {M}/r0_l1/level1.pt "
            f"--route3 {M}/route3_r1.json --route3-prev {M}/route3_r0.json --phi3-prev {M}/r0_phi3/phi.pt "
            f"--runs {' '.join(r0 + r1)} --demo {dtrain} --name {M}/r01 --out {M}/final_r2.json",
            [f"{T}:h{h}:route_r1", f"{T}:h{h}:route3_r1", f"{T}:h{h}:final_r1"], True, f"{M}/final_r2.json", DPRIO["r1"])
        r0x = [drun(h, "r0x", "P", k, "", [], DPRIO["r0x"]) for k in R0X]
        r0xj = [f"{T}:h{h}:r0x:P:{k}" for k in R0X]
        job(f"{T}:h{h}:final_cx", f"{PY} {SRC}/refit.py {FAM} --model-seed {h} --route {M}/route_r0.json "
            f"--route3 {M}/route3_r0.json --runs {' '.join(r0 + r0x)} --demo {dtrain} --name {M}/r00x "
            f"--out {M}/final_cx.json", [f"{T}:h{h}:route_r0", f"{T}:h{h}:route3_r0"] + r0xj, True,
            f"{M}/final_cx.json", DPRIO["r0x"])
        for c, fin in (("r2", "final_r2"), ("cx", "final_cx")):
            for k in range(4):
                drun(h, c, "E", k, f"--final {M}/{fin}.json", [f"{T}:h{h}:{fin}"], DPRIO[c])

# Shared GPUs: one job each when free (logs/dag_pusht/per_gpu "0:2 1:2 2:1 ...")
print(json.dumps(dict(jobs=jobs, gpus=[0, 1, 2, 3, 4, 5, 6], per_gpu=2, cpu_slots=12, min_free_mb=30000,
                      log_dir=f"{GS}/logs/dag_pusht"), indent=1))
