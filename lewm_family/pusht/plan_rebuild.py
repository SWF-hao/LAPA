#!/usr/bin/env python3
"""Job graph of the rebuild (App. K): LeWM family, five domains, high-level seeds 0-2.

Shared setup per domain (as in the paper): latent cache, action statistics, f_H (seed h), round-0 practice with the
offline HWM planner (4 seeds x 50 episodes per practice offset), Phi on the real landings (paper), low-level adaptation,
plus one extra round-0 practice seed (1005) whose segments are held out to score landing predictions.

Experiment 1 (model-internal vs real landings): Phi_model is trained exactly like Phi (same executed segments, so the
same commands; same ensemble, steps and hindsight pairs) but regresses the low-level planner's own predicted terminal
latent instead of the real landing. Both are scored on the held-out practice segments and evaluated as planners with
the same high- and low-level CEM budgets.
Experiment 2 (fixed two-round budget): update_policies.py, policies lapa / ptau / Lonly / both.
Held-out evaluation: G in the paper's offsets x eval seeds x 50 episodes (non-trivial tasks where the paper uses them).
Usage: python3 plan_rebuild.py [doms...] > plan.json ; python3 dag.py plan.json
"""
import json
import os
import sys

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
PY = f"{W}/envs/ail/bin/python"
THREADS = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
EVAL_SEEDS = [111, 123, 222, 333, 444]
POLS = ["both", "Lonly", "lapa", "ptau"]          # fixed policies first, so the rules usually reuse their runs
D = {
    "pusht": dict(ev="run_eval.py", nt="", GS=[25, 50, 100, 150], PG=[50, 100, 150], hl="--steps 30000 --stop-at 8000"),
    "cube": dict(ev="run_eval_cube.py", nt=" --min-move 0.05", GS=[25, 50, 100, 150], PG=[50, 100, 150], hl="--steps 10000"),
    "tworoom": dict(ev="run_eval_tworoom.py", nt=" --min-move 32", GS=[25, 50, 100], PG=[50, 100], hl="--steps 10000"),
    "scene": dict(ev="run_eval_scene.py", nt=" --nontrivial", GS=[25, 50, 100, 150], PG=[50, 100, 150], hl="--steps 10000"),
    "pointmaze": dict(ev="run_eval_pointmaze.py", nt=" --nontrivial", GS=[25, 50, 100, 150], PG=[50, 100, 150],
                      hl="--steps 10000"),
}
doms = [x for x in sys.argv[1:] if not x.startswith("-")] or list(D)
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5, env=None):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done, prio=prio,
                     env=env))
    return name


for dom in doms:
    c = D[dom]
    R = f"{W}/runs/{dom}"
    env = {"AIL_DOMAIN": dom, **THREADS}
    if dom != "pusht":
        env["MUJOCO_GL"] = "egl"
    J = lambda name, cmd, deps=(), **k: job(f"{dom}:{name}", cmd, deps, env=env, **k)  # noqa: E731
    EV, NT, GS, PGs = c["ev"], c["nt"], c["GS"], c["PG"]

    def evals(tag, flags, deps, prio, wrap=""):
        for G in GS:
            for s in EVAL_SEEDS:
                t = f"{tag}_G{G}_full_s{s}"
                J(t, f"{wrap}{PY} {EV} --mode hier --goal-offset {G} --episodes 50 --eval-seed {s}{NT} {flags} --tag {t}",
                  deps, done=f"{R}/eval/{t}/result.json", prio=prio if G >= 100 else prio + 1)

    wm = None
    if dom in ("scene", "pointmaze"):
        wm = J("wait_lewm", f"while ! grep -q LEWM_DONE {W}/logs/lewm/{dom}.log; do sleep 60; done", gpu=False, prio=0)
        if dom == "pointmaze":
            wm = J("recal_bn", f"{PY} {W}/src/maze/recal_bn.py --h5 {W}/data/pointmaze/pointmaze.h5 "
                   f"--ckpt {W}/data/pointmaze/hf_pointmaze --batches 300", [wm],
                   done=f"{W}/data/pointmaze/hf_pointmaze/recal_bn.json", prio=0)
    else:
        wm = J("wait_data", f"while ! grep -q DL_ALL_DONE {W}/logs/download.log; do sleep 60; done", gpu=False, prio=0)
    CACHE = f"{W}/data/{dom}/cache"
    cache = [J(f"cache{i}", f"{PY} encode_cache.py --shard {i} --nshards 8 --out {CACHE}/shard_{i}.npz", [wm],
               done=f"{CACHE}/shard_{i}.npz", prio=0) for i in range(8)]
    stats = J("action_stats", f"{PY} -c \"from ail_common import action_stats; action_stats()\"", [wm], gpu=False,
              done=f"{W}/data/{dom}/action_stats.json", prio=0)
    for h in (0, 1, 2):
        P = f"h{h}_"
        hlname = "hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}"
        HL = f"{R}/hl/{hlname}/hl_final.pt"
        jhl = J(f"{P}train_hl", f"{PY} train_hl.py --name {hlname} --seed {h} {c['hl']} && cp {R}/hl/{hlname}/hl.pt {HL}",
                cache + [stats], done=HL, prio=0)
        r0, r0x = [], []
        for G in PGs:
            for s in (1001, 1002, 1003, 1004, 1005):
                t = f"{P}hier_G{G}_full_s{s}_train"
                (r0 if s < 1005 else r0x).append(t)
                J(t, f"{PY} {EV} --mode hier --split train --goal-offset {G} --episodes 50 --eval-seed {s} --hl {HL} --tag {t}",
                  [jhl], done=f"{R}/eval/{t}/result.json", prio=1)
        dr0 = [f"{dom}:{t}" for t in r0]
        dr0x = [f"{dom}:{t}" for t in r0x]
        PHI0, PHIM, L10 = f"{R}/phi/{P}phi_r0/phi.pt", f"{R}/phi/{P}phiModel_r0/phi.pt", f"{R}/l1ft/{P}l1ft_r0"
        x = f"--xeval-runs {' '.join(r0x)}"
        jphi = J(f"{P}phi_r0", f"{PY} train_phi.py --name {P}phi_r0 --hindsight --runs {' '.join(r0)} {x}", dr0 + dr0x,
                 done=PHI0, prio=2)
        jphim = J(f"{P}phiModel_r0", f"{PY} train_phi.py --name {P}phiModel_r0 --label model --hindsight "
                  f"--runs {' '.join(r0)} {x}", dr0 + dr0x, done=PHIM, prio=2)
        jl1 = J(f"{P}l1ft_r0", f"{PY} finetune_l1.py --name {P}l1ft_r0 --runs {' '.join(r0)}", dr0,
                done=f"{L10}/weights.pt", prio=2)
        # experiment 1 + the offline reference
        evals(f"{P}nthier", f"--hl {HL}", [jhl], 3)
        evals(f"{P}nthierPhi", f"--hl {HL} --phi {PHI0}", [jphi], 3)
        evals(f"{P}nthierPhiModel", f"--hl {HL} --phi {PHIM}", [jphim], 3)
        # experiment 2
        RV = f"{R}/review"
        for k, pol in enumerate(POLS):
            q = lambda st, extra="": f"{PY} update_policies.py {st} --dom {dom} --h {h} --pol {pol}{extra}"  # noqa: E731
            jr0 = J(f"{P}{pol}_route0", q("route0"), dr0, gpu=False, done=f"{RV}/{P}{pol}_route0.json", prio=2)
            pr = []
            for G in PGs:
                for s in (1101, 1102, 1103, 1104):
                    pr.append(J(f"{P}{pol}_practice_G{G}_s{s}", q("practice", f" --G {G} --s {s}"), [jr0, jphi, jl1],
                                done=f"{RV}/{P}{pol}_practice_G{G}_s{s}.done", prio=2 + k))
            jr1 = J(f"{P}{pol}_route1", q("route1"), pr, gpu=False, done=f"{RV}/{P}{pol}_route1.json", prio=2)
            jrf = J(f"{P}{pol}_refit", q("refit"), [jr1], done=f"{RV}/{P}{pol}_final.json", prio=2 + k)
            for G in GS:
                for s in EVAL_SEEDS:
                    J(f"{P}{pol}_eval_G{G}_s{s}", q("eval", f" --G {G} --s {s}"), [jrf],
                      done=f"{RV}/{P}{pol}_eval_G{G}_s{s}.done", prio=3 + k + (0 if G >= 100 else 1))

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=4, max_gpu_procs=12, cpu_slots=16,
                      log_dir=f"{W}/logs/dag_rebuild"), indent=1))
