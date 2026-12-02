#!/usr/bin/env python3
"""ICML extension: the full study on a HELD-OUT domain (Scene, LIBERO-Goal or PointMaze), run after the method and the routing
thresholds (rho_H = 5%, rho_L = 50%) were fixed on Push-T, Cube and TwoRoom. Same protocol as TwoRoom:
  encode cache with the domain's LeWM -> three high levels (seeds 0-2, 10k steps)
  per seed h: round-0 practice (HWM planner, 4 seeds x 50 episodes per practice G) -> Phi (agent), Phi (100k demonstrator
  pairs), low level adapted on agent data / on demonstrator data only -> Alg. 1 routing (rho_H = 0.05) ->
  round-1 practice with the routed planner -> routing -> refit on R0+R1 ("ours1" = Alg. 1 round 2);
  DAgger control ctrl2x (round-0 levels refit on R0 + as many more round-0 episodes); baselines kappa and relabel.
  Held-out evaluation for every method x G x 5 eval seeds x 50 episodes (non-trivial tasks only).
LIBERO additionally: the same study under a LIBERO-Plus-style robot initial-state shift (--robot-perturb, practice in
the shifted setting too): tags with the infix 'rp'.
Usage: python3 plan_icml_newdom.py scene|libero|pointmaze > ../../logs/plan_icml_<dom>.json; python3 dag.py <that file>
"""
import os
import json
import sys

DOM = sys.argv[1]
W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/{DOM}"
THREADS = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
CFG = {
    "scene": dict(py=f"{W}/envs/ail/bin/python", ev="run_eval_scene.py", GS=[25, 50, 100, 150], PG=[50, 100, 150],
                  env={"AIL_DOMAIN": "scene", "MUJOCO_GL": "egl", **THREADS}, shifts={"": ""}),
    "pointmaze": dict(py=f"{W}/envs/ail/bin/python", ev="run_eval_pointmaze.py", GS=[25, 50, 100, 150], PG=[50, 100, 150],
                      env={"AIL_DOMAIN": "pointmaze", "MUJOCO_GL": "egl", **THREADS}, shifts={"": ""}),
    "libero": dict(py=os.environ.get("LEWM_PY", "python"), ev="run_eval_libero.py",
                   GS=[25, 50, 100], PG=[50, 100],
                   env={"AIL_DOMAIN": "libero", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", **THREADS},
                   shifts={"": "", "rp": " --robot-perturb 0.15"}),
}[DOM]
PY, EV, GS, PG, ENV = CFG["py"], CFG["ev"], CFG["GS"], CFG["PG"], CFG["env"]
if "--no-shift" in sys.argv:          # LIBERO: drop the robot-initial-state-shift study (base success too low to test it)
    CFG["shifts"] = {"": ""}
PER_GPU = 2 if "--low-priority" in sys.argv else 4
EVAL_SEEDS = [111, 123, 222, 333, 444]
RHO = 0.05
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=ENV))
    return name


def evals(tag, mode, flags, deps, prio, wrap="", shift=""):
    for G in GS:
        for s in EVAL_SEEDS:
            t = f"{tag}_G{G}_full_s{s}"
            job(f"{DOM}:{t}", f"{wrap}{PY} {EV} --mode {mode} --goal-offset {G} --episodes 50 --eval-seed {s} "
                f"--nontrivial{shift} {flags} --tag {t}", deps, done=f"{R}/eval/{t}/result.json",
                prio=prio if G >= 100 else prio + 1)


def practice(tags_seeds, flags, deps, prio, wrap="", shift=""):
    out = []
    for tag, (G, s) in tags_seeds:
        out.append(job(f"{DOM}:{tag}", f"{wrap}{PY} {EV} --mode hier --split train --goal-offset {G} --episodes 50 "
                       f"--eval-seed {s}{shift} {flags} --tag {tag}", deps, done=f"{R}/eval/{tag}/result.json", prio=prio))
    return out


# 0. wait for the domain's LeWM (src/scene/train_lewm.py, log logs/lewm/<dom>.log)
j_wm = job(f"{DOM}:wait_lewm", f"while ! grep -q LEWM_DONE {W}/logs/lewm/{DOM}.log; do sleep 60; done", gpu=False, prio=0)
if DOM == "pointmaze":
    # PointMaze frames differ only in the agent's position: the BatchNorm running statistics lag the encoder during
    # training, so recompute them on training windows before anything uses the model (src/maze/recal_bn.py)
    j_wm = job(f"{DOM}:recal_bn", f"{PY} {W}/src/maze/recal_bn.py --h5 {W}/data/pointmaze/pointmaze.h5 "
               f"--ckpt {W}/data/pointmaze/hf_pointmaze --batches 300", [j_wm],
               done=f"{W}/data/pointmaze/hf_pointmaze/recal_bn.json", prio=0)
# 1. latent cache (8 shards) with the domain's own LeWM
CACHE = f"{W}/data/{DOM}/cache"
j_cache = [job(f"{DOM}:cache{i}", f"{PY} encode_cache.py --shard {i} --nshards 8 --out {CACHE}/shard_{i}.npz",
               [j_wm], done=f"{CACHE}/shard_{i}.npz", prio=0) for i in range(8)]
j_stats = job(f"{DOM}:action_stats", f"{PY} -c \"from ail_common import action_stats; action_stats()\"", [j_wm], gpu=False,
              done=f"{W}/data/{DOM}/action_stats.json", prio=0)
for sk, sflag in CFG["shifts"].items():
    evals(f"{sk}ntflat", "flat", "", [j_stats], 5, shift=sflag)
L1X = f"{R}/l1ft/l1ft_expert_only"
j_l1x = None
for h in (0, 1, 2):
    hlname = "hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}"
    HL = f"{R}/hl/{hlname}/hl_final.pt"
    j_hl = job(f"{DOM}:h{h}:train_hl", f"{PY} train_hl.py --name {hlname} --seed {h} --steps 10000 && "
               f"cp {R}/hl/{hlname}/hl.pt {HL}", j_cache + [j_stats], done=HL, prio=0)
    for sk, sflag in CFG["shifts"].items():
        P = f"h{h}_{sk}"                      # run/model name prefix; sk = '' (standard) or 'rp' (shifted)
        ts = lambda seeds, fmt: [(fmt.format(G=G, s=s), (G, s)) for G in PG for s in seeds]
        r0 = ts([1001, 1002, 1003, 1004], P + "hier_G{G}_full_s{s}_train")
        j_r0 = practice(r0, f"--hl {HL}", [j_hl], 1, shift=sflag)
        r0s = " ".join(t for t, _ in r0)
        PHI0, PHIX, L10 = f"{R}/phi/{P}phi_r0/phi.pt", f"{R}/phi/h{h}_phiExp_n100k/phi.pt", f"{R}/l1ft/{P}l1ft_r0"
        j_phi = job(f"{DOM}:{P}phi_r0", f"{PY} train_phi.py --name {P}phi_r0 --hindsight --runs {r0s}", j_r0, done=PHI0, prio=2)
        j_l1 = job(f"{DOM}:{P}l1ft_r0", f"{PY} finetune_l1.py --name {P}l1ft_r0 --runs {r0s}", j_r0,
                   done=f"{L10}/weights.pt", prio=2)
        if sk == "":
            j_phix = job(f"{DOM}:h{h}:phiExp", f"{PY} train_phi.py --name h{h}_phiExp_n100k --hindsight --source expert "
                         f"--n-expert 100000 --hl {HL}", [j_hl], done=PHIX, prio=2)
            if h == 0:
                j_l1x = job(f"{DOM}:l1ft_expert_only", f"{PY} finetune_l1.py --name l1ft_expert_only --agent-frac 0.0 "
                            f"--runs {r0s}", j_r0, done=f"{L1X}/weights.pt", prio=2)
        ROUTE0 = f"{R}/route/{P}r0.json"
        j_route0 = job(f"{DOM}:{P}route_r0", f"{PY} route.py --eval-dir {R}/eval --runs {r0s} --rho-h {RHO} --out {ROUTE0}",
                       j_r0, gpu=False, done=ROUTE0, prio=2)
        t = lambda m: f"{P}nt{m}"
        evals(t("hier"), "hier", f"--hl {HL}", [j_hl], 4, shift=sflag)
        evals(t("hierPhi"), "hier", f"--hl {HL} --phi {PHI0}", [j_phi], 4, shift=sflag)
        evals(t("hierL1ft"), "hier", f"--hl {HL} --wm-dir {L10}", [j_l1], 4, shift=sflag)
        evals(t("hierL1ftPhi"), "hier", f"--hl {HL} --wm-dir {L10} --phi {PHI0}", [j_l1, j_phi], 4, shift=sflag)
        evals(t("flatL1ft"), "flat", f"--wm-dir {L10}", [j_l1], 5, shift=sflag)
        if sk == "":
            evals(t("hierPhiExp"), "hier", f"--hl {HL} --phi {PHIX}", [j_phix], 4)
            evals(t("hierL1ftExp"), "hier", f"--hl {HL} --wm-dir {L1X}", [j_l1x], 5)
            K = f"{R}/kappa/h{h}_kappa_r0/kappa.pt"
            j_k = job(f"{DOM}:h{h}:kappa", f"{PY} train_kappa.py --name h{h}_kappa_r0 --hindsight --runs {r0s}", j_r0,
                      done=K, prio=2)
            evals(t("hierK1"), "hier", f"--hl {HL} --kappa {K} --kappa-weight 0.3", [j_k], 5)
            RL = f"{R}/hl/h{h}_hlRelabel_r0/hl_final.pt"
            j_rl = job(f"{DOM}:h{h}:relabel", f"{PY} train_hl_relabel.py --name h{h}_hlRelabel_r0 --hl {HL} --runs {r0s} "
                       f"--seed {h}", j_r0, done=f"{R}/hl/h{h}_hlRelabel_r0/report.json", prio=2)
            evals(t("hierRelabel"), "hier", f"--hl {RL}", [j_rl], 5)
        # Alg. 1: round-1 practice with the routed planner, refit on R0 + R1
        r1 = ts([1101, 1102, 1103, 1104], P + "r1_G{G}_full_s{s}_train")
        j_r1 = practice(r1, f"--hl {HL}", [j_route0, j_phi, j_l1], 3,
                        wrap=f"{PY} dyncmd.py --route {ROUTE0} --phi {PHI0} --l1 {L10} -- ", shift=sflag)
        r1s = " ".join(x for x, _ in r1)
        ROUTE1, FINAL = f"{R}/route/{P}r1.json", f"{R}/route/{P}final.json"
        j_route1 = job(f"{DOM}:{P}route_r1", f"{PY} route.py --eval-dir {R}/eval --runs {r1s} --rho-h {RHO} --out {ROUTE1}",
                       j_r1, gpu=False, done=ROUTE1, prio=3)
        j_refit = job(f"{DOM}:{P}refit", f"{PY} refit.py --py {PY} --route0 {ROUTE0} --route1 {ROUTE1} --phi0 {PHI0} "
                      f"--l10 {L10} --runs0 {r0s} --runs1 {r1s} --phi-name {P}phi_r01 --l1-name {P}l1ft_r01 "
                      f"--runs-root {R} --out {FINAL}", [j_route1], done=FINAL, prio=3)
        evals(t("ours1"), "hier", f"--hl {HL}", [j_refit], 4, wrap=f"{PY} dyncmd.py --final {FINAL} -- ", shift=sflag)
        if sk == "":
            # DAgger control: round-0 levels refit on R0 + as many more round-0 episodes (not re-collected)
            r0x = ts([1005, 1006, 1007, 1008], P + "hier_G{G}_full_s{s}_train")
            j_r0x = practice(r0x, f"--hl {HL}", [j_hl], 3)
            FX = f"{R}/route/{P}final_ctrl2x.json"
            j_cx = job(f"{DOM}:{P}refit_ctrl2x", f"{PY} refit.py --py {PY} --route0 {ROUTE0} --route1 {ROUTE0} --phi0 {PHI0} "
                       f"--l10 {L10} --runs0 {r0s} --runs1 {' '.join(x for x, _ in r0x)} --phi-name {P}phi_r00x "
                       f"--l1-name {P}l1ft_r00x --runs-root {R} --out {FX}", j_r0x + [j_route0], done=FX, prio=3)
            evals(t("ctrl2x"), "hier", f"--hl {HL}", [j_cx], 4, wrap=f"{PY} dyncmd.py --final {FX} -- ")

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=PER_GPU, max_gpu_procs=12, cpu_slots=8,
                      log_dir=f"{W}/logs/dag_icml_{DOM}"), indent=1))
