#!/usr/bin/env python3
"""TwoRoom, stage B: the full study on a third domain, same protocol as Push-T and Cube (plan_multiseed.py +
plan_ctrl.py), for high-level seeds 0-2 (trained in stage A).

Per seed h: round-0 practice (600 train-split episodes, HWM-style planner) -> Phi from agent data, Phi from 100k
demonstrator pairs, low level adapted on agent data -> Alg. 1 routing -> round-1 practice with the routed planner ->
routing -> refit on R0+R1 ("ours1"); DAgger control "ctrl2x" (round-0 levels refit on R0 + 600 more round-0 episodes).
Held-out evaluation on non-trivial tasks (--min-move) for every method x G x eval seeds {111, 123, 222, 333, 444}.
Tags: held-out runs are h{h}_nt<method>_G<G>_full_s<seed>; flat CEM is ntflat (no high level).
Usage: python3 plan_tworoom_main.py "<eval Gs>" "<practice Gs>" <min_move_px> > plan.json
"""
import os
import json
import sys

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/tworoom"
PY = os.environ.get("LEWM_PY", "python")
EV = "run_eval_tworoom.py"
ENV = {"AIL_DOMAIN": "tworoom", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
GS = [int(x) for x in sys.argv[1].split()] if len(sys.argv) > 1 else [25, 50, 100]
PRACTICE_G = [int(x) for x in sys.argv[2].split()] if len(sys.argv) > 2 else [50, 100]
MM = float(sys.argv[3]) if len(sys.argv) > 3 else 32.0
EVAL_SEEDS = [111, 123, 222, 333, 444]
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=ENV))
    return name


def evals(tag, mode, flags, deps, prio):
    for G in GS:
        for s in EVAL_SEEDS:
            t = f"{tag}_G{G}_full_s{s}"
            job(f"tworoom:{t}", f"{PY} {EV} --mode {mode} --goal-offset {G} --episodes 50 --eval-seed {s} "
                f"--min-move {MM} {flags} --tag {t}", deps, done=f"{R}/eval/{t}/result.json", prio=prio)


def practice(tags_seeds, flags, deps, prio, wrap=""):
    out = []
    for tag, (G, s) in tags_seeds:
        out.append(job(f"tworoom:{tag}", f"{wrap}{PY} {EV} --mode hier --split train --goal-offset {G} --episodes 50 "
                       f"--eval-seed {s} {flags} --tag {tag}", deps, done=f"{R}/eval/{tag}/result.json", prio=prio))
    return out


evals("ntflat", "flat", "", [], 5)
L1X = f"{R}/l1ft/l1ft_expert_only"
j_l1x = None
for h in (0, 1, 2):
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    pre = "" if h == 0 else f"h{h}_"
    # the high level is trained by plan_tworoom_setup.py (another runner): wait for its file
    j_hl = job(f"tworoom:h{h}:wait_hl", f"while [ ! -f {HL} ]; do sleep 60; done", gpu=False, prio=0)
    ts = lambda seeds, fmt: [(fmt.format(G=G, s=s), (G, s)) for G in PRACTICE_G for s in seeds]
    r0 = ts([1001, 1002, 1003, 1004], pre + "hier_G{G}_full_s{s}_train")
    j_r0 = practice(r0, f"--hl {HL}", [j_hl], 1)
    r0s = " ".join(t for t, _ in r0)
    PHI0, PHIX, L10 = f"{R}/phi/{pre}phi_r0/phi.pt", f"{R}/phi/{pre}phiExp_n100k/phi.pt", f"{R}/l1ft/{pre}l1ft_r0"
    j_phi = job(f"tworoom:h{h}:phi_r0", f"{PY} train_phi.py --name {pre}phi_r0 --hindsight --runs {r0s}", j_r0,
                done=PHI0, prio=2)
    j_phix = job(f"tworoom:h{h}:phiExp", f"{PY} train_phi.py --name {pre}phiExp_n100k --hindsight --source expert "
                 f"--n-expert 100000 --hl {HL}", [j_hl], done=PHIX, prio=2)
    j_l1 = job(f"tworoom:h{h}:l1ft_r0", f"{PY} finetune_l1.py --name {pre}l1ft_r0 --runs {r0s}", j_r0,
               done=f"{L10}/weights.pt", prio=2)
    if h == 0:
        j_l1x = job("tworoom:l1ft_expert_only", f"{PY} finetune_l1.py --name l1ft_expert_only --agent-frac 0.0 --runs {r0s}",
                    j_r0, done=f"{L1X}/weights.pt", prio=2)
    ROUTE0 = f"{R}/route/h{h}_r0.json"
    j_route0 = job(f"tworoom:h{h}:route_r0", f"{PY} route.py --eval-dir {R}/eval --runs {r0s} --out {ROUTE0}", j_r0,
                   gpu=False, done=ROUTE0, prio=2)
    t = lambda m: f"h{h}_nt{m}"
    evals(t("hier"), "hier", f"--hl {HL}", [j_hl], 4)
    evals(t("hierPhiExp"), "hier", f"--hl {HL} --phi {PHIX}", [j_phix], 4)
    evals(t("hierPhi"), "hier", f"--hl {HL} --phi {PHI0}", [j_phi], 4)
    evals(t("hierL1ft"), "hier", f"--hl {HL} --wm-dir {L10}", [j_l1], 4)
    evals(t("hierL1ftPhi"), "hier", f"--hl {HL} --wm-dir {L10} --phi {PHI0}", [j_l1, j_phi], 4)
    evals(t("hierL1ftExp"), "hier", f"--hl {HL} --wm-dir {L1X}", [j_l1x], 5)
    r1 = ts([1101, 1102, 1103, 1104], f"h{h}_r1_" + "G{G}_full_s{s}_train")
    j_r1 = practice(r1, f"--hl {HL}", [j_route0, j_phi, j_l1], 3,
                    wrap=f"{PY} dyncmd.py --route {ROUTE0} --phi {PHI0} --l1 {L10} -- ")
    r1s = " ".join(x for x, _ in r1)
    ROUTE1, FINAL = f"{R}/route/h{h}_r1.json", f"{R}/route/h{h}_final.json"
    j_route1 = job(f"tworoom:h{h}:route_r1", f"{PY} route.py --eval-dir {R}/eval --runs {r1s} --out {ROUTE1}", j_r1,
                   gpu=False, done=ROUTE1, prio=3)
    j_refit = job(f"tworoom:h{h}:refit", f"{PY} refit.py --py {PY} --route0 {ROUTE0} --route1 {ROUTE1} --phi0 {PHI0} "
                  f"--l10 {L10} --runs0 {r0s} --runs1 {r1s} --phi-name h{h}_phi_r01 --l1-name h{h}_l1ft_r01 "
                  f"--runs-root {R} --out {FINAL}", [j_route1], done=FINAL, prio=3)
    evals(t("ours1"), "hier", f"--hl {HL}", [j_refit], 4)
    for job_ in jobs[-len(GS) * len(EVAL_SEEDS):]:      # ours1 evals run through dyncmd with the final components
        job_["cmd"] = job_["cmd"].replace(f"&& {PY} {EV}", f"&& {PY} dyncmd.py --final {FINAL} -- {PY} {EV}")
    r0x = ts([1005, 1006, 1007, 1008], pre + "hier_G{G}_full_s{s}_train")
    j_r0x = practice(r0x, f"--hl {HL}", [j_hl], 3)
    FX = f"{R}/route/h{h}_final_ctrl2x.json"
    j_cx = job(f"tworoom:h{h}:refit_ctrl2x", f"{PY} refit.py --py {PY} --route0 {ROUTE0} --route1 {ROUTE0} --phi0 {PHI0} "
               f"--l10 {L10} --runs0 {r0s} --runs1 {' '.join(x for x, _ in r0x)} --phi-name h{h}_phi_r00x "
               f"--l1-name h{h}_l1ft_r00x --runs-root {R} --out {FX}", j_r0x + [j_route0], done=FX, prio=3)
    evals(t("ctrl2x"), "hier", f"--hl {HL}", [j_cx], 4)
    for job_ in jobs[-len(GS) * len(EVAL_SEEDS):]:
        job_["cmd"] = job_["cmd"].replace(f"&& {PY} {EV}", f"&& {PY} dyncmd.py --final {FX} -- {PY} {EV}")

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=6, max_gpu_procs=12, cpu_slots=8,
                      log_dir=f"{W}/logs/dag_tworoom"), indent=1))
