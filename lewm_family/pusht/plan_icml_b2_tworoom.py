#!/usr/bin/env python3
"""ICML extension, batch 2 (TwoRoom, three high-level seeds, non-trivial tasks, G in {25, 50, 100}).

The routing threshold is re-set on all three development domains to rho_H = 5% (Push-T 27-46%, Cube <= 3.5%,
TwoRoom 9-13% competence failures), so on TwoRoom Alg. 1 now updates BOTH levels. Round 1 under this rule is the
existing hierL1ftPhi planner (Phi_r0 + l1ft_r0). This batch runs the rest of Alg. 1 under the rule:
  route_r0 (rho_H=0.05) -> round-1 practice with both levels (seeds 1101-1104, tags h{h}_r1b_*) -> route -> refit both
  on R0+R1b -> eval  h{h}_ntours1b   (Alg. 1 round 2)
  round-2 practice with that planner (seeds 1201-1204, h{h}_r2b_*) -> route -> refit on R0+R1b+R2b
                  -> eval  h{h}_ntours2b   (round 3)
  DAgger control: both levels refit on R0 + 600 more round-0 episodes (existing seeds 1005-1008) -> h{h}_ntctrl2xb
Baselines on TwoRoom: relabelled high level (h{h}_nthierRelabel) and miss penalty kappa, lambda = 0.3 (h{h}_nthierK1).
Usage: python3 plan_icml_b2_tworoom.py > ../../logs/plan_icml_b2.json && python3 dag.py ../../logs/plan_icml_b2.json
"""
import os
import json

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
R = f"{W}/runs/tworoom"
PY = os.environ.get("LEWM_PY", "python")
EV = "run_eval_tworoom.py"
ENV = {"AIL_DOMAIN": "tworoom", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
GS = [25, 50, 100]
PRACTICE_G = [50, 100]
MM = 32.0
RHO = 0.05
EVAL_SEEDS = [111, 123, 222, 333, 444]
jobs = []


def job(name, cmd, deps=(), gpu=True, done=None, prio=5):
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[d for d in deps if d], gpu=gpu, done=done,
                     prio=prio, env=ENV))
    return name


def evals(tag, flags, deps, prio, wrap=""):
    for G in GS:
        for s in EVAL_SEEDS:
            t = f"{tag}_G{G}_full_s{s}"
            job(f"b2:{t}", f"{wrap}{PY} {EV} --mode hier --goal-offset {G} --episodes 50 --eval-seed {s} "
                f"--min-move {MM} {flags} --tag {t}", deps, done=f"{R}/eval/{t}/result.json", prio=prio)


def practice(tags_seeds, flags, deps, prio, wrap=""):
    out = []
    for tag, (G, s) in tags_seeds:
        out.append(job(f"b2:{tag}", f"{wrap}{PY} {EV} --mode hier --split train --goal-offset {G} --episodes 50 "
                       f"--eval-seed {s} {flags} --tag {tag}", deps, done=f"{R}/eval/{tag}/result.json", prio=prio))
    return out


for h in (0, 1, 2):
    HL = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
    pre = "" if h == 0 else f"h{h}_"
    ts = lambda seeds, fmt: [(fmt.format(G=G, s=s), (G, s)) for G in PRACTICE_G for s in seeds]
    r0s = " ".join(t for t, _ in ts([1001, 1002, 1003, 1004], pre + "hier_G{G}_full_s{s}_train"))
    r0xs = " ".join(t for t, _ in ts([1005, 1006, 1007, 1008], pre + "hier_G{G}_full_s{s}_train"))
    PHI0, L10 = f"{R}/phi/{pre}phi_r0/phi.pt", f"{R}/l1ft/{pre}l1ft_r0"
    ROUTE0 = f"{R}/route/h{h}_r0_rho5.json"
    j_route0 = job(f"b2:h{h}:route_r0", f"{PY} route.py --eval-dir {R}/eval --runs {r0s} --rho-h {RHO} --out {ROUTE0}",
                   gpu=False, done=ROUTE0, prio=0)
    # round 1 practice with the planner selected by the new rule (both levels), then refit both on R0 + R1b
    r1 = ts([1101, 1102, 1103, 1104], f"h{h}_r1b_" + "G{G}_full_s{s}_train")
    j_r1 = practice(r1, f"--hl {HL}", [j_route0], 1, wrap=f"{PY} dyncmd.py --route {ROUTE0} --phi {PHI0} --l1 {L10} -- ")
    r1s = " ".join(x for x, _ in r1)
    ROUTE1, FINAL = f"{R}/route/h{h}_r1b_rho5.json", f"{R}/route/h{h}_final_rho5.json"
    j_route1 = job(f"b2:h{h}:route_r1", f"{PY} route.py --eval-dir {R}/eval --runs {r1s} --rho-h {RHO} --out {ROUTE1}",
                   j_r1, gpu=False, done=ROUTE1, prio=1)
    j_refit = job(f"b2:h{h}:refit", f"{PY} refit.py --py {PY} --route0 {ROUTE0} --route1 {ROUTE1} --phi0 {PHI0} "
                  f"--l10 {L10} --runs0 {r0s} --runs1 {r1s} --phi-name h{h}_phi_r01b --l1-name h{h}_l1ft_r01b "
                  f"--runs-root {R} --out {FINAL}", [j_route1], done=FINAL, prio=1)
    evals(f"h{h}_ntours1b", f"--hl {HL}", [j_refit], 2, wrap=f"{PY} dyncmd.py --final {FINAL} -- ")
    # round 2 practice with the round-2 planner -> refit on R0 + R1b + R2b
    r2 = ts([1201, 1202, 1203, 1204], f"h{h}_r2b_" + "G{G}_full_s{s}_train")
    j_r2 = practice(r2, f"--hl {HL}", [j_refit], 3, wrap=f"{PY} dyncmd.py --final {FINAL} -- ")
    r2s = " ".join(x for x, _ in r2)
    ROUTE2, FINAL2 = f"{R}/route/h{h}_r2b_rho5.json", f"{R}/route/h{h}_final2_rho5.json"
    j_route2 = job(f"b2:h{h}:route_r2", f"{PY} route.py --eval-dir {R}/eval --runs {r2s} --rho-h {RHO} --out {ROUTE2}",
                   j_r2, gpu=False, done=ROUTE2, prio=3)
    j_refit2 = job(f"b2:h{h}:refit2", f"{PY} refit_k.py --py {PY} --prev {FINAL} --route {ROUTE2} --runs {r0s} {r1s} {r2s} "
                   f"--phi-name h{h}_phi_r012b --l1-name h{h}_l1ft_r012b --runs-root {R} --out {FINAL2}",
                   [j_route2], done=FINAL2, prio=3)
    evals(f"h{h}_ntours2b", f"--hl {HL}", [j_refit2], 4, wrap=f"{PY} dyncmd.py --final {FINAL2} -- ")
    # DAgger control under the new rule: both levels refit on R0 + R0x (as much data, NOT re-collected)
    FX = f"{R}/route/h{h}_final_ctrl2x_rho5.json"
    j_cx = job(f"b2:h{h}:refit_ctrl2x", f"{PY} refit.py --py {PY} --route0 {ROUTE0} --route1 {ROUTE0} --phi0 {PHI0} "
               f"--l10 {L10} --runs0 {r0s} --runs1 {r0xs} --phi-name h{h}_phi_r00xb --l1-name h{h}_l1ft_r00xb "
               f"--runs-root {R} --out {FX}", [j_route0], done=FX, prio=2)
    evals(f"h{h}_ntctrl2xb", f"--hl {HL}", [j_cx], 3, wrap=f"{PY} dyncmd.py --final {FX} -- ")
    # baselines
    RL = f"{R}/hl/h{h}_hlRelabel_r0/hl_final.pt"
    j_rl = job(f"b2:h{h}:relabel", f"{PY} train_hl_relabel.py --name h{h}_hlRelabel_r0 --hl {HL} --runs {r0s} --seed {h}",
               done=f"{R}/hl/h{h}_hlRelabel_r0/report.json", prio=0)
    evals(f"h{h}_nthierRelabel", f"--hl {RL}", [j_rl], 2)
    K = f"{R}/kappa/h{h}_kappa_r0/kappa.pt"
    j_k = job(f"b2:h{h}:kappa", f"{PY} train_kappa.py --name h{h}_kappa_r0 --hindsight --runs {r0s}", done=K, prio=0)
    evals(f"h{h}_nthierK1", f"--hl {HL} --kappa {K} --kappa-weight 0.3", [j_k], 3)

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=4, max_gpu_procs=10, cpu_slots=8,
                      log_dir=f"{W}/logs/dag_icml_b2"), indent=1))
