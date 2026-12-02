#!/usr/bin/env python3
"""Update policies (App. K.4): three policies under the same fixed two-round practice budget.

  lapa  : Alg. 1 (failed segment = competence if p > e; update H if share >= rho_H = 5%, L if dynamics share >= rho_L = 50%)
  ptau  : the same thresholds, but a failed segment counts as competence if the planner predicted the miss (p > tau)
  Lonly : always adapt only the low level (in each round)

Every policy runs the same schedule: round-0 practice (shared) -> decision 0 -> round-1 practice with the planner that
decision 0 selects (same seeds and episode counts for every policy) -> decision 1 -> refit the selected levels on R0+R1
(refit.py, unchanged) -> held-out evaluation.

Policies that make the same decisions run the same algorithm. To keep that exact (a paired difference of zero instead of
GPU noise), every artefact is keyed by the decisions that produced it, computed once and shared:
  round-1 practice run  <P>r1rv<sig0>_G<G>_full_s<s>_train          (sig = H, L, HL or 0 = no update)
  final planner         <runs>/route/<P>final_rv_<sig0>_<sig1>.json
  evaluation run        <P>ntrv_<sig0>_<sig1>_G<G>_full_s<s>
A per-policy marker under <runs>/review/ records which shared artefact the policy used.

Subcommands (all take --dom --h --pol):
  route0                    write the policy's decision 0
  practice --G --s          round-1 practice run of the policy
  route1                    decision 1 on the policy's round-1 practice
  refit                     final planner
  eval --G --s [--ev-args]  held-out evaluation of the final planner
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

W = os.environ.get("LAPA_ROOT", ".")
PY = os.environ.get("PY", sys.executable)
EV = {"pusht": "run_eval.py", "cube": "run_eval_cube.py", "tworoom": "run_eval_tworoom.py",
      "scene": "run_eval_scene.py", "pointmaze": "run_eval_pointmaze.py"}
NT = {"pusht": "", "cube": " --min-move 0.05", "tworoom": " --min-move 32", "scene": " --nontrivial",
      "pointmaze": " --nontrivial"}
PG = {"tworoom": [50, 100]}
R1_SEEDS = [1101, 1102, 1103, 1104]
RHO_H, RHO_L, TAU = 0.05, 0.5, 75.0


def sig(d):
    s = ("H" if d["fire_high"] else "") + ("L" if d["fire_low"] else "")
    return s or "0"


def once(key_dir: Path, done: Path, cmd: str):
    """Run `cmd` once for a shared artefact: the first caller takes the lock and runs it, later callers wait."""
    while True:
        if done.exists():
            return
        try:
            key_dir.mkdir(parents=True)
        except FileExistsError:
            time.sleep(20)
            continue
        print("RUN", cmd, flush=True)
        rc = subprocess.run(cmd, shell=True).returncode
        if rc != 0 or not done.exists():
            key_dir.rmdir()
            sys.exit(f"failed rc={rc}: {cmd}")
        return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["route0", "practice", "route1", "refit", "eval"])
    p.add_argument("--dom", required=True)
    p.add_argument("--h", type=int, required=True)
    p.add_argument("--pol", required=True, choices=["lapa", "ptau", "Lonly"])
    p.add_argument("--G", type=int)
    p.add_argument("--s", type=int)
    p.add_argument("--episodes", type=int, default=50)
    a = p.parse_args()
    R = Path(W) / "runs" / a.dom
    P = f"h{a.h}_"
    HL = R / "hl" / ("hl_k5_u8_m3" if a.h == 0 else f"hl_k5_u8_m3_s{a.h}") / "hl_final.pt"
    PHI0, L10 = R / "phi" / f"{P}phi_r0" / "phi.pt", R / "l1ft" / f"{P}l1ft_r0"
    RV = R / "review"
    LOCK = RV / "locks"
    pg = PG.get(a.dom, [50, 100, 150])
    r0s = [f"{P}hier_G{G}_full_s{s}_train" for G in pg for s in (1001, 1002, 1003, 1004)]
    rt0, rt1 = RV / f"{P}{a.pol}_route0.json", RV / f"{P}{a.pol}_route1.json"
    fixed = {"Lonly": dict(fire_high=False, fire_low=True)}
    rule = {"lapa": "pe", "ptau": "ptau"}.get(a.pol)
    ev, nt = EV[a.dom], NT[a.dom]
    RV.mkdir(parents=True, exist_ok=True)
    (R / "route").mkdir(parents=True, exist_ok=True)

    def decide(runs, out):
        if a.pol in fixed:
            out.write_text(json.dumps(dict(policy=a.pol, runs=runs, **fixed[a.pol]), indent=1))
        else:
            subprocess.run(f"{PY} route.py --eval-dir {R}/eval --runs {' '.join(runs)} --rho-h {RHO_H} --rho-l {RHO_L} "
                           f"--tau {TAU} --rule {rule} --out {out}", shell=True, check=True)

    if a.stage == "route0":
        decide(r0s, rt0)
        print("DECISION0", a.pol, sig(json.loads(rt0.read_text())))
        return
    s0 = sig(json.loads(rt0.read_text()))
    r1s = [f"{P}r1rv{s0}_G{G}_full_s{s}_train" for G in pg for s in R1_SEEDS]
    if a.stage == "practice":
        tag = f"{P}r1rv{s0}_G{a.G}_full_s{a.s}_train"
        extra = (f" --phi {PHI0}" if "H" in s0 else "") + (f" --wm-dir {L10}" if "L" in s0 else "")
        cmd = (f"{PY} {ev} --mode hier --split train --goal-offset {a.G} --episodes {a.episodes} --eval-seed {a.s} "
               f"--hl {HL}{extra} --tag {tag}")
        once(LOCK / tag, R / "eval" / tag / "result.json", cmd)
        (RV / f"{P}{a.pol}_practice_G{a.G}_s{a.s}.done").write_text(tag)
        return
    if a.stage == "route1":
        decide(r1s, rt1)
        print("DECISION1", a.pol, s0, sig(json.loads(rt1.read_text())))
        return
    s1 = sig(json.loads(rt1.read_text()))
    key = f"{s0}_{s1}"
    final = R / "route" / f"{P}final_rv_{key}.json"
    if a.stage == "refit":
        cmd = (f"{PY} refit.py --py {PY} --route0 {rt0} --route1 {rt1} --phi0 {PHI0} --l10 {L10} "
               f"--runs0 {' '.join(r0s)} --runs1 {' '.join(r1s)} --phi-name {P}phi_rv_{key} --l1-name {P}l1ft_rv_{key} "
               f"--runs-root {R} --out {final}")
        once(LOCK / f"final_{P}{key}", final, cmd)
        (RV / f"{P}{a.pol}_final.json").write_text(json.dumps(dict(key=key, final=str(final))))
        return
    if a.stage == "eval":
        tag = f"{P}ntrv_{key}_G{a.G}_full_s{a.s}"
        cmd = (f"{PY} dyncmd.py --final {final} -- {PY} {ev} --mode hier --goal-offset {a.G} --episodes {a.episodes} "
               f"--eval-seed {a.s}{nt} --hl {HL} --tag {tag}")
        once(LOCK / tag, R / "eval" / tag / "result.json", cmd)
        (RV / f"{P}{a.pol}_eval_G{a.G}_s{a.s}.done").write_text(tag)


if __name__ == "__main__":
    main()
