#!/usr/bin/env python3
"""Post-hoc analyses for the multi-seed study, per domain and high-level seed h (paper Table I and Fig. 2a):
  - high level's one-segment landing error on held-out demonstrator transitions (hl_expert_heldout.py)
  - landing error of f_H / no-motion / Phi(agent) / Phi(100k demonstrator) on held-out agent subgoal segments
  - low-level 25-step model error on agent vs demonstrator actions for base / adapted-on-agent / adapted-on-demonstrator
  - failure attribution (route.py statistics) per method at G = 100 and 150 over the 5 eval seeds
Usage: python3 plan_post.py [--ready] > plan_post.json; python3 dag.py plan_post.json
  --ready keeps only jobs whose input files all exist (run again later for the rest; finished jobs are skipped).
"""
import json
import os
import sys

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
DOMS = {"pusht": (os.environ.get("LEWM_PY", "python"), "", {"AIL_DOMAIN": "pusht", **THREADS}),
        "cube": (f"{W}/envs/ail/bin/python", "nt", {"AIL_DOMAIN": "cube", "MUJOCO_GL": "egl", **THREADS}),
        "tworoom": (os.environ.get("LEWM_PY", "python"), "nt",
                    {"AIL_DOMAIN": "tworoom", **THREADS})}
# goal offsets per domain: held-out runs used for landing/model errors, round-0 practice, attribution
HELD_G = {"pusht": (50, 100, 150), "cube": (50, 100, 150), "tworoom": (25, 50, 100)}
PRAC_G = {"pusht": (50, 100, 150), "cube": (50, 100, 150), "tworoom": (50, 100)}
ATTR_G = {"pusht": (100, 150), "cube": (100, 150), "tworoom": (50, 100)}
jobs = []


READY = "--ready" in sys.argv


def job(name, cmd, env, gpu=True, done=None, prio=5, inputs=()):
    if READY and not all(os.path.exists(f) for f in inputs):
        return
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[], gpu=gpu, done=done, prio=prio, env=env))


def res(R, runs):
    return [f"{R}/eval/{r}/result.json" for r in runs.split()]


for dom, (py, nt, env) in DOMS.items():
    R = f"{W}/runs/{dom}"
    A = f"{R}/analysis"
    for h in (0, 1, 2):
        pre = "" if h == 0 else f"h{h}_"
        hl = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
        if h == 0 and dom != "tworoom":
            m = (dict(hier="hier", phi="hierPhi", phi_exp="hierPhiExp100k", l1="hierL1ft", both="hierL1ftPhi0") if dom == "pusht"
                 else dict(hier="nthier", phi="nthierPhi", phi_exp="nthierPhiExp100k", l1="nthierL1ft", both="nthierL1ftPhi0"))
        else:
            m = {k: f"h{h}_{nt}{v}" for k, v in dict(hier="hier", phi="hierPhi", phi_exp="hierPhiExp", l1="hierL1ft",
                                                        both="hierL1ftPhi").items()}
        m["ours1"] = f"h{h}_{nt}ours1"
        held = " ".join(f"{m['hier']}_G{G}_full_s{s}" for G in HELD_G[dom] for s in (111, 123, 222))
        job(f"{dom}:h{h}:hl_expert", f"{py} hl_expert_heldout.py --hl {hl} --out {A}/hl_expert_landing_h{h}.json", env,
            done=f"{A}/hl_expert_landing_h{h}.json", inputs=[hl])
        job(f"{dom}:h{h}:xeval_phi", f"{py} xeval_phi.py --subgoal-only --runs {held} --phis {pre}phi_r0 {pre}phiExp_n100k "
            f"--out {A}/xeval_phi_h{h}.json", env, done=f"{A}/xeval_phi_h{h}.json",
            inputs=res(R, held) + [f"{R}/phi/{pre}phi_r0/phi.pt", f"{R}/phi/{pre}phiExp_n100k/phi.pt"])
        job(f"{dom}:h{h}:model_err", f"{py} eval_model_err.py --wm-dirs base {pre}l1ft_r0 l1ft_expert_only --runs {held} "
            f"--out {A}/model_err_h{h}.json", env, done=f"{A}/model_err_h{h}.json",
            inputs=res(R, held) + [f"{R}/l1ft/{pre}l1ft_r0/weights.pt", f"{R}/l1ft/l1ft_expert_only/weights.pt"])
        job(f"{dom}:h{h}:landing_vs_model", f"{py} landing_vs_model.py --runs {held} --phi {pre}phi_r0 "
            f"--out {A}/landing_vs_model_h{h}.json", env, done=f"{A}/landing_vs_model_h{h}.json",
            inputs=res(R, held) + [f"{R}/phi/{pre}phi_r0/phi.pt"])
        r0 = " ".join(f"{pre}hier_G{G}_full_s{s}_train" for G in PRAC_G[dom] for s in (1001, 1002, 1003, 1004))
        for tau in (50, 100):
            out = f"{A}/route_tau/h{h}_r0_tau{tau}.json"
            job(f"{dom}:h{h}:route_tau{tau}", f"python3 route.py --eval-dir {R}/eval --runs {r0} --tau {tau} --out {out}",
                env, gpu=False, done=out, prio=6, inputs=res(R, r0))
        for key, tag in m.items():
            for G in ATTR_G[dom]:
                runs = " ".join(f"{tag}_G{G}_full_s{s}" for s in (111, 123, 222, 333, 444))
                out = f"{A}/attr/h{h}_{key}_G{G}.json"
                job(f"{dom}:h{h}:attr_{key}_G{G}", f"python3 route.py --eval-dir {R}/eval --runs {runs} --out {out}", env,
                    gpu=False, done=out, prio=6, inputs=res(R, runs))
        # DAgger matrix (Fig. 2b): low-level models M0 (offline), M1 (+ round-0 data), M2 (+ round-0 and round-1 data)
        # on held-out segments of planners pi0 (HWM-style), pi1 (after the round-0 update, plans with M1) and
        # pi2 (after the round-1 update = Alg. 1 two rounds, plans with M2). Expert error comes with every file.
        wms = ["base", f"{pre}l1ft_r0", f"h{h}_l1ft_r01"]
        try:   # the round-1 planner is whatever round-0 routing selected
            r = json.load(open(f"{R}/route/h{h}_r0.json"))
            pi1 = m["both"] if r["fire_high"] and r["fire_low"] else m["l1"] if r["fire_low"] else m["phi"]
        except OSError:
            pi1 = m["both"]
        pis = dict(pi0=m["hier"], pi1=pi1, pi2=m["ours1"])
        for j, tag in pis.items():
            runs = " ".join(f"{tag}_G{G}_full_s{s}" for G in HELD_G[dom] for s in (111, 123, 222))
            out = f"{A}/dagger/h{h}_{j}.json"
            job(f"{dom}:h{h}:dagger_{j}", f"{py} eval_model_err.py --wm-dirs {' '.join(wms)} --runs {runs} --out {out}",
                env, done=out, inputs=res(R, runs) + [f"{R}/l1ft/{w}/weights.pt" for w in wms[1:]])

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=2, cpu_slots=16, log_dir=f"{W}/logs/dag_post"), indent=1))
