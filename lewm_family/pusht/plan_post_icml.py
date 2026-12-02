#!/usr/bin/env python3
"""Post-hoc analyses for the ICML version (extends plan_post.py; output files live next to the RSS ones).

Held-out domains (scene, libero, pointmaze; libero with the robot-initial-state shift as prefix 'rp'), per high-level seed h:
  high level's landing error on held-out demonstrator transitions; landing error of f_H / no motion / Phi(agent) /
  Phi(100k demonstrator pairs) on held-out agent subgoal segments; low-level 25-step error on agent vs demonstrator
  actions for base / adapted-on-agent / adapted-on-demonstrator; Phi vs the low level's own landing prediction;
  attribution (route.py statistics) per method; routing robustness to tau; low-level DAgger matrix.
Development domains: attribution of the new planners (Alg. 1 under rho_H = 5%, kappa, relabelled f_H) and routing
robustness of the later rounds.
Usage: python3 plan_post_icml.py [--ready] > plan.json; python3 dag.py plan.json
"""
import json
import os
import sys

W = os.environ.get("LAPA_ROOT", ".")
SRC = f"{W}/src/pusht"
TH = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
RT = os.environ.get("LEWM_PY", "python")
PYS = {"pusht": (RT, {"AIL_DOMAIN": "pusht", **TH}), "cube": (f"{W}/envs/ail/bin/python", {"AIL_DOMAIN": "cube", "MUJOCO_GL": "egl", **TH}),
       "tworoom": (RT, {"AIL_DOMAIN": "tworoom", **TH}), "scene": (f"{W}/envs/ail/bin/python", {"AIL_DOMAIN": "scene", "MUJOCO_GL": "egl", **TH}),
       "libero": (RT, {"AIL_DOMAIN": "libero", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", **TH}),
       "pointmaze": (f"{W}/envs/ail/bin/python", {"AIL_DOMAIN": "pointmaze", "MUJOCO_GL": "egl", **TH})}
SEEDS = (111, 123, 222, 333, 444)
READY = "--ready" in sys.argv
jobs = []


def job(name, cmd, env, gpu=True, done=None, prio=5, inputs=()):
    if READY and not all(os.path.exists(f) for f in inputs):
        return
    jobs.append(dict(name=name, cmd=f"cd {SRC} && {cmd}", deps=[], gpu=gpu, done=done, prio=prio, env=env))


def res(R, runs):
    return [f"{R}/eval/{r}/result.json" for r in runs.split()]


def attr(dom, h, key, tag, Gs, env):
    R, A = f"{W}/runs/{dom}", f"{W}/runs/{dom}/analysis"
    for G in Gs:
        runs = " ".join(f"{tag}_G{G}_full_s{s}" for s in SEEDS)
        out = f"{A}/attr/h{h}_{key}_G{G}.json"
        job(f"post:{dom}:h{h}:attr_{key}_G{G}", f"python3 route.py --eval-dir {R}/eval --runs {runs} --out {out}", env,
            gpu=False, done=out, prio=6, inputs=res(R, runs))


# ---------------------------------------------------------------- held-out domains
# held_g: goal offsets of the held-out analyses (gap table, model error, DAgger matrix); Scene/PointMaze evaluate the
# second and third high-level seeds at G = 100 and 150 only, so these analyses use those offsets for every seed
for dom, held_g, prac_g, attr_g in (("scene", (100, 150), (50, 100, 150), (100, 150)),
                                    ("libero", (25, 50, 100), (50, 100), (50, 100)),
                                    ("pointmaze", (100, 150), (50, 100, 150), (100, 150))):
    py, env = PYS[dom]
    R, A = f"{W}/runs/{dom}", f"{W}/runs/{dom}/analysis"
    for sk in ("", "rp") if dom == "libero" else ("",):
        for h in (0, 1, 2):
            P = f"h{h}_{sk}"
            sfx = f"_{sk}" if sk else ""
            hl = f"{R}/hl/" + ("hl_k5_u8_m3" if h == 0 else f"hl_k5_u8_m3_s{h}") + "/hl_final.pt"
            m = {k: f"{P}nt{v}" for k, v in dict(hier="hier", phi="hierPhi", l1="hierL1ft", both="hierL1ftPhi",
                                                 ours1="ours1").items()}
            if not sk:
                m.update(phi_exp=f"{P}nthierPhiExp", kappa=f"{P}nthierK1",
                         relabel=f"{P}nthierRelabel", ctrl2x=f"{P}ntctrl2x")
            held = " ".join(f"{m['hier']}_G{G}_full_s{s}" for G in held_g for s in (111, 123, 222))
            if not sk:
                job(f"post:{dom}:h{h}:hl_expert", f"{py} hl_expert_heldout.py --hl {hl} --out {A}/hl_expert_landing_h{h}.json",
                    env, done=f"{A}/hl_expert_landing_h{h}.json", inputs=[hl])
            phis = f"{P}phi_r0" + ("" if sk else f" h{h}_phiExp_n100k")
            job(f"post:{dom}:{P}xeval", f"{py} xeval_phi.py --subgoal-only --runs {held} --phis {phis} "
                f"--out {A}/xeval_phi_h{h}{sfx}.json", env, done=f"{A}/xeval_phi_h{h}{sfx}.json",
                inputs=res(R, held) + [f"{R}/phi/{p}/phi.pt" for p in phis.split()])
            wms = f"base {P}l1ft_r0" + ("" if sk else " l1ft_expert_only")
            job(f"post:{dom}:{P}model_err", f"{py} eval_model_err.py --wm-dirs {wms} --runs {held} "
                f"--out {A}/model_err_h{h}{sfx}.json", env, done=f"{A}/model_err_h{h}{sfx}.json",
                inputs=res(R, held) + [f"{R}/l1ft/{w}/weights.pt" for w in wms.split()[1:]])
            job(f"post:{dom}:{P}landing_vs_model", f"{py} landing_vs_model.py --runs {held} --phi {P}phi_r0 "
                f"--out {A}/landing_vs_model_h{h}{sfx}.json", env, done=f"{A}/landing_vs_model_h{h}{sfx}.json",
                inputs=res(R, held) + [f"{R}/phi/{P}phi_r0/phi.pt"])
            r0 = " ".join(f"{P}hier_G{G}_full_s{s}_train" for G in prac_g for s in (1001, 1002, 1003, 1004))
            for tau in (50, 75, 100):
                out = f"{A}/route_tau/h{h}{sfx}_r0_tau{tau}.json"
                job(f"post:{dom}:{P}route_tau{tau}", f"python3 route.py --eval-dir {R}/eval --runs {r0} --tau {tau} "
                    f"--rho-h 0.05 --out {out}", env, gpu=False, done=out, prio=6, inputs=res(R, r0))
            for key, tag in m.items():
                attr(dom, f"{h}{sfx}", key, tag, attr_g, env)
            wms_d = ["base", f"{P}l1ft_r0", f"{P}l1ft_r01"] + ([] if sk else [f"{P}l1ft_r00x"])
            try:
                r = json.load(open(f"{R}/route/{P}r0.json"))
                pi1 = m["both"] if r["fire_high"] and r["fire_low"] else m["l1"] if r["fire_low"] else m["phi"]
            except OSError:
                pi1 = m["both"]
            # pi_cx: the DAgger control (round-0 levels refit on twice the round-0 data) with its own model l1ft_r00x
            pis = dict(pi0=m["hier"], pi1=pi1, pi2=m["ours1"]) | ({} if sk else dict(pi_cx=m["ctrl2x"]))
            for j, tag in pis.items():
                runs = " ".join(f"{tag}_G{G}_full_s{s}" for G in held_g for s in (111, 123, 222))
                out = f"{A}/dagger/h{h}{sfx}_{j}.json"
                job(f"post:{dom}:{P}dagger_{j}", f"{py} eval_model_err.py --wm-dirs {' '.join(wms_d)} --runs {runs} --out {out}",
                    env, done=out, inputs=res(R, runs) + [f"{R}/l1ft/{w}/weights.pt" for w in wms_d[1:]])

# ---------------------------------------------------------------- development domains: new planners
for h in (0, 1, 2):
    _, env = PYS["tworoom"]
    for key, tag in dict(round2b=f"h{h}_ntours1b", round3b=f"h{h}_ntours2b", relabel=f"h{h}_nthierRelabel",
                         kappa=f"h{h}_nthierK1", ctrl2xb=f"h{h}_ntctrl2xb").items():
        attr("tworoom", h, key, tag, (50, 100), env)
    # TwoRoom DAgger matrix under the rule (pi1 = both levels after round 0, pi2 = round 2 of the rule)
    py_t = PYS["tworoom"][0]
    R = f"{W}/runs/tworoom"
    pre_t = "" if h == 0 else f"h{h}_"
    wms_t = ["base", f"{pre_t}l1ft_r0", f"h{h}_l1ft_r01b"]
    for j, tag in dict(pi0=f"h{h}_nthier", pi1=f"h{h}_nthierL1ftPhi", pi2=f"h{h}_ntours1b").items():
        runs = " ".join(f"{tag}_G{G}_full_s{s}" for G in (25, 50, 100) for s in (111, 123, 222))
        out = f"{R}/analysis/dagger/rho5_h{h}_{j}.json"
        job(f"post:tworoom:h{h}:dagger_rho5_{j}", f"{py_t} eval_model_err.py --wm-dirs {' '.join(wms_t)} --runs {runs} --out {out}",
            env, done=out, inputs=res(R, runs) + [f"{R}/l1ft/{w}/weights.pt" for w in wms_t[1:]])
    _, env = PYS["cube"]
    for key, tag in dict(round3b=f"h{h}_ntours2b", round4b=f"h{h}_ntours3b", ours2=f"h{h}_ntours2", ours3=f"h{h}_ntours3",
                         ours2phi=f"h{h}_ntours2Phi", ours3phi=f"h{h}_ntours3Phi").items():
        attr("cube", h, key, tag, (100, 150), env)
    _, env = PYS["pusht"]
    pre = "" if h == 0 else f"h{h}_"
    for key, tag in dict(relabel=f"h{h}_hierRelabel", kappa=f"{pre}hierK1", ours2=f"h{h}_ours2", ours3=f"h{h}_ours3").items():
        attr("pusht", h, key, tag, (100, 150), env)
    # routing robustness of every Cube round under rho_H = 5%
    for k in (1, 2, 3):
        R = f"{W}/runs/cube"
        runs = " ".join(f"h{h}_r{k}_G{G}_full_s{s}_train" for G in (50, 100, 150) for s in range(1001 + 100 * k, 1005 + 100 * k))
        for tau in (50, 75, 100):
            out = f"{R}/analysis/route_tau/h{h}_r{k}_tau{tau}_rho5.json"
            job(f"post:cube:h{h}:r{k}_tau{tau}", f"python3 route.py --eval-dir {R}/eval --runs {runs} --tau {tau} --rho-h 0.05 "
                f"--out {out}", env, gpu=False, done=out, prio=6, inputs=res(R, runs))

print(json.dumps(dict(jobs=jobs, gpus=list(range(8)), per_gpu=2, max_gpu_procs=13, cpu_slots=16,
                      log_dir=f"{W}/logs/dag_post_icml"), indent=1))
