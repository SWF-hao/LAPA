#!/usr/bin/env python3
"""Agent-in-the-loop study on the official two-level H-JEPA (FourRoom).

Runs the official H-JEPA hierarchical planner on tasks [start, end) of a task file as ONE World of
n environments (the official eval.chunk_size=n mode); the gradient solvers optimise the n
environments together (batch_size=n: the summed cost and AdamW are per-environment independent, so
this only changes speed). Optionally
  --phi PATH   plans the level-2 rollout through the landing model Phi (the commanded subgoal stays
               the level-2 predictor's first prediction; the cost is evaluated on predicted landings),
  --l1 PATH    replaces the level-1 predictor / action embedder by an adapted copy.
It records, for every 10-step segment (= one level-2 step = one replanning interval), the latents
needed for Phi training, failure attribution and low-level adaptation:
  e1_0, e2_0       level-1 / level-2 embedding of the observation where the segment starts
  sub              level-2 subgoal commanded to level 1 (NaN if the level-2 solve was skipped)
  pred2            level-1 plan's predicted latent after the segment, encoded to level 2
  pred1            level-1 plan's predicted level-1 latent after the segment
  act              the executed level-1 action blocks (normalised, as the level-1 model consumes them)
  e1_1, e2_1       embeddings of the observation actually reached 10 steps later
Segments interrupted by success (termination) are dropped, as in h_jepa/subgoal_gap_eval.py.
Three-level models (e.g. --model hjepa_l3, official config <env>_l3): a segment is still one level-2 step; in addition,
every solver call records the level-3/level-2 interface (keys c3_*): the level-3 embedding of the observation (c3_e3),
the level-3 subgoal handed to level 2 (c3_sub3, NaN if the level-3 solve was skipped) and the level-2 plan's predicted
landing one level-3 step (= two level-2 steps) ahead, encoded to level 3 (c3_pred3); hj_common.load_segments3 pairs a
call with the call one level-3 step later. --phi3 plans the level-3 rollout through a level-3 landing model.
Outputs: <out>/results.jsonl (one line per task) and <out>/seg/task_<i>.npz.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import types
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn.attention import SDPBackend, sdpa_kernel

import planning_eval
import stable_worldmodel as swm

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from hj_common import ckpt_path  # noqa: E402


# ----------------------------------------------------------------------------------------- Phi
def phi_rollout(self, info, action_sequence):
    """Level-2 rollout through the landing model: z_{k+1} = Phi(z_k, f(z_k, A_k)).
    Index 1 keeps the raw first prediction f(z_0, A_0): it is the subgoal handed to level 1.
    The cost (last index) is the predicted landing of the last macro step."""
    jepa = self.model
    B, S, T = action_sequence.shape[:3]
    _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
    z = _init["embed_0"][:, -1:].unsqueeze(1).expand(B, S, -1, -1).reshape(B * S, 1, -1)
    acts = action_sequence.reshape(B * S, T, -1)
    outs = [z]
    for t in range(T):
        pred = jepa.predict(z, jepa.action_embed(acts[:, t:t + 1]))[:, -1:]
        land = self._phi(z[:, 0], pred[:, 0])[:, None]
        outs.append(pred if (t == 0 and T > 1) else land)
        z = land
    info["embed_0"] = _init["embed_0"].unsqueeze(1).expand(B, S, -1, -1)
    info["predicted_embed_0"] = torch.cat(outs, 1).reshape(B, S, T + 1, -1)
    return info


class PhiMean(torch.nn.Module):
    def __init__(self, ens):
        super().__init__()
        self.ens = ens

    def forward(self, z, target):
        return torch.stack([m(z, target) for m in self.ens.members], 0).mean(0)


# ----------------------------------------------------------------------------------------- recorder
class Recorder:
    """Per-environment segment recorder for one World of n tasks (batched)."""
    KEYS = ("e1_0", "e2_0", "sub", "pred2", "pred1", "act", "e1_1", "e2_1")

    C3 = ("t", "e3", "sub3", "has3", "pred3")

    def __init__(self, n):
        self.n = n
        self.rows = [{k: [] for k in self.KEYS} for _ in range(n)]
        self.meta = [[] for _ in range(n)]          # (start_step, has_sub)
        self.calls = [{k: [] for k in self.C3} for _ in range(n)]   # level-3/level-2 interface, one row per call
        self.three = False
        self.pending = None
        self.closed = np.zeros(n, bool)

    def attach(self, solver):
        low = solver.level_solvers[1]
        upper = solver.level_models[1]
        stride = int(upper.temporal_stride)
        orig_solve = solver.solve
        rec = self
        npy = lambda x: x.float().cpu().numpy()  # noqa: E731
        rec.three = len(solver.level_models) >= 3
        mid = solver.level_solvers[2] if rec.three else None
        stride3 = int(solver.level_models[2].temporal_stride) if rec.three else None

        def solve(info_dict, steps_taken, eval_budget):
            steps_taken = int(steps_taken)
            interval = solver._replanning_interval()   # solver is configured only when the World attaches it
            assert interval == stride * int(solver._level_plan_config(1).action_block), "segment != one level-2 step"
            enc = None
            if not rec.closed.all():
                enc = solver._encode_all_levels(info_dict, key="pixels")
                e1, e2 = npy(enc["embed_1"][:, -1]), npy(enc["embed_2"][:, -1])
                assert e1.shape[0] == rec.n
                if rec.pending is not None and steps_taken - rec.pending["t"] == interval:
                    p = rec.pending
                    for b in np.flatnonzero(~rec.closed):
                        for k in rec.KEYS[:-2]:
                            rec.rows[b][k].append(p[k][b])
                        rec.rows[b]["e1_1"].append(e1[b])
                        rec.rows[b]["e2_1"].append(e2[b])
                        rec.meta[b].append((p["t"], p["has_sub"]))
                rec.pending = None
            cap = {}
            orig_low = low.solve

            def low_solve(*a, **kw):
                res = orig_low(*a, **kw)
                li = kw["info_dict"]
                pred = res["predictions"]["predicted_embed_0"]          # (B, T+1, D1)
                if pred.shape[1] <= stride:
                    return res
                dev = next(upper.parameters()).device
                with torch.no_grad():
                    proj, _ = low.model._project_to_goal_space(pred.to(dev).unsqueeze(1), None, use_upper_space=True,
                                                               dense=False, goal_level=2)
                has_sub = "goal_action" in li and "goal_embed_0_level" not in li
                sub = li["goal_embed_0"][:, 0] if has_sub else torch.full_like(proj[:, 0, 1], float("nan"))
                cap.update(sub=npy(sub), has_sub=bool(has_sub), pred2=npy(proj[:, 0, 1]), pred1=npy(pred[:, stride]),
                           act=npy(res["actions"][:, :stride].reshape(pred.shape[0], -1)))
                return res

            cap3 = {}
            orig_mid = mid.solve if rec.three else None

            def mid_solve(*a, **kw):
                res = orig_mid(*a, **kw)
                li = kw["info_dict"]
                pred = res["predictions"]["predicted_embed_0"]          # (B, T+1, D2)
                has3 = "goal_action" in li and "goal_embed_0_level" not in li
                if has3:
                    cap3["sub3"] = npy(li["goal_embed_0"][:, 0])
                if pred.shape[1] > stride3:
                    dev = next(solver.level_models[2].parameters()).device
                    with torch.no_grad():
                        proj, _ = mid.model._project_to_goal_space(pred.to(dev).unsqueeze(1), None, use_upper_space=True,
                                                                   dense=False, goal_level=3)
                    cap3["pred3"] = npy(proj[:, 0, 1])
                return res

            low.solve = low_solve
            if rec.three:
                mid.solve = mid_solve
            try:
                out = orig_solve(info_dict, steps_taken, eval_budget)
            finally:
                low.solve = orig_low
                if rec.three:
                    mid.solve = orig_mid
            if enc is not None and cap:
                rec.pending = dict(cap, t=steps_taken, e1_0=e1, e2_0=e2)
            if enc is not None and rec.three:
                e3 = npy(enc["embed_3"][:, -1])
                nanv = np.full(e3.shape[1], np.nan, np.float32)
                for b in np.flatnonzero(~rec.closed):
                    c = rec.calls[b]
                    c["t"].append(steps_taken)
                    c["e3"].append(e3[b])
                    c["sub3"].append(cap3["sub3"][b] if "sub3" in cap3 else nanv)
                    c["has3"].append("sub3" in cap3)
                    c["pred3"].append(cap3["pred3"][b] if "pred3" in cap3 else nanv)
            return out

        solver.solve = solve
        return solver

    def save(self, b, task, path):
        """write the segments of env b (task index `task`) atomically"""
        arr = {k: (np.stack(v).astype(np.float32) if v else np.zeros((0,), np.float32)) for k, v in self.rows[b].items()}
        m = np.asarray(self.meta[b], dtype=np.int64).reshape(-1, 2)
        tmp = Path(str(path) + ".tmp.npz")
        extra = {}
        if self.three:
            c = self.calls[b]
            extra = dict(c3_t=np.asarray(c["t"], np.int64), c3_has3=np.asarray(c["has3"], bool),
                         **{f"c3_{k}": (np.stack(c[k]).astype(np.float32) if c[k] else np.zeros((0,), np.float32))
                            for k in ("e3", "sub3", "pred3")})
        np.savez_compressed(tmp, task=np.full(len(m), task, np.int64), t=m[:, 0], has_sub=m[:, 1].astype(bool), **arr,
                            **extra)
        os.replace(tmp, path)


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--seed-model", type=int, default=42)
    ap.add_argument("--env", default="fourroom", help="fourroom | pusht | cube | ant")
    ap.add_argument("--model", default="hjepa_l2", help="released model family/depth, e.g. hjepa_l2, hwm_l2")
    ap.add_argument("--cfg", default=None, help="official eval config (default <env>_l2)")
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phi", default=None, help="landing model of the level-2 rollout (level-2/level-1 interface)")
    ap.add_argument("--phi3", default=None, help="landing model of the level-3 rollout (three-level models)")
    ap.add_argument("--l1", default=None)
    ap.add_argument("--final", default=None,
                    help="json {phi: path|null, phi3: path|null, l1: path|null} written by a refit job (Alg. 1)")
    ap.add_argument("--solver-seed", type=int, default=42, help="planner generators use solver_seed + task index")
    ap.add_argument("--solver-batch", type=int, default=0, help="envs optimised together (0: all); speed only")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.final:
        fin = json.loads(Path(a.final).read_text())
        a.phi, a.l1, a.phi3 = fin.get("phi"), fin.get("l1"), fin.get("phi3")
        (out / "final_used.json").write_text(json.dumps(fin))

    payload = torch.load(a.tasks, map_location="cpu", weights_only=False)
    end = len(payload["data"]) if a.end is None else min(a.end, len(payload["data"]))
    n = end - a.start
    sb = a.solver_batch or n
    ck = ckpt_path(a.seed_model, a.model, a.env)
    depth = int(a.model.rsplit("_l", 1)[1]) if "_l" in a.model else 2
    cfg = planning_eval.load_eval_config(config_name=a.cfg or f"{a.env}_l{depth}")
    lv = [k for k in cfg.solver.solvers if k.startswith("level")]
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([
        f"policy={ck}", f"eval.eval_budget={a.budget}", f"eval.num_eval={n}",
        *[f"solver.solvers.{k}.seed={a.solver_seed}" for k in lv],
        *[f"solver.solvers.{k}.batch_size={sb}" for k in lv],
        f"output.dir={out}", *a.overrides]))
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world_cfg = OmegaConf.create(OmegaConf.to_container(cfg.world, resolve=True))
    transform = {"pixels": planning_eval.img_transform(cfg), "goal": planning_eval.img_transform(cfg)}
    image_shape = (int(cfg.eval.img_size),) * 2

    model = torch.load(ck, map_location="cpu", weights_only=False)
    if a.l1:
        sd = torch.load(a.l1, map_location="cpu", weights_only=False)
        missing, unexpected = model.get_level(1).load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
    model = model.to("cuda")
    process = planning_eval._build_eval_process_from_policy_normalizer(cfg, model=model)
    policy = planning_eval._build_policy(cfg, process, transform, model=model)
    solver = policy.solver
    if a.phi:
        from phi_model import load_phi
        lm2 = solver.level_solvers[2].model
        lm2._phi = PhiMean(load_phi(a.phi, "cuda"))
        lm2.rollout = types.MethodType(phi_rollout, lm2)
    if a.phi3:
        from phi_model import load_phi
        lm3 = solver.level_solvers[3].model
        lm3._phi = PhiMean(load_phi(a.phi3, "cuda"))
        lm3.rollout = types.MethodType(phi_rollout, lm3)
    rec = Recorder(n)
    rec.attach(solver)
    for s_ in solver.level_solvers.values():
        s_.torch_gen.manual_seed(a.solver_seed)

    orig_step = swm.World.step

    def step(world):
        r = orig_step(world)
        rec.closed |= np.asarray(world.terminateds, bool) | np.asarray(world.truncateds, bool)
        return r
    swm.World.step = step

    ep_idx = list(payload.get("episodes_idx") or range(len(payload["data"])))
    callables = OmegaConf.to_container(cfg.eval.get("callables"), resolve=True)
    chunk = {**payload, "data": [dict(ep) for ep in payload["data"][a.start:end]], "episodes_idx": ep_idx[a.start:end]}
    world = swm.World(**{**world_cfg, "num_envs": n}, image_shape=image_shape)
    t0 = time.time()
    try:
        world.set_policy(policy)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            m = world.evaluate_from_dataset(None, episodes_idx=None, start_steps=None,
                                            goal_offset_steps=cfg.eval.goal_offset_steps,
                                            eval_budget=cfg.eval.eval_budget, callables=callables,
                                            load_eval_trajs_path=chunk, process=process,
                                            start_state_mode=cfg.eval.get("start_state_mode", "dataset_full"),
                                            goal_state_mode=cfg.eval.get("goal_state_mode", "dataset_full"))
    finally:
        world.close()
    sec = time.time() - t0
    (out / "seg").mkdir(exist_ok=True)
    lines = []
    for b in range(n):
        rec.save(b, a.start + b, out / "seg" / f"task_{a.start + b:04d}.npz")
        lines.append(json.dumps(dict(task=a.start + b, success=bool(m["episode_successes"][b]),
                                     steps=float(m["steps_to_success"][b]), sec=sec / n)))
    tmp = out / "results.jsonl.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, out / "results.jsonl")
    (out / "DONE").write_text(str(n))
    print("RUN_DONE", out, "n", n, "succ", float(np.mean(m["episode_successes"])), "sec %.0f" % sec,
          "gpu_gb %.1f" % (torch.cuda.max_memory_allocated() / 2**30), flush=True)


if __name__ == "__main__":
    main()
