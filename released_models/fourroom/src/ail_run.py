#!/usr/bin/env python3
"""Agent-in-the-loop study on the official two-level H-JEPA (FourRoom).

Runs the official H-JEPA hierarchical planner (h_jepa/planning_eval.py semantics: one World per
task, planner generators reseeded with base seed + task index, as the official chunk_size=1
runner) on tasks [start, end) of a task file, and optionally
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

ROOT = Path(os.environ.get("LAPA_RELEASED_ROOT", ".") + "/.." + "")
CKPT = {42: ROOT / "ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt",
        43: ROOT / "ail/dl/fourroom_hjepa_l2/seed43/fourroom_hjepa_l2_object.ckpt",
        44: ROOT / "ail/dl/fourroom_hjepa_l2/seed44/fourroom_hjepa_l2_object.ckpt"}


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
    KEYS = ("e1_0", "e2_0", "sub", "pred2", "pred1", "act", "e1_1", "e2_1")

    def __init__(self):
        self.rows = {k: [] for k in self.KEYS}
        self.meta = []          # (task, start_step, has_sub)
        self.pending = None
        self.task = -1
        self.closed = False

    def new_task(self, task):
        self.task, self.pending, self.closed = task, None, False

    def terminated(self):
        self.pending, self.closed = None, True

    def attach(self, solver):
        low = solver.level_solvers[1]
        upper = solver.level_models[1]
        stride = int(upper.temporal_stride)
        orig_solve = solver.solve
        rec = self

        def solve(info_dict, steps_taken, eval_budget):
            steps_taken = int(steps_taken)
            interval = solver._replanning_interval()   # solver is configured only when the World attaches it
            assert interval == stride * int(solver._level_plan_config(1).action_block), "segment != one level-2 step"
            enc = None
            if not rec.closed:
                enc = solver._encode_all_levels(info_dict, key="pixels")
                if rec.pending is not None and steps_taken - rec.pending["t"] == interval:
                    p = rec.pending
                    p["e1_1"] = enc["embed_1"][0, -1].float().cpu()
                    p["e2_1"] = enc["embed_2"][0, -1].float().cpu()
                    for k in rec.KEYS:
                        rec.rows[k].append(p[k].numpy())
                    rec.meta.append((rec.task, p["t"], p["has_sub"]))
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
                cap.update(sub=sub[0].float().cpu(), has_sub=bool(has_sub), pred2=proj[0, 0, 1].float().cpu(),
                           pred1=pred[0, stride].float().cpu(),
                           act=res["actions"][0, :stride].reshape(-1).float().cpu())
                return res

            low.solve = low_solve
            try:
                out = orig_solve(info_dict, steps_taken, eval_budget)
            finally:
                low.solve = orig_low
            if enc is not None and cap:
                rec.pending = dict(cap, t=steps_taken, e1_0=enc["embed_1"][0, -1].float().cpu(),
                                   e2_0=enc["embed_2"][0, -1].float().cpu())
            return out

        solver.solve = solve
        return solver

    def save(self, path):
        """write this task's segments atomically and clear the buffers"""
        arr = {k: (np.stack(v).astype(np.float32) if v else np.zeros((0,), np.float32)) for k, v in self.rows.items()}
        m = np.asarray(self.meta, dtype=np.int64).reshape(-1, 3)
        tmp = Path(str(path) + ".tmp.npz")
        np.savez_compressed(tmp, task=m[:, 0], t=m[:, 1], has_sub=m[:, 2].astype(bool), **arr)
        os.replace(tmp, path)
        self.rows = {k: [] for k in self.KEYS}
        self.meta = []


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--seed-model", type=int, default=42, choices=sorted(CKPT))
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phi", default=None)
    ap.add_argument("--l1", default=None)
    ap.add_argument("--final", default=None, help="json {phi: path|null, l1: path|null} written by a refit job (Alg. 1)")
    ap.add_argument("--solver-seed", type=int, default=42, help="planner generators use solver_seed + task index")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.final:
        fin = json.loads(Path(a.final).read_text())
        a.phi, a.l1 = fin.get("phi"), fin.get("l1")
        (out / "final_used.json").write_text(json.dumps(fin))

    cfg = planning_eval.load_eval_config(config_name="fourroom_l2")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([
        f"policy={CKPT[a.seed_model]}", f"eval.eval_budget={a.budget}", "eval.num_eval=1",
        f"solver.solvers.level1.seed={a.solver_seed}", f"solver.solvers.level2.seed={a.solver_seed}",
        f"output.dir={out}", *a.overrides]))
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world_cfg = OmegaConf.create(OmegaConf.to_container(cfg.world, resolve=True))
    transform = {"pixels": planning_eval.img_transform(cfg), "goal": planning_eval.img_transform(cfg)}
    image_shape = (int(cfg.eval.img_size),) * 2

    model = torch.load(CKPT[a.seed_model], map_location="cpu", weights_only=False)
    if a.l1:
        sd = torch.load(a.l1, map_location="cpu", weights_only=False)
        missing, unexpected = model.get_level(1).load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
    model = model.to("cuda")
    process = planning_eval._build_eval_process_from_policy_normalizer(cfg, model=model)
    policy = planning_eval._build_policy(cfg, process, transform, model=model)
    solver = policy.solver
    if a.phi:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from phi_model import load_phi
        lm2 = solver.level_solvers[2].model
        lm2._phi = PhiMean(load_phi(a.phi, "cuda"))
        lm2.rollout = types.MethodType(phi_rollout, lm2)
    rec = Recorder()
    rec.attach(solver)
    gens = [(s.torch_gen, s.torch_gen.initial_seed()) for s in solver.level_solvers.values()]

    orig_step = swm.World.step

    def step(world):
        r = orig_step(world)
        if bool(world.terminateds[0]) or bool(world.truncateds[0]):
            rec.terminated()
        return r
    swm.World.step = step

    payload = torch.load(a.tasks, map_location="cpu", weights_only=False)
    end = len(payload["data"]) if a.end is None else min(a.end, len(payload["data"]))
    ep_idx = list(payload.get("episodes_idx") or range(len(payload["data"])))
    callables = OmegaConf.to_container(cfg.eval.get("callables"), resolve=True)
    done = set()
    resf = out / "results.jsonl"
    if resf.exists():
        done = {json.loads(l)["task"] for l in resf.read_text().splitlines() if l.strip()}
    for i in range(a.start, end):
        if i in done:
            continue
        for g, s in gens:
            g.manual_seed(s + i)
        rec.new_task(i)
        chunk = {**payload, "data": [dict(payload["data"][i])], "episodes_idx": [ep_idx[i]]}
        world = swm.World(**{**world_cfg, "num_envs": 1}, image_shape=image_shape)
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
        planning_eval.pop_solve_records(solver)
        rec.pending = None
        (out / "seg").mkdir(exist_ok=True)
        rec.save(out / "seg" / f"task_{i:04d}.npz")
        r = dict(task=i, success=bool(m["episode_successes"][0]), steps=float(m["steps_to_success"][0]),
                 sec=time.time() - t0)
        with resf.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print("TASK", json.dumps(r), flush=True)
    n_done = len({json.loads(l)["task"] for l in resf.read_text().splitlines() if l.strip()})
    if n_done >= end - a.start:
        (out / "DONE").write_text(str(n_done))
    print("RUN_DONE", out, flush=True)


if __name__ == "__main__":
    main()
