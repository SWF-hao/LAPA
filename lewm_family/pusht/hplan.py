"""Flat and hierarchical latent MPC on PushT with per-segment diagnostics.

Low level  : exact public LeWM CEM (5 tokens x 5 primitive steps, terminal SSE),
             but the target may be a latent subgoal instead of the goal image.
High level : CEM over macro-action sequences U (M x u_dim) with the HWM-style
             predictor; cost = min_k ||z_k - z_goal||^2 (+ optional competence
             cost); the first predicted latent is the low-level subgoal, or the
             goal itself when the planner expects to arrive within one macro step.

Every executed segment logs the decomposition used for failure attribution:
  miss         = ||z_real - target||^2            (did the low level reach its target?)
  planned_miss = ||z_hat_L(a*) - target||^2       (shortfall the low level itself predicted)
  model_err    = ||z_hat_L(a*) - z_real||^2       (low-level dynamics error on executed actions)
so that sqrt(miss) <= sqrt(planned_miss) + sqrt(model_err).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from ail_common import HORIZON_BLOCKS, TOKEN_DIM, ACTION_BLOCK, encode_frames, ev


@torch.inference_mode()
def rollout_low(wm, z_t: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """z_t (1,1,D) current-frame embedding, cand (S, H, 10) -> terminal latent (S, D)."""
    return ev.rollout_terminal_official(wm, current_embedding=z_t, candidates=cand)


@torch.inference_mode()
def cem_low(wm, z_t, target, *, samples, iters, elites, init_std=1.0, init_mean=None, horizon=HORIZON_BLOCKS,
            token_dim=TOKEN_DIM, project=None):
    """project (optional): maps standardised candidate tokens to the tokens that will actually be executed (e.g. LIBERO's
    clipped actions and binary gripper), so the model rolls out exactly what the robot will do."""
    device = z_t.device
    mean = torch.zeros(horizon, token_dim, device=device) if init_mean is None else init_mean.clone()
    std = torch.full_like(mean, float(init_std))
    for _ in range(iters):
        cand = torch.randn(samples, horizon, token_dim, device=device) * std + mean
        cand[0] = mean
        if project is not None:
            cand = project(cand)
        term = rollout_low(wm, z_t, cand)
        cost = (term - target).pow(2).sum(-1)
        _, idx = torch.topk(cost, k=elites, largest=False)
        elite = cand[idx]
        mean, std = elite.mean(0), elite.std(0)
    if project is not None:
        mean = project(mean[None])[0]
    term_mean = rollout_low(wm, z_t, mean[None])[0]
    planned_miss = float((term_mean - target[0]).pow(2).sum())
    return mean, term_mean, planned_miss


@torch.inference_mode()
def cem_high(hl, z_t, z_g, *, M, samples, iters, elites, init_std=1.0, u_clip=3.0, step_pen=0.0,
             kappa: Callable | None = None, kappa_weight: float = 0.0, phi=None, phi_pess: float = 0.0):
    """z_t, z_g: (D,).  Returns subgoal (D,), k* (0-based), cost, commanded subgoal sequence (M, D).

    Without phi this is HWM: the agent is assumed to land exactly on each predicted subgoal.
    With phi (closed-loop outcome model learned from the agent's own executions) every macro
    step is z_{k+1} = phi(z_k, f_H(z_k, u_k)): the high level plans in the dynamics of
    'world + my own low-level controller', and is scored by where the agent actually lands."""
    device = z_t.device
    du = hl.config["u_dim"]
    mean = torch.zeros(M, du, device=device)
    std = torch.full_like(mean, float(init_std))
    pen = step_pen * torch.arange(M, device=device, dtype=torch.float32)

    def closed_loop(U):
        S = U.shape[0]
        z = z_t.expand(S, -1)
        subs, lands, spread, acc = [], [], [], torch.zeros(S, device=device)
        for m in range(M):
            sub = hl.pred(z, U[:, m])
            if phi is not None:
                land, sp = phi.land(z, sub)
                acc = acc + sp
            else:
                land = sub
            subs.append(sub); lands.append(land); spread.append(acc)
            z = land
        return torch.stack(subs, 1), torch.stack(lands, 1), torch.stack(spread, 1)

    def score(U):
        zs, lands, spread = closed_loop(U)                             # (S, M, D) x2, (S, M)
        d = (lands - z_g).pow(2).sum(-1) + pen                         # (S, M)
        if phi is not None and phi_pess > 0:
            d = d + phi_pess * spread                                  # pessimism under epistemic spread
        if kappa is not None and kappa_weight > 0:
            # competence cost: the agent's predicted miss for every macro step it must execute
            prev = torch.cat([z_t.expand(U.shape[0], 1, -1), zs[:, :-1]], dim=1)
            pm = kappa.predicted_miss(prev.reshape(-1, zs.shape[-1]), zs.reshape(-1, zs.shape[-1]))
            pm = pm.reshape(U.shape[0], M).cumsum(1)                    # cost of executing steps 0..k
            d = d + kappa_weight * pm
        c, k = d.min(1)
        return c, k, zs

    for _ in range(iters):
        U = (torch.randn(samples, M, du, device=device) * std + mean).clamp(-u_clip, u_clip)
        U[0] = mean
        c, _, _ = score(U)
        _, idx = torch.topk(c, k=elites, largest=False)
        elite = U[idx]
        mean, std = elite.mean(0), elite.std(0)
    c, k, zs = score(mean[None])
    return zs[0, 0], int(k[0]), float(c[0]), zs[0]


@torch.inference_mode()
def pusht_step(env, action):
    env.step(action)
    return ev.success_and_distance(env)


def pusht_inverse(token, mean, scale):
    return ev.inverse_action_token(token, mean=mean, scale=scale)


def run_episode(env, wm, hl, *, mode, init_image, goal_image, budget, action_mean, action_scale, device,
                low_cfg, high_cfg, kappa=None, kappa_weight=0.0, kappa_direct=False,
                phi=None, phi_pess=0.0, phi_direct=False, step_fn=pusht_step, inverse_fn=pusht_inverse):
    z_g = encode_frames(wm, np.asarray(goal_image)[None], device)[0]
    cur = np.asarray(init_image, dtype=np.uint8)
    success, steps, dist = False, 0, float("nan")
    segs, lat = [], []
    while steps < budget and not success:
        z_t = encode_frames(wm, cur[None], device)[0]
        info = {}
        if mode == "flat":
            target, direct = z_g, True
        else:
            sub, kstar, hcost, _ = cem_high(hl, z_t, z_g, kappa=kappa, kappa_weight=kappa_weight,
                                            phi=phi, phi_pess=phi_pess, **high_cfg)
            direct = kstar == 0
            info = dict(kstar=kstar, hcost=hcost, sub_step=float((sub - z_t).pow(2).sum()))
            if phi is not None:
                land_sub, _ = phi.land(z_t[None], sub[None])
                land_dir, _ = phi.land(z_t[None], z_g[None])
                info["phi_land_sub_goal"] = float((land_sub[0] - z_g).pow(2).sum())
                info["phi_land_direct_goal"] = float((land_dir[0] - z_g).pow(2).sum())
                info["phi_pred_miss_sub"] = float((land_sub[0] - sub).pow(2).sum())
                if phi_direct and info["phi_land_direct_goal"] <= hcost:
                    direct = True
            if kappa is not None:
                # competence-aware hand-off: going straight for the goal costs (1+lambda) * predicted miss
                pm_direct = float(kappa.predicted_miss(z_t[None], z_g[None])[0])
                info["pm_direct"] = pm_direct
                if kappa_direct and (1 + kappa_weight) * pm_direct <= hcost:
                    direct = True
            target = z_g if direct else sub
            if kappa is not None:
                info["kappa_pred_miss"] = float(kappa.predicted_miss(z_t[None], target[None])[0])
        plan, term_pred, planned_miss = cem_low(wm, z_t[None, None], target[None], **low_cfg)
        if plan.shape[0] != HORIZON_BLOCKS:
            # long-horizon flat planner: receding horizon, execute the first 5 tokens; the
            # diagnostics compare against the model's prediction for exactly those tokens
            plan = plan[:HORIZON_BLOCKS]
            term_pred = rollout_low(wm, z_t[None, None], plan[None])[0]
            planned_miss = float((term_pred - target).pow(2).sum())
        executed = 0
        for b in range(HORIZON_BLOCKS):
            raw = inverse_fn(plan[b], action_mean, action_scale)
            for act in raw:
                ok, dist = step_fn(env, act)
                steps += 1
                executed += 1
                if ok:
                    success = True
                    break
                if steps >= budget:
                    break
            if success or steps >= budget:
                break
        cur = np.asarray(env.render(), dtype=np.uint8)
        z_real = encode_frames(wm, cur[None], device)[0]
        full = executed == HORIZON_BLOCKS * ACTION_BLOCK
        segs.append(dict(
            t0=steps - executed, executed=executed, direct=bool(direct), full=bool(full),
            planned_miss=planned_miss,
            model_err=float((term_pred - z_real).pow(2).sum()) if full else None,
            miss=float((z_real - target).pow(2).sum()),
            goal_lat_before=float((z_t - z_g).pow(2).sum()),
            goal_lat_after=float((z_real - z_g).pow(2).sum()),
            state_dist_after=float(dist), success_after=bool(success), **info))
        lat.append((torch.stack([z_t, target, z_real, term_pred]).half().cpu().numpy(),
                    plan.float().cpu().numpy()))
    return dict(success=bool(success), steps=int(steps), final_distance=float(dist), segments=segs), lat
