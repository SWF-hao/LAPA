"""Closed-loop outcome model Phi(z_t, target): where the agent's OWN low-level
planner actually lands after one 25-step segment aimed at `target`.

Phi = target + correction, with the correction zero-initialised, so an untrained
Phi is exactly HWM's implicit assumption ("the low level reaches its subgoal").
Only agent-in-the-loop data can train the correction.  An ensemble provides an
epistemic-uncertainty estimate (used for pessimism / practice selection)."""
from __future__ import annotations

import torch
from torch import nn


class PhiNet(nn.Module):
    def __init__(self, z_dim: int = 192, hidden: int = 1024, depth: int = 3, residual: bool = True):
        super().__init__()
        self.residual = residual
        layers, d = [], 3 * z_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, z_dim)
        if residual:   # zero-initialised correction: an untrained Phi is exactly the HWM assumption
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, z_t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        y = self.out(self.body(torch.cat([z_t, target, target - z_t], dim=-1)))
        return target + y if self.residual else y   # ablation: residual=False predicts the landing directly


class PhiEnsemble(nn.Module):
    def __init__(self, n: int = 5, **kw):
        super().__init__()
        self.config = dict(n=n, **kw)
        self.members = nn.ModuleList([PhiNet(**kw) for _ in range(n)])

    def forward(self, z_t, target):
        return torch.stack([m(z_t, target) for m in self.members], 0)   # (n, B, D)

    @torch.no_grad()
    def land(self, z_t, target):
        """mean predicted landing latent (B, D) and per-sample epistemic spread (B,)"""
        y = self(z_t, target)
        return y.mean(0), y.var(0).sum(-1)


def load_phi(path, device) -> PhiEnsemble:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PhiEnsemble(**ck["config"])
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.to(device).eval().requires_grad_(False)
