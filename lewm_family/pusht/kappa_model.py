"""Competence model kappa(z_t, target): predicts how far the agent's OWN low-level
planner will end from a latent target after one 25-step segment
(log1p of the latent SSE 'miss').  Trained only on the agent's executions.

An ensemble gives an epistemic-uncertainty signal for self-proposed practice.
"""
from __future__ import annotations

import torch
from torch import nn


class KappaNet(nn.Module):
    def __init__(self, z_dim: int = 192, hidden: int = 512, depth: int = 3):
        super().__init__()
        layers, d = [], 3 * z_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d = hidden
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z_t: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_t, target, target - z_t], dim=-1)
        return nn.functional.softplus(self.net(x)).squeeze(-1)   # predicted log1p(miss) >= 0


class KappaEnsemble(nn.Module):
    def __init__(self, n: int = 5, **kw):
        super().__init__()
        self.config = dict(n=n, **kw)
        self.members = nn.ModuleList([KappaNet(**kw) for _ in range(n)])

    def forward(self, z_t, target):
        return torch.stack([m(z_t, target) for m in self.members], 0)   # (n, B)

    @torch.no_grad()
    def predicted_miss(self, z_t, target):
        """Expected latent SSE miss (same units as the planning cost)."""
        return torch.expm1(self(z_t, target).mean(0))

    @torch.no_grad()
    def disagreement(self, z_t, target):
        return self(z_t, target).std(0)


def load_kappa(path, device) -> KappaEnsemble:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    k = KappaEnsemble(**ck["config"])
    k.load_state_dict(ck["state_dict"], strict=True)
    return k.to(device).eval().requires_grad_(False)
