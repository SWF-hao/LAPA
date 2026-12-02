"""HWM-style high level on top of the frozen LeWM latent space (shared latent).

* MacroEncoder: K low-level action tokens (K x 10, standardised) -> macro-action u
  (u_dim, batch-normalised so that planning can search u ~ N(0, I)).
* HighPredictor: (z_t, u) -> z_{t+K tokens}, residual MLP with u injected in
  every block.  One macro step = K * 5 primitive steps.
"""
from __future__ import annotations

import torch
from torch import nn


class MacroEncoder(nn.Module):
    def __init__(self, k_blocks: int = 5, token_dim: int = 10, u_dim: int = 8, hidden: int = 512):
        super().__init__()
        self.k_blocks, self.token_dim, self.u_dim = k_blocks, token_dim, u_dim
        self.net = nn.Sequential(
            nn.Linear(k_blocks * token_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, u_dim),
        )
        self.norm = nn.BatchNorm1d(u_dim, affine=False, momentum=0.01)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B, K, 10) -> (B, u_dim)
        return self.norm(self.net(tokens.flatten(1)))


class _Block(nn.Module):
    def __init__(self, hidden: int, u_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.cond = nn.Linear(u_dim, 2 * hidden)
        self.fc1 = nn.Linear(hidden, 2 * hidden)
        self.fc2 = nn.Linear(2 * hidden, hidden)
        self.act = nn.GELU()

    def forward(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        scale, shift = self.cond(u).chunk(2, dim=-1)
        x = self.norm(h) * (1 + scale) + shift
        return h + self.fc2(self.act(self.fc1(x)))


class HighPredictor(nn.Module):
    def __init__(self, z_dim: int = 192, u_dim: int = 8, hidden: int = 1024, depth: int = 4):
        super().__init__()
        self.inp = nn.Linear(z_dim + u_dim, hidden)
        self.blocks = nn.ModuleList([_Block(hidden, u_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, z_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([z, u], dim=-1))
        for b in self.blocks:
            h = b(h, u)
        return z + self.out(self.out_norm(h))


class HighLevel(nn.Module):
    def __init__(self, k_blocks: int = 5, u_dim: int = 8, z_dim: int = 192, hidden: int = 1024, depth: int = 4,
                 token_dim: int = 10):
        super().__init__()
        self.config = dict(k_blocks=k_blocks, u_dim=u_dim, z_dim=z_dim, hidden=hidden, depth=depth,
                           token_dim=token_dim)
        self.enc = MacroEncoder(k_blocks=k_blocks, token_dim=token_dim, u_dim=u_dim)
        self.pred = HighPredictor(z_dim=z_dim, u_dim=u_dim, hidden=hidden, depth=depth)

    def rollout(self, z0: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        """z0 (B, D), U (B, M, u_dim) -> predicted macro-step latents (B, M, D)."""
        z, outs = z0, []
        for m in range(U.shape[1]):
            z = self.pred(z, U[:, m])
            outs.append(z)
        return torch.stack(outs, dim=1)


def load_high_level(path, device) -> HighLevel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    hl = HighLevel(**ck["config"])
    hl.load_state_dict(ck["state_dict"], strict=True)
    return hl.to(device).eval().requires_grad_(False)
