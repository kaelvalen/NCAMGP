"""Monotone FC-NCA: less fuel or less fire never increases consumed fuel, anywhere, at any step.

State: fire f, remaining fuel u, accumulated heat exposure E. With s the fuel load a cell
would hold had it never burned (s = u * exp(h(E))), one step is

    E' = E + kappa(s) * m(h) * sum_j W_j(env) f_j
    d  = u * (1 - exp(-(h(E') - h(E))))      # = s * (H(E') - H(E)),  H = 1 - exp(-h)
    u' = u - d,   f' = (1 - delta(env)) f + d

W, kappa, m >= 0; h, kappa nondecreasing; delta in (0, 1) sees neither fuel nor moisture.
Summing over time turns this into a recursion on cumulative fire that is monotone in fuel and
initial fire; the proof is in docs/superpowers/specs/2026-12-22-monotone-fc-nca-g2.md.
It needs `static` to be constant during the rollout.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _neighborhood(x: torch.Tensor, mode: str) -> torch.Tensor:
    """(B, 1, H, W) -> (B, 9, H, W): the 3x3 neighborhood of every cell."""
    h, w = x.shape[-2:]
    p = F.pad(x, (1, 1, 1, 1), mode=mode)
    return torch.cat(
        [p[..., i : i + h, j : j + w] for i in range(3) for j in range(3)], dim=1
    )


class MonotoneFCNCA(nn.Module):
    """Fuel-constrained NCA whose burned area responds monotonically to fuel and ignition."""

    # Sharpness of the smooth ignition threshold h(E).
    BETA = 40.0

    def __init__(self, hidden_dims: Sequence[int] = (64, 64)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 11  # 9 elevation differences, wx, wy
        for dim in hidden_dims:
            layers += [nn.Conv2d(in_dim, dim, 1), nn.SiLU()]
            in_dim = dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Conv2d(in_dim, 11, 1)  # 9 weights, decay, ignition threshold
        nn.init.normal_(self.head.weight, std=0.02)
        assert self.head.bias is not None
        with torch.no_grad():
            self.head.bias[:9] = -0.5
            self.head.bias[9] = -0.8
            self.head.bias[10] = -4.0
        self.moisture_raw = nn.Parameter(torch.zeros(2))
        self.receptivity_raw = nn.Parameter(torch.full((2,), -3.0))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(fire)

    def rates(self, static: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Environment-only coefficients: spread weights (>= 0), decay in (0, 1), threshold (>= 0)."""
        z, wind, moisture = static[:, 0:1], static[:, 1:3], static[:, 3:4]
        dz = 10.0 * (z - _neighborhood(z, "replicate"))
        out = self.head(self.mlp(torch.cat([dz, wind], dim=1))).to(static.dtype)
        a, b = F.softplus(self.moisture_raw)
        weights = F.softplus(out[:, :9]) * torch.exp(-(a * moisture + b * moisture**2))
        return weights, torch.sigmoid(out[:, 9:10]), F.softplus(out[:, 10:11])

    def _hazard(self, exposure: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Smooth nondecreasing threshold with h(0) = 0."""
        return (
            F.softplus(self.BETA * (exposure - theta))
            - F.softplus(-self.BETA * theta)
        ) / self.BETA

    def _advance(
        self,
        rates: Tuple[torch.Tensor, ...],
        fire: torch.Tensor,
        fuel: torch.Tensor,
        exposure: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weights, decay, theta = rates
        fuel = fuel.clamp_min(0.0)
        h0 = self._hazard(exposure, theta)
        load = (fuel * torch.exp(h0.clamp_max(50.0))).clamp_max(1.0)
        a, b = F.softplus(self.receptivity_raw)
        receptivity = 1.0 + a * load + b * load**2
        heat = (weights * _neighborhood(fire, "constant")).sum(dim=1, keepdim=True)
        exposure = exposure + receptivity * heat
        burned = fuel * -torch.expm1(h0 - self._hazard(exposure, theta))
        return (1.0 - decay) * fire + burned, fuel - burned, exposure

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_hidden(fire)
        return self._advance(self.rates(static), fire, fuel, hidden)

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Same contract as FuelConservingNCA8Fire.rollout.

        Time-varying (5D) forcing runs, but the monotone-response guarantee does not cover it.
        """
        varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = static.shape[1] if varying else 1
        rates = self.rates(static[:, 0] if varying else static)
        f, u, e = f0, u0, self.init_hidden(f0)
        fires, fuels = [], []
        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                mask = firebreak_at[1].to(u.device)
                u = torch.where(mask, torch.zeros_like(u), u)
                f = torch.where(mask, torch.zeros_like(f), f)
            if varying and t > 0 and t % spf == 0 and t // spf < n_forcing:
                rates = self.rates(static[:, t // spf])
            f, u, e = self._advance(rates, f, u, e)
            # Only the readout is clamped: clamping the state would break the telescoping sum.
            fires.append(f.clamp_max(1.0))
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)
