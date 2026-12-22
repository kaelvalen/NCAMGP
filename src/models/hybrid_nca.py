"""Scar-Gated Hybrid Fuel-Constrained NCA for domains with post-burn scar recovery.

Extends FC-NCA with bounded learned fuel recovery (`rho_t = sigmoid(z_2)`) and
bounded scar smoldering flare-up (`eta_t = sigmoid(z_3)`), gated strictly to
previously burned non-rock cells (`0 < u_t < u_scar` or active scar history).

Hard invariants preserved everywhere:
  1. Fuel non-negativity: `u_{t+1} >= 0` identically (`0.00%` negative fuel).
  2. Unburned non-spontaneous ignition: in unburned regions (`g_scar = 0` and
     `m_t = 0`), fire creation is identically zero (`0.00%` spontaneous ignition).
  3. Zero-fuel barrier preservation: on bare rock and cleared firebreaks
     (`u_t <= rock_eps`), `g_scar = 0`, so fuel recovery and smoldering are zero.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScarGatedHybridNCA(nn.Module):
    """FC-NCA extended with bounded scar-gated fuel recovery and smoldering heads."""

    DYNAMIC_CHANNELS = 2

    def __init__(
        self,
        static_channels: int = 4,
        hidden_channels: int = 6,
        hidden_dims: Sequence[int] = (128, 64),
        fire_eps: float = 1.0e-4,
        hidden_alpha: float = 0.30,
        u_scar: float = 0.25,
        rock_eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.hidden_channels = int(hidden_channels)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.fire_eps = float(fire_eps)
        self.hidden_alpha = float(hidden_alpha)
        self.u_scar = float(u_scar)
        self.rock_eps = float(rock_eps)

        self.state_channels = (
            self.static_channels + self.DYNAMIC_CHANNELS + self.hidden_channels
        )
        self.perception_channels = self.state_channels * 4
        # Outputs: [z_burn, z_decay, z_recovery, z_smolder, delta_c...]
        self.out_channels = 4 + self.hidden_channels

        ident = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
        )
        sobel_x = (
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
            / 8.0
        )
        sobel_y = (
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            )
            / 8.0
        )
        laplacian = (
            torch.tensor(
                [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]],
                dtype=torch.float32,
            )
            / 8.0
        )
        bank = torch.stack([ident, sobel_x, sobel_y, laplacian], dim=0)
        kernels = bank.repeat(self.state_channels, 1, 1).unsqueeze(1)
        self.register_buffer("perception_kernels", kernels)

        layers = []
        in_dim = self.perception_channels
        for h_dim in self.hidden_dims:
            layers.append(nn.Conv2d(in_dim, h_dim, kernel_size=1))
            layers.append(nn.SiLU())
            in_dim = h_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Conv2d(in_dim, self.out_channels, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.mlp.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="linear")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        assert self.head.bias is not None
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -2.0  # burn rate ~0.12
            self.head.bias[1] = -0.8  # decay rate ~0.31
            self.head.bias[2] = -2.5  # scar recovery rate ~0.076
            self.head.bias[3] = -3.0  # scar smoldering rate ~0.047

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fire.shape
        return torch.zeros(
            (b, self.hidden_channels, h, w), dtype=fire.dtype, device=fire.device
        )

    def perceive(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        static_pad = F.pad(static, (1, 1, 1, 1), mode="replicate")
        fuel_pad = F.pad(fuel, (1, 1, 1, 1), mode="replicate")
        fire_pad = F.pad(fire, (1, 1, 1, 1), mode="constant", value=0.0)
        hidden_pad = F.pad(hidden, (1, 1, 1, 1), mode="constant", value=0.0)
        x_pad = torch.cat([static_pad, fire_pad, fuel_pad, hidden_pad], dim=1)
        kernels = self.perception_kernels.to(dtype=x_pad.dtype)
        return F.conv2d(x_pad, kernels, padding=0, groups=self.state_channels)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        scar_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_hidden(fire)
        u_safe = fuel.clamp_min(0.0)
        non_rock = u_safe > self.rock_eps
        if scar_mask is None:
            scar_mask = ((fire > self.fire_eps) & non_rock).to(fire.dtype)

        feats = self.perceive(static, fire, u_safe, hidden)
        out = self.head(self.mlp(feats))
        r_t = torch.sigmoid(out[:, 0:1])
        delta_t = torch.sigmoid(out[:, 1:2])
        rho_t = torch.sigmoid(out[:, 2:3])
        eta_t = torch.sigmoid(out[:, 3:4])
        delta_c = out[:, 4:]

        # 1. Local active-fire neighborhood mask (zero spontaneous ignition in unburned regions).
        nb_fire = F.max_pool2d(fire, kernel_size=3, stride=1, padding=1)
        m_t = (nb_fire > self.fire_eps).to(fire.dtype)

        # 2. Scar gate: strictly non-rock cells where fire previously passed or fuel is in scar band.
        g_scar = (non_rock & ((scar_mask > 0.5) | (u_safe < self.u_scar))).to(
            fire.dtype
        )

        # 3. Non-negative fuel consumption + bounded scar-only fuel recovery.
        du_t = m_t * r_t * u_safe
        u_after_burn = (u_safe - du_t).clamp_min(0.0)
        du_rec = g_scar * rho_t * (self.u_scar - u_after_burn).clamp_min(0.0)
        u_next = (u_after_burn + du_rec).clamp(0.0, 1.0)

        # 4. Conservation-coupled fire update + bounded scar-only smoldering flare-up.
        has_scar_fuel = (u_next > self.rock_eps).to(fire.dtype)
        df_smolder = g_scar * has_scar_fuel * eta_t * (1.0 - fire).clamp_min(0.0)
        f_next = ((1.0 - delta_t) * fire + du_t + df_smolder).clamp(0.0, 1.0)

        c_next = (1.0 - self.hidden_alpha) * hidden + self.hidden_alpha * torch.tanh(
            delta_c
        )
        scar_next = torch.maximum(
            scar_mask, ((f_next > self.fire_eps) & non_rock).to(fire.dtype)
        )
        return f_next, u_next, c_next, scar_next

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f = f0
        u = u0.clamp_min(0.0)
        c = self.init_hidden(f0)
        scar = ((f > self.fire_eps) & (u > self.rock_eps)).to(f.dtype)
        fires = []
        fuels = []
        is_time_varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = int(static.shape[1]) if is_time_varying else 1

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
                scar = torch.where(fb_mask, torch.zeros_like(scar), scar)
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            f, u, c, scar = self.step(st_t, f, u, c, scar)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)


class AgnosticScarGatedHybridNCA(nn.Module):
    """Simulator-agnostic Scar-Gated Hybrid FC-NCA with zero hardcoded simulator constants.

    Replaces any fixed scar fuel threshold with:
      1. Internal cumulative burn tracker `b_t` (`b_0 = 0`, `b_{t+1} = clamp(b_t + du_t, 0, 1)`),
         activating recovery/smoldering strictly where `b_t > tau` and `u_t > rock_eps`.
      2. A learned recovery ceiling `u_thresh = sigmoid(theta_u)` initialized neutrally at 0.50.

    Hard invariants preserved everywhere:
      - `u_{t+1} >= 0` identically (`0.00%` negative fuel).
      - Unburned zero-fire spontaneous ignition is strictly `0.00%` (`b_0 = 0`, `m_t = 0`).
      - Zero-fuel firebreaks (`u = 0, b = 0`) experience `0.00%` strip fuel regrowth.
    """

    DYNAMIC_CHANNELS = 2

    def __init__(
        self,
        static_channels: int = 4,
        hidden_channels: int = 6,
        hidden_dims: Sequence[int] = (128, 64),
        fire_eps: float = 1.0e-4,
        hidden_alpha: float = 0.30,
        init_theta_u: float = 0.0,
        rock_eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.hidden_channels = int(hidden_channels)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.fire_eps = float(fire_eps)
        self.hidden_alpha = float(hidden_alpha)
        self.rock_eps = float(rock_eps)

        self.state_channels = (
            self.static_channels + self.DYNAMIC_CHANNELS + self.hidden_channels
        )
        self.perception_channels = self.state_channels * 4
        self.out_channels = 4 + self.hidden_channels

        ident = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
        )
        sobel_x = (
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
            / 8.0
        )
        sobel_y = (
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            )
            / 8.0
        )
        laplacian = (
            torch.tensor(
                [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]],
                dtype=torch.float32,
            )
            / 8.0
        )
        bank = torch.stack([ident, sobel_x, sobel_y, laplacian], dim=0)
        kernels = bank.repeat(self.state_channels, 1, 1).unsqueeze(1)
        self.register_buffer("perception_kernels", kernels)

        layers = []
        in_dim = self.perception_channels
        for h_dim in self.hidden_dims:
            layers.append(nn.Conv2d(in_dim, h_dim, kernel_size=1))
            layers.append(nn.SiLU())
            in_dim = h_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Conv2d(in_dim, self.out_channels, kernel_size=1)
        # Neutral scalar parameter for learned recovery ceiling u_thresh = sigmoid(theta_u) (init 0.50).
        self.theta_u = nn.Parameter(
            torch.tensor(float(init_theta_u), dtype=torch.float32)
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.mlp.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="linear")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        assert self.head.bias is not None
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -2.0  # burn rate ~0.12
            self.head.bias[1] = -0.8  # decay rate ~0.31
            self.head.bias[2] = -2.5  # scar recovery rate ~0.076
            self.head.bias[3] = -3.0  # scar smoldering rate ~0.047

    @property
    def learned_u_thresh(self) -> float:
        return float(torch.sigmoid(self.theta_u).item())

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fire.shape
        return torch.zeros(
            (b, self.hidden_channels, h, w), dtype=fire.dtype, device=fire.device
        )

    def perceive(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        static_pad = F.pad(static, (1, 1, 1, 1), mode="replicate")
        fuel_pad = F.pad(fuel, (1, 1, 1, 1), mode="replicate")
        fire_pad = F.pad(fire, (1, 1, 1, 1), mode="constant", value=0.0)
        hidden_pad = F.pad(hidden, (1, 1, 1, 1), mode="constant", value=0.0)
        x_pad = torch.cat([static_pad, fire_pad, fuel_pad, hidden_pad], dim=1)
        kernels = self.perception_kernels.to(dtype=x_pad.dtype)
        return F.conv2d(x_pad, kernels, padding=0, groups=self.state_channels)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        burn_tracker: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_hidden(fire)
        u_safe = fuel.clamp_min(0.0)
        if burn_tracker is None:
            burn_tracker = torch.zeros_like(u_safe)

        feats = self.perceive(static, fire, u_safe, hidden)
        out = self.head(self.mlp(feats))
        r_t = torch.sigmoid(out[:, 0:1])
        delta_t = torch.sigmoid(out[:, 1:2])
        rho_t = torch.sigmoid(out[:, 2:3])
        eta_t = torch.sigmoid(out[:, 3:4])
        delta_c = out[:, 4:]

        # 1. Local active-fire neighborhood mask (zero spontaneous ignition in unburned regions).
        nb_fire = F.max_pool2d(fire, kernel_size=3, stride=1, padding=1)
        m_t = (nb_fire > self.fire_eps).to(fire.dtype)

        # 2. Non-negative local fuel consumption + cumulative burn tracker update.
        du_t = m_t * r_t * u_safe
        u_after_burn = (u_safe - du_t).clamp_min(0.0)
        b_next = (burn_tracker + du_t).clamp(0.0, 1.0)

        # 3. Simulator-agnostic scar gate: strictly cells with cumulative burn b_t > tau and non-zero fuel.
        non_rock = u_safe > self.rock_eps
        g_scar = ((burn_tracker > self.fire_eps) & non_rock).to(fire.dtype)
        u_thresh = torch.sigmoid(self.theta_u).to(dtype=u_after_burn.dtype)
        du_rec = g_scar * rho_t * F.relu(u_thresh - u_after_burn)
        u_next = (u_after_burn + du_rec).clamp(0.0, 1.0)

        # 4. Conservation-coupled fire update + bounded scar-only smoldering/rebound head.
        has_scar_fuel = (u_next > self.rock_eps).to(fire.dtype)
        df_smolder = g_scar * has_scar_fuel * eta_t * (1.0 - fire).clamp_min(0.0)
        f_next = ((1.0 - delta_t) * fire + du_t + df_smolder).clamp(0.0, 1.0)

        c_next = (1.0 - self.hidden_alpha) * hidden + self.hidden_alpha * torch.tanh(
            delta_c
        )
        return f_next, u_next, c_next, b_next

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
        b0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f = f0
        u = u0.clamp_min(0.0)
        c = self.init_hidden(f0)
        b = torch.zeros_like(u) if b0 is None else b0.clamp(0.0, 1.0)
        fires = []
        fuels = []
        is_time_varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = int(static.shape[1]) if is_time_varying else 1

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
                b = torch.where(fb_mask, torch.zeros_like(b), b)
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            f, u, c, b = self.step(st_t, f, u, c, b)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)
