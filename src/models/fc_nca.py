"""Fuel-Constrained Neural Cellular Automaton (FC-NCA) for 2D wildfire spread.

State tensor (12 channels by default):
- 4 read-only static channels: [z, wx, wy, h]
- 2 dynamic physical channels: [f_t, u_t]
- 6 hidden channels: c_t

Perception:
- Fixed 3x3 per-channel filters: Identity, Sobel_x, Sobel_y, Laplacian (48 features).

Update MLP:
- Configurable 1x1 conv layers (default hidden_dims=[128, 64] -> 15,048 trainable params).
- Exact parameter parity between use_physics_constraint=True (FC-NCA) and
  use_physics_constraint=False (Unconstrained NCA).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FuelConservingNCA(nn.Module):
    """Local 3x3 NCA with an optional hard-coded fuel conservation & non-spontaneous ignition layer."""

    STATIC_CHANNELS = 4
    DYNAMIC_CHANNELS = 2

    def __init__(
        self,
        static_channels: int = 4,
        hidden_channels: int = 6,
        hidden_dims: Sequence[int] = (128, 64),
        use_physics_constraint: bool = True,
        fire_eps: float = 1.0e-4,
        hidden_alpha: float = 0.30,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.hidden_channels = int(hidden_channels)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.use_physics_constraint = bool(use_physics_constraint)
        self.fire_eps = float(fire_eps)
        self.hidden_alpha = float(hidden_alpha)

        self.state_channels = (
            self.static_channels + self.DYNAMIC_CHANNELS + self.hidden_channels
        )
        self.perception_channels = self.state_channels * 4
        self.out_channels = 2 + self.hidden_channels

        # Register fixed 3x3 perception bank: [Identity, Sobel_x, Sobel_y, Laplacian] per state channel.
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
        bank = torch.stack([ident, sobel_x, sobel_y, laplacian], dim=0)  # (4, 3, 3)
        # Depthwise grouped conv with groups=state_channels produces 4 outputs per input channel.
        kernels = bank.repeat(self.state_channels, 1, 1).unsqueeze(1)  # (4*C, 1, 3, 3)
        self.register_buffer("perception_kernels", kernels)

        # Build 1x1 conv MLP: 48 -> hidden_dims[0] -> ... -> (2 + hidden_channels)
        layers = []
        in_dim = self.perception_channels
        for h_dim in self.hidden_dims:
            layers.append(nn.Conv2d(in_dim, h_dim, kernel_size=1))
            layers.append(nn.SiLU())
            in_dim = h_dim
        self.head = nn.Conv2d(in_dim, self.out_channels, kernel_size=1)
        self.mlp = nn.Sequential(*layers)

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
        if self.use_physics_constraint:
            # Start with moderate burn rate (~0.12) and fire decay (~0.31) so gradients stay active.
            with torch.no_grad():
                self.head.bias[0] = -2.0
                self.head.bias[1] = -0.8
        else:
            # Slight positive bias on df at step 0 prevents dead clamp gradients on zero-fire regions.
            with torch.no_grad():
                self.head.bias[0] = 0.01

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fire.shape
        return torch.zeros(
            (b, self.hidden_channels, h, w),
            dtype=fire.dtype,
            device=fire.device,
        )

    def perceive(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Apply fixed 3x3 filters with physically consistent boundary padding."""
        # Replicate static terrain/wind/moisture and fuel so boundaries do not inject false gradients.
        static_pad = F.pad(static, (1, 1, 1, 1), mode="replicate")
        fuel_pad = F.pad(fuel, (1, 1, 1, 1), mode="replicate")
        # Zero-pad fire and hidden state to match zero-fire external boundary condition.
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance state by one step, returning (f_{t+1}, u_{t+1}, c_{t+1})."""
        if hidden is None:
            hidden = self.init_hidden(fire)

        feats = self.perceive(static, fire, fuel, hidden)
        out = self.head(self.mlp(feats))
        delta_c = out[:, 2:]

        if self.use_physics_constraint:
            r_t = torch.sigmoid(out[:, 0:1])
            delta_t = torch.sigmoid(out[:, 1:2])

            # 1. Neighborhood fire mask prevents spontaneous ignition far from active fire.
            nb_fire = F.max_pool2d(fire, kernel_size=3, stride=1, padding=1)
            m_t = (nb_fire > self.fire_eps).to(fire.dtype)

            # 2. Strictly non-increasing, non-negative fuel consumption.
            u_safe = fuel.clamp_min(0.0)
            du_t = m_t * r_t * u_safe
            u_next = (u_safe - du_t).clamp_min(0.0)

            # 3. Conservation-coupled fire update.
            f_next = ((1.0 - delta_t) * fire + du_t).clamp(0.0, 1.0)
        else:
            # Unconstrained NCA ablation: direct additive updates without physical conservation layer.
            df_t = out[:, 0:1]
            du_t = out[:, 1:2]
            f_next = (fire + df_t).clamp(0.0, 1.0)
            u_next = fuel + du_t

        # Contractive bounded update keeps c_t strictly in (-1, 1) for arbitrary rollout horizons.
        c_next = (1.0 - self.hidden_alpha) * hidden + self.hidden_alpha * torch.tanh(
            delta_c
        )
        return f_next, u_next, c_next

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive multi-step rollout returning (fire_seq, fuel_seq) of shape (B, T, 1, H, W).

        Supports both time-invariant 4D `static` of shape (B, C, H, W) and time-varying 5D
        `static` of shape (B, T_f, C, H, W) where each forcing frame is held constant for
        `steps_per_forcing` consecutive internal NCA steps.

        Note: returns predictions for steps 1..steps (excluding t=0) to match training targets directly.
        If firebreak_at=(t_step, mask) is given, zeros fuel and fire on `mask` before advancing step t_step.
        """
        f = f0
        u = u0
        c = self.init_hidden(f0)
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
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            f, u, c = self.step(st_t, f, u, c)
            fires.append(f)
            fuels.append(u)

        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)
