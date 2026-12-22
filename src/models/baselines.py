"""Baseline models sharing the exact same rollout interface as FuelConservingNCA:

1. PersistenceBaseline : predicts (f_t, u_t) unchanged (0 params).
2. RuleBasedCA         : simple non-learned neighbor-threshold + linear wind heuristic (0 params).
3. WildfireUNet        : compact 2D U-Net (~266K params) with GroupNorm (no BatchNorm)
                         for fair zero-shot spatial scaling comparisons.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RolloutMixin:
    """Shared autoregressive rollout wrapper with mid-rollout firebreak hook."""

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f = f0
        u = u0
        fires = []
        fuels = []
        is_time_varying = static.ndim == 5
        n_forcing = int(static.shape[1]) if is_time_varying else 1
        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_t = static[:, min(t, n_forcing - 1)] if is_time_varying else static
            f, u = self.step(st_t, f, u)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class PersistenceBaseline(_RolloutMixin, nn.Module):
    """Zero-parameter persistence baseline: predicts active fire and fuel unchanged."""

    def __init__(self) -> None:
        super().__init__()

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return fire.clone(), fuel.clone()


class RuleBasedCA(_RolloutMixin, nn.Module):
    """Simple non-learned heuristic CA using a neighbor threshold and linear wind/slope bias.

    Intentionally omits fuel moisture and Rothermel exponential spread equations so it serves as
    a calibrated hand-crafted heuristic baseline rather than a copy of the ground-truth simulator.
    """

    OFFSETS: Tuple[Tuple[int, int], ...] = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    def __init__(
        self,
        spread_rate: float = 1.60,
        wind_bias: float = 0.70,
        slope_bias: float = 2.00,
        fire_decay: float = 0.30,
        neighbor_threshold: float = 0.02,
        self_burn: float = 0.65,
    ) -> None:
        super().__init__()
        self.spread_rate = float(spread_rate)
        self.wind_bias = float(wind_bias)
        self.slope_bias = float(slope_bias)
        self.fire_decay = float(fire_decay)
        self.neighbor_threshold = float(neighbor_threshold)
        self.self_burn = float(self_burn)

    def to_param_dict(self) -> dict:
        return {
            "spread_rate": self.spread_rate,
            "wind_bias": self.wind_bias,
            "slope_bias": self.slope_bias,
            "fire_decay": self.fire_decay,
            "neighbor_threshold": self.neighbor_threshold,
            "self_burn": self.self_burn,
        }

    @classmethod
    def from_param_dict(cls, params: dict) -> "RuleBasedCA":
        valid = {
            k: v
            for k, v in params.items()
            if k
            in (
                "spread_rate",
                "wind_bias",
                "slope_bias",
                "fire_decay",
                "neighbor_threshold",
                "self_burn",
            )
        }
        return cls(**valid)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = static[:, 0:1]
        wx = static[:, 1:2]
        wy = static[:, 2:3]
        f_pad = F.pad(fire, (1, 1, 1, 1), mode="constant", value=0.0)
        z_pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
        _, _, H, W = fire.shape

        weighted_sum = torch.zeros_like(fire)
        for dy, dx in self.OFFSETS:
            dist = math.hypot(dy, dx)
            ux, uy = dx / dist, dy / dist
            f_nb = f_pad[:, :, 1 - dy : 1 - dy + H, 1 - dx : 1 - dx + W]
            z_nb = z_pad[:, :, 1 - dy : 1 - dy + H, 1 - dx : 1 - dx + W]
            upslope = F.relu(z - z_nb)
            # Linear additive wind + slope heuristic (no exponentials, no moisture channel).
            w = (
                1.0 + self.wind_bias * (wx * ux + wy * uy) + self.slope_bias * upslope
            ).clamp_min(0.1)
            weighted_sum = weighted_sum + w * f_nb

        nb_score = weighted_sum / 8.0
        igniting = (
            (nb_score > self.neighbor_threshold) | (fire > self.neighbor_threshold)
        ).to(fire.dtype)

        # Linear thresholded burn rate.
        rate = (self.spread_rate * nb_score + self.self_burn * fire).clamp(0.0, 1.0)
        du = igniting * rate * fuel.clamp_min(0.0)
        u_next = (fuel - du).clamp_min(0.0)
        f_next = ((1.0 - self.fire_decay) * fire + du).clamp(0.0, 1.0)
        return f_next, u_next


class _PixelLayerNorm2d(nn.Module):
    """Channel-only LayerNorm applied independently at each (h, w) pixel.

    Unlike GroupNorm/BatchNorm, statistics depend solely on the C channels at a single
    spatial location, making normalization 100% invariant to grid dimensions (H, W).
    """

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.bias = nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 1)
        y = F.layer_norm(y, (self.num_channels,), self.weight, self.bias, self.eps)
        return y.permute(0, 3, 1, 2)


def _make_norm(norm_type: str, out_ch: int, num_groups: int) -> nn.Module:
    if norm_type == "group":
        g = min(num_groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        return nn.GroupNorm(g, out_ch)
    if norm_type == "batch":
        return nn.BatchNorm2d(out_ch)
    if norm_type == "pixel_layernorm":
        return _PixelLayerNorm2d(out_ch)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type: {norm_type!r}")


class _ConvBlock(nn.Module):
    """Two 3x3 convolutions with configurable normalization (default: GroupNorm) + SiLU."""

    def __init__(
        self, in_ch: int, out_ch: int, num_groups: int = 8, norm_type: str = "group"
    ) -> None:
        super().__init__()
        use_bias = norm_type == "none"
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=use_bias),
            _make_norm(norm_type, out_ch, num_groups),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=use_bias),
            _make_norm(norm_type, out_ch, num_groups),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WildfireUNet(_RolloutMixin, nn.Module):
    """Compact 2D U-Net baseline (~267K params with base_channels=24), default GroupNorm."""

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 24,
        num_groups: int = 8,
        out_channels: int = 2,
        norm_type: str = "group",
    ) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.norm_type = str(norm_type)
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.enc1 = _ConvBlock(in_channels, c1, num_groups, norm_type=norm_type)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = _ConvBlock(c1, c2, num_groups, norm_type=norm_type)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = _ConvBlock(c2, c3, num_groups, norm_type=norm_type)

        self.dec2 = _ConvBlock(c3 + c2, c2, num_groups, norm_type=norm_type)
        self.dec1 = _ConvBlock(c2 + c1, c1, num_groups, norm_type=norm_type)
        self.head = nn.Conv2d(c1, self.out_channels, kernel_size=1)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        assert self.head.bias is not None
        with torch.no_grad():
            if self.out_channels == 2:
                self.head.bias[0] = 0.01
                self.head.bias[1] = 0.0
            else:
                # Sparse fire prior (~1% positive class) for direct single-step segmentation.
                self.head.bias.fill_(-3.5)

    def forward_logits(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([static, fire, fuel], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)

    def predict_fire_prob(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> torch.Tensor:
        """Single-step fire probability prediction in (0, 1) for NDWS next-day forecasting."""
        logits = self.forward_logits(static, fire, fuel)
        return torch.sigmoid(logits[:, 0:1])

    def rollout_fire_probs(
        self,
        forcing: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        """Autoregressive multi-day fire probability rollout returning (B, steps, 1, H, W).

        Accepts either 4D static `(B, C, H, W)` or 5D time-varying `(B, T, C, H, W)` forcing.
        """
        f = f0
        preds = []
        is_time_varying = forcing.ndim == 5
        n_forcing = int(forcing.shape[1]) if is_time_varying else 1
        for d in range(steps):
            st_d = forcing[:, min(d, n_forcing - 1)] if is_time_varying else forcing
            f = self.predict_fire_prob(st_d, f, u0)
            preds.append(f)
        return torch.stack(preds, dim=1)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_logits(static, fire, fuel)
        f_next = (fire + out[:, 0:1]).clamp(0.0, 1.0)
        u_next = fuel + out[:, 1:2]
        return f_next, u_next
