"""FC-NCA v2: Anisotropic 8-Directional Fuel-Constrained NCA, v1 8-Fire Control, and Spotting Add-On.

Implements:
  - `SpottingPyramid`: Optional, bias-free, normalization-free, FiLM-modulated multi-scale
    ember transport pyramid with anti-runaway zero-weight / -7.0-bias spotting head gated
    strictly outside the local 3x3 neighborhood `(1 - m_loc)`.
  - `FuelConservingNCA8Fire`: Root-cause control keeping v1's frozen 4-filter bank and adding
    8 learnable 3x3 kernels on the fire channel only (~16.1k params on synthetic).
  - `SpottingWrappedFCNCA`: Thin wrapper attaching `SpottingPyramid` to v1 `FuelConservingNCA`
    for the mandatory `v1 + spotting` attribution control.
  - `AnisotropicFCNCA`: Pure-surface (~9.0k-13.2k params) 8-directional bilinear conductance-flux
    NCA with optional switchable spotting pyramid, zero spatial normalization layers, and exact
    non-negative monotonic fuel conservation by construction.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fc_nca import FuelConservingNCA

# 8-connected Moore neighborhood offsets (dy, dx) matching WildfireSimulator.NEIGHBORS.
MOORE_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _build_moore_shift_bank() -> torch.Tensor:
    """Return (8, 1, 3, 3) one-hot shift kernels extracting each of the 8 Moore neighbors."""
    bank = torch.zeros((8, 1, 3, 3), dtype=torch.float32)
    for idx, (dy, dx) in enumerate(MOORE_OFFSETS):
        # Neighbor at (y - dy, x - dx) corresponds to kernel tap at (1 - dy, 1 - dx).
        bank[idx, 0, 1 - dy, 1 - dx] = 1.0
    return bank


class SpottingPyramid(nn.Module):
    """Bias-free, normalization-free, FiLM-modulated ember transport pyramid.

    Guarantees:
      - Exact zero output on fire-free grids (`f_t == 0 => s_t == 0`).
      - Exact zero output inside local 3x3 neighborhood (`m_loc == 1 => s_t == 0`).
      - Exact zero output outside the finite support cone and wherever transport energy is zero.
      - Anti-runaway initialization (`spot_head.weight = 0, bias = -7.0` => `s_0 <= 9.1e-4 << tau`).
    """

    def __init__(
        self,
        static_channels: int,
        hidden_channels: int = 16,
        pyramid_levels: int = 3,
        fire_eps: float = 1.0e-2,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.hidden_channels = int(hidden_channels)
        self.pyramid_levels = int(pyramid_levels)
        self.fire_eps = float(fire_eps)

        c = self.hidden_channels
        self.emit_proj = nn.Conv2d(self.static_channels + 2, c, kernel_size=1)

        self.enc_convs = nn.ModuleList(
            [
                nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, bias=False)
                for _ in range(self.pyramid_levels)
            ]
        )
        self.film_projs = nn.ModuleList(
            [
                nn.Conv2d(self.static_channels, c, kernel_size=1)
                for _ in range(self.pyramid_levels)
            ]
        )
        self.bottleneck = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False)
        self.dec_convs = nn.ModuleList(
            [
                nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False)
                for _ in range(self.pyramid_levels)
            ]
        )
        self.spot_head = nn.Conv2d(c + self.static_channels + 1, 1, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (self.emit_proj, *self.enc_convs, self.bottleneck, *self.dec_convs):
            nn.init.kaiming_normal_(mod.weight, nonlinearity="linear")
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        for fp in self.film_projs:
            nn.init.normal_(fp.weight, mean=0.0, std=0.02)
            assert fp.bias is not None
            nn.init.zeros_(fp.bias)
        # Anti-runaway initialization: uniform s_0 = sigmoid(-7.0) ~ 9.1e-4 << tau = 1e-2.
        nn.init.zeros_(self.spot_head.weight)
        assert self.spot_head.bias is not None
        nn.init.constant_(self.spot_head.bias, -7.0)

    @staticmethod
    @torch.no_grad()
    def compute_support_mask(
        fire: torch.Tensor,
        levels: int,
        fire_eps: float = 1.0e-2,
    ) -> torch.Tensor:
        """Parameter-free finite-support cone matching the L-level stride-2 pyramid."""
        sup = (fire > float(fire_eps)).to(dtype=fire.dtype)
        shapes = []
        for _ in range(int(levels)):
            shapes.append(sup.shape[-2:])
            sup = F.avg_pool2d(sup, kernel_size=3, stride=2, padding=1)
        for l in range(int(levels) - 1, -1, -1):
            sup = F.interpolate(
                sup, size=shapes[l], mode="bilinear", align_corners=False
            )
            sup = F.avg_pool2d(sup, kernel_size=3, stride=1, padding=1)
        return (sup > 1.0e-6).to(dtype=fire.dtype)

    def forward(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        m_loc: torch.Tensor,
    ) -> torch.Tensor:
        """Return non-local spotting burn fraction `s_t` in [0, 1) of shape (B, 1, H, W)."""
        support_mask = self.compute_support_mask(
            fire.detach(), self.pyramid_levels, self.fire_eps
        )
        emit_in = torch.cat([static, fire, fuel], dim=1)
        e0 = fire * torch.sigmoid(self.emit_proj(emit_in))

        shapes = []
        enc_feats = []
        x = e0
        s_cur = static
        for enc, film in zip(self.enc_convs, self.film_projs):
            shapes.append(x.shape[-2:])
            x = F.silu(enc(x))
            s_cur = F.avg_pool2d(s_cur, kernel_size=3, stride=2, padding=1)
            if s_cur.shape[-2:] != x.shape[-2:]:
                s_cur = F.interpolate(
                    s_cur, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
            # Purely multiplicative FiLM preserves exact zero outside active-fire cone.
            x = x * (1.0 + torch.tanh(film(s_cur)))
            enc_feats.append(x)

        x = F.silu(self.bottleneck(x))

        # Decode with coarse skips only (l >= 1); omit full-res e0 skip so spotting cannot offload surface spread.
        for d_idx, dec in enumerate(self.dec_convs):
            target_l = self.pyramid_levels - 1 - d_idx
            x = F.interpolate(
                x, size=shapes[target_l], mode="bilinear", align_corners=False
            )
            if target_l >= 1:
                x = x + enc_feats[target_l - 1]
            x = F.silu(dec(x))

        transport_out = x
        e_norm = (
            torch.sqrt(transport_out.pow(2).mean(dim=1, keepdim=True) + 1.0e-12)
            - 1.0e-6
        ).clamp_min(0.0)
        spot_logits = self.spot_head(torch.cat([transport_out, static, fuel], dim=1))
        return (
            (1.0 - m_loc)
            * support_mask
            * torch.tanh(e_norm)
            * torch.sigmoid(spot_logits)
        )


class FuelConservingNCA8Fire(nn.Module):
    """Root-cause control: frozen v1 4-filter bank + 8 learnable 3x3 kernels on the fire channel.

    Tests whether separating the 8 individual fire neighbors alone (+1.1k params over v1)
    closes the simulator gap without needing explicit bilinear directional conductance.
    """

    def __init__(
        self,
        static_channels: int = 4,
        hidden_channels: int = 6,
        hidden_dims: Sequence[int] = (128, 64),
        fire_eps: float = 1.0e-2,
        hidden_alpha: float = 0.30,
        extra_elev_kernels: bool = False,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.hidden_channels = int(hidden_channels)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.fire_eps = float(fire_eps)
        self.hidden_alpha = float(hidden_alpha)
        self.extra_elev_kernels = bool(extra_elev_kernels)

        self.state_channels = self.static_channels + 2 + self.hidden_channels
        extra_ch = 16 if self.extra_elev_kernels else 8
        self.perception_channels = self.state_channels * 4 + extra_ch
        self.out_channels = 2 + self.hidden_channels

        # Frozen v1 perception bank: [Identity, Sobel_x, Sobel_y, Laplacian]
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
        self.register_buffer(
            "perception_kernels", bank.repeat(self.state_channels, 1, 1).unsqueeze(1)
        )

        # 8 learnable 3x3 kernels on fire initialized to Moore one-hot shifts.
        self.fire_kernels = nn.Parameter(_build_moore_shift_bank())
        if self.extra_elev_kernels:
            self.elev_kernels = nn.Parameter(_build_moore_shift_bank())
        else:
            self.register_parameter("elev_kernels", None)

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
            self.head.bias[0] = -2.0
            self.head.bias[1] = -0.8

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
        base_feats = F.conv2d(
            x_pad,
            self.perception_kernels.to(dtype=x_pad.dtype),
            padding=0,
            groups=self.state_channels,
        )
        fire_feats = F.conv2d(
            fire_pad, self.fire_kernels.to(dtype=fire_pad.dtype), padding=0
        )
        if self.elev_kernels is not None:
            elev_pad = static_pad[:, 0:1]
            elev_feats = F.conv2d(
                elev_pad, self.elev_kernels.to(dtype=elev_pad.dtype), padding=0
            )
            return torch.cat([base_feats, fire_feats, elev_feats], dim=1)
        return torch.cat([base_feats, fire_feats], dim=1)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden is None:
            hidden = self.init_hidden(fire)

        feats = self.perceive(static, fire, fuel, hidden)

        out = self.head(self.mlp(feats))
        r_t = torch.sigmoid(out[:, 0:1])
        delta_t = torch.sigmoid(out[:, 1:2])
        delta_c = out[:, 2:]

        nb_fire = F.max_pool2d(fire, kernel_size=3, stride=1, padding=1)
        m_t = (nb_fire > self.fire_eps).to(fire.dtype)

        u_safe = fuel.clamp_min(0.0)
        du_t = m_t * r_t * u_safe
        u_next = (u_safe - du_t).clamp_min(0.0)
        f_next = ((1.0 - delta_t) * fire + du_t).clamp(0.0, 1.0)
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
        f = f0
        u = u0
        c = self.init_hidden(f0)
        fires, fuels = [], []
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


class SpottingWrappedFCNCA(nn.Module):
    """Attaches `SpottingPyramid` to a physics-constrained FC-NCA (`v1` or `v1 + 8-fire`)."""

    def __init__(
        self,
        base: Union[FuelConservingNCA, FuelConservingNCA8Fire],
        spotting_channels: int = 16,
        spotting_levels: int = 3,
        spotting_every: int = 1,
    ) -> None:
        super().__init__()
        if isinstance(base, FuelConservingNCA) and not base.use_physics_constraint:
            raise ValueError(
                "SpottingWrappedFCNCA requires a physics-constrained FC-NCA base"
            )
        self.base = base
        self.default_spotting_every = max(1, int(spotting_every))
        self.spotting = SpottingPyramid(
            static_channels=base.static_channels,
            hidden_channels=spotting_channels,
            pyramid_levels=spotting_levels,
            fire_eps=base.fire_eps,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        return self.base.init_hidden(fire)

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        spotting_active: bool = True,
        return_spotting: bool = False,
    ):
        if hidden is None:
            hidden = self.base.init_hidden(fire)

        feats = self.base.perceive(static, fire, fuel, hidden)
        out = self.base.head(self.base.mlp(feats))
        r_loc = torch.sigmoid(out[:, 0:1])
        delta_t = torch.sigmoid(out[:, 1:2])
        delta_c = out[:, 2:]

        nb_fire = F.max_pool2d(fire, kernel_size=3, stride=1, padding=1)
        m_loc = (nb_fire > self.base.fire_eps).to(fire.dtype)
        a_t = m_loc * r_loc

        if spotting_active:
            s_t = self.spotting(static, fire, fuel, m_loc)
            r_eff = a_t + (1.0 - a_t) * s_t
        else:
            s_t = torch.zeros_like(fire)
            r_eff = a_t

        u_safe = fuel.clamp_min(0.0)
        du_t = r_eff * u_safe
        u_next = (u_safe - du_t).clamp_min(0.0)
        f_next = ((1.0 - delta_t) * fire + du_t).clamp(0.0, 1.0)
        c_next = (
            1.0 - self.base.hidden_alpha
        ) * hidden + self.base.hidden_alpha * torch.tanh(delta_c)
        if return_spotting:
            return f_next, u_next, c_next, s_t
        return f_next, u_next, c_next

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
        spotting_active: bool = True,
        spotting_every: Optional[int] = None,
        return_spotting_mean: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        f = f0
        u = u0
        c = self.init_hidden(f0)
        fires, fuels = [], []
        spot_sum = f0.new_zeros(())
        spot_calls = 0
        is_time_varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = int(static.shape[1]) if is_time_varying else 1
        se = max(
            1,
            int(
                self.default_spotting_every
                if spotting_every is None
                else spotting_every
            ),
        )

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            do_spot = bool(spotting_active) and (((t + 1) % se) == 0)
            if return_spotting_mean:
                f, u, c, s_t = self.step(
                    st_t, f, u, c, spotting_active=do_spot, return_spotting=True
                )
                if do_spot:
                    spot_sum = spot_sum + s_t.mean()
                    spot_calls += 1
            else:
                f, u, c = self.step(st_t, f, u, c, spotting_active=do_spot)
            fires.append(f)
            fuels.append(u)

        f_seq = torch.stack(fires, dim=1)
        u_seq = torch.stack(fuels, dim=1)
        if return_spotting_mean:
            return f_seq, u_seq, spot_sum / max(1, spot_calls)
        return f_seq, u_seq


class AnisotropicFCNCA(nn.Module):
    """FC-NCA v2: Anisotropic 8-directional conductance-flux NCA with optional spotting pyramid."""

    def __init__(
        self,
        static_channels: int = 4,
        hidden_channels: int = 4,
        cond_channels: int = 32,
        num_flux_heads: int = 4,
        hidden_dims: Sequence[int] = (64, 48),
        fire_eps: float = 1.0e-2,
        hidden_alpha: float = 0.30,
        use_spotting: bool = False,
        spotting_channels: int = 16,
        spotting_levels: int = 3,
    ) -> None:
        super().__init__()
        self.static_channels = int(static_channels)
        self.hidden_channels = int(hidden_channels)
        self.cond_channels = int(cond_channels)
        self.num_flux_heads = int(num_flux_heads)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.fire_eps = float(fire_eps)
        self.hidden_alpha = float(hidden_alpha)
        self.use_spotting = bool(use_spotting)
        self.spotting_channels = int(spotting_channels)
        self.spotting_levels = int(spotting_levels)

        self.register_buffer("neighbor_shifts", _build_moore_shift_bank())

        # Directional conductance field over [static, u_t, c_t]
        env_ch = self.static_channels + 1 + self.hidden_channels
        self.cond_conv1 = nn.Conv2d(
            env_ch, self.cond_channels, kernel_size=3, padding=0
        )
        self.cond_conv2 = nn.Conv2d(
            self.cond_channels, 8 * self.num_flux_heads, kernel_size=1
        )

        # Lightweight depthwise 3x3 context on [f_t, u_t, c_t] (2 filters per channel)
        dyn_ch = 2 + self.hidden_channels
        self.dw_conv = nn.Conv2d(
            dyn_ch, 2 * dyn_ch, kernel_size=3, padding=0, groups=dyn_ch
        )

        # Compact per-cell 1x1 MLP
        mlp_in = self.static_channels + dyn_ch + 1 + self.num_flux_heads + 2 * dyn_ch
        self.out_channels = 2 + self.hidden_channels
        layers = []
        in_dim = mlp_in
        for h_dim in self.hidden_dims:
            layers.append(nn.Conv2d(in_dim, h_dim, kernel_size=1))
            layers.append(nn.SiLU())
            in_dim = h_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Conv2d(in_dim, self.out_channels, kernel_size=1)

        if self.use_spotting:
            self.spotting: Optional[SpottingPyramid] = SpottingPyramid(
                static_channels=self.static_channels,
                hidden_channels=self.spotting_channels,
                pyramid_levels=self.spotting_levels,
                fire_eps=self.fire_eps,
            )
        else:
            self.spotting = None

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (self.cond_conv1, self.dw_conv, *self.mlp.modules()):
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="linear")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.normal_(self.cond_conv2.weight, mean=0.0, std=0.05)
        assert self.cond_conv2.bias is not None
        nn.init.constant_(self.cond_conv2.bias, -1.0)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        assert self.head.bias is not None
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -2.0
            self.head.bias[1] = -0.8

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        b, _, h, w = fire.shape
        return torch.zeros(
            (b, self.hidden_channels, h, w), dtype=fire.dtype, device=fire.device
        )

    def step(
        self,
        static: torch.Tensor,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        spotting_active: Optional[bool] = None,
        return_spotting: bool = False,
    ):
        if hidden is None:
            hidden = self.init_hidden(fire)

        # Physics-consistent boundary padding: replicate for static/fuel, zero for fire/hidden.
        static_pad = F.pad(static, (1, 1, 1, 1), mode="replicate")
        fuel_pad = F.pad(fuel, (1, 1, 1, 1), mode="replicate")
        fire_pad = F.pad(fire, (1, 1, 1, 1), mode="constant", value=0.0)
        hidden_pad = F.pad(hidden, (1, 1, 1, 1), mode="constant", value=0.0)

        # 1. Exact 8-neighbor fire unfolding & local ignition mask.
        f_nb = F.conv2d(
            fire_pad, self.neighbor_shifts.to(dtype=fire_pad.dtype), padding=0
        )  # (B, 8, H, W)
        nb_max_f = torch.maximum(fire, f_nb.amax(dim=1, keepdim=True))
        m_loc = (nb_max_f > self.fire_eps).to(fire.dtype)

        # 2. Anisotropic 8-directional conductance-flux layer.
        env_pad = torch.cat([static_pad, fuel_pad, hidden_pad], dim=1)
        cond_h = F.silu(self.cond_conv1(env_pad))
        raw_g = self.cond_conv2(cond_h)  # (B, 8 * H_f, H, W)
        b, _, h, w = fire.shape
        g = 4.0 * torch.sigmoid(raw_g).view(b, self.num_flux_heads, 8, h, w)
        phi = (g * f_nb.unsqueeze(1)).sum(dim=2)  # (B, H_f, H, W)

        # 3. Lightweight depthwise local context on [f, u, c].
        dyn_pad = torch.cat([fire_pad, fuel_pad, hidden_pad], dim=1)
        dw_feats = self.dw_conv(dyn_pad)

        # 4. Compact per-cell update MLP.
        mlp_in = torch.cat([static, fire, fuel, hidden, nb_max_f, phi, dw_feats], dim=1)
        out = self.head(self.mlp(mlp_in))
        r_loc = torch.sigmoid(out[:, 0:1])
        delta_t = torch.sigmoid(out[:, 1:2])
        delta_c = out[:, 2:]

        a_t = m_loc * r_loc

        # 5. Optional non-local fuel-constrained spotting gate.
        use_spot_now = (
            self.use_spotting
            if spotting_active is None
            else (bool(spotting_active) and self.use_spotting)
        )
        if use_spot_now and self.spotting is not None:
            s_t = self.spotting(static, fire, fuel, m_loc)
            r_eff = a_t + (1.0 - a_t) * s_t
        else:
            s_t = torch.zeros_like(fire)
            r_eff = a_t

        # 6. Unified hard fuel-conservation update layer.
        u_safe = fuel.clamp_min(0.0)
        du_t = r_eff * u_safe
        u_next = (u_safe - du_t).clamp_min(0.0)
        f_next = ((1.0 - delta_t) * fire + du_t).clamp(0.0, 1.0)
        c_next = (1.0 - self.hidden_alpha) * hidden + self.hidden_alpha * torch.tanh(
            delta_c
        )

        if return_spotting:
            return f_next, u_next, c_next, s_t
        return f_next, u_next, c_next

    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
        steps_per_forcing: int = 1,
        spotting_active: Optional[bool] = None,
        spotting_every: int = 1,
        return_spotting_mean: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        f = f0
        u = u0
        c = self.init_hidden(f0)
        fires, fuels = [], []
        spot_sum = f0.new_zeros(())
        spot_calls = 0
        is_time_varying = static.ndim == 5
        spf = max(1, int(steps_per_forcing))
        n_forcing = int(static.shape[1]) if is_time_varying else 1
        se = max(1, int(spotting_every))
        want_spot = (
            self.use_spotting
            if spotting_active is None
            else (bool(spotting_active) and self.use_spotting)
        )

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                fb_mask = firebreak_at[1].to(device=u.device)
                u = torch.where(fb_mask, torch.zeros_like(u), u)
                f = torch.where(fb_mask, torch.zeros_like(f), f)
            st_t = (
                static[:, min(t // spf, n_forcing - 1)] if is_time_varying else static
            )
            do_spot = want_spot and (((t + 1) % se) == 0)
            if return_spotting_mean:
                f, u, c, s_t = self.step(
                    st_t, f, u, c, spotting_active=do_spot, return_spotting=True
                )
                if do_spot:
                    spot_sum = spot_sum + s_t.mean()
                    spot_calls += 1
            else:
                f, u, c = self.step(st_t, f, u, c, spotting_active=do_spot)
            fires.append(f)
            fuels.append(u)

        f_seq = torch.stack(fires, dim=1)
        u_seq = torch.stack(fuels, dim=1)
        if return_spotting_mean:
            return f_seq, u_seq, spot_sum / max(1, spot_calls)
        return f_seq, u_seq
