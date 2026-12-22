"""Vectorized, smooth, deterministic 2D wildfire spread simulator in PyTorch.

Coordinate convention:
- Tensors have shape (B, C, H, W).
- Static environment channels: [z, wx, wy, h]
    z  in [0, 1]   : elevation (fixed physical cell wavelengths across grid sizes)
    wx in [-1, 1]  : wind x-component (east / increasing column index)
    wy in [-1, 1]  : wind y-component (south / increasing row index)
    h  in [0, 1]   : fuel moisture
- Dynamic state channels:
    f in [0, 1]    : active fire intensity
    u in [0, 1]    : remaining fuel load (monotonically non-increasing)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class SimulatorConfig:
    """Parameters governing Rothermel-inspired local spread and optional spotting."""

    base_spread_rate: float = 1.25
    wind_coeff: float = 0.90
    slope_coeff: float = 1.40
    moisture_coeff: float = 1.40
    burn_rate: float = 0.60
    fire_decay: float = 0.32
    heat_retention: float = 0.25
    ignition_threshold: float = 0.015
    spotting_rate: float = 0.025
    spotting_min_dist: int = 5
    spotting_max_dist: int = 10
    spotting_fire_threshold: float = 0.35

    @classmethod
    def from_dict(cls, d: dict) -> "SimulatorConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class WildfireState:
    """Container for static environment and dynamic fire/fuel tensors."""

    static: torch.Tensor  # (B, 4, H, W): [z, wx, wy, h]
    fire: torch.Tensor  # (B, 1, H, W): f_t in [0, 1]
    fuel: torch.Tensor  # (B, 1, H, W): u_t in [0, 1]

    def clone(self) -> "WildfireState":
        return WildfireState(
            static=self.static.clone(),
            fire=self.fire.clone(),
            fuel=self.fuel.clone(),
        )

    def to(self, device: torch.device | str) -> "WildfireState":
        return WildfireState(
            static=self.static.to(device),
            fire=self.fire.to(device),
            fuel=self.fuel.to(device),
        )


@dataclass
class FirebreakSpec:
    """Line-segment firebreak specification in pixel coordinates."""

    y0: float
    x0: float
    y1: float
    x1: float
    width: float = 3.0


def _gaussian_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    return kernel


def _smooth_2d(field: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian blur with reflect/replicate padding for fixed cell scales."""
    k1d = _gaussian_kernel_1d(sigma, field.device)
    r = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1)
    c = field.shape[1]
    x = F.pad(field, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, kh.expand(c, 1, 1, -1), groups=c)
    x = F.conv2d(x, kv.expand(c, 1, -1, 1), groups=c)
    return x


def _multi_scale_noise(
    batch_size: int,
    height: int,
    width: int,
    sigmas: Tuple[float, ...],
    weights: Tuple[float, ...],
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Generate scale-consistent procedural 2D fields using fixed pixel-space sigmas.

    Using fixed pixel-space wavelengths ensures 64x64, 128x128, and 256x256 grids
    share the same per-cell gradient distribution (no spatial-scaling shift).
    """
    acc = torch.zeros(
        (batch_size, 1, height, width), dtype=torch.float32, device=device
    )
    for sigma, weight in zip(sigmas, weights):
        raw = torch.randn(
            (batch_size, 1, height, width),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        smoothed = _smooth_2d(raw, sigma)
        # Normalize each octave to unit variance so gradient scale stays grid-size invariant.
        std = (
            smoothed.flatten(1)
            .std(dim=1, keepdim=True)
            .clamp_min(1e-5)
            .view(-1, 1, 1, 1)
        )
        acc = acc + weight * (smoothed / std)
    # Map roughly [-2.5, 2.5] -> [0, 1] with smooth saturation (preserves local gradient scale).
    return torch.sigmoid(0.85 * acc)


class WildfireSimulator:
    """Vectorized 2D Rothermel-inspired wildfire spread simulator."""

    # 8-connected Moore neighborhood offsets (dy, dx) from neighbor j to target cell i.
    # Neighbor j is located at (y - dy, x - dx).
    NEIGHBORS: Tuple[Tuple[int, int], ...] = (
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
        config: Optional[SimulatorConfig] = None,
        enable_spotting: bool = False,
    ) -> None:
        self.config = config or SimulatorConfig()
        self.enable_spotting = enable_spotting
        self._dist_norm = sum(1.0 / math.hypot(dy, dx) for dy, dx in self.NEIGHBORS)

    def generate_initial_state(
        self,
        height: int = 64,
        width: int = 64,
        batch_size: int = 1,
        seed: int = 0,
        device: torch.device | str = "cpu",
        n_ignitions: Optional[int] = None,
        ignition_margin: Optional[int] = None,
    ) -> WildfireState:
        """Procedurally generate deterministic terrain, wind, moisture, fuel, and ignitions."""
        dev = torch.device(device)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))

        # Elevation z in [0, 1] with fixed physical wavelengths in pixels.
        z = _multi_scale_noise(
            batch_size,
            height,
            width,
            sigmas=(4.0, 9.0, 18.0),
            weights=(0.30, 0.45, 0.25),
            generator=gen,
            device=dev,
        )

        # Wind vector (wx, wy) in [-1, 1]: scenario-level mean wind + gentle spatial gusts.
        angles = torch.rand((batch_size, 1, 1, 1), generator=gen, device=dev) * (
            2.0 * math.pi
        )
        speeds = 0.20 + 0.65 * torch.rand(
            (batch_size, 1, 1, 1), generator=gen, device=dev
        )
        gust_x = (
            _multi_scale_noise(batch_size, height, width, (10.0,), (1.0,), gen, dev)
            - 0.5
        ) * 0.25
        gust_y = (
            _multi_scale_noise(batch_size, height, width, (10.0,), (1.0,), gen, dev)
            - 0.5
        ) * 0.25
        wx = (speeds * torch.cos(angles) + gust_x).clamp(-1.0, 1.0)
        wy = (speeds * torch.sin(angles) + gust_y).clamp(-1.0, 1.0)

        # Fuel moisture h in [0.05, 0.85]: slightly moister in low valleys + smooth patches.
        moisture_noise = _multi_scale_noise(
            batch_size,
            height,
            width,
            sigmas=(5.0, 12.0),
            weights=(0.55, 0.45),
            generator=gen,
            device=dev,
        )
        h = (0.08 + 0.52 * moisture_noise + 0.18 * (1.0 - z)).clamp(0.05, 0.85)

        # Heterogeneous fuel load u_0 in [0, 1] with natural sparse/rocky patches.
        fuel_noise = _multi_scale_noise(
            batch_size,
            height,
            width,
            sigmas=(3.0, 8.0),
            weights=(0.45, 0.55),
            generator=gen,
            device=dev,
        )
        u = (0.25 + 0.85 * fuel_noise).clamp(0.0, 1.0)
        # Occasional natural bare patches (rivers/rocky outcrops) where fuel is near zero.
        rock_noise = _multi_scale_noise(
            batch_size,
            height,
            width,
            sigmas=(3.5,),
            weights=(1.0,),
            generator=gen,
            device=dev,
        )
        u = torch.where(rock_noise < 0.16, torch.zeros_like(u), u)

        # Initial ignitions: 1 to 3 small warm spots (scaled subtly for larger grids if not fixed).
        fire = torch.zeros(
            (batch_size, 1, height, width), dtype=torch.float32, device=dev
        )
        margin = (
            ignition_margin
            if ignition_margin is not None
            else max(6, min(height, width) // 6)
        )
        yy = torch.arange(height, device=dev, dtype=torch.float32).view(height, 1)
        xx = torch.arange(width, device=dev, dtype=torch.float32).view(1, width)

        for b in range(batch_size):
            if n_ignitions is not None:
                k_ign = n_ignitions
            else:
                k_ign = int(torch.randint(1, 4, (1,), generator=gen, device=dev).item())
            for _ in range(k_ign):
                cy = int(
                    torch.randint(
                        margin,
                        max(margin + 1, height - margin),
                        (1,),
                        generator=gen,
                        device=dev,
                    ).item()
                )
                cx = int(
                    torch.randint(
                        margin,
                        max(margin + 1, width - margin),
                        (1,),
                        generator=gen,
                        device=dev,
                    ).item()
                )
                dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
                spot = 0.85 * torch.exp(-dist2 / 2.2)
                spot = torch.where(dist2 <= 4.5, spot, torch.zeros_like(spot))
                # Ensure ignition sits on burnable fuel so scenarios do not immediately fizzle out.
                local_fuel = torch.where(dist2 <= 6.0, u[b, 0].clamp_min(0.75), u[b, 0])
                u[b, 0] = local_fuel
                fire[b, 0] = torch.maximum(fire[b, 0], spot)

        static = torch.cat([z, wx, wy, h], dim=1)
        return WildfireState(static=static, fire=fire, fuel=u)

    @staticmethod
    def build_firebreak_mask(
        height: int,
        width: int,
        spec: FirebreakSpec,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Create a (1, 1, H, W) boolean mask for an 8-connected solid line-segment firebreak.

        Scales the Euclidean half-width by (|nx| + |ny|) where (nx, ny) is the unit line normal,
        so width=1, 2, 3 produces a continuous 1-, 2-, or 3-cell barrier without diagonal
        pinhole gaps at oblique angles while matching exact integer widths when axis-aligned.
        """
        dev = torch.device(device)
        yy = torch.arange(height, device=dev, dtype=torch.float32).view(height, 1)
        xx = torch.arange(width, device=dev, dtype=torch.float32).view(1, width)

        dy = spec.y1 - spec.y0
        dx = spec.x1 - spec.x0
        seg_len2 = dx * dx + dy * dy
        if seg_len2 < 1e-6:
            dist = torch.sqrt((yy - spec.y0) ** 2 + (xx - spec.x0) ** 2)
            half_w = 0.5 * spec.width
        else:
            t = (((yy - spec.y0) * dy + (xx - spec.x0) * dx) / seg_len2).clamp(0.0, 1.0)
            py = spec.y0 + t * dy
            px = spec.x0 + t * dx
            dist = torch.sqrt((yy - py) ** 2 + (xx - px) ** 2)
            seg_len = math.sqrt(seg_len2)
            l1_normal = (abs(dx) + abs(dy)) / seg_len
            half_w = 0.5 * spec.width * l1_normal
        mask = dist <= half_w
        return mask.view(1, 1, height, width)

    @staticmethod
    def apply_firebreak(
        state: WildfireState,
        spec: FirebreakSpec,
    ) -> Tuple[WildfireState, torch.Tensor]:
        """Zero out fuel and fire along the specified strip mid-rollout."""
        _, _, h, w = state.fuel.shape
        mask = WildfireSimulator.build_firebreak_mask(
            h, w, spec, device=state.fuel.device
        )
        new_fuel = torch.where(mask, torch.zeros_like(state.fuel), state.fuel)
        new_fire = torch.where(mask, torch.zeros_like(state.fire), state.fire)
        return WildfireState(static=state.static, fire=new_fire, fuel=new_fuel), mask

    def step(
        self,
        state: WildfireState,
        enable_spotting: Optional[bool] = None,
        step_seed: Optional[int] = None,
    ) -> WildfireState:
        """Advance wildfire state by one deterministic timestep."""
        cfg = self.config
        use_spotting = (
            self.enable_spotting if enable_spotting is None else enable_spotting
        )

        z = state.static[:, 0:1]
        wx = state.static[:, 1:2]
        wy = state.static[:, 2:3]
        h = state.static[:, 3:4]
        f = state.fire
        u = state.fuel

        # Pad fire with zeros (no external fire outside domain) and elevation with replicate (zero boundary slope).
        f_pad = F.pad(f, (1, 1, 1, 1), mode="constant", value=0.0)
        z_pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
        _, _, H, W = f.shape

        flux = torch.zeros_like(f)
        for dy, dx in self.NEIGHBORS:
            # Neighbor j is at (y - dy, x - dx) in unpadded coords -> (1 - dy, 1 - dx) offset in padded tensor.
            y_start = 1 - dy
            x_start = 1 - dx
            f_nb = f_pad[:, :, y_start : y_start + H, x_start : x_start + W]
            z_nb = z_pad[:, :, y_start : y_start + H, x_start : x_start + W]

            dist = math.hypot(dy, dx)
            # Unit spread vector from neighbor j to target cell i.
            ux = dx / dist
            uy = dy / dist

            # Wind alignment along spread direction.
            wind_align = wx * ux + wy * uy
            phi_wind = torch.exp(cfg.wind_coeff * wind_align)

            # Upslope acceleration (z_i > z_j); scaled so typical gradients (~0.05/cell) matter clearly.
            upslope = F.relu((z - z_nb) / dist)
            phi_slope = 1.0 + cfg.slope_coeff * (12.0 * upslope)

            flux = flux + (1.0 / dist) * phi_wind * phi_slope * f_nb

        moisture_damping = torch.exp(-cfg.moisture_coeff * h)
        flux = (cfg.base_spread_rate / self._dist_norm) * moisture_damping * flux

        # Neighborhood fire mask prevents spontaneous ignition far from active fire.
        nb_max_fire = F.max_pool2d(f, kernel_size=3, stride=1, padding=1)
        has_fire = (nb_max_fire > 1e-4).to(f.dtype)

        # Smooth effective heat drive: self fire + incoming Rothermel flux.
        local_drive = has_fire * (cfg.heat_retention * f + flux)
        # Smooth threshold above ignition_threshold so fire fronts stay crisp.
        drive_eff = F.relu(local_drive - cfg.ignition_threshold)

        # Irreversible fuel consumption in [0, u_t]: strictly non-increasing, never negative.
        burn_frac = 1.0 - torch.exp(-cfg.burn_rate * (drive_eff * 6.0))
        du = (has_fire * burn_frac * u).clamp(min=0.0)
        du = torch.minimum(du, u)
        u_next = (u - du).clamp_min(0.0)

        # Fire intensity coupled directly to consumed fuel (conservation-consistent).
        f_next = ((1.0 - cfg.fire_decay) * f + du).clamp(0.0, 1.0)

        if use_spotting:
            f_next, u_next = self._apply_spotting(
                f_current=f,
                f_next=f_next,
                u_next=u_next,
                wx=wx,
                wy=wy,
                h=h,
                step_seed=0 if step_seed is None else step_seed,
            )

        return WildfireState(static=state.static, fire=f_next, fuel=u_next)

    def _apply_spotting(
        self,
        f_current: torch.Tensor,
        f_next: torch.Tensor,
        u_next: torch.Tensor,
        wx: torch.Tensor,
        wy: torch.Tensor,
        h: torch.Tensor,
        step_seed: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministic long-range downwind ember spotting (5 to 10 cells)."""
        cfg = self.config
        B, _, H, W = f_current.shape
        dev = f_current.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(step_seed) + 7919)

        # Deterministic selection of emitting cells among intense fire cells.
        emit_rand = torch.rand((B, 1, H, W), generator=gen, device=dev)
        wind_mag = torch.sqrt(wx * wx + wy * wy).clamp_min(1e-5)
        emit_mask = (
            (f_current >= cfg.spotting_fire_threshold)
            & (wind_mag >= 0.15)
            & (emit_rand < cfg.spotting_rate * wind_mag.clamp_max(1.0))
        )

        coords = torch.nonzero(emit_mask, as_tuple=False)  # (K, 4): [b, 0, y, x]
        if coords.numel() == 0:
            return f_next, u_next

        k = coords.shape[0]
        dists = cfg.spotting_min_dist + (
            cfg.spotting_max_dist - cfg.spotting_min_dist
        ) * torch.rand((k,), generator=gen, device=dev)
        jitter_y = torch.randint(-1, 2, (k,), generator=gen, device=dev)
        jitter_x = torch.randint(-1, 2, (k,), generator=gen, device=dev)

        b_idx = coords[:, 0]
        src_y = coords[:, 2]
        src_x = coords[:, 3]
        ux = wx[b_idx, 0, src_y, src_x] / wind_mag[b_idx, 0, src_y, src_x]
        uy = wy[b_idx, 0, src_y, src_x] / wind_mag[b_idx, 0, src_y, src_x]

        dst_y = (src_y.float() + dists * uy).round().long() + jitter_y
        dst_x = (src_x.float() + dists * ux).round().long() + jitter_x

        valid = (dst_y >= 1) & (dst_y < H - 1) & (dst_x >= 1) & (dst_x < W - 1)
        if not valid.any():
            return f_next, u_next

        b_v = b_idx[valid]
        y_v = dst_y[valid]
        x_v = dst_x[valid]

        # Ignite a small 3x3 ember kernel where fuel is available and not overly wet.
        f_out = f_next.clone()
        u_out = u_next.clone()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                strength = 0.55 if (dy == 0 and dx == 0) else 0.25
                yy = y_v + dy
                xx = x_v + dx
                avail = u_out[b_v, 0, yy, xx]
                dryness = (1.0 - h[b_v, 0, yy, xx]).clamp(0.0, 1.0)
                spark = torch.where(
                    avail > 0.12, strength * dryness * avail, torch.zeros_like(avail)
                )
                du_spark = torch.minimum(spark, avail)
                u_out[b_v, 0, yy, xx] = (avail - du_spark).clamp_min(0.0)
                f_out[b_v, 0, yy, xx] = (f_out[b_v, 0, yy, xx] + du_spark).clamp_max(
                    1.0
                )

        return f_out, u_out

    def rollout(
        self,
        initial_state: WildfireState,
        steps: int,
        enable_spotting: Optional[bool] = None,
        seed: int = 0,
        firebreak_at: Optional[Tuple[int, FirebreakSpec]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Run a multi-step rollout, returning fire_seq (B, T+1, 1, H, W) and fuel_seq (B, T+1, 1, H, W)."""
        state = initial_state.clone()
        fires = [state.fire]
        fuels = [state.fuel]
        fb_mask: Optional[torch.Tensor] = None

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                state, fb_mask = self.apply_firebreak(state, firebreak_at[1])
                # Record post-firebreak state at step t so downstream models see the same intervention.
                fires[-1] = state.fire
                fuels[-1] = state.fuel
            state = self.step(
                state,
                enable_spotting=enable_spotting,
                step_seed=seed * 1009 + t,
            )
            fires.append(state.fire)
            fuels.append(state.fuel)

        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1), fb_mask
