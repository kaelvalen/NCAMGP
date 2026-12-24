"""Second, in-house simulator with a different burn law from src/sim/wildfire.py.

A cell stores heat that leaks away, ignites when the heat passes a moisture-dependent
temperature, and then loses mass at a constant rate until its fuel is gone. While burning it
emits heat that depends nonlinearly on its fuel load. There is no du = m * b * u term, and the
leaky heat puts the law outside the monotone FC-NCA family. Terrain, wind, moisture, fuel and
ignitions come from the base generator, so only the physics differs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F

from src.data.dataset import SyntheticWildfireDataset
from src.sim.wildfire import WildfireSimulator, WildfireState


@dataclass
class HeatConfig:
    leak: float = 0.35
    transfer: float = 1.0
    wind_coeff: float = 0.90
    slope_coeff: float = 10.0
    ignition_base: float = 0.10
    ignition_moisture: float = 0.20
    mass_rate: float = 0.20
    emission_power: float = 1.5


@dataclass
class HeatState(WildfireState):
    heat: torch.Tensor
    load: torch.Tensor  # fuel the cell had when it was last untouched by fire


class HeatSimulator(WildfireSimulator):
    def __init__(self, heat_config: HeatConfig | None = None) -> None:
        super().__init__()
        self.heat_config = heat_config or HeatConfig()

    def start(self, state: WildfireState) -> HeatState:
        return HeatState(
            state.static,
            state.fire,
            state.fuel,
            torch.zeros_like(state.fire),
            state.fuel,
        )

    def treat(self, state: HeatState, mask: torch.Tensor, ratio: float) -> HeatState:
        """Scale fuel on `mask`; full removal also puts out fire there."""
        scale = torch.where(mask, ratio, 1.0)
        fire = state.fire * (scale > 0)
        return HeatState(
            state.static, fire, state.fuel * scale, state.heat, state.load * scale
        )

    def step(self, state: WildfireState, **_: object) -> HeatState:
        if not isinstance(state, HeatState):
            state = self.start(state)
        cfg = self.heat_config
        z, wx, wy, moisture = state.static.split(1, dim=1)
        h, w = z.shape[-2:]
        fire_pad = F.pad(state.fire, (1, 1, 1, 1))
        z_pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
        incoming = torch.zeros_like(state.fire)
        for dy, dx in self.NEIGHBORS:
            dist = math.hypot(dy, dx)
            rows, cols = slice(1 - dy, 1 - dy + h), slice(1 - dx, 1 - dx + w)
            wind = torch.exp(cfg.wind_coeff * (wx * dx + wy * dy) / dist)
            slope = torch.exp(cfg.slope_coeff * (z - z_pad[:, :, rows, cols]) / dist)
            incoming = incoming + wind * slope * fire_pad[:, :, rows, cols] / dist
        heat = (1.0 - cfg.leak) * state.heat + cfg.transfer / self._dist_norm * incoming
        burning = (state.fire > 0) | (
            heat >= cfg.ignition_base + cfg.ignition_moisture * moisture
        )
        burned = burning * state.fuel.clamp_max(cfg.mass_rate)
        fire = (burned > 0) * state.load**cfg.emission_power
        return HeatState(state.static, fire, state.fuel - burned, heat, state.load)

    def rollout(
        self, initial_state: WildfireState, steps: int, **_: object
    ) -> Tuple[torch.Tensor, torch.Tensor, None]:
        state = self.start(initial_state)
        fires, fuels = [state.fire], [state.fuel]
        for _t in range(steps):
            state = self.step(state)
            fires.append(state.fire)
            fuels.append(state.fuel)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1), None


class HeatDataset(SyntheticWildfireDataset):
    """SyntheticWildfireDataset with trajectories from HeatSimulator."""

    def __init__(self, *args, device: torch.device | str = "cpu", **kwargs) -> None:
        super().__init__(*args, precompute=False, device=device, **kwargs)
        self.sim = HeatSimulator()
        self._episodes = self._generate_all(device=device)
