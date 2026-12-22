"""Second distinct model-misspecification synthetic wildfire simulator (Regime B).

Leaves `src/sim/wildfire.py` and `src/sim/misspecified.py` untouched and introduces
a physically distinct set of violations of FC-NCA's strict monotonicity and local
ignition laws:
  1. Moisture-driven high-cap canopy needle-drop replenishment:
     Unlike Regime A (dry-driven low cap <= 0.24), Regime B replenishes fuel on
     previously burned non-rock cells toward a *moist*-modulated high cap
     `u_cap_b = 0.42 * (0.4 + 0.6 * h)` (~0.19 to 0.38, opposite moisture sign
     and ~1.6x higher ceiling than Regime A) when surface flame subsides.
  2. Upslope/wind-driven thermal scorch rebound inside replenished scars:
     Previously burned cells whose needle-litter fuel exceeds `0.16` re-flare
     proportionally to elevation slope and wind speed, independent of surface
     3x3 neighbor fire above `tau`, while keeping unburned spontaneous ignition
     and bare-rock regrowth strictly at 0.00%.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from src.sim.wildfire import SimulatorConfig, WildfireSimulator, WildfireState


@dataclass
class MisspecifiedBConfig:
    """Parameters governing Regime B (moisture-driven needle drop + thermal rebound)."""

    # Moisture-driven high recovery ceiling: u_rec_b = cap_scale * (0.4 + 0.6 * h)
    cap_scale: float = 0.42
    # Base replenishment rate modulated by (0.3 + 0.7 * h)
    recovery_rate: float = 0.22
    # Maximum surface fire intensity for canopy needle-drop accumulation
    recovery_fire_thresh: float = 0.28
    # Bare rock exclusion threshold
    rock_eps: float = 1.0e-6
    # Burn-history activation threshold (cell must have burned with f > burn_fire_thresh)
    burn_fire_thresh: float = 0.05

    # Thermal scorch rebound strength inside replenished scars
    rebound_rate: float = 2.40
    rebound_u_min: float = 0.16
    rebound_u_max: float = 0.40
    rebound_fire_max: float = 0.22


class MisspecifiedBSimulator(WildfireSimulator):
    """Regime B misspecified simulator with moist needle-drop recovery and thermal rebound."""

    def __init__(
        self,
        config: Optional[SimulatorConfig] = None,
        misspec_config: Optional[MisspecifiedBConfig] = None,
        enable_spotting: bool = False,
    ) -> None:
        super().__init__(config=config, enable_spotting=enable_spotting)
        self.misspec = misspec_config or MisspecifiedBConfig()

    def _slope_mag(self, z: torch.Tensor) -> torch.Tensor:
        z_pad = F.pad(z, (1, 1, 1, 1), mode="replicate")
        dz_dx = 0.5 * (z_pad[:, :, 1:-1, 2:] - z_pad[:, :, 1:-1, :-2])
        dz_dy = 0.5 * (z_pad[:, :, 2:, 1:-1] - z_pad[:, :, :-2, 1:-1])
        return torch.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1e-8)

    def step_with_burn_history(
        self,
        state: WildfireState,
        burned_ever: torch.Tensor,
        enable_spotting: Optional[bool] = None,
        step_seed: Optional[int] = None,
    ) -> tuple[WildfireState, torch.Tensor]:
        base_next = super().step(
            state, enable_spotting=enable_spotting, step_seed=step_seed
        )
        mc = self.misspec

        z = state.static[:, 0:1]
        wx = state.static[:, 1:2]
        wy = state.static[:, 2:3]
        h = state.static[:, 3:4]
        f_curr = state.fire
        u_curr = state.fuel
        f_base = base_next.fire
        u_base = base_next.fuel

        non_rock = u_curr > mc.rock_eps
        burned_next = burned_ever | ((f_curr > mc.burn_fire_thresh) & non_rock)

        # 1. Moisture-driven high-cap canopy needle-drop replenishment strictly in burned scars.
        u_rec_b = mc.cap_scale * (0.40 + 0.60 * h)
        in_scar = (
            burned_next
            & non_rock
            & (u_base < u_rec_b)
            & (f_curr < mc.recovery_fire_thresh)
        )
        moist_factor = 0.30 + 0.70 * h
        du_rec = (
            mc.recovery_rate
            * moist_factor
            * in_scar.to(u_base.dtype)
            * F.relu(u_rec_b - u_base)
        )
        u_next = (u_base + du_rec).clamp(0.0, 1.0)

        # 2. Upslope + wind thermal scorch rebound inside replenished burned scars.
        slope_mag = self._slope_mag(z)
        wind_mag = torch.sqrt(wx * wx + wy * wy)
        rebound_zone = (
            burned_next
            & non_rock
            & (u_next > mc.rebound_u_min)
            & (u_next < mc.rebound_u_max)
            & (f_curr < mc.rebound_fire_max)
        ).to(f_base.dtype)
        df_rebound = (
            mc.rebound_rate
            * rebound_zone
            * (0.35 + 4.0 * slope_mag)
            * (0.25 + wind_mag)
            * u_next
        )
        f_next = (f_base + df_rebound).clamp(0.0, 1.0)

        burned_next = burned_next | ((f_next > mc.burn_fire_thresh) & non_rock)
        return WildfireState(static=state.static, fire=f_next, fuel=u_next), burned_next

    def rollout(
        self,
        init_state: WildfireState,
        steps: int,
        seed: int = 0,
        firebreak_at=None,
        enable_spotting: Optional[bool] = None,
    ):
        state = WildfireState(
            static=init_state.static.clone(),
            fire=init_state.fire.clone(),
            fuel=init_state.fuel.clone(),
        )
        burned_ever = (state.fire > self.misspec.burn_fire_thresh) & (
            state.fuel > self.misspec.rock_eps
        )
        fires = [state.fire]
        fuels = [state.fuel]
        fb_mask = None

        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                spec = firebreak_at[1]
                _, _, H, W = state.fuel.shape
                fb_mask = self.build_firebreak_mask(
                    H, W, spec, device=state.fuel.device
                )
                state = WildfireState(
                    static=state.static,
                    fire=torch.where(fb_mask, torch.zeros_like(state.fire), state.fire),
                    fuel=torch.where(fb_mask, torch.zeros_like(state.fuel), state.fuel),
                )
                burned_ever = torch.where(
                    fb_mask, torch.zeros_like(burned_ever), burned_ever
                )
            state, burned_ever = self.step_with_burn_history(
                state,
                burned_ever,
                enable_spotting=enable_spotting,
                step_seed=seed * 1000 + t,
            )
            fires.append(state.fire)
            fuels.append(state.fuel)

        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1), fb_mask


class MisspecifiedBDataset:
    """Drop-in synthetic dataset backed by `MisspecifiedBSimulator` (Regime B)."""

    def __init__(
        self,
        num_episodes: int,
        grid_size: int = 64,
        episode_steps: int = 40,
        seed_offset: int = 0,
        sim_config: Optional[SimulatorConfig] = None,
        misspec_config: Optional[MisspecifiedBConfig] = None,
        window_steps: Optional[int] = None,
        device: torch.device | str = "cpu",
        p_t0: float = 0.0,
    ) -> None:
        from src.data.dataset import WildfireEpisode

        self.num_episodes = int(num_episodes)
        self.grid_size = int(grid_size)
        self.episode_steps = int(episode_steps)
        self.seed_offset = int(seed_offset)
        self.sim = MisspecifiedBSimulator(
            config=sim_config, misspec_config=misspec_config
        )
        self.window_steps = window_steps
        self.p_t0 = float(p_t0)

        dev = torch.device(device)
        episodes = []
        with torch.no_grad():
            for i in range(self.num_episodes):
                ep_seed = self.seed_offset + i
                init = self.sim.generate_initial_state(
                    height=self.grid_size,
                    width=self.grid_size,
                    batch_size=1,
                    seed=ep_seed,
                    device=dev,
                )
                fire_seq, fuel_seq, _ = self.sim.rollout(
                    init, steps=self.episode_steps, seed=ep_seed
                )
                episodes.append(
                    WildfireEpisode(
                        static=init.static[0].cpu(),
                        fire=fire_seq[0].cpu(),
                        fuel=fuel_seq[0].cpu(),
                        seed=ep_seed,
                    )
                )
        self._episodes = episodes

    def get_episode(self, idx: int):
        return self._episodes[idx]

    def set_window_steps(self, window_steps: Optional[int]) -> None:
        self.window_steps = window_steps

    def __len__(self) -> int:
        return self.num_episodes

    def __getitem__(self, idx: int):
        ep = self._episodes[idx]
        if self.window_steps is None or self.window_steps >= self.episode_steps:
            b0 = torch.zeros_like(ep.fuel[0])
            return {"static": ep.static, "fire": ep.fire, "fuel": ep.fuel, "b0": b0}
        max_start = self.episode_steps - self.window_steps
        if self.p_t0 > 0.0 and float(torch.rand(1).item()) < self.p_t0:
            t0 = 0
        else:
            t0 = int(torch.randint(0, max_start + 1, (1,)).item())
        t1 = t0 + self.window_steps + 1
        if t0 == 0:
            b0 = torch.zeros_like(ep.fuel[0])
        else:
            # Exact causal cumulative fuel burned prior to t0 (0 at t0=0, strictly aligned with deploy).
            du_prior = (
                F.relu(ep.fuel[:t0] - ep.fuel[1 : t0 + 1]).sum(dim=0).clamp(0.0, 1.0)
            )
            b0 = du_prior
        return {
            "static": ep.static,
            "fire": ep.fire[t0:t1],
            "fuel": ep.fuel[t0:t1],
            "b0": b0,
        }
