"""Model-misspecification synthetic wildfire simulator.

Leaves `src/sim/wildfire.py` untouched and extends `WildfireSimulator` with two
physically motivated, strictly Markovian violations of FC-NCA's hard constraints
(Eqs. 1-3):
  1. Post-burn fuel availability recovery (duff exposure / canopy litter drop):
     partially burned cells (u > rock_eps, u < u_rec) slowly recover available
     fuel toward a moisture-modulated duff ceiling when surface flaming subsides,
     violating strict monotonic fuel depletion (u_{t+1} <= u_t).
  2. Sub-surface smoldering flare-up:
     dry, windy, previously burned cells with recovered duff fuel can flare up
     without requiring an active surface neighbor above `tau`, violating the
     local surface-ignition gate m_t = I(max_{N_3} f_t > tau).

Because both perturbations depend strictly on the Markov state (static, f_t, u_t),
unconstrained neural baselines can in principle learn the exact transition operator,
isolating the structural accuracy cost of hard constraints under misspecification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from src.sim.wildfire import SimulatorConfig, WildfireSimulator, WildfireState


@dataclass
class MisspecifiedConfig:
    """Parameters governing the misspecification terms added to `WildfireSimulator`."""

    # Fuel recovery ceiling u_rec = recovery_cap * (1 - 0.3 * h), strictly below min unburned fuel (~0.25)
    recovery_cap: float = 0.24
    # Fractional fuel replenishment rate per step inside low-flame burned scars
    recovery_rate: float = 0.20
    # Maximum surface fire intensity at which post-burn recovery occurs
    recovery_fire_thresh: float = 0.22
    # Bare rock exclusion threshold (exact bare rock has u == 0; burned cells stay > 1e-6)
    rock_eps: float = 1.0e-6

    # Sub-surface smoldering flare-up strength in dry, windy scars
    smolder_rate: float = 4.50
    # Smoldering activates strictly inside the burned-scar fuel band (smolder_u_min < u < smolder_u_max)
    smolder_u_min: float = 0.08
    smolder_u_max: float = 0.24
    # Maximum surface flaming intensity for sub-surface smoldering flare-up
    smolder_fire_max: float = 0.18
    # Minimum wind speed for oxygen-driven smoldering flare-up
    smolder_wind_min: float = 0.15


class MisspecifiedWildfireSimulator(WildfireSimulator):
    """WildfireSimulator augmented with Markovian fuel recovery and smoldering flare-up."""

    def __init__(
        self,
        config: Optional[SimulatorConfig] = None,
        misspec_config: Optional[MisspecifiedConfig] = None,
        enable_spotting: bool = False,
    ) -> None:
        super().__init__(config=config, enable_spotting=enable_spotting)
        self.misspec = misspec_config or MisspecifiedConfig()

    def step(
        self,
        state: WildfireState,
        enable_spotting: Optional[bool] = None,
        step_seed: Optional[int] = None,
    ) -> WildfireState:
        """Advance state by one step with base Rothermel spread plus misspecification terms."""
        base_next = super().step(
            state, enable_spotting=enable_spotting, step_seed=step_seed
        )
        mc = self.misspec

        wx = state.static[:, 1:2]
        wy = state.static[:, 2:3]
        h = state.static[:, 3:4]
        f_curr = state.fire
        u_curr = state.fuel
        f_base = base_next.fire
        u_base = base_next.fuel

        # 1. Fuel availability recovery (violates monotonic u_{t+1} <= u_t).
        # Applies strictly to burned non-rock cells whose fuel dropped below the duff ceiling.
        u_rec = mc.recovery_cap * (1.0 - 0.3 * h)
        in_scar = (
            (u_curr > mc.rock_eps)
            & (u_base < u_rec)
            & (f_curr < mc.recovery_fire_thresh)
        )
        du_rec = mc.recovery_rate * in_scar.to(u_base.dtype) * F.relu(u_rec - u_base)
        u_next = (u_base + du_rec).clamp(0.0, 1.0)

        # 2. Sub-surface smoldering flare-up (violates surface-neighbor ignition gate m_t).
        # Dry, windy scars with recovered duff fuel can re-ignite even when surface neighbors are cool.
        wind_mag = torch.sqrt(wx * wx + wy * wy)
        dryness = (1.0 - h).clamp(0.0, 1.0)
        wind_drive = F.relu(wind_mag - mc.smolder_wind_min)
        smolder_zone = (
            (u_next > mc.smolder_u_min)
            & (u_next < mc.smolder_u_max)
            & (f_curr < mc.smolder_fire_max)
        ).to(f_base.dtype)
        df_smolder = mc.smolder_rate * smolder_zone * wind_drive * dryness * u_next
        f_next = (f_base + df_smolder).clamp(0.0, 1.0)

        return WildfireState(static=state.static, fire=f_next, fuel=u_next)


class MisspecifiedWildfireDataset:
    """Drop-in synthetic dataset backed by `MisspecifiedWildfireSimulator`.

    Exposes the exact same PyTorch Dataset contract (`__len__`, `__getitem__`,
    `get_episode`, `set_window_steps`) as `SyntheticWildfireDataset` without
    modifying `src/data/dataset.py`.
    """

    def __init__(
        self,
        num_episodes: int,
        grid_size: int = 64,
        episode_steps: int = 40,
        seed_offset: int = 0,
        sim_config: Optional[SimulatorConfig] = None,
        misspec_config: Optional[MisspecifiedConfig] = None,
        window_steps: Optional[int] = None,
        device: torch.device | str = "cpu",
        p_t0: float = 0.0,
    ) -> None:
        from src.data.dataset import WildfireEpisode

        self.num_episodes = int(num_episodes)
        self.grid_size = int(grid_size)
        self.episode_steps = int(episode_steps)
        self.seed_offset = int(seed_offset)
        self.sim = MisspecifiedWildfireSimulator(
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
            return {"static": ep.static, "fire": ep.fire, "fuel": ep.fuel}
        max_start = self.episode_steps - self.window_steps
        if self.p_t0 > 0.0 and float(torch.rand(1).item()) < self.p_t0:
            t0 = 0
        else:
            t0 = int(torch.randint(0, max_start + 1, (1,)).item())
        t1 = t0 + self.window_steps + 1
        return {
            "static": ep.static,
            "fire": ep.fire[t0:t1],
            "fuel": ep.fuel[t0:t1],
        }
