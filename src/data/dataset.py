"""Modular wildfire episode dataset interface.

Designed so synthetic episodes and future real satellite adapters (e.g., Next Day
Wildfire Spread / NDWS) expose the exact same tensor contract to train.py and eval.py:
    static : (4, H, W)       [z, wx, wy, h]
    fire   : (T+1, 1, H, W)  active fire sequence in [0, 1]
    fuel   : (T+1, 1, H, W)  remaining fuel sequence in [0, 1]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from src.sim.wildfire import SimulatorConfig, WildfireSimulator


@dataclass
class WildfireEpisode:
    """Single spatiotemporal wildfire trajectory."""

    static: torch.Tensor  # (C_s, H, W)
    fire: torch.Tensor  # (T+1, 1, H, W)
    fuel: torch.Tensor  # (T+1, 1, H, W)
    seed: int
    dynamic_forcing: Optional[torch.Tensor] = (
        None  # optional (T, C_d, H, W) daily/hourly forcing
    )
    valid_mask: Optional[torch.Tensor] = (
        None  # optional (T+1, 1, H, W) bool valid-observation mask
    )


class WildfireEpisodeSource(ABC):
    """Abstract episode source allowing plug-in real datasets (e.g., NDWS)."""

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_episode(self, idx: int) -> WildfireEpisode:
        raise NotImplementedError


class SyntheticWildfireDataset(Dataset, WildfireEpisodeSource):
    """Pre-generated or on-demand deterministic synthetic wildfire trajectories."""

    def __init__(
        self,
        num_episodes: int,
        grid_size: int = 64,
        episode_steps: int = 40,
        seed_offset: int = 0,
        sim_config: Optional[SimulatorConfig] = None,
        enable_spotting: bool = False,
        window_steps: Optional[int] = None,
        precompute: bool = True,
        device: torch.device | str = "cpu",
        p_t0: float = 0.0,
    ) -> None:
        self.num_episodes = num_episodes
        self.grid_size = grid_size
        self.episode_steps = episode_steps
        self.seed_offset = seed_offset
        self.sim = WildfireSimulator(config=sim_config, enable_spotting=enable_spotting)
        self.enable_spotting = enable_spotting
        self.window_steps = window_steps
        self.p_t0 = float(p_t0)
        self._episodes: Optional[List[WildfireEpisode]] = None

        if precompute:
            self._episodes = self._generate_all(device=device)

    def _generate_all(
        self, device: torch.device | str = "cpu"
    ) -> List[WildfireEpisode]:
        episodes: List[WildfireEpisode] = []
        dev = torch.device(device)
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
                    init,
                    steps=self.episode_steps,
                    enable_spotting=self.enable_spotting,
                    seed=ep_seed,
                )
                episodes.append(
                    WildfireEpisode(
                        static=init.static[0].cpu(),
                        fire=fire_seq[0].cpu(),
                        fuel=fuel_seq[0].cpu(),
                        seed=ep_seed,
                    )
                )
        return episodes

    def get_episode(self, idx: int) -> WildfireEpisode:
        if self._episodes is not None:
            return self._episodes[idx]
        ep_seed = self.seed_offset + idx
        with torch.no_grad():
            init = self.sim.generate_initial_state(
                height=self.grid_size,
                width=self.grid_size,
                batch_size=1,
                seed=ep_seed,
                device="cpu",
            )
            fire_seq, fuel_seq, _ = self.sim.rollout(
                init,
                steps=self.episode_steps,
                enable_spotting=self.enable_spotting,
                seed=ep_seed,
            )
        return WildfireEpisode(
            static=init.static[0],
            fire=fire_seq[0],
            fuel=fuel_seq[0],
            seed=ep_seed,
        )

    def set_window_steps(self, window_steps: Optional[int]) -> None:
        """Update BPTT window length cleanly during curriculum training."""
        self.window_steps = window_steps

    def __len__(self) -> int:
        return self.num_episodes

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep = self.get_episode(idx)
        if self.window_steps is None or self.window_steps >= self.episode_steps:
            return {
                "static": ep.static,
                "fire": ep.fire,
                "fuel": ep.fuel,
            }
        # Sample a random contiguous window [t0, t0 + window_steps] for multi-step BPTT.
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
