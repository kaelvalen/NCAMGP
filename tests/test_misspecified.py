"""Offline unit tests for the misspecified simulator and WSTS weak fuel depletion loss."""

import torch

from src.experiments.rebuttal_round2 import BurnedHistoryFuelDepletionLoss
from src.sim.misspecified import (
    MisspecifiedConfig,
    MisspecifiedWildfireDataset,
    MisspecifiedWildfireSimulator,
)
from src.sim.wildfire import SimulatorConfig, WildfireSimulator


def test_misspecified_simulator_recovers_fuel_in_scars_but_not_on_bare_rock():
    sim_cfg = SimulatorConfig()
    clean = WildfireSimulator(sim_cfg)
    mis = MisspecifiedWildfireSimulator(sim_cfg, MisspecifiedConfig())
    init = clean.generate_initial_state(height=32, width=32, batch_size=2, seed=123)
    rock_mask = init.fuel == 0.0

    _, u_clean, _ = clean.rollout(init, steps=24, seed=123)
    f_mis, u_mis, _ = mis.rollout(init, steps=24, seed=123)

    assert f_mis.min() >= 0.0 and f_mis.max() <= 1.0
    assert u_mis.min() >= 0.0 and u_mis.max() <= 1.0
    # Clean simulator is strictly non-increasing; misspecified simulator has genuine fuel recovery.
    assert float((u_clean[:, 1:] - u_clean[:, :-1]).max()) <= 1e-6
    assert float((u_mis[:, 1:] - u_mis[:, :-1]).max()) > 1e-3
    # Bare rock (u_0 == 0) remains strictly zero fuel throughout.
    if rock_mask.any():
        assert (
            float(u_mis[:, 1:][rock_mask.unsqueeze(1).expand_as(u_mis[:, 1:])].max())
            == 0.0
        )


def test_misspecified_dataset_contract_and_window_sampling():
    ds = MisspecifiedWildfireDataset(
        num_episodes=2, grid_size=16, episode_steps=10, window_steps=4, p_t0=1.0
    )
    assert len(ds) == 2
    item = ds[0]
    assert item["static"].shape == (4, 16, 16)
    assert item["fire"].shape == (5, 1, 16, 16)
    assert item["fuel"].shape == (5, 1, 16, 16)
    ep = ds.get_episode(0)
    assert torch.allclose(item["fire"], ep.fire[:5])


def test_burned_history_fuel_depletion_loss_targets_only_inactive_valid_scars():
    loss_fn = BurnedHistoryFuelDepletionLoss()
    # B=1, T=2, 1x4x4
    f0 = torch.zeros(1, 1, 4, 4)
    f0[0, 0, 0, 0] = 1.0  # burned on day 0, inactive on day 1 -> penalized on day 1 & 2
    f0[0, 0, 0, 1] = (
        1.0  # burned on day 0, STILL active on day 1 -> NOT penalized on day 1, penalized on day 2
    )

    targets = torch.zeros(1, 2, 1, 4, 4)
    targets[0, 0, 0, 0, 1] = 1.0  # still active on day 1
    valid = torch.ones(1, 2, 1, 4, 4, dtype=torch.bool)
    valid[0, 1, 0, 0, 0] = False  # clouded out on day 2 -> excluded from day 2 loss

    u_days = torch.full((1, 2, 1, 4, 4), 0.5, requires_grad=True)
    u_days_det = u_days.detach().clone()
    u_days_det[0, 0, 0, 0, 0] = 0.8
    u_days_det[0, 1, 0, 0, 1] = 0.4
    u_days_req = u_days_det.requires_grad_(True)

    loss = loss_fn(u_days_req, f0, targets, valid)
    # Day 1: only (0,0) is burned_prior & inactive & valid -> 0.8
    # Day 2: (0,0) invalid; (0,1) burned_prior & inactive & valid -> 0.4
    # Mean across the 2 active days = (0.8 + 0.4) / 2 = 0.6
    assert torch.isclose(loss, torch.tensor(0.6), atol=1e-6)
    loss.backward()
    assert u_days_req.grad is not None
    # Unburned pixels must receive zero gradient.
    assert float(u_days_req.grad[:, :, :, 2:, :].abs().max()) == 0.0
    # Active-on-day-1 pixel (0,1) must receive zero gradient on day 1.
    assert float(u_days_req.grad[0, 0, 0, 0, 1]) == 0.0
    assert float(u_days_req.grad[0, 0, 0, 0, 0]) > 0.0
    assert float(u_days_req.grad[0, 1, 0, 0, 1]) > 0.0
