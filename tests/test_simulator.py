"""Unit tests for the deterministic 2D wildfire simulator and dataset."""

import torch

from src.data.dataset import SyntheticWildfireDataset
from src.sim.wildfire import (
    FirebreakSpec,
    SimulatorConfig,
    WildfireSimulator,
    WildfireState,
)


def test_determinism_and_arbitrary_shapes():
    sim = WildfireSimulator(SimulatorConfig())
    for h, w in [(64, 64), (128, 128), (256, 256), (48, 80)]:
        s1 = sim.generate_initial_state(height=h, width=w, batch_size=2, seed=123)
        s2 = sim.generate_initial_state(height=h, width=w, batch_size=2, seed=123)
        assert s1.static.shape == (2, 4, h, w)
        assert s1.fire.shape == (2, 1, h, w)
        assert s1.fuel.shape == (2, 1, h, w)
        assert torch.equal(s1.static, s2.static)
        assert torch.equal(s1.fire, s2.fire)
        assert torch.equal(s1.fuel, s2.fuel)

        f1, u1, _ = sim.rollout(s1, steps=5, seed=123)
        f2, u2, _ = sim.rollout(s2, steps=5, seed=123)
        assert f1.shape == (2, 6, 1, h, w)
        assert u1.shape == (2, 6, 1, h, w)
        assert torch.equal(f1, f2)
        assert torch.equal(u1, u2)


def test_simulator_physics_invariants():
    sim = WildfireSimulator(SimulatorConfig())
    init = sim.generate_initial_state(height=64, width=64, batch_size=4, seed=7)
    fire_seq, fuel_seq, _ = sim.rollout(init, steps=25, seed=7)

    # Bounds
    assert fire_seq.min().item() >= 0.0
    assert fire_seq.max().item() <= 1.0
    assert fuel_seq.min().item() >= 0.0
    assert fuel_seq.max().item() <= 1.0

    # Strict fuel monotonicity: u_{t+1} <= u_t
    du = fuel_seq[:, 1:] - fuel_seq[:, :-1]
    assert du.max().item() <= 1e-7

    # Fire actually spreads and consumes meaningful fuel
    burned_fraction = (fuel_seq[:, 0] - fuel_seq[:, -1]).mean().item()
    assert burned_fraction > 0.03, (
        f"Fire barely spread: burned_fraction={burned_fraction}"
    )


def test_wind_and_slope_directional_bias():
    sim = WildfireSimulator(SimulatorConfig())
    H, W = 64, 64
    cy, cx = 32, 32

    # Flat terrain, strong eastward wind (wx=+0.9, wy=0)
    z = torch.full((1, 1, H, W), 0.5)
    wx = torch.full((1, 1, H, W), 0.9)
    wy = torch.zeros((1, 1, H, W))
    h = torch.full((1, 1, H, W), 0.2)
    u = torch.full((1, 1, H, W), 0.9)
    f = torch.zeros((1, 1, H, W))
    f[:, :, cy - 1 : cy + 2, cx - 1 : cx + 2] = 0.8

    state_wind = WildfireState(static=torch.cat([z, wx, wy, h], dim=1), fire=f, fuel=u)
    _, u_wind, _ = sim.rollout(state_wind, steps=18, seed=0)
    burned_wind = u_wind[0, 0, 0] - u_wind[0, -1, 0]
    east_burned = burned_wind[:, cx + 2 :].sum().item()
    west_burned = burned_wind[:, : cx - 1].sum().item()
    assert east_burned > west_burned * 1.4, (
        f"Expected downwind bias: east={east_burned}, west={west_burned}"
    )

    # Zero wind, uphill ramp toward east (z increases with x)
    ramp = torch.linspace(0.0, 1.0, W).view(1, 1, 1, W).expand(1, 1, H, W)
    wx0 = torch.zeros((1, 1, H, W))
    state_slope = WildfireState(
        static=torch.cat([ramp, wx0, wy, h], dim=1), fire=f, fuel=u
    )
    _, u_slope, _ = sim.rollout(state_slope, steps=18, seed=0)
    burned_slope = u_slope[0, 0, 0] - u_slope[0, -1, 0]
    uphill_burned = burned_slope[:, cx + 2 :].sum().item()
    downhill_burned = burned_slope[:, : cx - 1].sum().item()
    assert uphill_burned > downhill_burned * 1.15, (
        f"Expected upslope bias: uphill={uphill_burned}, downhill={downhill_burned}"
    )


def test_firebreak_blocks_spread():
    sim = WildfireSimulator(SimulatorConfig())
    H, W = 64, 64
    z = torch.full((1, 1, H, W), 0.5)
    wx = torch.full((1, 1, H, W), 0.8)
    wy = torch.zeros((1, 1, H, W))
    h = torch.full((1, 1, H, W), 0.2)
    u = torch.full((1, 1, H, W), 0.9)
    f = torch.zeros((1, 1, H, W))
    f[:, :, 30:34, 18:22] = 0.85

    init = WildfireState(static=torch.cat([z, wx, wy, h], dim=1), fire=f, fuel=u)
    spec = FirebreakSpec(y0=0, x0=34, y1=63, x1=34, width=3.0)
    fire_seq, fuel_seq, fb_mask = sim.rollout(
        init, steps=30, firebreak_at=(4, spec), seed=0
    )
    assert fb_mask is not None
    # Everything strictly east of the firebreak (x >= 37) must stay unburned.
    east_fire_max = fire_seq[0, :, 0, :, 37:].max().item()
    east_fuel_loss = (
        (fuel_seq[0, 0, 0, :, 37:] - fuel_seq[0, -1, 0, :, 37:]).max().item()
    )
    assert east_fire_max == 0.0
    assert east_fuel_loss == 0.0

    # Diagonal width=1 firebreak must also be 8-connected solid (no diagonal pinhole leak).
    wx_d = torch.full((1, 1, H, W), 0.7)
    wy_d = torch.full((1, 1, H, W), 0.7)
    f_d = torch.zeros((1, 1, H, W))
    f_d[:, :, 16:20, 16:20] = 0.85
    init_d = WildfireState(
        static=torch.cat([z, wx_d, wy_d, h], dim=1), fire=f_d, fuel=u
    )
    spec_d = FirebreakSpec(y0=63, x0=0, y1=0, x1=63, width=1.0)
    f_seq_d, _, _ = sim.rollout(init_d, steps=28, firebreak_at=(2, spec_d), seed=0)
    yy = torch.arange(H).view(H, 1)
    xx = torch.arange(W).view(1, W)
    protected = (yy + xx) > 65
    assert f_seq_d[0, :, 0][:, protected].max().item() == 0.0


def test_spotting_creates_downwind_jumps_deterministically():
    sim = WildfireSimulator(SimulatorConfig(spotting_rate=0.10))
    H, W = 64, 64
    z = torch.full((1, 1, H, W), 0.5)
    wx = torch.full((1, 1, H, W), 0.9)
    wy = torch.zeros((1, 1, H, W))
    h = torch.full((1, 1, H, W), 0.15)
    u = torch.full((1, 1, H, W), 0.9)
    f = torch.zeros((1, 1, H, W))
    f[:, :, 30:34, 14:18] = 0.85

    init = WildfireState(static=torch.cat([z, wx, wy, h], dim=1), fire=f, fuel=u)
    # Place a wide firebreak at x=24 so local fire cannot cross, but 5-10 cell spotting can!
    spec = FirebreakSpec(y0=0, x0=24, y1=63, x1=24, width=3.0)
    f_no_spot, _, _ = sim.rollout(
        init, steps=20, enable_spotting=False, firebreak_at=(0, spec), seed=42
    )
    f_spot_a, u_spot_a, _ = sim.rollout(
        init, steps=20, enable_spotting=True, firebreak_at=(0, spec), seed=42
    )
    f_spot_b, u_spot_b, _ = sim.rollout(
        init, steps=20, enable_spotting=True, firebreak_at=(0, spec), seed=42
    )

    assert torch.equal(f_spot_a, f_spot_b)
    assert torch.equal(u_spot_a, u_spot_b)
    assert f_no_spot[0, :, 0, :, 27:].max().item() == 0.0
    assert f_spot_a[0, :, 0, :, 27:].max().item() > 0.1


def test_dataset_contract():
    ds = SyntheticWildfireDataset(
        num_episodes=4,
        grid_size=64,
        episode_steps=12,
        seed_offset=10,
        window_steps=6,
        precompute=True,
    )
    assert len(ds) == 4
    item = ds[0]
    assert item["static"].shape == (4, 64, 64)
    assert item["fire"].shape == (7, 1, 64, 64)
    assert item["fuel"].shape == (7, 1, 64, 64)
