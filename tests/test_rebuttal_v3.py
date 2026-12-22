"""Focused offline unit tests for Round 4 reachability masking, agnostic hybrid NCA, and Regime B."""

from __future__ import annotations

import torch

from src.models import (
    AgnosticScarGatedHybridNCA,
    FuelConservingNCA,
    PostHocReachabilityWrapper,
    WildfireUNet,
    geodesic_reachability_mask,
)
from src.sim.misspecified_b import (
    MisspecifiedBConfig,
    MisspecifiedBDataset,
    MisspecifiedBSimulator,
)


def test_geodesic_reachability_mask_respects_k_steps_and_zero_fuel_firebreak():
    f0 = torch.zeros(1, 1, 16, 16)
    f0[:, :, 8, 3] = 1.0
    u0 = torch.ones(1, 1, 16, 16)
    # Full vertical width-1 zero-fuel firebreak at x = 6
    u0[:, :, :, 6] = 0.0

    # After 2 steps, x = 5 is reachable; after 10 steps, fire MUST NOT cross x = 6
    r2 = geodesic_reachability_mask(f0, u0, steps=2, tau=1e-2)
    assert bool(r2[0, 0, 8, 5]) is True
    assert bool(r2[0, 0, 8, 6]) is False

    r10 = geodesic_reachability_mask(f0, u0, steps=10, tau=1e-2)
    assert bool(r10[0, 0, :, 6:].any()) is False, (
        "Geodesic dilation crossed zero-fuel firebreak"
    )
    assert bool(r10[0, 0, 8, 5]) is True

    # If a gap exists in the firebreak at y = 0, fire can route around it in enough steps
    u0_gap = u0.clone()
    u0_gap[:, :, 0, 6] = 0.5
    r20 = geodesic_reachability_mask(f0, u0_gap, steps=20, tau=1e-2)
    assert bool(r20[0, 0, 0, 7]) is True


def test_posthoc_reachability_wrapper_blocks_firebreak_on_unconstrained_and_unet():
    torch.manual_seed(0)
    unc = FuelConservingNCA(use_physics_constraint=False).eval()
    wrapped_unc = PostHocReachabilityWrapper(unc, tau=1e-2, monotonic_fuel=True).eval()

    st = torch.rand(1, 4, 24, 24)
    f0 = torch.zeros(1, 1, 24, 24)
    f0[:, :, 10:14, 4:7] = 0.8
    u0 = 0.7 * torch.ones(1, 1, 24, 24)
    fb = torch.zeros(1, 1, 24, 24, dtype=torch.bool)
    fb[:, :, :, 12:14] = True
    u0 = torch.where(fb, torch.zeros_like(u0), u0)

    fp, up = wrapped_unc.rollout(st, f0, u0, steps=16, firebreak_at=(0, fb))
    assert float(up.min().item()) >= 0.0
    assert float(up[:, :, 0, :, 12:14].max().item()) == 0.0
    assert float(fp[:, :, 0, :, 14:].max().item()) == 0.0

    # Satellite U-Net wrapper blocks crossing zero-fuel strip
    unet = WildfireUNet(
        in_channels=18, base_channels=24, out_channels=1, norm_type="none"
    ).eval()
    wrapped_u = PostHocReachabilityWrapper(unet, tau=1e-2, steps_per_day=6).eval()
    forcing = torch.rand(1, 5, 16, 24, 24)
    f_sat = wrapped_u.rollout_fire_probs(forcing, f0, u0, steps=5, firebreak_at=(0, fb))
    assert f_sat.shape == (1, 5, 1, 24, 24)
    assert float(f_sat[:, :, 0, :, 14:].max().item()) == 0.0


def test_agnostic_hybrid_nca_invariants_and_theta_u_gradient_flow():
    torch.manual_seed(2)
    m = AgnosticScarGatedHybridNCA(
        static_channels=4, hidden_channels=6, hidden_dims=(128, 64), fire_eps=1e-4
    )
    assert m.count_parameters() == 15_179
    assert abs(m.learned_u_thresh - 0.5) < 1e-6

    st = torch.rand(1, 4, 20, 20)
    # 1. Zero fire on unburned map (even with low fuel 0.15!) -> 0.00% spontaneous ignition because b0 = 0
    f0_zero = torch.zeros(1, 1, 20, 20)
    u0_low = torch.full((1, 1, 20, 20), 0.15)
    with torch.no_grad():
        fp0, up0 = m.rollout(st, f0_zero, u0_low, steps=10)
    assert float(fp0.max().item()) == 0.0, (
        "Agnostic hybrid must NOT ignite unburned low-fuel terrain"
    )
    assert float((up0 - u0_low.unsqueeze(1)).abs().max().item()) == 0.0

    # 2. Active fire burns fuel -> accumulates b_t -> activates learned theta_u gradient flow
    f0 = torch.zeros(1, 1, 20, 20)
    f0[:, :, 8:12, 8:12] = 0.8
    u0 = torch.full((1, 1, 20, 20), 0.35)
    fp, up = m.rollout(st, f0, u0, steps=6)
    assert float(up.min().item()) >= 0.0
    loss = fp.mean() + up.mean()
    loss.backward()
    assert m.theta_u.grad is not None and float(m.theta_u.grad.abs().item()) > 0.0, (
        "theta_u received no gradient"
    )

    # 3. Zero-fuel firebreak stays at exact 0 fuel and blocks spread
    fb = torch.zeros(1, 1, 20, 20, dtype=torch.bool)
    fb[:, :, :, 13:15] = True
    u0_fb = torch.where(fb, torch.zeros_like(u0), u0)
    with torch.no_grad():
        fp_fb, up_fb = m.rollout(st, f0, u0_fb, steps=12, firebreak_at=(0, fb))
    assert float(up_fb[:, :, 0, :, 13:15].max().item()) == 0.0
    assert float(fp_fb[:, :, 0, :, 15:].max().item()) == 0.0


def test_misspecified_b_simulator_recovers_fuel_in_moist_scars_with_zero_unburned_ignition():
    sim = MisspecifiedBSimulator(misspec_config=MisspecifiedBConfig())
    init = sim.generate_initial_state(
        height=32, width=32, batch_size=1, seed=7, device="cpu"
    )
    # Zero fire map -> zero spontaneous ignition & zero fuel increase
    init_zero = type(init)(
        static=init.static, fire=torch.zeros_like(init.fire), fuel=init.fuel.clone()
    )
    f0_seq, u0_seq, _ = sim.rollout(init_zero, steps=10, seed=7)
    assert float(f0_seq.max().item()) == 0.0
    assert float((u0_seq[:, 1:] - u0_seq[:, :-1]).max().item()) <= 1e-7

    # Active fire episode -> positive fuel recovery inside scars, bare rock stays 0
    ds = MisspecifiedBDataset(
        num_episodes=4, grid_size=32, episode_steps=24, seed_offset=0, window_steps=8
    )
    item = ds[0]
    assert item["b0"].shape == (1, 32, 32)
    ep = ds.get_episode(0)
    du = ep.fuel[1:] - ep.fuel[:-1]
    assert float((du > 1e-3).float().mean().item()) > 0.005, (
        "Regime B should exhibit scar fuel recovery"
    )
    rock = ep.fuel[0] == 0.0
    if bool(rock.any()):
        assert float(ep.fuel[:, rock].max().item()) == 0.0
