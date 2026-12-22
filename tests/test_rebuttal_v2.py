"""Focused offline unit tests for Round 3 rebuttal models and invariants."""

from __future__ import annotations

import torch

from src.models.baselines import WildfireUNet
from src.models.hybrid_nca import ScarGatedHybridNCA


def test_unet_no_norm_is_invariant_to_grid_size_and_trains():
    torch.manual_seed(0)
    m = WildfireUNet(
        in_channels=18, base_channels=24, out_channels=1, norm_type="none"
    ).eval()
    assert m.count_parameters() > 260_000
    st64 = torch.rand(1, 16, 64, 64)
    f64 = torch.zeros(1, 1, 64, 64)
    u64 = torch.rand(1, 1, 64, 64)
    f64[:, :, 28:36, 28:36] = 1.0

    # Embed the exact 64x64 patch inside a 128x128 canvas: interior far from borders must match identically.
    st128 = torch.zeros(1, 16, 128, 128)
    f128 = torch.zeros(1, 1, 128, 128)
    u128 = torch.zeros(1, 1, 128, 128)
    st128[:, :, 32:96, 32:96] = st64
    f128[:, :, 32:96, 32:96] = f64
    u128[:, :, 32:96, 32:96] = u64

    with torch.no_grad():
        y64 = m.forward_logits(st64, f64, u64)
        y128 = m.forward_logits(st128, f128, u128)
    # Interior window well away from U-Net 2-level receptive field border must match closely
    diff = (y64[:, :, 24:40, 24:40] - y128[:, :, 56:72, 56:72]).abs().max().item()
    assert diff < 1e-5, f"No-Norm U-Net interior differed across grid sizes: {diff}"

    # Verify rollout_fire_probs works cleanly on 5D forcing
    forcing = torch.rand(2, 5, 16, 32, 32)
    f0 = torch.rand(2, 1, 32, 32)
    u0 = torch.rand(2, 1, 32, 32)
    m.train()
    probs = m.rollout_fire_probs(forcing, f0, u0, steps=5)
    assert probs.shape == (2, 5, 1, 32, 32)
    probs.mean().backward()


def test_scar_gated_hybrid_nca_preserves_unburned_and_nonnegativity_invariants():
    torch.manual_seed(1)
    m = ScarGatedHybridNCA(
        static_channels=4,
        hidden_channels=6,
        hidden_dims=(128, 64),
        fire_eps=1e-4,
        u_scar=0.25,
    )
    assert m.count_parameters() == 15_178

    static = torch.rand(2, 4, 32, 32)
    # Unburned terrain (u >= 0.5) with zero fire -> zero spontaneous ignition and zero fuel increase
    f0_zero = torch.zeros(2, 1, 32, 32)
    u0_unburned = 0.5 + 0.4 * torch.rand(2, 1, 32, 32)
    with torch.no_grad():
        fp, up = m.rollout(static, f0_zero, u0_unburned, steps=12)
    assert float(fp.max().item()) == 0.0, (
        "Spontaneous ignition occurred in unburned terrain"
    )
    assert float(up.min().item()) >= 0.0
    assert float((up - u0_unburned.unsqueeze(1)).max().item()) <= 1e-7

    # Bare rock / zero-fuel firebreak (u == 0) must stay at exact 0 fuel and 0 fire
    f0 = torch.zeros(2, 1, 32, 32)
    f0[:, :, 14:18, 8:12] = 0.8
    u0 = 0.6 * torch.ones(2, 1, 32, 32)
    fb_mask = torch.zeros(2, 1, 32, 32, dtype=torch.bool)
    fb_mask[:, :, :, 16:19] = True
    u0 = torch.where(fb_mask, torch.zeros_like(u0), u0)
    with torch.no_grad():
        fp2, up2 = m.rollout(static, f0, u0, steps=15, firebreak_at=(0, fb_mask))
    assert float(up2.min().item()) >= 0.0
    assert float(up2[:, :, 0, :, 16:19].max().item()) == 0.0, (
        "Fuel regrew inside zero-fuel firebreak"
    )
    assert float(fp2[:, :, 0, :, 19:].max().item()) == 0.0, (
        "Fire crossed width-3 zero-fuel firebreak"
    )

    # Burned scar (0 < u < 0.25) CAN recover fuel monotonically up to u_scar and flare up
    f0_scar = torch.zeros(1, 1, 16, 16)
    u0_scar = torch.full((1, 1, 16, 16), 0.70)
    u0_scar[:, :, 6:10, 6:10] = 0.10
    fp3, up3 = m.rollout(static[:1, :, :16, :16], f0_scar, u0_scar, steps=4)
    assert float(up3[:, -1, 0, 6:10, 6:10].mean().item()) > 0.10, (
        "Scar should recover fuel"
    )
    assert float(fp3[:, -1, 0, 6:10, 6:10].mean().item()) > 0.0, (
        "Scar should permit smoldering flare-up"
    )
    # Far unburned corner must remain strictly zero fire
    assert float(fp3[:, -1, 0, 0:2, 0:2].max().item()) == 0.0
    (fp3.mean() + up3.mean()).backward()
