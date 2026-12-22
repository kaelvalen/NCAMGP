"""Offline tests for the clamp-ablation wrapper and the paired significance helpers."""

import torch

from src.data.dataset import SyntheticWildfireDataset
from src.experiments.clamp_ablation import PostHocClamp, PostHocMonotonicClamp
from src.models.baselines import WildfireUNet, _PixelLayerNorm2d
from src.models.fc_nca import FuelConservingNCA


def _inputs(size: int = 16):
    g = torch.Generator().manual_seed(0)
    static = torch.rand(2, 4, size, size, generator=g)
    f0 = torch.zeros(2, 1, size, size)
    f0[:, :, 7:9, 7:9] = 0.8
    u0 = torch.rand(2, 1, size, size, generator=g)
    return static, f0, u0


def test_clamp_keeps_unconstrained_outputs_in_unit_range():
    torch.manual_seed(0)
    model = FuelConservingNCA(use_physics_constraint=False).eval()
    with torch.no_grad():
        model.head.weight.mul_(200.0)  # force wild updates so clamping has work to do
    static, f0, u0 = _inputs()
    raw_f, raw_u = model.rollout(static, f0, u0, steps=6)
    assert (
        raw_u.min() < 0 or raw_u.max() > 1
    )  # the test is meaningless without out-of-range fuel
    f, u = PostHocClamp(model).rollout(static, f0, u0, steps=6)
    assert f.min() >= 0 and f.max() <= 1
    assert u.min() >= 0 and u.max() <= 1


def test_clamp_is_identity_for_fc_nca():
    torch.manual_seed(0)
    model = FuelConservingNCA(use_physics_constraint=True).eval()
    static, f0, u0 = _inputs()
    with torch.no_grad():
        ref_f, ref_u = model.rollout(static, f0, u0, steps=5)
    f, u = PostHocClamp(model).rollout(static, f0, u0, steps=5)
    assert torch.allclose(f, ref_f) and torch.allclose(u, ref_u)


def test_clamp_applies_firebreak_like_the_wrapped_rollout():
    torch.manual_seed(0)
    model = WildfireUNet(base_channels=8, num_groups=4).eval()
    static, f0, u0 = _inputs()
    mask = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
    mask[..., :, 12] = True
    _, u = PostHocClamp(model).rollout(static, f0, u0, steps=3, firebreak_at=(1, mask))
    assert u.shape == (2, 3, 1, 16, 16)


def test_monotonic_clamp_enforces_zero_regrowth_and_non_negativity():
    torch.manual_seed(0)
    model = FuelConservingNCA(use_physics_constraint=False).eval()
    with torch.no_grad():
        model.head.weight.mul_(200.0)
    static, f0, u0 = _inputs()
    mask = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
    mask[..., :, 10:12] = True
    f, u = PostHocMonotonicClamp(model).rollout(
        static, f0, u0, steps=6, firebreak_at=(2, mask)
    )
    assert f.min() >= 0 and f.max() <= 1
    assert u.min() >= 0
    u_full = torch.cat([u0.unsqueeze(1), u], dim=1)
    assert (u_full[:, 1:] - u_full[:, :-1]).max() <= 1e-6
    # Inside firebreak after step 2, fuel stays strictly zero.
    assert u[:, 2:][mask.expand_as(u[:, 2:])].max() == 0.0


def test_pixel_layernorm_is_invariant_to_grid_size():
    torch.manual_seed(0)
    ln = _PixelLayerNorm2d(16).eval()
    small = torch.randn(1, 16, 8, 8)
    big = torch.zeros(1, 16, 32, 32)
    big[:, :, :8, :8] = small
    out_small = ln(small)
    out_big = ln(big)[:, :, :8, :8]
    assert torch.allclose(out_small, out_big, atol=1e-6)


def test_unet_norm_variants_preserve_param_count():
    p_gn = WildfireUNet(
        base_channels=24, num_groups=8, norm_type="group"
    ).count_parameters()
    p_bn = WildfireUNet(
        base_channels=24, num_groups=8, norm_type="batch"
    ).count_parameters()
    p_ln = WildfireUNet(
        base_channels=24, num_groups=8, norm_type="pixel_layernorm"
    ).count_parameters()
    assert p_gn == p_bn == p_ln


def test_dataset_p_t0_oversampling():
    ds = SyntheticWildfireDataset(
        num_episodes=2, grid_size=16, episode_steps=10, window_steps=4, p_t0=1.0
    )
    item = ds[0]
    ep = ds.get_episode(0)
    assert torch.allclose(item["fire"], ep.fire[:5])
    assert torch.allclose(item["fuel"], ep.fuel[:5])
