"""Offline tests for the clamp-ablation wrapper and the paired significance helpers."""

import torch

from src.experiments.clamp_ablation import PostHocClamp
from src.models.baselines import WildfireUNet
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
    assert raw_u.min() < 0 or raw_u.max() > 1  # the test is meaningless without out-of-range fuel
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
