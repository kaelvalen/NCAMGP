"""Offline unit tests for sliding-window tiled 2D U-Net inference."""

import pytest
import torch

from src.models.baselines import WildfireUNet
from src.models.tiling import TiledUNetWrapper, compute_tile_starts, make_blend_window


def test_compute_tile_starts_covers_exact_and_non_divisible_lengths():
    assert compute_tile_starts(64, 64, 32) == [0]
    assert compute_tile_starts(128, 64, 32) == [0, 32, 64]
    assert compute_tile_starts(256, 64, 32) == [0, 32, 64, 96, 128, 160, 192]
    assert compute_tile_starts(100, 64, 32) == [0, 32, 36]
    assert compute_tile_starts(40, 64, 32) == [0]


def test_blend_window_strictly_positive_and_partition_of_unity():
    w_cos = make_blend_window(64, 64, blend="cosine")
    assert w_cos.shape == (1, 1, 64, 64)
    assert float(w_cos.min()) > 0.0
    # Half-overlap Hann sum equals 1.0 identically in the overlap zone.
    w1d = w_cos[0, 0, 32, :]
    overlap_sum = w1d[32:] + w1d[:32]
    assert torch.allclose(
        overlap_sum,
        torch.full_like(overlap_sum, float(w1d.max()) + float(w1d.min())),
        atol=1e-5,
    )

    w_uni = make_blend_window(64, 64, blend="uniform")
    assert torch.all(w_uni == 1.0)


@pytest.mark.parametrize("blend", ["cosine", "uniform"])
def test_tiled_wrapper_is_exact_identity_at_native_tile_size(blend: str):
    torch.manual_seed(0)
    unet = WildfireUNet(
        in_channels=6, base_channels=8, num_groups=4, out_channels=2
    ).eval()
    wrapped = TiledUNetWrapper(unet, tile_size=16, stride=8, blend=blend).eval()
    static = torch.randn(2, 4, 16, 16)
    f0 = torch.rand(2, 1, 16, 16)
    u0 = torch.rand(2, 1, 16, 16)
    with torch.no_grad():
        ref_f, ref_u = unet.rollout(static, f0, u0, steps=3)
        til_f, til_u = wrapped.rollout(static, f0, u0, steps=3)
    assert torch.equal(ref_f, til_f)
    assert torch.equal(ref_u, til_u)


@pytest.mark.parametrize("blend", ["cosine", "uniform"])
def test_tiled_wrapper_synthetic_and_satellite_shapes_and_chunk_invariance(blend: str):
    torch.manual_seed(1)
    # Synthetic 2-channel rollout on 32x32 with 16x16 tiles, stride 8.
    unet_syn = WildfireUNet(
        in_channels=6, base_channels=8, num_groups=4, out_channels=2
    ).eval()
    w_big = TiledUNetWrapper(
        unet_syn, tile_size=16, stride=8, blend=blend, max_tile_batch=64
    ).eval()
    w_small = TiledUNetWrapper(
        unet_syn, tile_size=16, stride=8, blend=blend, max_tile_batch=2
    ).eval()

    static = torch.randn(2, 4, 32, 32)
    f0 = torch.rand(2, 1, 32, 32)
    u0 = torch.rand(2, 1, 32, 32)
    with torch.no_grad():
        f_a, u_a = w_big.rollout(static, f0, u0, steps=4)
        f_b, u_b = w_small.rollout(static, f0, u0, steps=4)
    assert f_a.shape == (2, 4, 1, 32, 32)
    assert u_a.shape == (2, 4, 1, 32, 32)
    assert torch.isfinite(f_a).all() and torch.isfinite(u_a).all()
    assert f_a.min() >= 0.0 and f_a.max() <= 1.0
    assert torch.allclose(f_a, f_b, atol=1e-5)
    assert torch.allclose(u_a, u_b, atol=1e-5)

    # Satellite 1-channel autoregressive rollout on 32x32 with time-varying forcing.
    unet_sat = WildfireUNet(
        in_channels=10, base_channels=8, num_groups=4, out_channels=1
    ).eval()
    ws_big = TiledUNetWrapper(
        unet_sat, tile_size=16, stride=8, blend=blend, max_tile_batch=64
    ).eval()
    ws_small = TiledUNetWrapper(
        unet_sat, tile_size=16, stride=8, blend=blend, max_tile_batch=3
    ).eval()
    forcing = torch.randn(2, 3, 8, 32, 32)
    with torch.no_grad():
        p_a = ws_big.rollout_fire_probs(forcing, f0, u0, steps=3)
        p_b = ws_small.rollout_fire_probs(forcing, f0, u0, steps=3)
    assert p_a.shape == (2, 3, 1, 32, 32)
    assert p_a.min() >= 0.0 and p_a.max() <= 1.0
    assert torch.allclose(p_a, p_b, atol=1e-5)


def test_tiled_wrapper_preserves_constant_field_exactly():
    """For a tile-constant model, both cosine and uniform stitching must reproduce exact constants."""

    class _ConstantModel(torch.nn.Module):
        def step(self, static, fire, fuel):
            return torch.full_like(fire, 0.37), torch.full_like(fuel, 0.61)

        def predict_fire_prob(self, static, fire, fuel):
            return torch.full_like(fire, 0.42)

    for blend in ("cosine", "uniform"):
        w = TiledUNetWrapper(_ConstantModel(), tile_size=16, stride=8, blend=blend)
        st = torch.zeros(1, 4, 40, 36)
        f0 = torch.zeros(1, 1, 40, 36)
        u0 = torch.zeros(1, 1, 40, 36)
        f1, u1 = w.step(st, f0, u0)
        p1 = w.predict_fire_prob(st, f0, u0)
        assert torch.allclose(f1, torch.full_like(f1, 0.37), atol=1e-6)
        assert torch.allclose(u1, torch.full_like(u1, 0.61), atol=1e-6)
        assert torch.allclose(p1, torch.full_like(p1, 0.42), atol=1e-6)
