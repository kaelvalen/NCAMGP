"""Unit tests for Persistence, Rule-Based CA, and GroupNorm 2D U-Net baselines."""

import pytest
import torch
import torch.nn as nn

from src.models.baselines import PersistenceBaseline, RuleBasedCA, WildfireUNet


def test_unet_capacity_and_no_batchnorm():
    unet = WildfireUNet(base_channels=24, num_groups=8)
    n_params = unet.count_parameters()
    assert 150_000 <= n_params <= 300_000, (
        f"U-Net params out of target range: {n_params}"
    )
    # Strictly no BatchNorm layers (must use GroupNorm for fair zero-shot spatial scaling).
    for mod in unet.modules():
        assert not isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))


def test_all_baselines_interface_and_scaling():
    models = [
        PersistenceBaseline(),
        RuleBasedCA(),
        WildfireUNet(base_channels=24, num_groups=8),
    ]
    for size in (64, 128, 256):
        static = torch.rand(1, 4, size, size)
        f0 = torch.zeros(1, 1, size, size)
        f0[:, :, size // 2 - 1 : size // 2 + 2, size // 2 - 1 : size // 2 + 2] = 0.8
        u0 = torch.full((1, 1, size, size), 0.9)
        for model in models:
            f_seq, u_seq = model.rollout(static, f0, u0, steps=3)
            assert f_seq.shape == (1, 3, 1, size, size)
            assert u_seq.shape == (1, 3, 1, size, size)


def test_persistence_keeps_state_identical():
    model = PersistenceBaseline()
    static = torch.rand(2, 4, 32, 32)
    f0 = torch.rand(2, 1, 32, 32)
    u0 = torch.rand(2, 1, 32, 32)
    f_seq, u_seq = model.rollout(static, f0, u0, steps=4)
    for t in range(4):
        assert torch.equal(f_seq[:, t], f0)
        assert torch.equal(u_seq[:, t], u0)


def test_rule_ca_spreads_with_wind_and_conserves_fuel():
    model = RuleBasedCA()
    H, W = 64, 64
    static = torch.zeros(1, 4, H, W)
    static[:, 1] = 0.8  # eastward wind
    f0 = torch.zeros(1, 1, H, W)
    f0[:, :, 30:34, 30:34] = 0.85
    u0 = torch.full((1, 1, H, W), 0.9)
    f_seq, u_seq = model.rollout(static, f0, u0, steps=12)
    assert u_seq.min().item() >= 0.0
    burned = u0[0, 0] - u_seq[0, -1, 0]
    assert burned[:, 34:].sum().item() > burned[:, :30].sum().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM test")
def test_unet_vram_budget():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    unet = WildfireUNet(base_channels=24, num_groups=8).to(device)
    static = torch.rand(16, 4, 64, 64, device=device)
    f0 = torch.rand(16, 1, 64, 64, device=device)
    u0 = torch.rand(16, 1, 64, 64, device=device)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        f_seq, u_seq = unet.rollout(static, f0, u0, steps=16)
        loss = f_seq.mean() + u_seq.mean()
    loss.backward()

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert peak_gib < 4.5, f"U-Net peak VRAM too high: {peak_gib:.2f} GiB"
