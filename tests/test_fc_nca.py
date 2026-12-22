"""Unit tests for FC-NCA physics invariants, zero-shot scaling, and VRAM budget."""

import pytest
import torch
import torch.nn.functional as F

from src.models.fc_nca import FuelConservingNCA


def test_parameter_parity_and_capacity():
    fc = FuelConservingNCA(
        hidden_channels=6, hidden_dims=(128, 64), use_physics_constraint=True
    )
    unc = FuelConservingNCA(
        hidden_channels=6, hidden_dims=(128, 64), use_physics_constraint=False
    )
    n_fc = fc.count_parameters()
    n_unc = unc.count_parameters()
    assert n_fc == n_unc
    # 48*128+128 + 128*64+64 + 64*8+8 = 15,048 trainable params
    assert n_fc == 15048


def test_exact_fuel_monotonicity_and_non_negativity():
    torch.manual_seed(0)
    model = FuelConservingNCA(use_physics_constraint=True)
    static = torch.rand(2, 4, 64, 64)
    f = torch.rand(2, 1, 64, 64)
    u = torch.rand(2, 1, 64, 64)
    c = model.init_hidden(f)

    for _ in range(20):
        f_next, u_next, c = model.step(static, f, u, c)
        assert torch.all(u_next <= u + 1e-7), (
            f"Fuel increased: max delta={(u_next - u).max().item()}"
        )
        assert torch.all(u_next >= 0.0), f"Negative fuel: min={u_next.min().item()}"
        assert torch.all(f_next >= 0.0) and torch.all(f_next <= 1.0)
        f, u = f_next, u_next


def test_zero_spontaneous_ignition():
    torch.manual_seed(1)
    model = FuelConservingNCA(use_physics_constraint=True, fire_eps=1e-3)
    # Push burn logits strongly positive to stress-test the neighborhood mask.
    with torch.no_grad():
        model.head.bias[0] = 10.0

    static = torch.rand(2, 4, 64, 64)
    u = torch.ones(2, 1, 64, 64)
    # Put fire only in a small corner so the rest has max_pool_3x3(f) == 0.
    f = torch.zeros(2, 1, 64, 64)
    f[:, :, 5:8, 5:8] = 0.9

    nb_fire = F.max_pool2d(f, kernel_size=3, stride=1, padding=1)
    zero_mask = nb_fire == 0.0
    assert zero_mask.any()

    f_next, u_next, _ = model.step(static, f, u)
    assert f_next[zero_mask].max().item() == 0.0
    assert torch.equal(u_next[zero_mask], u[zero_mask])


def test_zero_shot_spatial_scaling_shapes():
    torch.manual_seed(2)
    model = FuelConservingNCA(use_physics_constraint=True)
    for size in (64, 128, 256):
        static = torch.rand(1, 4, size, size)
        f0 = torch.zeros(1, 1, size, size)
        f0[:, :, size // 2, size // 2] = 0.8
        u0 = torch.ones(1, 1, size, size)
        f_seq, u_seq = model.rollout(static, f0, u0, steps=4)
        assert f_seq.shape == (1, 4, 1, size, size)
        assert u_seq.shape == (1, 4, 1, size, size)
        assert torch.all(u_seq >= 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM test")
def test_vram_budget_forward_backward():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = FuelConservingNCA(use_physics_constraint=True).to(device)
    static = torch.rand(16, 4, 64, 64, device=device)
    f0 = torch.rand(16, 1, 64, 64, device=device)
    u0 = torch.rand(16, 1, 64, 64, device=device)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        f_seq, u_seq = model.rollout(static, f0, u0, steps=16)
        loss = f_seq.mean() + u_seq.mean()
    loss.backward()

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    # Must stay well below 8 GiB VRAM budget (target < 2.0 GiB for batch 16, 16-step BPTT).
    assert peak_gib < 2.0, f"Peak VRAM too high: {peak_gib:.2f} GiB"
