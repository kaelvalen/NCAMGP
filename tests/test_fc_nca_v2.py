"""Stage 0 invariant, cone-radius, anti-runaway, scale, and gradient tests for FC-NCA v2."""

from __future__ import annotations

import torch

from src.models import (
    AnisotropicFCNCA,
    FuelConservingNCA,
    FuelConservingNCA8Fire,
    SpottingPyramid,
    SpottingWrappedFCNCA,
)


def _make_sample(
    b: int = 2,
    c_static: int = 4,
    h: int = 64,
    w: int = 64,
    seed: int = 0,
):
    gen = torch.Generator().manual_seed(seed)
    static = torch.rand((b, c_static, h, w), generator=gen)
    fuel = torch.rand((b, 1, h, w), generator=gen).clamp(0.0, 1.0)
    fire = torch.zeros((b, 1, h, w))
    cy, cx = h // 2, w // 2
    fire[:, :, cy - 1 : cy + 2, cx - 1 : cx + 2] = 0.75
    return static, fire, fuel


def test_parameter_counts():
    syn_v2 = AnisotropicFCNCA(static_channels=4, use_spotting=False)
    wsts_v2 = AnisotropicFCNCA(static_channels=16, use_spotting=False)
    syn_v1_8f = FuelConservingNCA8Fire(static_channels=4)
    syn_v2_spot = AnisotropicFCNCA(
        static_channels=4, use_spotting=True, spotting_levels=3
    )

    assert 8500 <= syn_v2.count_parameters() <= 9500, syn_v2.count_parameters()
    assert 12500 <= wsts_v2.count_parameters() <= 13800, wsts_v2.count_parameters()
    assert 15800 <= syn_v1_8f.count_parameters() <= 16500, syn_v1_8f.count_parameters()
    assert 24000 <= syn_v2_spot.count_parameters() <= 27500, (
        syn_v2_spot.count_parameters()
    )


def test_no_normalization_layers():
    for model in (
        AnisotropicFCNCA(static_channels=4, use_spotting=False),
        AnisotropicFCNCA(static_channels=16, use_spotting=True, spotting_levels=4),
        FuelConservingNCA8Fire(static_channels=4),
    ):
        for mod in model.modules():
            assert not isinstance(
                mod,
                (
                    torch.nn.BatchNorm2d,
                    torch.nn.GroupNorm,
                    torch.nn.LayerNorm,
                    torch.nn.InstanceNorm2d,
                ),
            )


def test_hard_fuel_invariants_surface_and_spotting():
    static, f0, u0 = _make_sample(b=2, c_static=4, h=64, w=64, seed=11)
    # Place explicit zero-fuel band to verify du == 0 on zero-fuel cells
    zero_band = torch.zeros_like(u0, dtype=torch.bool)
    zero_band[:, :, :, 35:38] = True
    u0 = torch.where(zero_band, torch.zeros_like(u0), u0)

    for use_spotting, spotting_active in ((False, False), (True, False), (True, True)):
        model = AnisotropicFCNCA(
            static_channels=4, use_spotting=use_spotting, spotting_levels=3
        )
        f_seq, u_seq = model.rollout(
            static, f0, u0, steps=12, spotting_active=spotting_active
        )

        assert float(u_seq.min().item()) >= 0.0
        u_full = torch.cat([u0.unsqueeze(1), u_seq], dim=1)
        assert float((u_full[:, 1:] - u_full[:, :-1]).max().item()) <= 1e-7
        assert float(f_seq.min().item()) >= 0.0
        assert float(f_seq.max().item()) <= 1.0

        # Zero-fuel cells burn zero fuel across all steps
        zb = zero_band.unsqueeze(1).expand_as(u_seq)
        assert float(u_seq[zb].abs().max().item()) == 0.0

        # Empty fire map => zero fire and zero fuel change even with spotting enabled
        f_empty = torch.zeros_like(f0)
        f_e, u_e = model.rollout(
            static, f_empty, u0, steps=6, spotting_active=spotting_active
        )
        assert float(f_e.abs().max().item()) == 0.0
        assert float((u_e - u0.unsqueeze(1)).abs().max().item()) == 0.0


def test_firebreak_containment_surface_mode():
    static, f0, u0 = _make_sample(b=1, c_static=4, h=64, w=64, seed=21)
    f0 = torch.zeros_like(f0)
    f0[:, :, 28:36, 20:26] = 0.85
    u0 = torch.full_like(u0, 0.8)
    # Width-1 vertical zero-fuel barrier at x=30
    u0[:, :, :, 30] = 0.0
    protected = torch.zeros_like(u0, dtype=torch.bool)
    protected[:, :, :, 31:] = True

    for use_spotting in (False, True):
        model = AnisotropicFCNCA(
            static_channels=4, use_spotting=use_spotting, spotting_levels=3
        )
        f_seq, u_seq = model.rollout(static, f0, u0, steps=16, spotting_active=False)
        behind = f_seq[:, :, :, :, 31:]
        assert float(behind.max().item()) == 0.0
        assert float(u_seq[:, :, :, :, 30].abs().max().item()) == 0.0


def test_measured_cone_radii():
    for grid_size, expected in (
        (64, {3: 20, 4: 31}),
        (128, {3: 20, 4: 37, 5: 57}),
    ):
        cy, cx = grid_size // 2, grid_size // 2
        fire = torch.zeros((1, 1, grid_size, grid_size))
        fire[0, 0, cy, cx] = 1.0
        for levels, exp_rad in expected.items():
            mask = SpottingPyramid.compute_support_mask(
                fire, levels=levels, fire_eps=1e-2
            )
            coords = torch.nonzero(mask[0, 0] > 0.5, as_tuple=False)
            cheb = int(
                torch.maximum((coords[:, 0] - cy).abs(), (coords[:, 1] - cx).abs())
                .max()
                .item()
            )
            assert cheb == exp_rad, (
                f"grid={grid_size} L={levels}: got {cheb}, expected {exp_rad}"
            )


def test_spotting_anti_runaway_at_init():
    static, f0, u0 = _make_sample(b=2, c_static=4, h=64, w=64, seed=33)
    u0 = torch.full_like(u0, 0.95)  # worst-case high fuel
    model = AnisotropicFCNCA(
        static_channels=4, use_spotting=True, spotting_levels=3, fire_eps=1e-2
    )

    # Verify exact zero-weight & -7.0 bias initialization on spot_head
    assert float(model.spotting.spot_head.weight.abs().max().item()) == 0.0
    assert abs(float(model.spotting.spot_head.bias.item()) - (-7.0)) < 1e-6

    f_off, _ = model.rollout(static, f0, u0, steps=2, spotting_active=False)
    f_on, _ = model.rollout(static, f0, u0, steps=2, spotting_active=True)

    for step_idx in (0, 1):
        ign_off = int((f_off[:, step_idx] > 1e-2).sum().item())
        ign_on = int((f_on[:, step_idx] > 1e-2).sum().item())
        max_diff = float((f_on[:, step_idx] - f_off[:, step_idx]).abs().max().item())
        assert ign_on == ign_off, (
            f"step={step_idx}: ign_on={ign_on} != ign_off={ign_off}"
        )
        assert max_diff < 1e-3, f"step={step_idx}: max_diff={max_diff} >= tau/10"


def test_non_divisible_grid_sizes_and_gradients():
    for size in (64, 80, 96, 100, 128, 256):
        static, f0, u0 = _make_sample(b=1, c_static=4, h=size, w=size, seed=size)
        model = AnisotropicFCNCA(
            static_channels=4, use_spotting=True, spotting_levels=3
        )
        f_seq, u_seq = model.rollout(static, f0, u0, steps=2, spotting_active=True)
        assert f_seq.shape == (1, 2, 1, size, size)
        assert u_seq.shape == (1, 2, 1, size, size)
        if size in (64, 80, 100):
            loss = f_seq.mean() + u_seq.mean()
            loss.backward()
            for name, p in model.named_parameters():
                assert p.grad is not None, f"None grad on {name} (size={size})"
                assert torch.isfinite(p.grad).all(), (
                    f"Non-finite grad on {name} (size={size})"
                )
            # Verify spot_head bias and weight receive non-zero gradient despite zero weight init
            assert float(model.spotting.spot_head.bias.grad.abs().item()) > 0.0
            assert float(model.spotting.spot_head.weight.grad.abs().max().item()) > 0.0


def test_v1_plus_spotting_control():
    static, f0, u0 = _make_sample(b=2, c_static=4, h=64, w=64, seed=44)
    u0 = torch.full_like(u0, 0.95)
    base_v1 = FuelConservingNCA(
        static_channels=4, use_physics_constraint=True, fire_eps=1e-2
    )
    wrapped = SpottingWrappedFCNCA(base_v1, spotting_levels=3)

    f_off, u_off = wrapped.rollout(static, f0, u0, steps=2, spotting_active=False)
    f_on, u_on = wrapped.rollout(static, f0, u0, steps=2, spotting_active=True)

    assert float(u_on.min().item()) >= 0.0
    u_full = torch.cat([u0.unsqueeze(1), u_on], dim=1)
    assert float((u_full[:, 1:] - u_full[:, :-1]).max().item()) <= 1e-7
    for step_idx in (0, 1):
        assert int((f_on[:, step_idx] > 1e-2).sum().item()) == int(
            (f_off[:, step_idx] > 1e-2).sum().item()
        )
        assert float((f_on[:, step_idx] - f_off[:, step_idx]).abs().max().item()) < 1e-3

    # Empty map yields exact zero
    f_e, u_e = wrapped.rollout(
        static, torch.zeros_like(f0), u0, steps=4, spotting_active=True
    )
    assert float(f_e.abs().max().item()) == 0.0
    assert float((u_e - u0.unsqueeze(1)).abs().max().item()) == 0.0


def test_thinning_protocol_b_gt_anchoring():
    import pytest
    import yaml
    from src.experiments.fc_nca_v2_benchmark import (
        THINNING_RATIOS,
        build_thinning_scenarios,
        evaluate_thinning_criterion,
        rollout_model_thinning,
    )
    from src.models import TrainTimeReachabilityWrapper, WildfireUNet

    if not torch.cuda.is_available():
        pytest.skip(
            "CUDA required to lock exact Case Study 2 CUDA micro thinning anchors"
        )

    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    device = torch.device("cuda")

    # Lock 1: exact CUDA micro attenuation anchors and containment counts on seeds 30000..30015 (width=3, t=8)
    scenarios = build_thinning_scenarios(cfg, width=3, device=device)
    assert len(scenarios) == 16
    assert tuple(THINNING_RATIOS) == (1.00, 0.70, 0.50, 0.40, 0.30, 0.20, 0.00)

    expected_micro = [1.000, 0.852, 0.639, 0.419, 0.124, 0.000, 0.000]
    expected_contained = [0, 0, 1, 2, 11, 16, 16]

    base_total = sum(sc["gt_burned"][1.00] for sc in scenarios)
    assert base_total > 0.0
    for r, exp_att, exp_cnt in zip(THINNING_RATIOS, expected_micro, expected_contained):
        micro_att = sum(sc["gt_burned"][r] for sc in scenarios) / base_total
        cnt = sum(1 for sc in scenarios if sc["gt_burned"][r] == 0.0)
        assert abs(micro_att - exp_att) < 0.002, (
            f"r={r}: micro_att={micro_att:.4f} vs {exp_att}"
        )
        assert cnt == exp_cnt, f"r={r}: contained={cnt} vs {exp_cnt}"

    # Verify Protocol B mechanics on both NCA (teacher-forced c_8) and TT-masked U-Net (mask updated on thinned u_8)
    sc0 = scenarios[0]
    nca = AnisotropicFCNCA(static_channels=4, use_spotting=False).to(device).eval()
    unet_tt = (
        TrainTimeReachabilityWrapper(
            WildfireUNet(base_channels=24, norm_type="none"), tau=1.0e-2
        )
        .to(device)
        .eval()
    )

    for model in (nca, unet_tt):
        f_r0, u_r0 = rollout_model_thinning(
            model, sc0, retained_ratio=0.0, protocol="B"
        )
        f_r1, u_r1 = rollout_model_thinning(
            model, sc0, retained_ratio=1.0, protocol="B"
        )
        assert f_r0.shape == (1, 28, 1, 64, 64)
        assert u_r0.shape == (1, 28, 1, 64, 64)
        assert f_r1.shape == (1, 28, 1, 64, 64)
        # Zero-fuel strip at t=8 blocks all fire behind barrier under both surface FC-NCA and TT-masked U-Net
        behind = sc0["protected"]
        assert float((f_r0.max(dim=1).values[behind]).max().item()) == 0.0

    # Verify exact Wilcoxon sign direction (alternative='less' on err_fc - err_unet) and IoU gate
    err_low = [0.05] * 16
    err_high = [0.25] * 16
    verdict_pass = evaluate_thinning_criterion(
        err_fc_per_scen=err_low,
        err_unet_per_scen=err_high,
        mean_iou_fc=0.80,
        mean_iou_unet=0.70,
    )
    assert verdict_pass["supported"] is True
    assert verdict_pass["wilcoxon_p"] < 0.05

    verdict_fail_iou = evaluate_thinning_criterion(
        err_fc_per_scen=err_low,
        err_unet_per_scen=err_high,
        mean_iou_fc=0.65,
        mean_iou_unet=0.70,
    )
    assert verdict_fail_iou["supported"] is False

    verdict_fail_sign = evaluate_thinning_criterion(
        err_fc_per_scen=err_high,
        err_unet_per_scen=err_low,
        mean_iou_fc=0.80,
        mean_iou_unet=0.70,
    )
    assert verdict_fail_sign["supported"] is False
    assert verdict_fail_sign["wilcoxon_p"] > 0.95
