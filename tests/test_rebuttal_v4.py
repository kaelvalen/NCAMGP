"""Focused offline unit tests for Round 5 train-time reachability wrapper and substep masking."""

from __future__ import annotations

import torch

from src.models import (
    PostHocReachabilityWrapper,
    TrainTimeReachabilityWrapper,
    WildfireUNet,
)


def test_traintime_reachability_wrapper_gradients_and_firebreak_invariants():
    """Verify TrainTimeReachabilityWrapper flows gradients inside reachable mask and blocks firebreaks."""
    inner = WildfireUNet(
        in_channels=6, base_channels=8, num_groups=4, out_channels=2, norm_type="none"
    )
    wrapped = TrainTimeReachabilityWrapper(inner, tau=1e-2, monotonic_fuel=True)

    static = torch.rand(2, 4, 16, 16)
    f0 = torch.zeros(2, 1, 16, 16)
    f0[:, :, 7:9, 3:5] = 0.8
    u0 = torch.full((2, 1, 16, 16), 0.7)
    fb_mask = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
    fb_mask[:, :, :, 7:9] = True

    f_seq, u_seq = wrapped.rollout(static, f0, u0, steps=6, firebreak_at=(0, fb_mask))
    assert f_seq.shape == (2, 6, 1, 16, 16)
    assert u_seq.shape == (2, 6, 1, 16, 16)
    # Zero fire crossing right side of firebreak, zero negative fuel, monotonic fuel
    assert float(f_seq[:, :, :, :, 9:].max().item()) == 0.0
    assert float(u_seq.min().item()) >= 0.0
    u_full = torch.cat([u0.unsqueeze(1), u_seq], dim=1)
    assert float((u_full[:, 1:] - u_full[:, :-1]).max().item()) <= 1e-6

    loss = f_seq.mean() + u_seq.mean()
    loss.backward()
    grad_norm = sum(
        p.grad.abs().sum().item() for p in wrapped.parameters() if p.grad is not None
    )
    assert grad_norm > 0.0


def test_traintime_reachability_wrapper_satellite_ndws_and_wsts_gradients():
    """Verify NDWS single-pass and WSTS 5-day BPTT gradient flow and strict outside-cone zeroing."""
    # NDWS 11 static channels -> in_channels = 13
    u_ndws = WildfireUNet(
        in_channels=13, base_channels=8, num_groups=4, out_channels=1, norm_type="none"
    )
    w_ndws = TrainTimeReachabilityWrapper(u_ndws, tau=1e-2, ndws_steps=2)
    st = torch.rand(2, 11, 16, 16)
    f0 = torch.zeros(2, 1, 16, 16)
    f0[:, :, 8, 8] = 1.0
    u0 = torch.ones(2, 1, 16, 16)
    p = w_ndws.predict_fire_prob(st, f0, u0)
    assert float(p[:, :, 0:5, :].max().item()) == 0.0
    p.mean().backward()
    assert any(
        param.grad is not None and param.grad.abs().sum().item() > 0.0
        for param in w_ndws.parameters()
    )

    # WSTS 16 forcing channels -> in_channels = 18
    u_wsts = WildfireUNet(
        in_channels=18, base_channels=8, num_groups=4, out_channels=1, norm_type="none"
    )
    w_wsts = TrainTimeReachabilityWrapper(u_wsts, tau=1e-2, steps_per_day=2)
    forcing = torch.rand(2, 3, 16, 16, 16)
    f_days = w_wsts.rollout_fire_probs(forcing, f0, u0, steps=3)
    assert f_days.shape == (2, 3, 1, 16, 16)
    f_days.mean().backward()
    assert any(
        param.grad is not None and param.grad.abs().sum().item() > 0.0
        for param in w_wsts.parameters()
    )


def test_posthoc_substep_depleting_rollout_blocks_firebreak():
    """Verify substep-level depleting-fuel rollout blocks firebreaks and matches shapes."""
    u_wsts = WildfireUNet(
        in_channels=18, base_channels=8, num_groups=4, out_channels=1, norm_type="none"
    )
    ph = PostHocReachabilityWrapper(u_wsts, tau=1e-2, steps_per_day=6)
    forcing = torch.rand(1, 3, 16, 16, 16)
    f0 = torch.zeros(1, 1, 16, 16)
    f0[:, :, 7:9, 2:4] = 1.0
    u0 = torch.full((1, 1, 16, 16), 0.6)
    fb = torch.zeros(1, 1, 16, 16, dtype=torch.bool)
    fb[:, :, :, 7:9] = True
    f_days = ph.rollout_fire_probs_substep(
        forcing, f0, u0, steps=3, firebreak_at=(0, fb)
    )
    assert f_days.shape == (1, 3, 1, 16, 16)
    assert float(f_days[:, :, :, :, 9:].max().item()) == 0.0
