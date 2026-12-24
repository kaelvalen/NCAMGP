"""Property tests for the monotone FC-NCA: G2 (monotone response) and G1 (envelope)."""

import pytest
import torch

from src.models.fc_nca_mono import MonotoneFCNCA

TOL = 1e-10


def _random_model(seed: int) -> MonotoneFCNCA:
    torch.manual_seed(seed)
    model = MonotoneFCNCA().double()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    return model


def _random_state(b: int = 16, n: int = 14):
    static = torch.rand(b, 4, n, n, dtype=torch.float64)
    static[:, 1:3] = static[:, 1:3] * 2 - 1
    fire = torch.rand(b, 1, n, n, dtype=torch.float64)
    fire = fire * (torch.rand_like(fire) < 0.05)
    return static, fire, torch.rand(b, 1, n, n, dtype=torch.float64)


@torch.no_grad()
def _run(model, static, f, u, steps, cut_at=None, mask=None, ratio=1.0):
    """Consumed fuel per step; at `cut_at` fuel on `mask` is scaled and, for ratio 0, fire removed."""
    e, consumed, out = model.init_hidden(f), torch.zeros_like(f), []
    for t in range(steps):
        if t == cut_at:
            u = torch.where(mask, u * ratio, u)
            f = torch.where(mask & (ratio == 0.0), torch.zeros_like(f), f)
        f, u_next, e = model.step(static, f, u, e)
        consumed = consumed + (u - u_next)
        u = u_next
        out.append(consumed)
    return torch.stack(out)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("cut_at", [0, 7])
@pytest.mark.parametrize("ratio", [0.0, 0.4])
def test_less_fuel_never_burns_more(seed, cut_at, ratio):
    model = _random_model(seed)
    static, f, u = _random_state()
    mask = torch.rand_like(u) < 0.2
    base = _run(model, static, f, u, 24)
    treated = _run(model, static, f, u, 24, cut_at, mask, torch.tensor(ratio))
    assert base[-1].max() > 0.05
    assert (treated - base).max() <= TOL


@pytest.mark.parametrize("seed", range(8))
def test_envelope_contains_rollout(seed):
    model = _random_model(seed)
    static, f, u = _random_state()
    lo_static, hi_static = static.clone(), static.clone()
    lo_static[:, 3] = (static[:, 3] + 0.1).clamp_max(1.0)
    hi_static[:, 3] = (static[:, 3] - 0.1).clamp_min(0.0)
    mid = _run(model, static, f, u, 24)
    low = _run(model, lo_static, f * 0.8, u * 0.9, 24)
    high = _run(model, hi_static, (f * 1.2).clamp_max(1), (u * 1.1).clamp_max(1), 24)
    assert (low - mid).max() <= TOL
    assert (mid - high).max() <= TOL


def test_physical_constraints_and_gradients():
    model = _random_model(0)
    static, f, u = _random_state()
    fires, fuels = model.rollout(static, f, u, steps=16)
    assert fuels.min() >= 0 and fires.min() >= 0 and fires.max() <= 1
    assert (fuels[:, 1:] <= fuels[:, :-1]).all()
    lone = torch.zeros_like(f)
    lone[:, :, 7, 7] = 0.8
    first, _ = model.rollout(static, lone, u, steps=1)
    assert first[:, 0, :, :5].abs().max() == 0  # no ignition away from fire
    (fires.mean() + fuels.mean()).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    assert model.moisture_raw.grad.abs().sum() > 0


def test_generic_monotone_rule_is_not_enough():
    """Counterexample: a burn fraction nondecreasing in *current* fire still violates G2."""

    def consumed(u):
        f, start = [0.6, 0.0, 0.0, 0.0], list(u)
        for _ in range(12):
            heat = [sum(f[max(0, i - 1) : i + 2]) for i in range(4)]
            rate = [0.0 if x <= 0 else (0.9 if x >= 0.7 else 0.3) for x in heat]
            burn = [a * r for a, r in zip(u, rate)]
            f = [min(1.0, 0.5 * a + b) for a, b in zip(f, burn)]
            u = [a - b for a, b in zip(u, burn)]
        return [a - b for a, b in zip(start, u)]

    full, thinned = consumed([1.0, 0.6, 0.6, 0.6]), consumed([0.5, 0.6, 0.6, 0.6])
    assert thinned[2] > full[2] + 0.01
    assert sum(thinned[1:]) > sum(full[1:]) + 0.01
