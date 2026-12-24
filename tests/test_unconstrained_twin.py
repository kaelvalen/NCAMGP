import torch

from src.experiments.unconstrained_twin import UnconstrainedTwin
from src.models.fc_nca_mono import MonotoneFCNCA


def _inputs():
    torch.manual_seed(0)
    fire = torch.zeros(2, 1, 16, 16)
    fire[..., 7:9, 7:9] = 1
    return torch.rand(2, 4, 16, 16), fire, torch.rand(2, 1, 16, 16)


def test_twin_equals_the_monotone_model_when_its_coefficients_are_monotone():
    static, fire, fuel = _inputs()
    mono, twin = MonotoneFCNCA(), UnconstrainedTwin()
    twin.rates = lambda _: mono.rates(static)
    for a, b in zip(
        mono.rollout(static, fire, fuel, 24), twin.rollout(static, fire, fuel, 24)
    ):
        assert torch.allclose(a, b, atol=1e-5)
    assert (twin.rollout(static, fire, fuel, 24)[1][:, -1] < fuel - 0.1).any()


def test_negative_weights_are_possible_and_fuel_never_grows():
    static, fire, fuel = _inputs()
    for see_fuel in (False, True):
        twin = UnconstrainedTwin(see_fuel)
        with torch.no_grad():
            twin.head.bias[1::2] -= 1.0
        seen = torch.cat([static, fuel], dim=1) if see_fuel else static
        assert twin.rates(seen)[0].min() < 0
        fuels = twin.rollout(static, fire, fuel, 24)[1]
        assert fuels.min() >= 0 and (fuels[:, 1:] <= fuels[:, :-1] + 1e-6).all()
        fuels.sum().backward()
        assert all(p.grad.abs().sum() > 0 for p in twin.parameters())
