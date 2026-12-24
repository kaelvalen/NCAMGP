import torch

from src.experiments.leaky_mono import LeakyMono, chain
from src.models.fc_nca_mono import MonotoneFCNCA


def test_peak_form_without_leak_is_the_monotone_model():
    torch.manual_seed(0)
    mono, leaky = MonotoneFCNCA(), LeakyMono("peak")
    leaky.load_state_dict(mono.state_dict() | {"leak_raw": torch.tensor(-40.0)})
    static, fuel = torch.rand(2, 4, 16, 16), torch.rand(2, 1, 16, 16)
    fire = torch.zeros_like(fuel)
    fire[..., 7:9, 7:9] = 1
    for a, b in zip(
        mono.rollout(static, fire, fuel, 24), leaky.rollout(static, fire, fuel, 24)
    ):
        assert torch.allclose(a, b, atol=1e-5)
    assert (mono.rollout(static, fire, fuel, 24)[1][:, -1] < fuel - 0.1).any()


def test_both_forms_keep_fuel_nonnegative_and_nonincreasing():
    torch.manual_seed(1)
    static, fuel = torch.rand(2, 4, 16, 16), torch.rand(2, 1, 16, 16)
    fire = (torch.rand_like(fuel) > 0.9).float()
    for form in ("peak", "rate"):
        fuels = LeakyMono(form).rollout(static, fire, fuel, 24)[1]
        assert fuels.min() >= 0 and (fuels[:, 1:] <= fuels[:, :-1] + 1e-6).all()


def test_leak_and_decay_together_break_the_monotone_response():
    """Counterexample of the G2 note; either loss alone keeps the guarantee."""
    full, thinned = chain(1.0, 0.35, 0.32), chain(0.3, 0.35, 0.32)
    assert max(b - a for a, b in zip(full[1:], thinned[1:])) > 0.1
    for leak, decay in ((0.0, 0.32), (0.35, 0.0)):
        full, thinned = chain(1.0, leak, decay), chain(0.3, leak, decay)
        assert all(b <= a + 1e-12 for a, b in zip(full, thinned))
