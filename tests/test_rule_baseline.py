import torch

from src.experiments.exploitation import rasterize
from src.experiments.rule_baseline import rule_plans


def test_line_lies_across_the_wind_and_ahead_of_the_fire():
    static, fire = torch.zeros(1, 4, 64, 64), torch.zeros(1, 1, 64, 64)
    static[:, 1] = 1.0  # wind toward larger x
    fire[:, :, 30:33, 20:23] = 1.0
    mask = rasterize(rule_plans(static, fire), torch.ones(1, 1, 64, 64).bool())[0, 0]
    y, x = mask.nonzero().T
    assert 0 < mask.sum() <= 120
    assert x.min() > 23 and x.max() - x.min() <= 3
    assert y.min() < 20 and y.max() > 40
