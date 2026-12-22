import torch

from src.experiments.planning_compute import ElementwiseCounter, measure


def test_counts_pointwise_reductions_and_pooling():
    x = torch.rand(1, 1, 4, 4)
    with ElementwiseCounter() as counter:
        (x * 2 + 1).sum()  # 16 + 16 + 16
        torch.nn.functional.max_pool2d(x, 3, stride=1, padding=1)  # 16 cells, 9 each
    assert counter.total == 48 + 144


def test_monotone_network_runs_once_per_weather_change():
    device = torch.device("cpu")
    constant, daily = (measure("mono", device, False, daily) for daily in (False, True))
    # Convolution cost scales with cells times network calls: 4x the cells, 5 calls instead of 1.
    assert round(daily["gflops_conv"] / constant["gflops_conv"], 6) == 20
