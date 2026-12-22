import torch

from src.experiments.planning_compute import ElementwiseCounter


def test_counts_pointwise_reductions_and_pooling():
    x = torch.rand(1, 1, 4, 4)
    with ElementwiseCounter() as counter:
        (x * 2 + 1).sum()  # 16 + 16 + 16
        torch.nn.functional.max_pool2d(x, 3, stride=1, padding=1)  # 16 cells, 9 each
    assert counter.total == 48 + 144
