"""Offline tests for paired significance helpers used by the WSTS benchmark."""

import numpy as np
import torch

from src.experiments.significance import (
    group_metrics,
    paired_bootstrap_ci,
    paired_wilcoxon_p,
    significance_rows,
)


def test_bootstrap_ci_brackets_a_constant_shift():
    rng = np.random.default_rng(0)
    b = rng.normal(0.5, 0.1, size=25)
    a = b + 0.03
    mean, lo, hi = paired_bootstrap_ci(a, b, n_resamples=2000, seed=1)
    assert abs(mean - 0.03) < 1e-9
    assert lo - 1e-9 <= 0.03 <= hi + 1e-9


def test_bootstrap_ci_covers_zero_for_noise():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 40), rng.normal(0, 1, 40)
    _, lo, hi = paired_bootstrap_ci(a, b, n_resamples=4000, seed=3)
    assert lo < 0 < hi


def test_wilcoxon_detects_consistent_gain_and_ignores_ties():
    b = np.linspace(0.1, 0.9, 25)
    assert paired_wilcoxon_p(b + 0.02 + 0.001 * np.arange(25), b) < 0.001
    assert paired_wilcoxon_p(b, b) == 1.0


def test_group_metrics_pools_windows_of_the_same_fire():
    preds = torch.zeros(3, 1, 1, 2, 2)
    tgts = torch.zeros(3, 1, 1, 2, 2)
    valids = torch.ones(3, 1, 1, 2, 2, dtype=torch.bool)
    tgts[:, 0, 0, 0, 0] = 1
    preds[0, 0, 0, 0, 0] = 0.9  # fire 7, window 0: hit
    preds[1, 0, 0, 0, 1] = 0.9  # fire 7, window 1: miss + false alarm
    preds[2, 0, 0, 0, 0] = 0.9  # fire 9: hit
    out = group_metrics(preds, tgts, valids, np.array([7, 7, 9]), threshold=0.5)
    assert set(out) == {7, 9}
    assert (
        abs(out[7]["iou"] - 1 / 3) < 1e-9
    )  # tp=1, fp=1, fn=1 pooled over both windows
    assert out[9]["iou"] == 1.0


def test_significance_rows_average_seeds_before_pairing():
    groups = [0, 1, 2, 3, 4, 5]
    fc = [
        {g: {"iou": 0.6 + 0.01 * g} for g in groups},
        {g: {"iou": 0.62 + 0.01 * g} for g in groups},
    ]
    base = [
        {g: {"iou": 0.5 + 0.01 * g} for g in groups},
        {g: {"iou": 0.5 + 0.01 * g} for g in groups},
    ]
    rows = significance_rows(
        {"fc_nca": fc, "unet": base}, [("fc_nca", "unet")], ["iou"], n_resamples=500
    )
    assert len(rows) == 1
    assert rows[0]["n"] == 6
    assert abs(rows[0]["mean_diff"] - 0.11) < 1e-9
