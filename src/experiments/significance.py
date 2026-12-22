"""Paired significance helpers: per-fire pooling, Wilcoxon signed-rank, paired bootstrap CIs."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

from src.experiments.ndws_benchmark import compute_masked_binary_metrics


def group_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    valids: torch.Tensor,
    groups: np.ndarray,
    threshold: float,
) -> Dict[int, Dict[str, float]]:
    """Pool every window of a group (e.g. one fire) and score it once over all its valid pixels."""
    out: Dict[int, Dict[str, float]] = {}
    for g in np.unique(groups):
        idx = torch.from_numpy(np.nonzero(groups == g)[0])
        out[int(g)] = compute_masked_binary_metrics(
            preds[idx], targets[idx], valids[idx], threshold=threshold
        )
    return out


def paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value of a - b; 1.0 when every difference is zero."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Mean of a - b with a percentile bootstrap CI from resampling the pairs."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_resamples, d.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def significance_rows(
    per_seed_scores: Dict[str, List[Dict[int, Dict[str, float]]]],
    comparisons: Sequence[Tuple[str, str]],
    metrics: Sequence[str],
    n_resamples: int = 10_000,
    seed: int = 0,
) -> List[dict]:
    """Average each group's score over seeds, then pair groups between two models.

    per_seed_scores[model] is a list (one entry per seed) of {group: {metric: value}}.
    """
    rows = []
    for ours, base in comparisons:
        groups = sorted(
            set.intersection(
                *(set(s) for s in per_seed_scores[ours] + per_seed_scores[base])
            )
        )
        for metric in metrics:
            a = np.array(
                [np.mean([s[g][metric] for s in per_seed_scores[ours]]) for g in groups]
            )
            b = np.array(
                [np.mean([s[g][metric] for s in per_seed_scores[base]]) for g in groups]
            )
            mean, lo, hi = paired_bootstrap_ci(a, b, n_resamples=n_resamples, seed=seed)
            rows.append(
                {
                    "model": ours,
                    "baseline": base,
                    "metric": metric,
                    "n": len(groups),
                    "mean_model": float(a.mean()),
                    "mean_baseline": float(b.mean()),
                    "mean_diff": mean,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "wilcoxon_p": paired_wilcoxon_p(a, b),
                    "wins": int((a > b).sum()),
                }
            )
    return rows
