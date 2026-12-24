"""Exploratory, not pre-registered: where does the monotone model lose accuracy on the second simulator?

Twins of the monotone model with the same structure: the network sets coefficients once, the automaton
runs all steps on accumulated heat. Validation IoU only, 5 seeds, no planner runs.

twin         no sign constraints: spread weights, threshold, moisture and receptivity terms are free.
twin_inputs  as twin, and the network also sees moisture and fuel, which the guarantee forbids.

Trained like the monotone model and 8-fire in heat_val.csv (GPU, bf16, same data, epochs and seeds), so
both can be compared with the twins directly.

The loss is reported as a sequential decomposition. Removal order: sign constraints first (mono -> twin), then
structure and hidden inputs together (twin -> 8-fire). The shares depend on this order. The cell "sign constraints
kept, inputs visible" was not trained, so the interaction is unknown.

twin_inputs is a side note. At a fixed threshold of 0.15 its IoU falls far below that of twin. twin_checks.py shows
why: its fire loss is lower and its PR-AUC about the same, but its best threshold is higher.

Usage: uv run python -m src.experiments.unconstrained_twin [--tuned]
"""

from __future__ import annotations

import sys

import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import average_precision_score

from src.experiments import exploitation as ex
from src.experiments.clean_accuracy import (
    BURNING,
    STEPS,
    load_split,
    predict,
    scenario_iou,
    tune,
)
from src.experiments.equal_budget_sweep import best_settings
from src.experiments.leaky_mono import EXPLORE
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.experiments.train_planning_models import SEEDS, load_config, make_split
from src.models.fc_nca_mono import MonotoneFCNCA, _neighborhood


class UnconstrainedTwin(MonotoneFCNCA):
    """Hidden state: heat E (may fall) and accumulated hazard, which gives the load before burning."""

    def __init__(self, see_fuel: bool = False) -> None:
        super().__init__()
        self.see_fuel = see_fuel
        if see_fuel:
            self.mlp[0] = torch.nn.Conv2d(13, self.mlp[0].out_channels, 1)
        with torch.no_grad():  # start from the same coefficients as the monotone model
            for raw in (
                self.head.bias[:9],
                self.head.bias[10:],
                self.moisture_raw,
                self.receptivity_raw,
            ):
                raw.copy_(F.softplus(raw))

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(fire).repeat(1, 2, 1, 1)

    def rates(self, static):
        z, wind, moisture = static[:, 0:1], static[:, 1:3], static[:, 3:4]
        inputs = [10.0 * (z - _neighborhood(z, "replicate")), wind]
        if self.see_fuel:
            inputs.append(static[:, 3:5])
        out = self.head(self.mlp(torch.cat(inputs, dim=1))).to(static.dtype)
        a, b = self.moisture_raw
        return (
            out[:, :9] * torch.exp(-(a * moisture + b * moisture**2)),
            torch.sigmoid(out[:, 9:10]),
            out[:, 10:11],
        )

    def _advance(self, rates, fire, fuel, hidden):
        weights, decay, theta = rates
        fuel = fuel.clamp_min(0.0)
        heat, hazard = hidden.split(1, dim=1)
        load = (fuel * torch.exp(hazard.clamp_max(50.0))).clamp_max(1.0)
        a, b = self.receptivity_raw
        incoming = (weights * _neighborhood(fire, "constant")).sum(dim=1, keepdim=True)
        after = heat + (1.0 + a * load + b * load**2) * incoming
        # Falling heat burns nothing; without this, fuel would grow back.
        rise = (self._hazard(after, theta) - self._hazard(heat, theta)).clamp_min(0.0)
        burned = fuel * -torch.expm1(-rise)
        return (
            (1 - decay) * fire + burned,
            fuel - burned,
            torch.cat([after, hazard + rise], dim=1),
        )

    def rollout(self, static, f0, u0, steps, **kwargs):
        if self.see_fuel:
            static = torch.cat([static, u0], dim=1)
        return super().rollout(static, f0, u0, steps, **kwargs)


VARIANTS = {"twin": UnconstrainedTwin, "twin_inputs": lambda: UnconstrainedTwin(True)}


def score_twins() -> pd.DataFrame:
    """The twins scored like every other model: threshold tuned per checkpoint, single precision."""
    val = load_split(load_config(), "heat", "val", torch.device("cpu"))
    truth, rows = val[1][:, 1 : STEPS + 1], []
    for name, build in VARIANTS.items():
        for seed in SEEDS:
            pred = predict(build, EXPLORE / name / f"seed_{seed}" / "best.pt", val)[0]
            threshold = tune(pred, truth)
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    threshold=threshold,
                    iou=float(scenario_iou(pred, truth, threshold).mean()),
                    iou_fixed=float(scenario_iou(pred, truth, BURNING).mean()),
                    pr_auc=average_precision_score(
                        (truth >= BURNING).flatten(), pred.flatten()
                    ),
                )
            )
    return pd.DataFrame(rows)


def decompose(scores: pd.DataFrame, out: str) -> None:
    """Gain at each step on validation, with a Welch 95% interval over training seeds."""
    scores = scores.groupby("model")
    steps = [
        ("sign constraints", "mono", "twin"),
        ("structure and inputs", "twin", "fc8"),
        ("total", "mono", "fc8"),
        ("side note: inputs shown to the network", "twin", "twin_inputs"),
    ]
    rows = []
    for metric in ("iou", "pr_auc", "iou_fixed"):
        for label, a, b in steps:
            x, y = (scores[metric].get_group(m) for m in (a, b))
            ci = stats.ttest_ind(y, x, equal_var=False).confidence_interval()
            rows.append(
                dict(
                    metric=metric,
                    step=label,
                    start=a,
                    end=b,
                    value_start=x.mean(),
                    value_end=y.mean(),
                    gain=y.mean() - x.mean(),
                    ci_low=ci.low,
                    ci_high=ci.high,
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(ex.Path("results/planning") / out, index=False)
    print(table.round(4).to_string(index=False))


def decompose_tuned() -> None:
    """Amendment 9: every model at its best setting of the sweep, 3 seeds."""
    root = ex.Path("results/planning")
    sweep = pd.concat(
        [pd.read_csv(root / f"heat_sweep{t}_exploratory.csv") for t in ("", "_twins")]
    )
    best = best_settings(sweep)
    print(best.round(4).to_string())
    chosen = sweep.set_index(["model", "lr", "epochs"]).loc[
        [(m, r.lr, r.epochs) for m, r in best.iterrows()]
    ]
    decompose(chosen.reset_index(), "heat_twin_decomposition_tuned.csv")


def main() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = make_split(cfg, "heat", "train", device, p_t0=0.25)
    val = make_split(cfg, "heat", "val", device)
    rows = []
    for name, build in VARIANTS.items():
        for seed in SEEDS:
            path = _train_synthetic_generic(
                build,
                name,
                cfg,
                train,
                val,
                EXPLORE / name / f"seed_{seed}",
                device,
                seed,
            )
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    params=ckpt["param_count"],
                    best_epoch=ckpt["epoch"],
                    **ckpt["val_metrics"],
                )
            )
    ex._write(ex.Path("results/planning/heat_twin_exploratory.csv"), rows)
    others = (
        pd.read_csv("results/planning/heat_clean_val.csv")
        .groupby(["model", "seed"], as_index=False)
        .mean()
    )
    decompose(pd.concat([others, score_twins()]), "heat_twin_decomposition.csv")


if __name__ == "__main__":
    decompose_tuned() if "--tuned" in sys.argv else main()
