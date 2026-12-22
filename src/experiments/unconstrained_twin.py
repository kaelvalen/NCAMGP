"""Exploratory, not pre-registered: where does the monotone model lose accuracy on the second simulator?

Twins of the monotone model with the same structure: the network sets coefficients once, the automaton
runs all steps on accumulated heat. Validation IoU only, 5 seeds, no planner runs.

twin         no sign constraints: spread weights, threshold, moisture and receptivity terms are free.
twin_inputs  as twin, and the network also sees moisture and fuel, which the guarantee forbids.

Trained like the monotone model and 8-fire in heat_val.csv (GPU, bf16, same data, epochs and seeds), so
both can be compared with the twins directly.

The loss is reported as a sequential decomposition, constraints removed in this order:
  1. sign constraints          mono -> twin
  2. inputs hidden from the net   twin -> twin_inputs
  3. remainder                 twin_inputs -> 8-fire: coefficients set once, accumulated heat, hidden state
The shares depend on the order. The cell "sign constraints kept, inputs visible" was not trained, so the
interaction of 1 and 2 is unknown and step 2 is its effect only after the sign constraints are gone.

Added after the run: step 2 came out negative. twin_inputs reaches a lower training loss than twin but a lower
IoU, on training episodes as well as validation ones, so this is not overfitting. A model that sees more
cannot fit worse in principle; the training loss and the IoU disagree. Step 2 is therefore not a measure of what
hiding the inputs costs, and the remainder is not a clean measure of the structure.

Usage: uv run python -m src.experiments.unconstrained_twin
"""

from __future__ import annotations

import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

from src.experiments import exploitation as ex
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
            for raw in (self.head.bias[:9], self.head.bias[10:], self.moisture_raw, self.receptivity_raw):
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
        return out[:, :9] * torch.exp(-(a * moisture + b * moisture**2)), torch.sigmoid(out[:, 9:10]), out[:, 10:11]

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
        return (1 - decay) * fire + burned, fuel - burned, torch.cat([after, hazard + rise], dim=1)

    def rollout(self, static, f0, u0, steps, **kwargs):
        if self.see_fuel:
            static = torch.cat([static, u0], dim=1)
        return super().rollout(static, f0, u0, steps, **kwargs)


VARIANTS = {"twin": UnconstrainedTwin, "twin_inputs": lambda: UnconstrainedTwin(True)}


def decompose(twins: pd.DataFrame) -> None:
    """Validation IoU gained at each step, with a Welch 95% interval over training seeds."""
    root = ex.Path("results/planning")
    iou = pd.concat([pd.read_csv(root / "heat_val.csv"), twins]).groupby("model").iou
    path = ["mono", "twin", "twin_inputs", "fc8"]
    labels = ["sign constraints", "hidden inputs", "remainder"]
    total = iou.mean()["fc8"] - iou.mean()["mono"]
    rows = []
    for label, a, b in zip(labels + ["total"], path[:-1] + ["mono"], path[1:] + ["fc8"]):
        x, y = iou.get_group(a), iou.get_group(b)
        ci = stats.ttest_ind(y, x, equal_var=False).confidence_interval()
        gain = y.mean() - x.mean()
        rows.append(dict(step=label, start=a, end=b, iou_start=x.mean(), iou_end=y.mean(), gain=gain,
                         ci_low=ci.low, ci_high=ci.high, share=gain / total))
    table = pd.DataFrame(rows)
    table.to_csv(root / "heat_twin_decomposition.csv", index=False)
    print(table.round(4).to_string(index=False))


def main() -> None:
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = make_split(cfg, "heat", "train", device, p_t0=0.25)
    val = make_split(cfg, "heat", "val", device)
    rows = []
    for name, build in VARIANTS.items():
        for seed in SEEDS:
            path = _train_synthetic_generic(build, name, cfg, train, val,
                                            EXPLORE / name / f"seed_{seed}", device, seed)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            rows.append(dict(model=name, seed=seed, params=ckpt["param_count"], best_epoch=ckpt["epoch"],
                             **ckpt["val_metrics"]))
    ex._write(ex.Path("results/planning/heat_twin_exploratory.csv"), rows)
    decompose(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
