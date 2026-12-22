"""Exploratory, not pre-registered: where does the monotone model lose accuracy on the second simulator?

Twins of the monotone model with the same structure: the network sets coefficients once, the automaton
runs all steps on accumulated heat. Validation IoU only, 5 seeds, no planner runs.

twin         no sign constraints: spread weights, threshold, moisture and receptivity terms are free.
twin_inputs  as twin, and the network also sees moisture and fuel, which the guarantee forbids.
mono_cpu     the monotone model itself, retrained here because the CPU trains without bf16.

Reading, fixed before the run, with share = (twin - mono_cpu) / (8-fire - mono), 8-fire at 0.714:
near 0 means the loss comes from what all three share (coefficients set once, accumulated heat), near 1 that
it comes from the constraints. Between twin and twin_inputs, the sign constraints are separated from
the hidden inputs. Fuel stays nonnegative and nonincreasing in all of them, as in 8-fire.

Usage: python -m src.experiments.unconstrained_twin --seed 42   (one per seed, CPU)
       python -m src.experiments.unconstrained_twin             (collects the table)
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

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


VARIANTS = {"mono_cpu": MonotoneFCNCA, "twin": UnconstrainedTwin, "twin_inputs": lambda: UnconstrainedTwin(True)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.seed is not None:
        cfg, cpu = load_config(), torch.device("cpu")
        train = make_split(cfg, "heat", "train", cpu, p_t0=0.25)
        val = make_split(cfg, "heat", "val", cpu)
        for name, build in VARIANTS.items():
            _train_synthetic_generic(build, name, cfg, train, val,
                                     EXPLORE / name / f"seed_{args.seed}", cpu, args.seed)
        return
    rows = []
    for name in VARIANTS:
        for seed in SEEDS:
            ckpt = torch.load(EXPLORE / name / f"seed_{seed}" / "best.pt", weights_only=False)
            rows.append(dict(model=name, seed=seed, params=ckpt["param_count"], best_epoch=ckpt["epoch"],
                             **ckpt["val_metrics"]))
    ex._write(ex.Path("results/planning/heat_twin_exploratory.csv"), rows)


if __name__ == "__main__":
    main()
