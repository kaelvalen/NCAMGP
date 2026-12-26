"""Exploratory: a planner without a model. One line of three strips across the wind, ahead of the fire.

The rule was fixed before its result was read and has no tuned constant: the line is centered on the fire,
perpendicular to the mean wind over the burning cells, 5 cells ahead of the front (the first distance at which
a strip of width 3 clears the 3-cell margin around the fire). Same scenarios, budget and scoring as the main run.
Usage: uv run python -m src.experiments.rule_baseline     (CPU, about a minute)
"""

import math
from pathlib import Path

import pandas as pd
import torch

from src.experiments.exploitation import (
    RATIOS,
    TEST_SEED,
    Evaluator,
    build_scenarios,
    simulator,
    simulator_rollout,
)

AHEAD, LENGTH = 5, 16  # cells; 16 is the longest strip a plan can hold


def rule_plans(static: torch.Tensor, fire: torch.Tensor) -> torch.Tensor:
    """(S, 4, N, N) maps and (S, 1, N, N) fire -> (S, 12) plans in the planner's own parametrization."""
    plans = []
    for maps, burning in zip(static, fire[:, 0] >= 0.05):
        cells = burning.nonzero().float()  # (y, x)
        wind = torch.stack([maps[2][burning].mean(), maps[1][burning].mean()])
        ahead = wind / wind.norm().clamp_min(1e-6)
        side = torch.stack([ahead[1], -ahead[0]])
        center = cells.mean(0)
        front = ((cells - center) @ ahead).max() + AHEAD
        angle = (torch.atan2(side[0], side[1]) / math.pi) % 1.0
        # the middle strip comes first, because the budget cuts the last one
        for k in (0, -1, 1):
            y, x = center + front * ahead + k * LENGTH * side
            plans += [(y - 4) / 56, (x - 4) / 56, angle, torch.tensor(1.0)]
    return torch.stack(plans).view(len(static), 12).clamp(0, 1)


@torch.no_grad()
def main() -> None:
    rows = []
    for name in ("base", "heat"):
        sim = simulator(name)
        scen = build_scenarios(sim, TEST_SEED, 32, torch.device("cpu"))
        plans = rule_plans(scen.static, scen.history[-1].fire)
        run = pd.read_csv(f"results/planning/{name}_exploitation.csv")
        for treatment, ratio in RATIOS.items():
            score = Evaluator(simulator_rollout(sim, scen), scen, ratio)
            realized = score(plans[:, None])[1][:, 0]
            for seed, r in zip(scen.seeds, realized.tolist()):
                part = run[(run.treatment == treatment) & (run.scenario == seed)]
                rows.append(
                    dict(
                        sim=name,
                        treatment=treatment,
                        scenario=seed,
                        realized=r,
                        regret=part.oracle.iloc[0] - r,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(Path("results/planning/rule_baseline_exploratory.csv"), index=False)
    both = df.assign(treatment="both")
    table = pd.concat([df, both]).groupby(["sim", "treatment"])[["realized", "regret"]]
    out = table.mean().reset_index()
    out.to_csv("results/planning/rule_baseline_summary_exploratory.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
