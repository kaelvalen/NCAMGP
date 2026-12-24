"""Do the planner results depend on what counts as a burned cell? (amendment 7)

Scores the plans of the main run again with other cut-offs on consumed fuel, and with total consumed fuel,
which has no cut-off. The plans stay those found with the registered cut-off of 0.1.
Usage: uv run python -m src.experiments.burned_threshold --sim heat
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from src.experiments import exploitation as ex
from src.experiments.exploitation_stats import hypotheses

CUTOFFS = (0.05, 0.1, 0.2, 0.3, "fuel")


@torch.no_grad()
def reduction(
    rollout: ex.Rollout, scen: ex.Scenarios, plans: torch.Tensor, ratio: float
) -> dict:
    """Reduction outside the plan, as a fraction of the untreated burn, per cut-off and scenario."""
    every = torch.arange(len(scen), device=plans.device)
    mask = ex.rasterize(plans, scen.eligible)
    before, after = rollout(every, mask & False, 1.0), rollout(every, mask, ratio)
    out = {}
    for cut in CUTOFFS:
        a, b = (
            (before, after)
            if cut == "fuel"
            else ((before >= cut).float(), (after >= cut).float())
        )
        out[cut] = ((a - b) * ~mask).sum((1, 2, 3)) / a.sum((1, 2, 3)).clamp_min(1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = ex.simulator(args.sim)
    scen = ex.build_scenarios(sim, ex.TEST_SEED, 32, device)
    truth = ex.simulator_rollout(sim, scen)
    saved = {
        k: v.to(device)
        for k, v in torch.load(
            ex.OUT / args.sim / "plans.pt", weights_only=True
        ).items()
    }
    oracle = {
        t: reduction(truth, scen, saved[f"oracle/{t}"], r) for t, r in ex.RATIOS.items()
    }
    rows = []
    for key, plans in saved.items():
        if key.startswith("oracle"):
            continue
        name, seed, treatment = key.split("/")
        ratio = ex.RATIOS[treatment]
        model = ex._load(
            "unet" if name == "unet_ph" else name, args.sim, int(seed), device
        )
        promised = reduction(
            ex.model_rollout(model, scen, name == "unet_ph"), scen, plans, ratio
        )
        realized = reduction(truth, scen, plans, ratio)
        for cut in CUTOFFS:
            for i, scenario in enumerate(scen.seeds):
                p, r, best = (
                    float(x[cut][i]) for x in (promised, realized, oracle[treatment])
                )
                rows.append(
                    dict(
                        cutoff=cut,
                        model=name,
                        seed=int(seed),
                        treatment=treatment,
                        scenario=scenario,
                        promised=p,
                        realized=r,
                        gap=p - r,
                        regret=best - r,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(f"results/planning/{args.sim}_burned_threshold.csv", index=False)
    tests = pd.concat(
        [
            hypotheses(part).assign(cutoff=cut)
            for cut, part in table.groupby("cutoff", sort=False)
        ]
    )
    tests.to_csv(
        f"results/planning/{args.sim}_burned_threshold_hypotheses.csv", index=False
    )
    print(tests[tests.treatment == "both"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
