"""Exploratory (amendment 11): the +-10% box of the envelope experiment, in the simulator and in 8-fire.

Usage: uv run python -m src.experiments.envelope_corners --sim heat --world simulator
       uv run python -m src.experiments.envelope_corners --sim heat --world fc8 [--tuned]
"""

from __future__ import annotations

import argparse
from itertools import product

import pandas as pd
import torch

from src.experiments import exploitation as ex
from src.experiments.envelope import (
    ACTIVE,
    SAMPLES,
    TOLERANCE,
    model_consumed,
    perturb,
    simulator_consumed,
)
from src.sim.wildfire import WildfireState

# Signs of fuel, moisture and fire. The first two are the extreme corners that bound a monotone model.
CORNERS = [(1, -1, 1), (-1, 1, -1)] + [
    c for c in product((1, -1), repeat=3) if c not in ((1, -1, 1), (-1, 1, -1))
]


def spill(corners: torch.Tensor, draws: torch.Tensor) -> dict:
    """How far draws leave the range spanned by the corner runs. Consumed fuel, (runs, steps, 1, H, W)."""
    low, high = corners.amin(0), corners.amax(0)
    excess = torch.maximum(low - draws, draws - high)
    active = (high > ACTIVE) | (draws > ACTIVE)
    area, bounds = ((v[:, -1] >= ex.BURNED).sum((1, 2, 3)) for v in (draws, corners))
    return dict(
        draws_out=float((excess > TOLERANCE).flatten(1).any(1).double().mean()),
        draws_out_001=float((excess > 0.01).flatten(1).any(1).double().mean()),
        cells_out=float((excess > TOLERANCE)[active].double().mean()),
        cells_out_001=float((excess > 0.01)[active].double().mean()),
        worst=float(excess.max().clamp_min(0)),
        area_low=int(bounds.min()),
        area_high=int(bounds.max()),
        area_out=float(((area < bounds.min()) | (area > bounds.max())).double().mean()),
        area_draws=float(area.double().mean()),
        width=float((high - low)[-1].mean()),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument("--world", choices=["simulator", "fc8"], required=True)
    parser.add_argument("--tuned", action="store_true")
    parser.add_argument(
        "--smoke", action="store_true", help="2 validation scenarios, nothing written"
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = ex.simulator(args.sim)
    scen = ex.build_scenarios(
        sim,
        *((ex.SMOKE_SEED, 2) if args.smoke else (ex.TEST_SEED, 32)),
        torch.device("cpu"),
    )
    first, rng = scen.history[0], torch.Generator().manual_seed(0)
    if args.world == "simulator":  # the monotone model beside it, for its width
        worlds = {("simulator", 0): lambda s: simulator_consumed(sim, s)}
        names, seeds, paths = ("mono",), ex.SEEDS, {}
    else:
        worlds, names, seeds, paths = {}, ("fc8",), ex.SEEDS, {}
        if args.tuned:
            best, seeds = (
                ex.best_settings(
                    pd.read_csv(f"results/planning/{args.sim}_sweep_exploratory.csv")
                ),
                ex.SWEEP_SEEDS,
            )
            paths = {
                s: ex.checkpoint(
                    args.sim, "fc8", best.lr["fc8"], int(best.epochs["fc8"]), s
                )
                for s in seeds
            }
    for name, seed in product(names, seeds):
        model = ex._load(name, args.sim, seed, device, paths.get(seed)).double()
        worlds[name, seed] = lambda s, m=model: model_consumed(m, s)
    rows = []
    for i, scenario in enumerate(scen.seeds):
        single = WildfireState(
            *(v[i : i + 1].double() for v in (first.static, first.fire, first.fuel))
        )

        def expand(n: int) -> WildfireState:
            return WildfireState(
                *(
                    v.expand(n, *v.shape[1:])
                    for v in (single.static, single.fire, single.fuel)
                )
            )

        # The draws of envelope.py: same generator, same order.
        x = (
            2 * torch.rand(SAMPLES, 3, ex.N, ex.N, generator=rng, dtype=torch.float64)
            - 1
        )
        x[SAMPLES // 2 :] = x[SAMPLES // 2 :].sign()
        signs = (
            torch.tensor(CORNERS, dtype=torch.float64)
            .view(-1, 3, 1, 1)
            .expand(-1, 3, ex.N, ex.N)
        )
        states = [perturb(expand(len(v)), v) for v in (signs, x)]
        states = [
            WildfireState(s.static.to(device), s.fire.to(device), s.fuel.to(device))
            for s in states
        ]
        for (world, seed), run in worlds.items():
            corners, draws = (run(s) for s in states)
            for label, used in (("extreme", corners[:2]), ("all 8", corners)):
                rows.append(
                    dict(
                        sim=args.sim,
                        world=world,
                        seed=seed,
                        scenario=scenario,
                        corners=label,
                    )
                    | spill(used, draws)
                )
    table = pd.DataFrame(rows)
    keys = ["sim", "world", "corners"]
    summary = table.drop(columns=["seed", "scenario"]).groupby(keys, sort=False).mean()
    summary["worst"] = table.groupby(keys, sort=False).worst.max()
    if not args.smoke:
        stem = f"results/planning/{args.sim}_corners_{args.world}{'_tuned' if args.tuned else ''}_exploratory"
        table.to_csv(f"{stem}.csv", index=False)
        summary.reset_index().to_csv(f"{stem}_summary.csv", index=False)
    print(summary.T.round(5).to_string())


if __name__ == "__main__":
    main()
