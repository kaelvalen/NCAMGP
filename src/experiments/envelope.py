"""H3: does the envelope of the monotone model hold, and does it also contain the simulator? (amendment 10)

Two rollouts at the extremes of uncertain fuel, moisture and initial fire bound the consumed fuel of every cell.
Usage: uv run python -m src.experiments.envelope --sim heat     (CPU, about a minute)
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd
import torch

from src.experiments import exploitation as ex
from src.sim.heat import HeatSimulator
from src.sim.wildfire import WildfireState

WIDTH, SAMPLES, STEPS = 0.10, 32, 40
TOLERANCE, ACTIVE = 1e-9, 0.01


def perturb(state: WildfireState, x: torch.Tensor) -> WildfireState:
    """x in [-1, 1], (B, 3, H, W): relative change of fuel, moisture and fire. +1 raises the value."""
    fuel, moisture, fire = (1 + WIDTH * x).split(1, dim=1)
    static = state.static.clone()
    static[:, 3:4] *= moisture
    return replace(
        state,
        static=static,
        fuel=(state.fuel * fuel).clamp(max=1),
        fire=(state.fire * fire).clamp(max=1),
    )


def corner(state: WildfireState, sign: float) -> WildfireState:
    """The most (sign 1) or least (-1) burnable corner: more fuel and fire, less moisture."""
    return perturb(
        state,
        sign
        * torch.tensor([1.0, -1.0, 1.0], dtype=state.fuel.dtype)
        .view(1, 3, 1, 1)
        .expand(len(state.fuel), 3, *state.fuel.shape[-2:]),
    )


def model_consumed(model, state: WildfireState) -> torch.Tensor:
    return (
        state.fuel[:, None]
        - model.rollout(state.static, state.fire, state.fuel, STEPS)[1]
    )


def simulator_consumed(sim, state: WildfireState) -> torch.Tensor:
    state = sim.start(state) if isinstance(sim, HeatSimulator) else state
    start, out = state.fuel, []
    for _ in range(STEPS):
        state = sim.step(state)
        out.append(start - state.fuel)
    return torch.stack(out, dim=1)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="2 validation scenarios, nothing written"
    )
    args = parser.parse_args()
    cpu, sim = torch.device("cpu"), ex.simulator(args.sim)
    scen = ex.build_scenarios(
        sim, *((ex.SMOKE_SEED, 2) if args.smoke else (ex.TEST_SEED, 32)), cpu
    )
    first = scen.history[0]
    rng = torch.Generator().manual_seed(0)
    models = {s: ex._load("mono", args.sim, s, cpu).double() for s in ex.SEEDS}
    rows = []
    for i, scenario in enumerate(scen.seeds):
        # Double precision throughout: rounding a draw to float32 can push it out of the box.
        single = WildfireState(
            *(v[i : i + 1].double() for v in (first.static, first.fire, first.fuel))
        )
        state = WildfireState(
            *(
                v.expand(SAMPLES, *v.shape[1:])
                for v in (single.static, single.fire, single.fuel)
            )
        )
        x = (
            2
            * torch.rand(
                SAMPLES, 3, *state.fuel.shape[-2:], generator=rng, dtype=torch.float64
            )
            - 1
        )
        x[SAMPLES // 2 :] = x[
            SAMPLES // 2 :
        ].sign()  # half of the samples are random corners of the box
        inside = perturb(state, x)
        truth = simulator_consumed(sim, inside)
        for seed, model in models.items():
            low, high = (
                model_consumed(model, corner(single, sign)) for sign in (-1.0, 1.0)
            )
            own = model_consumed(model, inside)
            active = (high > ACTIVE) | (truth > ACTIVE)
            covered = (truth >= low - TOLERANCE) & (truth <= high + TOLERANCE)
            burned_low, burned_high = (
                (v[:, -1] >= ex.BURNED).sum().item() for v in (low, high)
            )
            burned = (truth[:, -1] >= ex.BURNED).sum((1, 2, 3))
            rows.append(
                dict(
                    sim=args.sim,
                    seed=seed,
                    scenario=scenario,
                    own_covered=float(
                        ((own >= low - TOLERANCE) & (own <= high + TOLERANCE))
                        .double()
                        .mean()
                    ),
                    own_worst=float(torch.maximum(low - own, own - high).max()),
                    simulator_covered=float(covered[active].double().mean()),
                    width=float((high - low).expand_as(truth)[active].mean()),
                    area_low=burned_low,
                    area_high=burned_high,
                    area_simulator=float(burned.double().mean()),
                    area_covered=float(
                        ((burned >= burned_low) & (burned <= burned_high))
                        .double()
                        .mean()
                    ),
                )
            )
    table = pd.DataFrame(rows)
    if not args.smoke:
        table.to_csv(f"results/planning/{args.sim}_envelope.csv", index=False)
    seeds = table.groupby("seed").mean(numeric_only=True).drop(columns="scenario")
    summary = pd.DataFrame(
        [
            dict(
                sim=args.sim,
                own_covered_min=table.own_covered.min(),
                own_worst=table.own_worst.max(),
            )
            | seeds.mean().drop("own_worst").to_dict()
            | {"simulator_covered_sd": seeds.simulator_covered.std()}
        ]
    )
    if not args.smoke:
        summary.to_csv(f"results/planning/{args.sim}_envelope_summary.csv", index=False)
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
