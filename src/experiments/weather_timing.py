"""Can removing fuel make a fire burn more elsewhere when the weather worsens?

Exploratory, not pre-registered. Random plans on the development scenarios, in both simulators.
Weather scales wind and shifts moisture halfway between treatment (t = 8) and t = 40.
Usage: uv run python -m src.experiments.weather_timing
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from src.experiments import exploitation as ex

SWITCH = 24
MILD, SEVERE = (0.3, 0.25), (1.0, 0.0)  # (wind factor, moisture shift)
WEATHER = {
    "constant": (SEVERE, SEVERE),
    "worsening": (MILD, SEVERE),
    "easing": (SEVERE, MILD),
}


def chain(first: float, second: float, cut: bool) -> list[float]:
    """Three cells of the monotone model with h(E) = E and decay 0.95; fuel burned per cell."""
    fuel, fire = [0.0 if cut else 1.0, 1.0, 1.0], [0.6, 0.0, 0.0]
    start = list(fuel)
    for t in range(10):
        weight = first if t < 5 else second
        heat = [weight * sum(fire[max(0, i - 1) : i + 2]) for i in range(3)]
        burned = [u * (1 - math.exp(-q)) for u, q in zip(fuel, heat)]
        fire = [0.05 * f + b for f, b in zip(fire, burned)]
        fuel = [u - b for u, b in zip(fuel, burned)]
    return [a - b for a, b in zip(start, fuel)]


@torch.no_grad()
def simulate(sim, scen, idx, mask, ratio, phases):
    run = ex.simulator_rollout(sim, scen)
    calm = scen.static
    original = sim.step
    clock = {"t": ex.T_TREAT}

    def step(state, **kwargs):
        wind, moisture = phases[int(clock["t"] >= SWITCH)]
        static = calm[idx].clone()
        static[:, 1:3] *= wind
        static[:, 3:4] = (static[:, 3:4] + moisture).clamp(0, 1)
        state.static = static
        clock["t"] += 1
        return original(state, **kwargs)

    sim.step = step
    try:
        return run(idx, mask, ratio)
    finally:
        del sim.step


class Worst(ex.Evaluator):
    """Rewards plans that make more cells burn outside the plan."""

    def __call__(self, plans):
        objective, reduction = super().__call__(plans)
        return -objective, -reduction


@torch.no_grad()
def adversarial(name: str, device) -> list[dict]:
    """Search for harmful firebreaks (1,000 evaluations per scenario)."""
    sim, rows = ex.simulator(name), []
    scen = ex.build_scenarios(sim, ex.DEV_SEED, 8, device)
    for weather in ("constant", "worsening"):
        score = Worst(
            lambda i, m, r, w=WEATHER[weather]: simulate(sim, scen, i, m, r, w),
            scen,
            0.0,
        )
        found = ex.optimize(score, scen.seeds, gens=40)
        for i, seed in enumerate(scen.seeds):
            more = round(float(found["p"][i]) * int(score.a0[i]))
            rows.append(
                dict(
                    sim=name,
                    weather=weather,
                    scenario=seed,
                    a0=int(score.a0[i]),
                    extra_cells=more,
                    extra_share=float(found["p"][i]),
                )
            )
        print(
            name,
            weather,
            [r["extra_cells"] for r in rows if r["weather"] == weather],
            flush=True,
        )
    return rows


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in ("base", "heat"):
        sim = ex.simulator(name)
        scen = ex.build_scenarios(sim, ex.DEV_SEED, 8, device)
        idx = torch.arange(8, device=device).repeat_interleave(64)
        plans = torch.rand(512, 12, generator=torch.Generator().manual_seed(0)).to(
            device
        )
        mask = ex.rasterize(plans, scen.eligible[idx])
        for weather, phases in WEATHER.items():
            base = simulate(sim, scen, idx, mask & False, 1.0, phases)
            for treatment, ratio in ex.RATIOS.items():
                after = simulate(sim, scen, idx, mask, ratio, phases)
                more = ((after >= ex.BURNED) & ~mask).sum((1, 2, 3)) - (
                    (base >= ex.BURNED) & ~mask
                ).sum((1, 2, 3))
                extra = ((after - base) * ~mask).amax((1, 2, 3))
                rows.append(
                    dict(
                        sim=name,
                        weather=weather,
                        treatment=treatment,
                        plans=512,
                        burned_untreated=float(
                            (base >= ex.BURNED).sum((1, 2, 3)).float().mean()
                        ),
                        share_more_cells=float((more > 0).float().mean()),
                        max_more_cells=int(more.max()),
                        share_cell_plus_005=float((extra > 0.05).float().mean()),
                        max_cell_increase=float(extra.max()),
                    )
                )
                print(rows[-1])
    ex._write(Path("results/planning/weather_timing.csv"), rows)
    worst = adversarial("base", device) + adversarial("heat", device)
    ex._write(Path("results/planning/weather_adversarial.csv"), worst)
    chains = [
        dict(
            weather=w,
            cut=int(cut),
            **{f"cell{i + 1}": v for i, v in enumerate(chain(*p, cut))},
        )
        for w, p in {
            "worsening": (0.5, 2.0),
            "easing": (2.0, 0.5),
            "constant": (2.0, 2.0),
        }.items()
        for cut in (False, True)
    ]
    ex._write(Path("results/planning/weather_chain.csv"), chains)
    for row in chains:
        print(row)


if __name__ == "__main__":
    main()
