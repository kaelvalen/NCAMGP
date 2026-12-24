"""Exploratory, not pre-registered: the monotone model with heat that leaks away.

Second simulator, validation scenarios only. Leaking heat makes the timing of fire matter: the
monotone-response proof fails (counterexample in the G2 note), so wrong-way responses are counted instead.
Usage: uv run python -m src.experiments.leaky_mono
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from src.experiments import exploitation as ex
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.experiments.train_planning_models import OUT, SEEDS, load_config, make_split
from src.experiments.weather_timing import Worst
from src.models.fc_nca_mono import MonotoneFCNCA, _neighborhood

EXPLORE = Path("outputs/planning_explore/heat")
SCENARIOS, PLANS = 16, 64


class LeakyMono(MonotoneFCNCA):
    """Hidden state: heat E and accumulated hazard A. One extra parameter, the leak.

    peak: a cell burns when its heat reaches a new maximum. With zero leak this is MonotoneFCNCA.
    rate: a cell burns at a rate set by its current heat.
    """

    def __init__(self, form: str) -> None:
        super().__init__()
        self.form = form
        self.leak_raw = torch.nn.Parameter(torch.tensor(-1.0))

    def init_hidden(self, fire: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(fire).repeat(1, 2, 1, 1)

    def _advance(self, rates, fire, fuel, hidden):
        weights, decay, theta = rates
        fuel = fuel.clamp_min(0.0)
        heat, hazard = hidden.split(1, dim=1)
        load = (fuel * torch.exp(hazard.clamp_max(50.0))).clamp_max(1.0)
        a, b = torch.nn.functional.softplus(self.receptivity_raw)
        incoming = (weights * _neighborhood(fire, "constant")).sum(dim=1, keepdim=True)
        heat = (1 - torch.sigmoid(self.leak_raw)) * heat + (
            1 + a * load + b * load**2
        ) * incoming
        level = self._hazard(heat, theta)
        after = torch.maximum(hazard, level) if self.form == "peak" else hazard + level
        burned = fuel * -torch.expm1(hazard - after)
        return (
            (1 - decay) * fire + burned,
            fuel - burned,
            torch.cat([heat, after], dim=1),
        )


def chain(first_cell_fuel: float, leak: float, decay: float) -> list[float]:
    """Fuel burned per cell: peak form on five cells, h(E) = max(E - 0.6, 0), g = kappa = 1."""
    weights = [
        [4, 2, 0, 0, 0],
        [0.5, 4, 2, 0, 0],
        [0, 4, 1, 1, 0],
        [0, 0, 1, 4, 0],
        [0, 0, 0, 4, 4],
    ]
    fuel, fire = [first_cell_fuel, 1.0, 0.5, 0.5, 0.5], [1.0, 0.0, 0.0, 0.0, 0.0]
    heat, hazard, burned = [0.0] * 5, [0.0] * 5, [0.0] * 5
    for _ in range(24):
        heat = [
            (1 - leak) * e + sum(w * f for w, f in zip(row, fire))
            for e, row in zip(heat, weights)
        ]
        after = [max(a, e - 0.6) for a, e in zip(hazard, heat)]
        new = [
            s * (math.exp(-a) - math.exp(-b)) for s, a, b in zip(fuel, hazard, after)
        ]
        fire = [(1 - decay) * f + d for f, d in zip(fire, new)]
        hazard, burned = after, [b + d for b, d in zip(burned, new)]
    return burned


def response(before: torch.Tensor, after: torch.Tensor, mask: torch.Tensor) -> dict:
    """How often plans raise burning outside their own cells. Inputs: consumed fuel per plan."""
    more = ((after >= ex.BURNED) & ~mask).sum((1, 2, 3)) - (
        (before >= ex.BURNED) & ~mask
    ).sum((1, 2, 3))
    change = (after - before) * ~mask
    extra = change.amax((1, 2, 3))
    return dict(
        plans=len(mask),
        share_more_cells=float((more > 0).float().mean()),
        max_more_cells=int(more.max()),
        share_more_fuel=float((change.sum((1, 2, 3)) > 1e-3).float().mean()),
        share_cell_plus_005=float((extra > 0.05).float().mean()),
        max_cell_increase=float(extra.max()),
    )


@torch.no_grad()
def wrong_way(
    rollout, scen, treatment: str, ratio: float, plans=None, search: bool = True
) -> dict:
    """Random plans, then a 1,000-evaluation search for plans that make more cells burn."""
    device = scen.static.device
    if plans is None:
        plans = torch.rand(
            len(scen) * PLANS, 12, generator=torch.Generator().manual_seed(0)
        ).to(device)
    plans = plans.reshape(-1, 12)
    idx = torch.arange(len(scen), device=device).repeat_interleave(
        len(plans) // len(scen)
    )
    mask = ex.rasterize(plans, scen.eligible[idx])
    base = rollout(torch.arange(len(scen), device=device), scen.eligible & False, 1.0)[
        idx
    ]
    after = torch.cat(
        [rollout(i, m, ratio) for i, m in zip(idx.split(512), mask.split(512))]
    )
    found = dict(treatment=treatment) | response(base, after, mask)
    if not search:
        return found | dict(searched_worst_mean="", searched_worst_max="")
    score = Worst(rollout, scen, ratio)
    worst = ex.optimize(score, scen.seeds, gens=40)["p"] * score.a0
    return found | dict(
        searched_worst_mean=float(worst.mean()),
        searched_worst_max=round(float(worst.max())),
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    train = make_split(cfg, "heat", "train", device, p_t0=0.25)
    val = make_split(cfg, "heat", "val", device)
    sim = ex.simulator("heat")
    scen = ex.build_scenarios(sim, cfg["data"]["val_seed_offset"], SCENARIOS, device)
    chains = [
        dict(leak=leak, decay=decay, first_cell_fuel=fuel)
        | {f"cell{i + 1}": v for i, v in enumerate(chain(fuel, leak, decay))}
        for leak, decay in ((0.35, 0.32), (0.0, 0.32), (0.35, 0.0))
        for fuel in (1.0, 0.3)
    ]
    ex._write(Path("results/planning/leaky_chain.csv"), chains)
    rows = []

    def add(name: str, seed, rollout, iou="", leak="") -> None:
        for treatment, ratio in ex.RATIOS.items():
            rows.append(
                dict(model=name, seed=seed, val_iou=iou, leak=leak)
                | wrong_way(rollout, scen, treatment, ratio)
            )
            print(rows[-1], flush=True)

    add("simulator", "", ex.simulator_rollout(sim, scen))
    for name in ("leaky_peak", "leaky_rate", "mono", "fc8"):
        for seed in SEEDS:
            if name.startswith("leaky"):
                form = name.split("_")[1]
                path = _train_synthetic_generic(
                    lambda: LeakyMono(form),
                    name,
                    cfg,
                    train,
                    val,
                    EXPLORE / name / f"seed_{seed}",
                    device,
                    seed,
                )
                model = LeakyMono(form).to(device).eval()
            else:
                path = OUT / "heat" / name / f"seed_{seed}" / "best.pt"
                model = ex._load(name, "heat", seed, device)
            ckpt = torch.load(path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            leak = (
                float(torch.sigmoid(model.leak_raw))
                if hasattr(model, "leak_raw")
                else ""
            )
            add(
                name,
                seed,
                ex.model_rollout(model, scen),
                ckpt["val_metrics"]["iou"],
                leak,
            )
    ex._write(Path("results/planning/heat_leaky_mono_exploratory.csv"), rows)


if __name__ == "__main__":
    main()
