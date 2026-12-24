"""How often does a treatment make more burn elsewhere, in the simulator and in the models?

Descriptive (amendments 5 and 6). Run after exploitation.py.
Usage: uv run python -m src.experiments.simulator_wrong_way --sim heat
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from src.experiments import exploitation as ex
from src.experiments.leaky_mono import response, wrong_way


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model and treatment, and over both: mean share over seeds and plans, largest count."""
    rows = pd.concat([rows, rows.assign(treatment="both")])
    for column in ("searched_worst_mean", "searched_worst_max"):
        rows[column] = pd.to_numeric(rows[column])
    return rows.groupby(["model", "treatment"], as_index=False, sort=False).agg(
        share_more_cells=("share_more_cells", "mean"),
        share_cell_plus_005=("share_cell_plus_005", "mean"),
        max_more_cells=("max_more_cells", "max"),
        searched_worst_max=("searched_worst_max", "max"),
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="read the pipeline-check plans"
    )
    parser.add_argument(
        "--tuned",
        action="store_true",
        help="only the models, with the checkpoints of amendment 9",
    )
    args = parser.parse_args()
    tag, first, count = (
        ("_smoke", ex.SMOKE_SEED, 1) if args.smoke else ("", ex.TEST_SEED, 32)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = ex.simulator(args.sim)
    scen = ex.build_scenarios(sim, first, count, device)
    rollout = ex.simulator_rollout(sim, scen)
    every = torch.arange(len(scen), device=device)
    base = rollout(every, scen.eligible & False, 1.0)

    # Same generator as ex.optimize, so these are the 64 random plans of the main run.
    random = torch.stack(
        [
            torch.rand(ex.N_RANDOM, 12, generator=torch.Generator().manual_seed(s))[:64]
            for s in scen.seeds
        ]
    )
    saved = (
        {}
        if args.tuned
        else torch.load(ex.OUT / args.sim / f"plans{tag}.pt", weights_only=True)
    )
    rows = []
    for treatment, ratio in {} if args.tuned else ex.RATIOS.items():
        sources: dict[str, list] = {"random": [random]}
        for (
            key,
            plans,
        ) in saved.items():  # "oracle/<treatment>" or "<model>/<seed>/<treatment>"
            if key.endswith("/" + treatment):
                sources.setdefault(key.split("/")[0], []).append(plans[:, None])
        for source, parts in sources.items():
            plans = torch.cat(parts, dim=1).to(device)
            idx = every.repeat_interleave(plans.shape[1])
            mask = ex.rasterize(plans.flatten(0, 1), scen.eligible[idx])
            after = torch.cat(
                [
                    rollout(i, m, ratio)
                    for i, m in zip(idx.split(ex.MAX_CELLS), mask.split(ex.MAX_CELLS))
                ]
            )
            rows.append(
                dict(sim=args.sim, treatment=treatment, source=source)
                | response(base[idx], after, mask)
            )
            print(rows[-1], flush=True)
    if rows:
        ex._write(
            Path(f"results/planning/{args.sim}_simulator_wrong_way{tag}.csv"), rows
        )

    # Amendment 6: the same random plans inside each model, and a search for harmful plans.
    worlds = [("simulator", "", rollout)]
    if args.tuned:
        tag = "_tuned"
        best = ex.best_settings(
            pd.read_csv(f"results/planning/{args.sim}_sweep_exploratory.csv")
        )
    for name in ("mono", "fc8", "unc", "unet") + (
        () if args.tuned else ("unet_ph", "unet_tt")
    ):
        for seed in (42,) if args.smoke else ex.SWEEP_SEEDS if args.tuned else ex.SEEDS:
            path = (
                ex.checkpoint(
                    args.sim, name, best.lr[name], int(best.epochs[name]), seed
                )
                if args.tuned
                else None
            )
            model = ex._load(
                "unet" if name == "unet_ph" else name, args.sim, seed, device, path
            )
            worlds.append(
                (name, seed, ex.model_rollout(model, scen, name == "unet_ph"))
            )
    rows = []
    for name, seed, world in worlds:
        for treatment, ratio in ex.RATIOS.items():
            search = name in ("simulator", "mono", "fc8")
            rows.append(
                dict(sim=args.sim, model=name, seed=seed)
                | wrong_way(world, scen, treatment, ratio, random.to(device), search)
            )
            print(rows[-1], flush=True)
    ex._write(Path(f"results/planning/{args.sim}_model_wrong_way{tag}.csv"), rows)
    summarize(pd.DataFrame(rows)).to_csv(
        f"results/planning/{args.sim}_model_wrong_way_summary{tag}.csv", index=False
    )


if __name__ == "__main__":
    main()
