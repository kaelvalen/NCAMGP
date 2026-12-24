"""Exploratory: does the accuracy ranking change when every model gets the same search budget? (amendment 7)

Learning rate x epochs, 3 seeds, validation only. The main planner study keeps its registered checkpoints;
amendment 9 plans again with the setting that best_settings picks for each model.
Resumable: finished checkpoints are kept. The cell (3e-3, 90) reuses the registered checkpoints.
Usage: uv run python -m src.experiments.equal_budget_sweep --sim heat
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.experiments.clean_accuracy import (
    BURNING,
    STEPS,
    load_split,
    predict,
    scenario_iou,
    tune,
)
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.experiments.train_planning_models import MODELS, OUT, load_config, make_split

RATES, EPOCHS, SEEDS = (1e-3, 3e-3, 1e-2), (90, 180), (42, 43, 44)
REGISTERED = (3e-3, 90)
TWINS = Path(
    "outputs/planning_explore/heat"
)  # leaky_mono.EXPLORE, which cannot be imported here


def checkpoint(sim: str, name: str, lr: float, epochs: int, seed: int) -> Path:
    if (lr, epochs) == REGISTERED:
        root = TWINS if name.startswith("twin") else OUT / sim
        return root / name / f"seed_{seed}" / "best.pt"
    return (
        Path("outputs/planning_sweep")
        / sim
        / name
        / f"lr{lr:g}_ep{epochs}"
        / f"seed_{seed}"
        / "best.pt"
    )


def best_settings(table: pd.DataFrame) -> pd.DataFrame:
    """Amendment 9: highest mean validation PR-AUC; a setting with a diverged seed is out."""
    cells = (
        table.groupby(["model", "lr", "epochs"], sort=False)
        .agg(
            pr_auc=("pr_auc", "mean"),
            iou=("iou", "mean"),
            runs=("seed", "size"),
            diverged=("diverged", "any"),
        )
        .reset_index()
    )
    cells = cells[(cells.runs == len(SEEDS)) & ~cells.diverged]
    return cells.loc[cells.groupby("model", sort=False).pr_auc.idxmax()].set_index(
        "model"
    )


def cell_config(cfg: dict, lr: float, epochs: int) -> dict:
    """The rollout-length curriculum keeps its proportions when training is longer."""
    cfg = copy.deepcopy(cfg)
    train = cfg["training"]
    train["rollout_schedule"] = [
        [start * epochs // train["epochs"], k] for start, k in train["rollout_schedule"]
    ]
    train |= dict(lr=lr, epochs=epochs)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument(
        "--twins",
        action="store_true",
        help="the two exploratory twins instead of the main models",
    )
    args = parser.parse_args()
    models, out = MODELS, Path(f"results/planning/{args.sim}_sweep_exploratory.csv")
    if args.twins:
        from src.experiments.unconstrained_twin import VARIANTS

        models, out = (
            VARIANTS,
            Path(f"results/planning/{args.sim}_sweep_twins_exploratory.csv"),
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    train, val = (
        make_split(cfg, args.sim, s, device, p_t0=p)
        for s, p in (("train", 0.25), ("val", 0.0))
    )
    data = load_split(cfg, args.sim, "val", device)
    truth = data[1][:, 1 : STEPS + 1]
    rows = []
    for name, build in models.items():
        for lr in RATES:
            for epochs in EPOCHS:
                for seed in SEEDS:
                    path, diverged = checkpoint(args.sim, name, lr, epochs, seed), False
                    if (lr, epochs) != REGISTERED:
                        folder = path.parent
                        done = (
                            folder / "done"
                        )  # best.pt alone may come from an interrupted run
                        try:
                            _train_synthetic_generic(
                                build,
                                name,
                                cell_config(cfg, lr, epochs),
                                train,
                                val,
                                folder,
                                device,
                                seed,
                                skip_existing=done.exists(),
                            )
                        except RuntimeError as error:
                            if "Non-finite loss" not in str(error):
                                raise
                            print(error, flush=True)
                            done.write_text("diverged")
                        done.touch()
                        diverged = done.read_text() == "diverged"
                    if diverged:
                        rows.append(
                            dict(
                                model=name,
                                lr=lr,
                                epochs=epochs,
                                seed=seed,
                                diverged=True,
                            )
                        )
                        continue
                    pred, ckpt = predict(build, path, data)
                    threshold = tune(pred, truth)
                    rows.append(
                        dict(
                            model=name,
                            lr=lr,
                            epochs=epochs,
                            seed=seed,
                            diverged=False,
                            best_epoch=ckpt["epoch"],
                            threshold=threshold,
                            iou=float(scenario_iou(pred, truth, threshold).mean()),
                            iou_fixed=float(scenario_iou(pred, truth, BURNING).mean()),
                            pr_auc=average_precision_score(
                                (truth >= BURNING).flatten().cpu(), pred.flatten().cpu()
                            ),
                        )
                    )
                    pd.DataFrame(rows).to_csv(out, index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    print(
        table.groupby(["model", "lr", "epochs"], sort=False)[
            ["iou", "pr_auc", "iou_fixed", "diverged"]
        ]
        .mean()
        .round(4)
        .to_string()
    )
    registered = (
        table[(table.lr == REGISTERED[0]) & (table.epochs == REGISTERED[1])]
        .groupby("model")[["iou", "pr_auc"]]
        .mean()
    )
    ranks = best_settings(table).join(registered, rsuffix="_registered")
    for column in ("pr_auc", "iou"):
        ranks[f"rank_{column}_registered"] = ranks[f"{column}_registered"].rank(
            ascending=False
        )
        ranks[f"rank_{column}"] = ranks[column].rank(ascending=False)
    ranks["iou_behind_best"] = ranks.iou.max() - ranks.iou
    ranks.to_csv(str(out).replace("_exploratory", "_ranking_exploratory"))
    print(ranks.round(4).to_string())


if __name__ == "__main__":
    main()
