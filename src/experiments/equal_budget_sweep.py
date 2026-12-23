"""Exploratory: does the accuracy ranking change when every model gets the same search budget? (amendment 7)

Learning rate x epochs, 3 seeds, validation only. The planner study keeps its registered checkpoints.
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

from src.experiments.clean_accuracy import BURNING, STEPS, load_split, predict, scenario_iou, tune
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.experiments.train_planning_models import MODELS, OUT, load_config, make_split

RATES, EPOCHS, SEEDS = (1e-3, 3e-3, 1e-2), (90, 180), (42, 43, 44)
REGISTERED = (3e-3, 90)


def cell_config(cfg: dict, lr: float, epochs: int) -> dict:
    """The rollout-length curriculum keeps its proportions when training is longer."""
    cfg = copy.deepcopy(cfg)
    train = cfg["training"]
    train["rollout_schedule"] = [[start * epochs // train["epochs"], k] for start, k in train["rollout_schedule"]]
    train |= dict(lr=lr, epochs=epochs)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    train, val = (make_split(cfg, args.sim, s, device, p_t0=p) for s, p in (("train", 0.25), ("val", 0.0)))
    data = load_split(cfg, args.sim, "val", device)
    truth = data[1][:, 1 : STEPS + 1]
    rows = []
    for name, build in MODELS.items():
        for lr in RATES:
            for epochs in EPOCHS:
                for seed in SEEDS:
                    if (lr, epochs) == REGISTERED:
                        path = OUT / args.sim / name / f"seed_{seed}" / "best.pt"
                    else:
                        folder = Path("outputs/planning_sweep") / args.sim / name / f"lr{lr:g}_ep{epochs}" / f"seed_{seed}"
                        done = folder / "done"  # best.pt alone may come from an interrupted run
                        path = folder / "best.pt"
                        try:
                            _train_synthetic_generic(build, name, cell_config(cfg, lr, epochs), train, val,
                                                     folder, device, seed, skip_existing=done.exists())
                        except RuntimeError as error:  # a high rate may diverge: keep the best epoch before it
                            if "Non-finite loss" not in str(error):
                                raise
                            print(error, flush=True)
                        done.touch()
                    if not path.exists():  # diverged before the first checkpoint
                        rows.append(dict(model=name, lr=lr, epochs=epochs, seed=seed))
                        continue
                    pred, ckpt = predict(build, path, data)
                    threshold = tune(pred, truth)
                    rows.append(dict(
                        model=name, lr=lr, epochs=epochs, seed=seed, best_epoch=ckpt["epoch"], threshold=threshold,
                        iou=float(scenario_iou(pred, truth, threshold).mean()),
                        iou_fixed=float(scenario_iou(pred, truth, BURNING).mean()),
                        pr_auc=average_precision_score((truth >= BURNING).flatten().cpu(), pred.flatten().cpu())))
                    pd.DataFrame(rows).to_csv(f"results/planning/{args.sim}_sweep_exploratory.csv", index=False)
    # A setting with a diverged seed has no mean, so it cannot be chosen as a model's best.
    cells = pd.DataFrame(rows).groupby(["model", "lr", "epochs"], sort=False)[["iou", "pr_auc", "iou_fixed"]].agg(
        lambda v: v.mean(skipna=False)).reset_index()
    print(cells.round(4).to_string(index=False))
    registered = cells[(cells.lr == REGISTERED[0]) & (cells.epochs == REGISTERED[1])].set_index("model")
    best = cells.loc[cells.groupby("model", sort=False).iou.idxmax()].set_index("model")
    ranks = best.join(registered[["iou", "pr_auc"]], rsuffix="_registered")
    ranks["rank_registered"], ranks["rank_best"] = (ranks[c].rank(ascending=False) for c in ("iou_registered", "iou"))
    ranks.to_csv(f"results/planning/{args.sim}_sweep_ranking_exploratory.csv")
    print(ranks.round(4).to_string())


if __name__ == "__main__":
    main()
