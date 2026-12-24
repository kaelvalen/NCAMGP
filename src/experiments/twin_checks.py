"""Exploratory: why does the twin that sees more score a lower IoU? No training, saved weights only.

Splits the training loss into its terms and reports PR-AUC, on training windows and full validation runs.
The weights are those of the epoch with the best validation IoU, not of the last epoch.
Usage: CUDA_VISIBLE_DEVICES= uv run python -m src.experiments.twin_checks
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.experiments.leaky_mono import EXPLORE
from src.experiments.train_planning_models import (
    MODELS,
    OUT,
    SEEDS,
    load_config,
    make_split,
)
from src.experiments.unconstrained_twin import VARIANTS
from src.train import WildfireLoss

BURNING, N_TRAIN, WINDOW = 0.15, 96, 16


def main() -> None:
    cfg, cpu = load_config(), torch.device("cpu")
    cfg["data"]["n_train"] = N_TRAIN
    lw = cfg["training"]["loss_weights"]
    loss = WildfireLoss(
        lw["focal_bce"], lw["dice"], lw["fuel_mse"], lw["focal_gamma"], lw["pos_weight"]
    )
    data = {}
    for split, window in (("train", WINDOW), ("val", None)):
        ds = make_split(cfg, "heat", split, cpu, p_t0=0.25 if split == "train" else 0.0)
        ds.set_window_steps(window)
        torch.manual_seed(0)  # every model sees the same windows
        items = [ds[i] for i in range(len(ds))]
        data[split] = [
            torch.stack([x[k] for x in items]) for k in ("static", "fire", "fuel")
        ]
    rows = []
    for name in ("mono", "twin", "twin_inputs", "fc8"):
        for seed in SEEDS:
            root = EXPLORE if name in VARIANTS else OUT / "heat"
            model = (VARIANTS | MODELS)[name]()
            ckpt = torch.load(
                root / name / f"seed_{seed}" / "best.pt",
                map_location=cpu,
                weights_only=False,
            )
            model.load_state_dict(ckpt["state_dict"])
            row = dict(model=name, seed=seed, epoch=ckpt["epoch"])
            for split, (static, fire, fuel) in data.items():
                steps = WINDOW if split == "train" else 32
                with torch.no_grad():
                    f, u = model.eval().rollout(
                        static, fire[:, 0], fuel[:, 0], steps=steps
                    )
                target = fire[:, 1 : steps + 1]
                parts = loss(f, u, target, fuel[:, 1 : steps + 1])[1]
                label, score = (
                    (target >= BURNING).flatten().numpy(),
                    f.float().flatten().numpy(),
                )
                precision, recall, threshold = precision_recall_curve(label, score)
                iou = 1 / (1 / precision.clip(1e-9) + 1 / recall.clip(1e-9) - 1)
                hit = ((f >= BURNING) & (target >= BURNING)).sum()
                row |= {
                    f"{split}_{k}": v
                    for k, v in dict(
                        loss=parts["total"],
                        focal_bce=lw["focal_bce"] * parts["focal_bce"],
                        dice=lw["dice"] * parts["dice"],
                        fuel=lw["fuel_mse"] * parts["fuel_mse"],
                        pr_auc=average_precision_score(label, score),
                        iou=float(hit / ((f >= BURNING) | (target >= BURNING)).sum()),
                        best_iou=iou.max(),
                        best_threshold=float(threshold[iou[:-1].argmax()]),
                    ).items()
                }
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(Path("results/planning/heat_twin_checks.csv"), index=False)
    print(
        table.groupby("model", sort=False)
        .mean()
        .drop(columns="seed")
        .T.round(4)
        .to_string()
    )
    print(
        table.groupby("model", sort=False)[["val_pr_auc", "val_best_iou"]]
        .std()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
