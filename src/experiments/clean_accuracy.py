"""Clean rollout accuracy: IoU at each checkpoint's own validation threshold, and PR-AUC (amendment 7).

A cell truly burns when f >= 0.15. The threshold on the prediction is chosen per checkpoint on validation
scenarios and then kept. IoU at a fixed 0.15 is written too, for the appendix table. Single precision.
Usage: uv run python -m src.experiments.clean_accuracy --sim heat           (validation)
       uv run python -m src.experiments.clean_accuracy --sim heat --test    (once, for the final table)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.experiments.train_planning_models import MODELS, OUT, SEEDS, load_config, make_split

BURNING, STEPS = 0.15, 32
GRID = torch.arange(5, 61) / 100


def scenario_iou(pred: torch.Tensor, truth: torch.Tensor, threshold: float) -> torch.Tensor:
    """IoU of burning cells over all steps, per scenario."""
    p, t = (pred >= threshold).flatten(1), (truth >= BURNING).flatten(1)
    return (p & t).sum(1) / (p | t).sum(1).clamp_min(1)


def tune(pred: torch.Tensor, truth: torch.Tensor) -> float:
    return float(GRID[torch.stack([scenario_iou(pred, truth, float(t)).mean() for t in GRID]).argmax()])


def load_split(cfg: dict, sim: str, split: str, device) -> list[torch.Tensor]:
    data = make_split(cfg, sim, split, device)
    items = [data[i] for i in range(len(data))]
    return [torch.stack([x[k] for x in items]) for k in ("static", "fire", "fuel")]


@torch.no_grad()
def predict(build, path: Path, data: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
    static, fire, fuel = data
    model = build().to(static.device).eval()
    ckpt = torch.load(path, map_location=static.device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.rollout(static, fire[:, 0], fuel[:, 0], steps=STEPS)[0].float(), ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    val = load_split(cfg, args.sim, "val", device)
    final = load_split(cfg, args.sim, "test", device) if args.test else val
    rows = []
    for name, build in MODELS.items():
        for seed in SEEDS:
            path = OUT / args.sim / name / f"seed_{seed}" / "best.pt"
            pred, ckpt = predict(build, path, val)
            threshold = tune(pred, val[1][:, 1 : STEPS + 1])
            pred = predict(build, path, final)[0] if args.test else pred
            truth = final[1][:, 1 : STEPS + 1]
            tuned, fixed = scenario_iou(pred, truth, threshold), scenario_iou(pred, truth, BURNING)
            auc = average_precision_score((truth >= BURNING).flatten().cpu(), pred.flatten().cpu())
            rows += [dict(model=name, seed=seed, epoch=ckpt["epoch"], scenario=i, threshold=threshold,
                          iou=float(a), iou_fixed=float(b), pr_auc=auc) for i, (a, b) in enumerate(zip(tuned, fixed))]
    table = pd.DataFrame(rows)
    split = "test" if args.test else "val"
    table.to_csv(f"results/planning/{args.sim}_clean_{split}.csv", index=False)
    seeds = table.groupby(["model", "seed"], sort=False)[["threshold", "iou", "pr_auc", "iou_fixed"]].mean()
    summary = seeds.groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(f"results/planning/{args.sim}_clean_{split}_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
