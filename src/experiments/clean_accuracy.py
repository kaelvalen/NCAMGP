"""Clean rollout accuracy: IoU at each checkpoint's own validation threshold, and PR-AUC (amendment 7).

A cell truly burns when f >= 0.15. The threshold on the prediction is chosen per checkpoint on validation
scenarios and then kept. IoU at a fixed 0.15 is written too, for the appendix table. Single precision.
Usage: uv run python -m src.experiments.clean_accuracy --sim heat           (validation)
       uv run python -m src.experiments.clean_accuracy --sim heat --test    (once, for the final table)
With --tuned, the checkpoints that amendment 9 selects.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.experiments.exploitation_stats import compare
from src.experiments.train_planning_models import (
    MODELS,
    OUT,
    SEEDS,
    load_config,
    make_split,
)
from src.models.reachability import PostHocReachabilityWrapper

BURNING, STEPS = 0.15, 32
MARGIN = 0.01  # equivalence in clean IoU, amendment 3
GRID = torch.arange(5, 61) / 100


def scenario_iou(
    pred: torch.Tensor, truth: torch.Tensor, threshold: float
) -> torch.Tensor:
    """IoU of burning cells over all steps, per scenario."""
    p, t = (pred >= threshold).flatten(1), (truth >= BURNING).flatten(1)
    return (p & t).sum(1) / (p | t).sum(1).clamp_min(1)


def tune(pred: torch.Tensor, truth: torch.Tensor) -> float:
    return float(
        GRID[
            torch.stack(
                [scenario_iou(pred, truth, float(t)).mean() for t in GRID]
            ).argmax()
        ]
    )


def load_split(cfg: dict, sim: str, split: str, device) -> list[torch.Tensor]:
    data = make_split(cfg, sim, split, device)
    items = [data[i] for i in range(len(data))]
    return [torch.stack([x[k] for x in items]) for k in ("static", "fire", "fuel")]


@torch.no_grad()
def predict(build, path: Path, data: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
    static, fire, fuel = data
    model = build().to(static.device).eval()
    ckpt = torch.load(path, map_location=static.device, weights_only=False)
    # The post-hoc mask has no weights of its own.
    (
        model.inner if isinstance(model, PostHocReachabilityWrapper) else model
    ).load_state_dict(ckpt["state_dict"])
    return model.rollout(static, fire[:, 0], fuel[:, 0], steps=STEPS)[0].float(), ckpt


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--tuned", action="store_true")
    args = parser.parse_args()
    tag = ("tuned_" if args.tuned else "") + ("test" if args.test else "val")
    if args.tuned:
        from src.experiments.equal_budget_sweep import (
            SEEDS as seeds,
            best_settings,
            checkpoint,
        )

        best = best_settings(
            pd.read_csv(f"results/planning/{args.sim}_sweep_exploratory.csv")
        )
        builders = {m: MODELS[m] for m in ("mono", "fc8", "unc", "unet")}
        paths = {
            (m, s): checkpoint(args.sim, m, best.lr[m], int(best.epochs[m]), s)
            for m in builders
            for s in seeds
        }
    else:
        builders, seeds = (
            MODELS | {"unet_ph": lambda: PostHocReachabilityWrapper(MODELS["unet"]())},
            SEEDS,
        )
        paths = {
            (m, s): OUT
            / args.sim
            / ("unet" if m == "unet_ph" else m)
            / f"seed_{s}"
            / "best.pt"
            for m in builders
            for s in seeds
        }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config()
    val = load_split(cfg, args.sim, "val", device)
    final = load_split(cfg, args.sim, "test", device) if args.test else val
    rows = []
    for name, build in builders.items():
        for seed in seeds:
            path = paths[name, seed]
            pred, ckpt = predict(build, path, val)
            threshold = tune(pred, val[1][:, 1 : STEPS + 1])
            pred = predict(build, path, final)[0] if args.test else pred
            truth = final[1][:, 1 : STEPS + 1]
            tuned, fixed = (
                scenario_iou(pred, truth, threshold),
                scenario_iou(pred, truth, BURNING),
            )
            auc = average_precision_score(
                (truth >= BURNING).flatten().cpu(), pred.flatten().cpu()
            )
            rows += [
                dict(
                    model=name,
                    seed=seed,
                    epoch=ckpt["epoch"],
                    scenario=i,
                    threshold=threshold,
                    iou=float(a),
                    iou_fixed=float(b),
                    pr_auc=auc,
                )
                for i, (a, b) in enumerate(zip(tuned, fixed))
            ]
    table = pd.DataFrame(rows)
    table.to_csv(f"results/planning/{args.sim}_clean_{tag}.csv", index=False)
    seeds = table.groupby(["model", "seed"], sort=False)[
        ["threshold", "iou", "pr_auc", "iou_fixed"]
    ].mean()
    summary = seeds.groupby("model", sort=False).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(f"results/planning/{args.sim}_clean_{tag}_summary.csv")
    print(summary.round(4).to_string())
    if args.test and not args.tuned:
        test = compare(table, "mono", "unet_tt", "iou", MARGIN)
        sides = (
            "p_noninf_scenarios",
            "p_noninf_seeds",
            "p_nonsup_scenarios",
            "p_nonsup_seeds",
        )
        test |= dict(p_tost=max(test[k] for k in sides), sim=args.sim)
        pd.DataFrame([test]).to_csv(
            f"results/planning/{args.sim}_clean_equivalence.csv", index=False
        )
        print(test)


if __name__ == "__main__":
    main()
