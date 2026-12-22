"""Diagnose why FC-NCA's synthetic step-1 IoU (~0.71) trails the baselines (~0.94-0.97).

Outputs (no checkpoints are written):
  outputs/ablations/step1_diagnosis.csv       per-step confusion metrics, mean ± std over seeds
  outputs/ablations/step1_first_step.csv      one-step IoU when the rollout starts from GT state at t0
  outputs/ablations/step1_dissection.json     FC-NCA step-1 breakdown (where errors sit, learned rates)
  outputs/ablations/step1_diagnosis.png       per-step curves + first-step-from-t0 curve
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.dataset import SyntheticWildfireDataset
from src.eval import discover_seeds, load_models_for_seed
from src.models.fc_nca import FuelConservingNCA
from src.sim.wildfire import SimulatorConfig

MODELS = ("fc_nca", "unc_nca", "unet")
DISPLAY = {"fc_nca": "FC-NCA", "unc_nca": "Unconstrained NCA", "unet": "2D U-Net"}
COLORS = {"fc_nca": "#d4401f", "unc_nca": "#2b2622", "unet": "#8a958c"}
STEPS_REPORTED = (1, 2, 3, 4, 5, 8, 16, 32)
START_TIMES = (0, 1, 2, 4, 8, 16)


def confusion(pred: torch.Tensor, true: torch.Tensor, thr: float) -> Dict[str, float]:
    """Pooled confusion counts and rates for one step; pred/true are (N, 1, H, W) intensities."""
    p, t = pred >= thr, true >= thr
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    n = pred.shape[0]
    return {
        "iou": tp / max(1, tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "gt_active": float(t.sum()) / n,
        "pred_active": float(p.sum()) / n,
        "fp": fp / n,
        "fn": fn / n,
    }


@torch.no_grad()
def fc_rates(model: FuelConservingNCA, static, fire, fuel) -> Dict[str, torch.Tensor]:
    """Re-run FC-NCA's first step to expose the learned burn rate r and decay delta."""
    hidden = model.init_hidden(fire)
    out = model.head(model.mlp(model.perceive(static, fire, fuel, hidden)))
    return {"r": torch.sigmoid(out[:, 0:1]), "delta": torch.sigmoid(out[:, 1:2])}


@torch.no_grad()
def dissect(
    model: FuelConservingNCA,
    static,
    f_a,
    u_a,
    f_b_true,
    u_b_true,
    f_b_pred,
    thr,
    fire_eps,
    sim_decay,
) -> dict:
    """Break down one FC-NCA step from GT state (f_a, u_a) against GT (f_b_true, u_b_true)."""
    pred, true = f_b_pred >= thr, f_b_true >= thr
    was = f_a >= thr  # "core": already active before the step
    fn, fp = (~pred & true), (pred & ~true)
    m = torch.nn.functional.max_pool2d(f_a, 3, 1, 1) > fire_eps
    rates = fc_rates(model, static, f_a, u_a)
    # Simulator's realised burn fraction on cells it could burn: du / u.
    burnable = m & (u_a > 0.05)
    b_sim = ((u_a - u_b_true) / u_a.clamp_min(1e-6)).clamp(0, 1)
    near = fn & (f_b_pred >= 0.5 * thr)
    n = f_a.shape[0]
    core_active = was
    return {
        "fn_per_episode": float(fn.sum()) / n,
        "fn_core_share": float((fn & was).sum()) / max(1, int(fn.sum())),
        "fn_front_share": float((fn & ~was).sum()) / max(1, int(fn.sum())),
        "fn_near_threshold_share": float(near.sum()) / max(1, int(fn.sum())),
        "fp_per_episode": float(fp.sum()) / n,
        "fp_core_share": float((fp & was).sum()) / max(1, int(fp.sum())),
        "gt_active_outside_mask": int((true & ~m).sum()),
        "mean_pred_on_gt_active": float(f_b_pred[true].mean()),
        "mean_true_on_gt_active": float(f_b_true[true].mean()),
        "delta_hat_on_core": float(rates["delta"][core_active].mean()),
        "delta_sim": sim_decay,
        "r_hat_on_burnable": float(rates["r"][burnable].mean()),
        "b_sim_on_burnable": float(b_sim[burnable].mean()),
        "r_hat_on_front_burnable": float(rates["r"][burnable & ~was].mean()),
        "b_sim_on_front_burnable": float(b_sim[burnable & ~was].mean()),
        "u_on_active_cells": float(u_a[was].mean()),
        "f_on_active_cells": float(f_a[was].mean()),
    }


def mean_std(vals: Sequence[float]) -> tuple:
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="outputs/ablations")
    args = ap.parse_args()

    import yaml

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_root = Path(cfg["output_dir"]) / "checkpoints"
    seeds = args.seeds or discover_seeds(cfg, ckpt_root)
    thr = float(cfg["evaluation"]["fire_threshold"])
    fire_eps = float(cfg["models"]["fc_nca"]["fire_eps"])
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    steps = max(STEPS_REPORTED)

    ds = SyntheticWildfireDataset(
        num_episodes=int(cfg["data"]["n_test"]),
        grid_size=int(cfg["simulator"]["train_grid_size"]),
        episode_steps=steps,
        seed_offset=int(cfg["data"]["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    static = torch.stack([ds.get_episode(i).static for i in range(len(ds))]).to(device)
    fire = torch.stack([ds.get_episode(i).fire for i in range(len(ds))]).to(
        device
    )  # (N, T+1, 1, H, W)
    fuel = torch.stack([ds.get_episode(i).fuel for i in range(len(ds))]).to(device)

    per_step: Dict[str, Dict[int, List[dict]]] = {
        m: {t: [] for t in STEPS_REPORTED} for m in MODELS
    }
    first_step: Dict[str, Dict[int, List[float]]] = {
        m: {t: [] for t in START_TIMES} for m in MODELS
    }
    dissections: Dict[str, List[dict]] = {"t0=0": [], "t0=8": []}

    for seed in seeds:
        models = load_models_for_seed(cfg, ckpt_root, seed, device)
        for name in MODELS:
            model = models[name]
            fp, _ = model.rollout(static, fire[:, 0], fuel[:, 0], steps=steps)
            for t in STEPS_REPORTED:
                row = confusion(fp[:, t - 1], fire[:, t], thr)
                # Same truth mask, looser prediction cut: separates calibration offset from ranking error.
                p_lo, t_hi = fp[:, t - 1] >= 0.10, fire[:, t] >= thr
                row["iou_pred_thr_0.10"] = int((p_lo & t_hi).sum()) / max(
                    1, int((p_lo | t_hi).sum())
                )
                per_step[name][t].append(row)
            for t0 in START_TIMES:
                f1, _ = model.rollout(static, fire[:, t0], fuel[:, t0], steps=1)
                first_step[name][t0].append(
                    confusion(f1[:, 0], fire[:, t0 + 1], thr)["iou"]
                )
            if name == "fc_nca":
                for t0 in (0, 8):
                    f1, _ = model.rollout(static, fire[:, t0], fuel[:, t0], steps=1)
                    dissections[f"t0={t0}"].append(
                        dissect(
                            model,
                            static,
                            fire[:, t0],
                            fuel[:, t0],
                            fire[:, t0 + 1],
                            fuel[:, t0 + 1],
                            f1[:, 0],
                            thr,
                            fire_eps,
                            sim_cfg.fire_decay,
                        )
                    )
        print(f"seed {seed} done", flush=True)

    rows = []
    for name in MODELS:
        for t in STEPS_REPORTED:
            row = {
                "model": name,
                "display_name": DISPLAY[name],
                "step": t,
                "n_seeds": len(seeds),
            }
            for k in per_step[name][t][0]:
                m, s = mean_std([r[k] for r in per_step[name][t]])
                row[f"{k}_mean"], row[f"{k}_std"] = m, s
            rows.append(row)
    with open(out / "step1_diagnosis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fs_rows = []
    for name in MODELS:
        for t0 in START_TIMES:
            m, s = mean_std(first_step[name][t0])
            fs_rows.append(
                {
                    "model": name,
                    "start_t0": t0,
                    "one_step_iou_mean": m,
                    "one_step_iou_std": s,
                }
            )
    with open(out / "step1_first_step.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fs_rows[0]))
        w.writeheader()
        w.writerows(fs_rows)

    diss = {
        k: {kk: mean_std([d[kk] for d in v]) for kk in v[0]}
        for k, v in dissections.items()
    }
    with open(out / "step1_dissection.json", "w", encoding="utf-8") as f:
        json.dump(diss, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for name in MODELS:
        sub = [r for r in rows if r["model"] == name]
        xs = [r["step"] for r in sub]
        for ax, key, label in (
            (axes[0], "iou", "IoU"),
            (axes[1], "recall", "Recall (solid) / precision (dashed)"),
        ):
            ax.errorbar(
                xs,
                [r[f"{key}_mean"] for r in sub],
                yerr=[r[f"{key}_std"] for r in sub],
                color=COLORS[name],
                marker="o",
                label=DISPLAY[name],
                capsize=2,
            )
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Rollout step t")
            ax.set_ylabel(label)
        axes[1].plot(
            xs,
            [r["precision_mean"] for r in sub],
            color=COLORS[name],
            linestyle="--",
            marker="x",
        )
        fsub = [r for r in fs_rows if r["model"] == name]
        axes[2].errorbar(
            [r["start_t0"] for r in fsub],
            [r["one_step_iou_mean"] for r in fsub],
            yerr=[r["one_step_iou_std"] for r in fsub],
            color=COLORS[name],
            marker="o",
            capsize=2,
        )
    axes[2].set_xlabel("Start from ground-truth state at t0 (hidden state zeroed)")
    axes[2].set_ylabel("IoU of the single next step")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].set_title("Per-step IoU along the 32-step rollout")
    axes[1].set_title("Recall vs precision per step")
    axes[2].set_title("One-step IoU by starting time")
    fig.tight_layout()
    fig.savefig(out / "step1_diagnosis.png", dpi=170)
    print(json.dumps(diss, indent=1))


if __name__ == "__main__":
    main()
