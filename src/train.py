"""Shared multi-step BPTT training script for FC-NCA, Unconstrained NCA, 2D U-Net,
and validation-split calibration for the heuristic Rule-Based CA baseline.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import SyntheticWildfireDataset
from src.metrics import compute_fire_mask_metrics
from src.models import FuelConservingNCA, RuleBasedCA, WildfireUNet
from src.sim.wildfire import SimulatorConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WildfireLoss(nn.Module):
    """Composite Focal-BCE + squared-denominator Soft Dice on fire + MSE on remaining fuel.

    Every term achieves its unique minimum at (f_pred, u_pred) == (f_true, u_true),
    preventing intensity inflation while heavily weighting sparse active fire fronts.
    """

    def __init__(
        self,
        focal_bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        fuel_mse_weight: float = 2.0,
        focal_gamma: float = 2.0,
        pos_weight: float = 3.0,
    ) -> None:
        super().__init__()
        self.focal_bce_weight = focal_bce_weight
        self.dice_weight = dice_weight
        self.fuel_mse_weight = fuel_mse_weight
        self.focal_gamma = focal_gamma
        self.pos_weight = pos_weight

    def forward(
        self,
        f_pred: torch.Tensor,
        u_pred: torch.Tensor,
        f_true: torch.Tensor,
        u_true: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p = f_pred.float().clamp(1e-5, 1.0 - 1e-5)
        y = f_true.float().clamp(0.0, 1.0)
        up = u_pred.float()
        ut = u_true.float()

        bce = -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p))
        focal = (p - y).abs().pow(self.focal_gamma)
        pos_w = torch.where(
            y > 0.05, torch.full_like(y, self.pos_weight), torch.ones_like(y)
        )
        loss_focal_bce = (pos_w * focal * bce).mean()

        inter = (p * y).sum(dim=(1, 2, 3, 4))
        denom = p.pow(2).sum(dim=(1, 2, 3, 4)) + y.pow(2).sum(dim=(1, 2, 3, 4))
        loss_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

        loss_fuel = (up - ut).pow(2).mean()

        total = (
            self.focal_bce_weight * loss_focal_bce
            + self.dice_weight * loss_dice
            + self.fuel_mse_weight * loss_fuel
        )
        parts = {
            "total": float(total.item()),
            "focal_bce": float(loss_focal_bce.item()),
            "dice": float(loss_dice.item()),
            "fuel_mse": float(loss_fuel.item()),
        }
        return total, parts


def build_model(model_name: str, cfg: dict) -> nn.Module:
    mcfg = cfg["models"]
    if model_name == "fc_nca":
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            hidden_channels=nc["hidden_channels"],
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=True,
            fire_eps=nc["fire_eps"],
            hidden_alpha=nc.get("hidden_alpha", 0.30),
        )
    if model_name == "unc_nca":
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            hidden_channels=nc["hidden_channels"],
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=False,
            fire_eps=nc["fire_eps"],
            hidden_alpha=nc.get("hidden_alpha", 0.30),
        )
    if model_name == "unet":
        uc = mcfg["unet"]
        return WildfireUNet(
            base_channels=uc["base_channels"],
            num_groups=uc["num_groups"],
        )
    raise ValueError(f"Unknown trainable model: {model_name}")


def rollout_steps_for_epoch(epoch: int, schedule: Sequence[Sequence[int]]) -> int:
    steps = int(schedule[0][1])
    for start_ep, k_steps in schedule:
        if epoch >= int(start_ep):
            steps = int(k_steps)
    return steps


@torch.no_grad()
def evaluate_val_rollout(
    model: nn.Module,
    val_ds: SyntheticWildfireDataset,
    steps: int,
    fire_threshold: float,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    all_f_pred, all_f_true = [], []
    all_u_pred, all_u_true = [], []

    for batch in loader:
        static = batch["static"].to(device)
        fire = batch["fire"].to(device)
        fuel = batch["fuel"].to(device)
        f0 = fire[:, 0]
        u0 = fuel[:, 0]
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
        ):
            f_pred, u_pred = model.rollout(static, f0, u0, steps=steps)
        all_f_pred.append(f_pred.float().cpu())
        all_f_true.append(fire[:, 1 : steps + 1].float().cpu())
        all_u_pred.append(u_pred.float().cpu())
        all_u_true.append(fuel[:, 1 : steps + 1].float().cpu())

    fp = torch.cat(all_f_pred, dim=0)
    ft = torch.cat(all_f_true, dim=0)
    up = torch.cat(all_u_pred, dim=0)
    ut = torch.cat(all_u_true, dim=0)
    metrics = compute_fire_mask_metrics(fp, ft, fire_threshold=fire_threshold)
    metrics["fuel_mae"] = float((up - ut).abs().mean().item())
    return metrics


@torch.no_grad()
def calibrate_rule_based_ca(
    val_ds: SyntheticWildfireDataset,
    steps: int,
    fire_threshold: float,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    """Deterministic coarse grid + coordinate search for RuleBasedCA strictly on val_ds."""
    t0 = time.perf_counter()
    val_ds.set_window_steps(None)
    # Stack entire validation split once on device for fast deterministic evaluation.
    static = torch.stack(
        [val_ds.get_episode(i).static for i in range(len(val_ds))], dim=0
    ).to(device)
    fire_all = torch.stack(
        [val_ds.get_episode(i).fire for i in range(len(val_ds))], dim=0
    ).to(device)
    fuel_all = torch.stack(
        [val_ds.get_episode(i).fuel for i in range(len(val_ds))], dim=0
    ).to(device)
    f0 = fire_all[:, 0]
    u0 = fuel_all[:, 0]
    f_true = fire_all[:, 1 : steps + 1]
    u_true = fuel_all[:, 1 : steps + 1]
    true_bin = f_true >= fire_threshold

    def score_params(params: dict) -> float:
        model = RuleBasedCA.from_param_dict(params).to(device)
        fp, _ = model.rollout(static, f0, u0, steps=steps)
        pred_bin = fp >= fire_threshold
        inter = (pred_bin & true_bin).sum().item()
        union = (pred_bin | true_bin).sum().item()
        return 1.0 if union == 0 else float(inter) / float(union)

    # Stage 1: Coarse grid over core heuristic rates.
    coarse_grid = {
        "spread_rate": [1.0, 1.8, 2.8, 4.0],
        "wind_bias": [0.5, 0.85, 1.2],
        "slope_bias": [0.0, 3.0, 8.0],
        "fire_decay": [0.26, 0.32, 0.38],
        "neighbor_threshold": [0.01, 0.03],
        "self_burn": [0.55],
    }
    best_params = {
        "spread_rate": 1.8,
        "wind_bias": 0.85,
        "slope_bias": 3.0,
        "fire_decay": 0.32,
        "neighbor_threshold": 0.02,
        "self_burn": 0.55,
    }
    best_iou = -1.0

    keys = list(coarse_grid.keys())
    for combo in itertools.product(*(coarse_grid[k] for k in keys)):
        cand = dict(zip(keys, combo))
        iou = score_params(cand)
        if iou > best_iou:
            best_iou = iou
            best_params = cand

    # Stage 2: Deterministic coordinate refinement (2 passes).
    refine_grids = {
        "spread_rate": [0.6, 0.9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 3.5, 4.0, 4.6, 5.2],
        "wind_bias": [0.3, 0.5, 0.65, 0.8, 0.95, 1.1, 1.25, 1.4],
        "slope_bias": [0.0, 1.5, 3.0, 5.0, 8.0, 12.0, 16.0, 22.0],
        "fire_decay": [0.22, 0.26, 0.29, 0.32, 0.35, 0.38, 0.42],
        "neighbor_threshold": [0.005, 0.01, 0.015, 0.02, 0.03, 0.045, 0.06],
        "self_burn": [0.25, 0.40, 0.55, 0.70, 0.85, 1.00],
    }
    for _ in range(2):
        for k, vals in refine_grids.items():
            for v in vals:
                cand = dict(best_params)
                cand[k] = v
                iou = score_params(cand)
                if iou > best_iou:
                    best_iou = iou
                    best_params = cand

    # Final validation metrics with full PR-AUC / F1 / fuel MAE.
    best_model = RuleBasedCA.from_param_dict(best_params).to(device)
    fp, up = best_model.rollout(static, f0, u0, steps=steps)
    val_metrics = compute_fire_mask_metrics(
        fp.cpu(), f_true.cpu(), fire_threshold=fire_threshold
    )
    val_metrics["fuel_mae"] = float((up - u_true).abs().mean().item())

    payload = {
        "model_name": "rule_ca",
        "params": best_params,
        "val_metrics": val_metrics,
        "calibration_time_sec": round(time.perf_counter() - t0, 2),
        "val_episodes": len(val_ds),
        "val_steps": steps,
    }
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    save_path = ckpt_root / "rule_based_ca.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[rule_ca] calibrated on val ({len(val_ds)} eps, {payload['calibration_time_sec']}s) | "
        f"val_iou={val_metrics['iou']:.4f} val_f1={val_metrics['f1']:.4f} "
        f"val_prauc={val_metrics['pr_auc']:.4f} val_fuel_mae={val_metrics['fuel_mae']:.4f} | "
        f"params={best_params}",
        flush=True,
    )
    return payload


def train_single_model(
    model_name: str,
    cfg: dict,
    train_ds: SyntheticWildfireDataset,
    val_ds: SyntheticWildfireDataset,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    epochs_override: Optional[int] = None,
) -> Dict[str, object]:
    set_seed(seed)
    model = build_model(model_name, cfg).to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
    amp_dtype = (
        torch.bfloat16
        if tcfg.get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    lw = tcfg["loss_weights"]
    criterion = WildfireLoss(
        focal_bce_weight=float(lw["focal_bce"]),
        dice_weight=float(lw["dice"]),
        fuel_mse_weight=float(lw["fuel_mse"]),
        focal_gamma=float(lw["focal_gamma"]),
        pos_weight=float(lw["pos_weight"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-4
    )

    ckpt_dir = out_dir / "checkpoints" / f"seed_{seed}" / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    schedule = tcfg["rollout_schedule"]
    val_steps = min(32, int(cfg["simulator"]["episode_steps"]))
    fire_threshold = float(cfg["evaluation"]["fire_threshold"])

    history: List[Dict[str, float]] = []
    best_val_iou = -1.0
    t_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        k_steps = rollout_steps_for_epoch(epoch, schedule)
        train_ds.set_window_steps(k_steps)
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=int(tcfg.get("num_workers", 0)),
        )

        model.train()
        ep_loss = 0.0
        ep_focal = 0.0
        ep_dice = 0.0
        ep_fuel = 0.0
        n_batches = 0

        for batch in loader:
            static = batch["static"].to(device)
            fire = batch["fire"].to(device)
            fuel = batch["fuel"].to(device)

            f0 = fire[:, 0]
            u0 = fuel[:, 0]
            f_target = fire[:, 1 : k_steps + 1]
            u_target = fuel[:, 1 : k_steps + 1]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_pred, u_pred = model.rollout(static, f0, u0, steps=k_steps)
                loss, parts = criterion(f_pred, u_pred, f_target, u_target)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            ep_loss += parts["total"]
            ep_focal += parts["focal_bce"]
            ep_dice += parts["dice"]
            ep_fuel += parts["fuel_mse"]
            n_batches += 1

        scheduler.step()
        record: Dict[str, float] = {
            "epoch": epoch + 1,
            "rollout_steps": k_steps,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": ep_loss / max(1, n_batches),
            "train_focal_bce": ep_focal / max(1, n_batches),
            "train_dice": ep_dice / max(1, n_batches),
            "train_fuel_mse": ep_fuel / max(1, n_batches),
        }

        should_val = ((epoch + 1) % 5 == 0) or (epoch == epochs - 1) or (epoch == 0)
        if should_val:
            val_ds.set_window_steps(None)
            val_metrics = evaluate_val_rollout(
                model,
                val_ds,
                steps=val_steps,
                fire_threshold=fire_threshold,
                device=device,
                amp_dtype=amp_dtype,
            )
            record["val_iou"] = val_metrics["iou"]
            record["val_f1"] = val_metrics["f1"]
            record["val_pr_auc"] = val_metrics["pr_auc"]
            record["val_fuel_mae"] = val_metrics["fuel_mae"]

            if val_metrics["iou"] > best_val_iou:
                best_val_iou = val_metrics["iou"]
                torch.save(
                    {
                        "model_name": model_name,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "config": cfg,
                        "epoch": epoch + 1,
                        "val_metrics": val_metrics,
                        "param_count": n_params,
                    },
                    ckpt_dir / "best.pt",
                )

            print(
                f"[seed={seed} | {model_name}] ep {epoch + 1:02d}/{epochs} (k={k_steps:2d}) | "
                f"loss={record['train_loss']:.4f} | "
                f"val_iou={val_metrics['iou']:.4f} val_f1={val_metrics['f1']:.4f} "
                f"val_prauc={val_metrics['pr_auc']:.4f} val_fuel_mae={val_metrics['fuel_mae']:.4f}",
                flush=True,
            )

        history.append(record)

    elapsed_s = time.perf_counter() - t_start
    peak_vram_gib = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    torch.save(
        {
            "model_name": model_name,
            "seed": seed,
            "state_dict": model.state_dict(),
            "config": cfg,
            "epoch": epochs,
            "param_count": n_params,
        },
        ckpt_dir / "last.pt",
    )

    summary = {
        "model_name": model_name,
        "seed": seed,
        "param_count": n_params,
        "epochs": epochs,
        "best_val_iou": best_val_iou,
        "train_time_sec": round(elapsed_s, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "history": history,
    }
    with open(ckpt_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train FC-NCA, Unconstrained NCA, 2D U-Net, and calibrate RuleBasedCA."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["fc_nca", "unc_nca", "unet", "rule_ca"],
        choices=["fc_nca", "unc_nca", "unet", "rule_ca"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seeds = (
        args.seeds
        if args.seeds is not None
        else [int(s) for s in cfg.get("seeds", [cfg["seed"]])]
    )
    out_dir = Path(args.output_dir or cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device} | seeds={seeds}", flush=True)

    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    grid_size = int(cfg["simulator"]["train_grid_size"])
    ep_steps = int(cfg["simulator"]["episode_steps"])

    t_gen = time.perf_counter()
    train_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=grid_size,
        episode_steps=ep_steps,
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    val_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=grid_size,
        episode_steps=ep_steps,
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    print(
        f"Generated {len(train_ds)} train and {len(val_ds)} val {grid_size}x{grid_size} episodes "
        f"in {time.perf_counter() - t_gen:.2f}s",
        flush=True,
    )

    summary_path = out_dir / "train_summary.json"
    existing = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    if "rule_ca" in args.models:
        val_steps = min(32, ep_steps)
        fire_threshold = float(cfg["evaluation"]["fire_threshold"])
        cal = calibrate_rule_based_ca(
            val_ds, val_steps, fire_threshold, out_dir, device
        )
        existing["rule_ca"] = cal

    neural_models = [m for m in args.models if m in ("fc_nca", "unc_nca", "unet")]
    for seed in seeds:
        seed_key = f"seed_{seed}"
        existing.setdefault(seed_key, {})
        for m in neural_models:
            ckpt_best = out_dir / "checkpoints" / seed_key / m / "best.pt"
            if args.skip_existing and ckpt_best.exists():
                print(
                    f"[seed={seed} | {m}] skipping existing checkpoint {ckpt_best}",
                    flush=True,
                )
                continue
            res = train_single_model(
                model_name=m,
                cfg=cfg,
                train_ds=train_ds,
                val_ds=val_ds,
                out_dir=out_dir,
                device=device,
                seed=seed,
                epochs_override=args.epochs,
            )
            existing[seed_key][m] = {
                kk: vv for kk, vv in res.items() if kk != "history"
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(existing, f, indent=2)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


if __name__ == "__main__":
    main()
