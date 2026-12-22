"""Multi-seed multi-day real-world satellite benchmark on WildfireSpreadTS (375 m VIIRS).

Trains Persistence (0 params), autoregressive GroupNorm 2D U-Net, Unconstrained NCA,
and FC-NCA on 64x64 crops over a T=5 day autoregressive rollout (K=6 internal NCA steps/day,
30 total steps) with strict leave-one-year-out splits (train: 2018+2019, val: 2021, test: 2020)
and evaluates on both 64x64 and 128x128 (zero-shot spatial scaling on real satellite data).

Reports:
  - Per-day horizon curves (t=1..5 PR-AUC, F1, IoU) at 64x64 and 128x128
  - Internal physical violations (neg_fuel, fuel_inc at eps=1e-3, N/A for U-Net)
  - Multi-day re-burn rate on previously burned-out pixels (all models)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.wsts import WildfireSpreadTSDataset, ensure_wsts_prepared
from src.eval import MODEL_COLORS, MODEL_DISPLAY, _mean_std
from src.experiments.ndws_benchmark import (
    MaskedNDWSLoss,
    compute_masked_binary_metrics,
    tune_threshold_on_val,
)
from src.models import FuelConservingNCA, WildfireUNet
from src.experiments.significance import group_metrics, significance_rows
from src.train import set_seed


class MultiDayMaskedLoss(nn.Module):
    """Average probability-space MaskedNDWSLoss across all T rollout days (t=1..T)."""

    def __init__(
        self,
        focal_bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_gamma: float = 2.0,
        pos_weight: float = 5.0,
    ) -> None:
        super().__init__()
        self.step_loss = MaskedNDWSLoss(
            focal_bce_weight=focal_bce_weight,
            dice_weight=dice_weight,
            focal_gamma=focal_gamma,
            pos_weight=pos_weight,
        )

    def forward(
        self,
        f_probs: torch.Tensor,  # (B, T, 1, H, W)
        targets: torch.Tensor,  # (B, T, 1, H, W)
        valid_mask: torch.Tensor,  # (B, T, 1, H, W)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        T = int(f_probs.shape[1])
        total = f_probs.new_zeros((), dtype=torch.float32)
        fbce_sum = 0.0
        dice_sum = 0.0
        n_valid_days = 0
        for d in range(T):
            vm_d = valid_mask[:, d]
            if not vm_d.any():
                continue
            l_d, parts_d = self.step_loss(f_probs[:, d], targets[:, d], vm_d)
            total = total + l_d
            fbce_sum += parts_d["focal_bce"]
            dice_sum += parts_d["dice"]
            n_valid_days += 1
        denom = max(1, n_valid_days)
        total = total / float(denom)
        return total, {
            "total": float(total.item()),
            "focal_bce": fbce_sum / float(denom),
            "dice": dice_sum / float(denom),
        }


def compute_multiday_reburn_metrics(
    pred_probs: torch.Tensor,  # (N, T, 1, H, W)
    f0: torch.Tensor,  # (N, 1, H, W)
    targets: torch.Tensor,  # (N, T, 1, H, W)
    valid_mask: torch.Tensor,  # (N, T, 1, H, W) bool
    threshold: float,
) -> Dict[str, float]:
    """Measure false re-ignition on pixels that burned on an earlier day (0..t-1) and went inactive."""
    T = int(pred_probs.shape[1])
    burned_prior = f0 >= 0.5  # (N, 1, H, W)
    scar_total = 0
    reburn_fp = 0
    prob_sum = 0.0

    for d in range(T):
        gt_d = targets[:, d] >= 0.5
        vm_d = valid_mask[:, d].bool()
        # Pixels that burned on at least one prior day (0..d) and are NOT active on target day d+1.
        scar_inactive = burned_prior & (~gt_d) & vm_d
        cnt = int(scar_inactive.sum().item())
        if cnt > 0:
            p_s = pred_probs[:, d][scar_inactive].float()
            scar_total += cnt
            reburn_fp += int((p_s >= threshold).sum().item())
            prob_sum += float(p_s.sum().item())
        burned_prior = burned_prior | (gt_d & vm_d)

    if scar_total == 0:
        return {"reburn_rate": 0.0, "reburn_mean_prob": 0.0, "scar_pixel_count": 0}
    return {
        "reburn_rate": float(reburn_fp) / float(scar_total),
        "reburn_mean_prob": float(prob_sum) / float(scar_total),
        "scar_pixel_count": scar_total,
    }


def build_wsts_model(model_name: str, cfg: dict) -> nn.Module:
    mcfg = cfg["models"]
    if model_name == "fc_nca":
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            static_channels=int(nc["static_channels"]),
            hidden_channels=int(nc["hidden_channels"]),
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=True,
            fire_eps=float(nc["fire_eps"]),
            hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        )
    if model_name == "unc_nca":
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            static_channels=int(nc["static_channels"]),
            hidden_channels=int(nc["hidden_channels"]),
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=False,
            fire_eps=float(nc["fire_eps"]),
            hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        )
    if model_name == "unet":
        uc = mcfg["unet"]
        return WildfireUNet(
            in_channels=int(uc["in_channels"]),
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            out_channels=int(uc.get("out_channels", 1)),
        )
    raise ValueError(f"Unknown WSTS model: {model_name}")


@torch.no_grad()
def predict_wsts_split(
    model_name: str,
    model: Optional[nn.Module],
    dataset: WildfireSpreadTSDataset,
    horizon: int,
    steps_per_day: int,
    violation_eps: float,
    device: torch.device,
    batch_size: int = 32,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Optional[float]]
]:
    """Run multi-day inference on a WSTS split and collect internal physical violation stats."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_preds, all_f0, all_tgts, all_valids = [], [], [], []

    is_nca = model_name in ("fc_nca", "unc_nca")
    neg_viol_sum = 0.0
    neg_count = 0
    neg_total_cells = 0
    neg_mag_all_sum = 0.0

    inc_viol_sum = 0.0
    inc_count = 0
    inc_total_trans = 0
    inc_mag_all_sum = 0.0

    spont_count = 0
    far_total = 0

    if model is not None:
        model.eval()

    total_steps = horizon * steps_per_day

    for batch in loader:
        forcing = batch["forcing"].to(device)  # (B, T, C, H, W)
        f0 = batch["f0"].to(device)  # (B, 1, H, W)
        u0 = batch["u0"].to(device)  # (B, 1, H, W)
        tgt = batch["target_fire"]  # (B, T, 1, H, W)
        v_mask = batch["target_valid"].to(device)  # (B, T, 1, H, W)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
        ):
            if model_name == "persistence":
                f_days = f0.unsqueeze(1).expand(-1, horizon, -1, -1, -1).clone()
            elif model_name == "unet":
                assert model is not None
                f_days = model.rollout_fire_probs(forcing, f0, u0, steps=horizon)
            else:
                assert model is not None
                f_seq, u_seq = model.rollout(
                    forcing, f0, u0, steps=total_steps, steps_per_forcing=steps_per_day
                )
                f_days = f_seq[:, steps_per_day - 1 :: steps_per_day]

                # Internal T*K physical consistency strictly on valid pixels.
                vm_sub = v_mask.repeat_interleave(
                    steps_per_day, dim=1
                )  # (B, T*K, 1, H, W)
                u_v = u_seq.float()
                u_full = torch.cat([u0.float().unsqueeze(1), u_v], dim=1)
                du = u_full[:, 1:] - u_full[:, :-1]

                neg_ex = torch.relu(-u_v)[vm_sub]
                neg_m = neg_ex > violation_eps
                neg_total_cells += int(neg_ex.numel())
                neg_count += int(neg_m.sum().item())
                neg_mag_all_sum += float(neg_ex.sum().item())
                neg_viol_sum += float(neg_ex[neg_m].sum().item())

                inc_ex = torch.relu(du)[vm_sub]
                inc_m = inc_ex > violation_eps
                inc_total_trans += int(inc_ex.numel())
                inc_count += int(inc_m.sum().item())
                inc_mag_all_sum += float(inc_ex.sum().item())
                inc_viol_sum += float(inc_ex[inc_m].sum().item())

                f_prev = torch.cat(
                    [f0.float().unsqueeze(1), f_seq[:, :-1].float()], dim=1
                )
                B, S, C, H, W = f_prev.shape
                nb_max = F.max_pool2d(f_prev.reshape(B * S, C, H, W), 3, 1, 1).reshape(
                    B, S, C, H, W
                )
                far_m = (nb_max <= 1e-4) & vm_sub
                far_total += int(far_m.sum().item())
                spont_count += int((far_m & (f_seq.float() >= 0.15)).sum().item())

        all_preds.append(f_days.float().cpu())
        all_f0.append(f0.float().cpu())
        all_tgts.append(tgt.float().cpu())
        all_valids.append(v_mask.bool().cpu())

    preds_t = torch.cat(all_preds, dim=0)
    f0_t = torch.cat(all_f0, dim=0)
    tgts_t = torch.cat(all_tgts, dim=0)
    valids_t = torch.cat(all_valids, dim=0)

    if is_nca:
        phys: Dict[str, Optional[float]] = {
            "neg_fuel_rate": float(neg_count) / max(1, neg_total_cells),
            "neg_fuel_mag_all": neg_mag_all_sum / max(1, neg_total_cells),
            "neg_fuel_mag_violating": neg_viol_sum / max(1, neg_count)
            if neg_count > 0
            else 0.0,
            "fuel_increase_rate": float(inc_count) / max(1, inc_total_trans),
            "fuel_inc_mag_all": inc_mag_all_sum / max(1, inc_total_trans),
            "fuel_inc_mag_violating": inc_viol_sum / max(1, inc_count)
            if inc_count > 0
            else 0.0,
            "spontaneous_ignition_rate": float(spont_count) / max(1, far_total),
        }
    else:
        phys = {
            "neg_fuel_rate": None,
            "neg_fuel_mag_all": None,
            "neg_fuel_mag_violating": None,
            "fuel_increase_rate": None,
            "fuel_inc_mag_all": None,
            "fuel_inc_mag_violating": None,
            "spontaneous_ignition_rate": None,
        }

    return preds_t, f0_t, tgts_t, valids_t, phys


def train_wsts_model(
    model_name: str,
    cfg: dict,
    train_ds: WildfireSpreadTSDataset,
    val_ds: WildfireSpreadTSDataset,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    epochs_override: Optional[int] = None,
) -> Dict[str, object]:
    set_seed(seed)
    model = build_wsts_model(model_name, cfg).to(device)
    n_params = model.count_parameters()

    wcfg = cfg["wsts"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    total_steps = horizon * steps_per_day
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
    viol_eps = float(ecfg["violation_eps"])
    amp_dtype = (
        torch.bfloat16
        if tcfg.get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    lw = tcfg["loss_weights"]
    criterion = MultiDayMaskedLoss(
        focal_bce_weight=float(lw["focal_bce"]),
        dice_weight=float(lw["dice"]),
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

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=int(tcfg.get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
    )

    history = []
    best_val_prauc = -1.0
    t_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            forcing = batch["forcing"].to(device, non_blocking=True)
            f0 = batch["f0"].to(device, non_blocking=True)
            u0 = batch["u0"].to(device, non_blocking=True)
            target = batch["target_fire"].to(device, non_blocking=True)
            v_mask = batch["target_valid"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                if model_name == "unet":
                    f_days = model.rollout_fire_probs(forcing, f0, u0, steps=horizon)
                else:
                    f_seq, _ = model.rollout(
                        forcing,
                        f0,
                        u0,
                        steps=total_steps,
                        steps_per_forcing=steps_per_day,
                    )
                    f_days = f_seq[:, steps_per_day - 1 :: steps_per_day]
                loss, parts = criterion(f_days, target, v_mask)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in {model_name} seed={seed} epoch={epoch + 1}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            ep_loss += parts["total"]
            n_batches += 1

        scheduler.step()
        rec: Dict[str, float] = {
            "epoch": epoch + 1,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": ep_loss / max(1, n_batches),
        }

        should_val = ((epoch + 1) % 3 == 0) or (epoch == epochs - 1) or (epoch == 0)
        if should_val:
            val_probs, _, val_tgts, val_valids, _ = predict_wsts_split(
                model_name,
                model,
                val_ds,
                horizon,
                steps_per_day,
                viol_eps,
                device,
                amp_dtype=amp_dtype,
            )
            tau, val_m = tune_threshold_on_val(
                val_probs, val_tgts, val_valids, ecfg["threshold_grid"]
            )
            rec["val_pr_auc"] = val_m["pr_auc"]
            rec["val_f1"] = val_m["f1"]
            rec["val_iou"] = val_m["iou"]
            rec["val_threshold"] = tau

            if val_m["pr_auc"] > best_val_prauc:
                best_val_prauc = val_m["pr_auc"]
                torch.save(
                    {
                        "model_name": model_name,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "val_metrics": val_m,
                        "val_threshold": tau,
                        "epoch": epoch + 1,
                        "param_count": n_params,
                    },
                    ckpt_dir / "best.pt",
                )

            print(
                f"[WSTS seed={seed} | {model_name:7s}] ep {epoch + 1:02d}/{epochs} | "
                f"loss={rec['train_loss']:.4f} | val_prauc={val_m['pr_auc']:.4f} "
                f"val_f1={val_m['f1']:.4f} val_iou={val_m['iou']:.4f} (tau={tau:.2f})",
                flush=True,
            )

        history.append(rec)

    elapsed = time.perf_counter() - t_start
    peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "model_name": model_name,
        "seed": seed,
        "param_count": n_params,
        "epochs": epochs,
        "best_val_pr_auc": best_val_prauc,
        "train_time_sec": round(elapsed, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "history": history,
    }
    with open(ckpt_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def plot_wsts_horizons_and_scaling(
    horizon_rows: List[dict],
    summary_rows: List[dict],
    out_path: Path,
    horizon: int,
    n_seeds: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    order = ("fc_nca", "unc_nca", "unet", "persistence")
    days = np.arange(1, horizon + 1)

    # Panel 1: 64x64 test PR-AUC across days t=1..5
    ax = axes[0]
    for m in order:
        rows = [r for r in horizon_rows if r["grid_size"] == 64 and r["model"] == m]
        rows.sort(key=lambda r: r["day"])
        means = np.array([r["pr_auc_mean"] for r in rows])
        stds = np.array([r["pr_auc_std"] for r in rows])
        ax.plot(
            days,
            means,
            marker="o",
            label=MODEL_DISPLAY[m],
            color=MODEL_COLORS[m],
            linewidth=2.0,
        )
        ax.fill_between(
            days, means - stds, means + stds, color=MODEL_COLORS[m], alpha=0.14
        )
    ax.set_xticks(days)
    ax.set_xlabel("Forecast Horizon (Days)")
    ax.set_ylabel("PR-AUC (Valid Pixels)")
    ax.set_title("64x64 Test Horizon Curve (375 m)", fontsize=9.8)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    # Panel 2: Zero-shot 128x128 test PR-AUC across days t=1..5
    ax2 = axes[1]
    for m in order:
        rows = [r for r in horizon_rows if r["grid_size"] == 128 and r["model"] == m]
        rows.sort(key=lambda r: r["day"])
        means = np.array([r["pr_auc_mean"] for r in rows])
        stds = np.array([r["pr_auc_std"] for r in rows])
        ax2.plot(
            days,
            means,
            marker="s",
            label=MODEL_DISPLAY[m],
            color=MODEL_COLORS[m],
            linewidth=2.0,
        )
        ax2.fill_between(
            days, means - stds, means + stds, color=MODEL_COLORS[m], alpha=0.14
        )
    ax2.set_xticks(days)
    ax2.set_xlabel("Forecast Horizon (Days)")
    ax2.set_ylabel("PR-AUC (Valid Pixels)")
    ax2.set_title("Zero-Shot 128x128 Test Horizon Curve", fontsize=9.8)
    ax2.grid(True, alpha=0.25)

    # Panel 3: Multi-day re-burn rate (%) on previously burned-out pixels (64 vs 128)
    ax3 = axes[2]
    x = np.arange(len(order))
    bw = 0.35
    rb64_m = [
        next(
            r["reburn_rate_mean"] * 100.0
            for r in summary_rows
            if r["grid_size"] == 64 and r["model"] == m
        )
        for m in order
    ]
    rb64_s = [
        next(
            r["reburn_rate_std"] * 100.0
            for r in summary_rows
            if r["grid_size"] == 64 and r["model"] == m
        )
        for m in order
    ]
    rb128_m = [
        next(
            r["reburn_rate_mean"] * 100.0
            for r in summary_rows
            if r["grid_size"] == 128 and r["model"] == m
        )
        for m in order
    ]
    rb128_s = [
        next(
            r["reburn_rate_std"] * 100.0
            for r in summary_rows
            if r["grid_size"] == 128 and r["model"] == m
        )
        for m in order
    ]
    ax3.bar(
        x - bw / 2,
        rb64_m,
        yerr=rb64_s,
        width=bw,
        capsize=2.5,
        label="64x64 Test",
        color="#4c78a8",
    )
    ax3.bar(
        x + bw / 2,
        rb128_m,
        yerr=rb128_s,
        width=bw,
        capsize=2.5,
        label="128x128 Zero-Shot",
        color="#f58518",
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(
        [MODEL_DISPLAY[m] for m in order], rotation=18, ha="right", fontsize=8.5
    )
    ax3.set_ylabel("Re-burn FP Rate (%)")
    ax3.set_title("Multi-Day Re-Burn on Burned-Out Pixels", fontsize=9.8)
    ax3.legend(frameon=False, fontsize=8)
    ax3.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"WildfireSpreadTS (375 m VIIRS, T={horizon} Days) Benchmark (mean ± std over {n_seeds} seeds)",
        fontsize=11.0,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _render_wsts_panel(
    ndvi: np.ndarray, f0: np.ndarray, f_prob: np.ndarray, valid: np.ndarray, is_gt: bool
) -> np.ndarray:
    rgb = np.zeros((*ndvi.shape, 3), dtype=np.float32)
    u = np.clip(ndvi, 0.0, 1.0)
    rgb[..., 0] = 0.14 + 0.14 * u
    rgb[..., 1] = 0.14 + 0.42 * u
    rgb[..., 2] = 0.12 + 0.08 * u
    rgb[~valid] = np.array([0.45, 0.50, 0.58], dtype=np.float32)

    fc = np.clip(f_prob, 0.0, 1.0)
    alpha = (
        (fc >= 0.5).astype(np.float32) * 0.92 if is_gt else np.clip(fc * 1.4, 0.0, 1.0)
    )
    alpha = alpha * valid.astype(np.float32)
    fire_rgb = np.stack(
        [
            np.clip(0.96 + 0.04 * fc, 0.0, 1.0),
            np.clip(0.24 + 0.74 * fc, 0.0, 1.0),
            np.clip(0.05 + 0.25 * (fc**2), 0.0, 1.0),
        ],
        axis=-1,
    )
    return np.clip(
        (1.0 - alpha[..., None]) * rgb + alpha[..., None] * fire_rgb, 0.0, 1.0
    )


def plot_wsts_qualitative(
    ds128: WildfireSpreadTSDataset,
    seed0_preds_128: Dict[str, torch.Tensor],
    out_path: Path,
    horizon: int,
) -> int:
    """Plot a 5-day 128x128 qualitative rollout on an active spreading 2020 test chip."""
    # Pick chip with strong multi-day active fire progression (top-quartile total fire pixels).
    fire_totals = ds128.fire[:, 1:].float().sum(dim=(1, 2, 3, 4)).numpy()
    idx = int(np.argsort(fire_totals)[int(0.85 * (len(fire_totals) - 1))])

    item = ds128[idx]
    u0 = item["u0"][0].numpy()
    f0 = item["f0"][0].numpy()
    gt = item["target_fire"][:, 0].numpy()  # (T, H, W)
    vm = item["target_valid"][:, 0].numpy()

    rows = [
        ("GT Active Fire", gt, True),
        ("FC-NCA (Ours)", seed0_preds_128["fc_nca"][idx, :, 0].numpy(), False),
        ("Unconstrained NCA", seed0_preds_128["unc_nca"][idx, :, 0].numpy(), False),
        ("2D U-Net (AR)", seed0_preds_128["unet"][idx, :, 0].numpy(), False),
    ]

    fig, axes = plt.subplots(
        len(rows), horizon, figsize=(2.6 * horizon, 2.55 * len(rows))
    )
    for r, (label, seq, is_gt) in enumerate(rows):
        for d in range(horizon):
            ax = axes[r, d]
            img = _render_wsts_panel(u0, f0, seq[d], vm[d], is_gt=is_gt)
            ax.imshow(img, interpolation="nearest")
            if (f0 >= 0.5).any():
                ax.contour(
                    (f0 >= 0.5).astype(float),
                    levels=[0.5],
                    colors=["#ffffff"],
                    linestyles="--",
                    linewidths=0.65,
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Day t+{d + 1}", fontsize=9.5)
            if d == 0:
                ax.set_ylabel(label, fontsize=9.0)

    fig.suptitle(
        f"WildfireSpreadTS Zero-Shot 128x128 Rollout (2020 Test Chip #{idx}, White Dashed = Day 0 Fire)",
        fontsize=10.8,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return idx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate FC-NCA and baselines on WildfireSpreadTS."
    )
    parser.add_argument("--config", type=str, default="configs/wsts.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-eval", type=int, default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    wcfg = cfg["wsts"]
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    train_crop = int(wcfg["train_crop_size"])
    full_chip = int(wcfg["chip_size"])

    data_dir = ensure_wsts_prepared(
        data_dir=cfg["data_dir"],
        manifest_path=cfg["manifest_path"],
        repo_id=wcfg["repo_id"],
        horizon=horizon,
        chip_size=full_chip,
        train_stride=int(wcfg["train_stride"]),
        eval_stride=int(wcfg["eval_stride"]),
        max_windows_train=int(wcfg["max_windows_train"]),
        max_windows_eval=int(wcfg["max_windows_eval"]),
        clip_bounds=wcfg.get("clip_bounds"),
    )

    out_dir = Path(args.output_dir or cfg["output_dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["seeds"]]
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    amp_dtype = (
        torch.bfloat16
        if cfg["training"].get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    train_ds = WildfireSpreadTSDataset(
        "train",
        data_dir=data_dir,
        crop_size=train_crop,
        random_crop=True,
        jitter_radius=int(wcfg.get("train_jitter_radius", 8)),
        max_samples=args.max_train,
    )
    val_ds64 = WildfireSpreadTSDataset(
        "val",
        data_dir=data_dir,
        crop_size=train_crop,
        random_crop=False,
        max_samples=args.max_eval,
    )
    test_ds64 = WildfireSpreadTSDataset(
        "test",
        data_dir=data_dir,
        crop_size=train_crop,
        random_crop=False,
        max_samples=args.max_eval,
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test",
        data_dir=data_dir,
        crop_size=full_chip,
        random_crop=False,
        max_samples=args.max_eval,
    )

    print(
        f"[WSTS] Loaded Zarr splits | train={len(train_ds)} (64x64) | val={len(val_ds64)} (64x64) | "
        f"test={len(test_ds64)} (64x64 & 128x128) | T={horizon} days, K={steps_per_day}/day | device={device}",
        flush=True,
    )

    neural_models = ("fc_nca", "unc_nca", "unet")
    if not args.eval_only:
        for seed in seeds:
            for m in neural_models:
                ckpt_best = out_dir / "checkpoints" / f"seed_{seed}" / m / "best.pt"
                if args.skip_existing and ckpt_best.exists():
                    print(
                        f"[WSTS seed={seed} | {m}] skipping existing {ckpt_best}",
                        flush=True,
                    )
                    continue
                train_wsts_model(
                    model_name=m,
                    cfg=cfg,
                    train_ds=train_ds,
                    val_ds=val_ds64,
                    out_dir=out_dir,
                    device=device,
                    seed=seed,
                    epochs_override=args.epochs,
                )

    all_models = ("persistence", "unet", "unc_nca", "fc_nca")
    eval_grids = [(train_crop, test_ds64), (full_chip, test_ds128)]

    per_grid_model_runs: Dict[Tuple[int, str], List[dict]] = {}
    per_grid_day_runs: Dict[Tuple[int, str, int], List[dict]] = {}
    # Per-seed scores pooled per test fire (independent samples) and per window (secondary).
    level_scores: Dict[Tuple[int, str, str], List[dict]] = {}
    seed0_preds_128: Dict[str, torch.Tensor] = {}

    for name in all_models:
        run_seeds = list(seeds) if name in neural_models else [seeds[0]]
        for s in run_seeds:
            if name == "persistence":
                model = None
                n_params = 0
                tau = 0.5
            else:
                model = build_wsts_model(name, cfg).to(device)
                n_params = model.count_parameters()
                ckpt_path = out_dir / "checkpoints" / f"seed_{s}" / name / "best.pt"
                payload = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(payload["state_dict"])
                val_probs, _, val_tgts, val_valids, _ = predict_wsts_split(
                    name,
                    model,
                    val_ds64,
                    horizon,
                    steps_per_day,
                    viol_eps,
                    device,
                    amp_dtype=amp_dtype,
                )
                tau, _ = tune_threshold_on_val(
                    val_probs, val_tgts, val_valids, thresh_grid
                )

            for gsize, tds in eval_grids:
                bs = 32 if gsize == 64 else 16
                preds, f0s, tgts, valids, phys = predict_wsts_split(
                    name,
                    model,
                    tds,
                    horizon,
                    steps_per_day,
                    viol_eps,
                    device,
                    batch_size=bs,
                    amp_dtype=amp_dtype,
                )
                if gsize == full_chip and s == seeds[0]:
                    seed0_preds_128[name] = preds

                overall_m = compute_masked_binary_metrics(
                    preds, tgts, valids, threshold=tau
                )
                reburn_m = compute_multiday_reburn_metrics(
                    preds, f0s, tgts, valids, threshold=tau
                )
                rec = {
                    "seed": s,
                    "grid_size": gsize,
                    "param_count": n_params,
                    "val_threshold": tau,
                    **overall_m,
                    **reburn_m,
                    **phys,
                }
                per_grid_model_runs.setdefault((gsize, name), []).append(rec)
                if name in neural_models:
                    level_scores.setdefault((gsize, name, "fire"), []).append(
                        group_metrics(preds, tgts, valids, tds.fire_idx, threshold=tau)
                    )
                    level_scores.setdefault((gsize, name, "window"), []).append(
                        group_metrics(
                            preds, tgts, valids, np.arange(len(tds)), threshold=tau
                        )
                    )

                for d in range(horizon):
                    dm = compute_masked_binary_metrics(
                        preds[:, d], tgts[:, d], valids[:, d], threshold=tau
                    )
                    per_grid_day_runs.setdefault((gsize, name, d + 1), []).append(dm)

    summary_rows: List[dict] = []
    horizon_rows: List[dict] = []

    for gsize, _ in eval_grids:
        tag = (
            "64x64 Test (In-Domain Size)"
            if gsize == train_crop
            else f"{gsize}x{gsize} Test (Zero-Shot Scaling)"
        )
        print(
            f"\n=== WildfireSpreadTS {tag} ({len(seeds)} seeds: {seeds}, T={horizon}d, K={steps_per_day}/d) ==="
        )
        for name in all_models:
            runs = per_grid_model_runs[(gsize, name)]
            row: dict = {
                "grid_size": gsize,
                "model": name,
                "display_name": MODEL_DISPLAY[name],
                "n_seeds": len(runs),
                "param_count": runs[0]["param_count"],
            }
            for k in (
                "pr_auc",
                "f1",
                "iou",
                "val_threshold",
                "reburn_rate",
                "reburn_mean_prob",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd

            for pk in (
                "neg_fuel_rate",
                "neg_fuel_mag_all",
                "neg_fuel_mag_violating",
                "fuel_increase_rate",
                "fuel_inc_mag_all",
                "fuel_inc_mag_violating",
                "spontaneous_ignition_rate",
            ):
                if runs[0][pk] is None:
                    row[f"{pk}_mean"] = None
                    row[f"{pk}_std"] = None
                else:
                    m, sd = _mean_std([r[pk] for r in runs])
                    row[f"{pk}_mean"] = m
                    row[f"{pk}_std"] = sd

            summary_rows.append(row)

            if row["neg_fuel_rate_mean"] is None:
                phys_str = "neg_u=   N/A | u_inc=   N/A"
            else:
                phys_str = (
                    f"neg_u={row['neg_fuel_rate_mean'] * 100:5.2f}% (mag={row['neg_fuel_mag_violating_mean']:.4f}) | "
                    f"u_inc={row['fuel_increase_rate_mean'] * 100:5.2f}% (mag={row['fuel_inc_mag_violating_mean']:.4f})"
                )
            print(
                f"{MODEL_DISPLAY[name]:18s} | params={row['param_count']:7d} | "
                f"PR-AUC={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} "
                f"F1={row['f1_mean']:.4f}±{row['f1_std']:.4f} "
                f"IoU={row['iou_mean']:.4f}±{row['iou_std']:.4f} | "
                f"reburn={row['reburn_rate_mean'] * 100:5.2f}%±{row['reburn_rate_std'] * 100:4.2f}% | {phys_str}"
            )

            for d in range(1, horizon + 1):
                druns = per_grid_day_runs[(gsize, name, d)]
                hrow: dict = {
                    "grid_size": gsize,
                    "model": name,
                    "display_name": MODEL_DISPLAY[name],
                    "day": d,
                }
                for k in ("pr_auc", "f1", "iou"):
                    m, sd = _mean_std([r[k] for r in druns])
                    hrow[f"{k}_mean"] = m
                    hrow[f"{k}_std"] = sd
                horizon_rows.append(hrow)

    # Print compact per-day PR-AUC horizon table
    for gsize, _ in eval_grids:
        print(f"\n--- Per-Day PR-AUC ({gsize}x{gsize}) ---")
        header = "Model              | " + " | ".join(
            f"Day {d}       " for d in range(1, horizon + 1)
        )
        print(header)
        for name in all_models:
            cells = []
            for d in range(1, horizon + 1):
                r = next(
                    x
                    for x in horizon_rows
                    if x["grid_size"] == gsize and x["model"] == name and x["day"] == d
                )
                cells.append(f"{r['pr_auc_mean']:.4f}±{r['pr_auc_std']:.3f}")
            print(f"{MODEL_DISPLAY[name]:18s} | " + " | ".join(cells))

    with open(out_dir / "wsts_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(out_dir / "wsts_horizons.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(horizon_rows[0].keys()))
        writer.writeheader()
        writer.writerows(horizon_rows)

    sig_rows: List[dict] = []
    for gsize, _ in eval_grids:
        for level in ("fire", "window"):
            scores = {m: level_scores[(gsize, m, level)] for m in neural_models}
            for r in significance_rows(
                scores,
                [("fc_nca", "unet"), ("fc_nca", "unc_nca")],
                ["pr_auc", "f1", "iou"],
            ):
                sig_rows.append(
                    {"grid_size": gsize, "level": level, "n_seeds": len(seeds), **r}
                )
    print("\n--- Paired FC-NCA minus baseline (scores averaged over seeds first) ---")
    for r in sig_rows:
        print(
            f"{r['grid_size']:3d} {r['level']:6s} n={r['n']:3d} vs {r['baseline']:7s} {r['metric']:6s} "
            f"diff={r['mean_diff']:+.4f} CI95=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4g} wins={r['wins']}/{r['n']}"
        )
    with open(
        out_dir / "wsts_significance.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sig_rows)

    plot_wsts_horizons_and_scaling(
        horizon_rows,
        summary_rows,
        out_path=fig_dir / "wsts_horizons_and_scaling.png",
        horizon=horizon,
        n_seeds=len(seeds),
    )
    qual_idx = plot_wsts_qualitative(
        test_ds128,
        seed0_preds_128,
        out_path=fig_dir / "wsts_rollout_qualitative.png",
        horizon=horizon,
    )

    with open(out_dir / "wsts_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": seeds,
                "horizon": horizon,
                "internal_steps_per_day": steps_per_day,
                "violation_eps": viol_eps,
                "n_train_windows": len(train_ds),
                "n_val_windows": len(val_ds64),
                "n_test_windows": len(test_ds64),
                "summary": summary_rows,
                "horizons": horizon_rows,
                "per_seed": {
                    f"{g}_{m}": v for (g, m), v in per_grid_model_runs.items()
                },
                "significance": sig_rows,
                "qualitative_chip_idx": qual_idx,
            },
            f,
            indent=2,
        )
    print(f"\nSaved WSTS summaries and figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
