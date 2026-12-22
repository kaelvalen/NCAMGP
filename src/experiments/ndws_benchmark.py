"""Multi-seed real-world satellite benchmark on Next Day Wildfire Spread (NDWS).

Evaluates Persistence, GroupNorm 2D U-Net (single-step), Unconstrained NCA (K=8 internal steps),
and FC-NCA (K=8 internal steps) across seeds [42, 43, 44] with strict cloud-mask (-1) exclusion,
probability-space float32 loss, validation-calibrated thresholds, subset breakdowns, and honest
visual failure analysis.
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
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.data.ndws import NDWSDataset, ensure_ndws_downloaded
from src.eval import MODEL_COLORS, MODEL_DISPLAY, _mean_std
from src.models import FuelConservingNCA, WildfireUNet
from src.train import set_seed


class MaskedNDWSLoss(nn.Module):
    """Probability-space Focal-BCE + Soft Dice strictly masked to valid (FireMask >= 0) pixels."""

    def __init__(
        self,
        focal_bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_gamma: float = 2.0,
        pos_weight: float = 6.0,
    ) -> None:
        super().__init__()
        self.focal_bce_weight = float(focal_bce_weight)
        self.dice_weight = float(dice_weight)
        self.focal_gamma = float(focal_gamma)
        self.pos_weight = float(pos_weight)

    def forward(
        self,
        f_prob: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        p = f_prob.float().clamp(1e-6, 1.0 - 1e-6)
        y = target.float()
        m = valid_mask.float()

        bce = -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p))
        pt = y * p + (1.0 - y) * (1.0 - p)
        focal = (1.0 - pt).pow(self.focal_gamma)
        pw = torch.where(
            y > 0.5, torch.full_like(y, self.pos_weight), torch.ones_like(y)
        )
        loss_bce = (m * pw * focal * bce).sum() / m.sum().clamp_min(1.0)

        pm = p * m
        ym = y * m
        loss_dice = 1.0 - (2.0 * (pm * ym).sum() + 1.0) / (pm.sum() + ym.sum() + 1.0)

        total = self.focal_bce_weight * loss_bce + self.dice_weight * loss_dice
        return total, {
            "total": float(total.item()),
            "focal_bce": float(loss_bce.item()),
            "dice": float(loss_dice.item()),
        }


def compute_masked_binary_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float,
) -> Dict[str, float]:
    """Compute IoU, F1, and PR-AUC strictly over valid (FireMask >= 0) pixels."""
    vm = valid_mask.bool()
    if not vm.any():
        return {"iou": 0.0, "f1": 0.0, "pr_auc": 0.0}

    p_v = probs[vm].float()
    y_v = targets[vm] >= 0.5
    pred_bin = p_v >= threshold

    tp = int((pred_bin & y_v).sum().item())
    fp = int((pred_bin & ~y_v).sum().item())
    fn = int((~pred_bin & y_v).sum().item())

    union = tp + fp + fn
    iou = 1.0 if union == 0 else float(tp) / float(union)
    denom_f1 = 2 * tp + fp + fn
    f1 = 1.0 if denom_f1 == 0 else float(2 * tp) / float(denom_f1)

    y_np = y_v.cpu().numpy().astype(np.uint8)
    p_np = p_v.cpu().numpy()
    if y_np.sum() == 0:
        pr_auc = 1.0 if fp == 0 else 0.0
    else:
        pr_auc = float(average_precision_score(y_np, p_np))

    return {"iou": iou, "f1": f1, "pr_auc": pr_auc}


def build_ndws_model(model_name: str, cfg: dict) -> nn.Module:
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
    raise ValueError(f"Unknown NDWS model: {model_name}")


@torch.no_grad()
def predict_split(
    model_name: str,
    model: Optional[nn.Module],
    dataset: NDWSDataset,
    internal_steps: int,
    violation_eps: float,
    device: torch.device,
    batch_size: int = 128,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, Dict[str, Optional[float]]]:
    """Run inference over an NDWS split and collect internal physical stats for K-step NCAs."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = []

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

    for batch in loader:
        static = batch["static"].to(device)
        f0 = batch["f0"].to(device)
        u0 = batch["u0"].to(device)
        v_mask = batch["target_valid"].to(device)  # (B, 1, H, W)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
        ):
            if model_name == "persistence":
                f_pred = f0
            elif model_name == "unet":
                assert model is not None
                f_pred = model.predict_fire_prob(static, f0, u0)
            else:
                assert model is not None
                f_seq, u_seq = model.rollout(static, f0, u0, steps=internal_steps)
                f_pred = f_seq[:, -1]

                # Internal K-step physical consistency strictly on valid pixels.
                vm_seq = v_mask.unsqueeze(1).expand_as(u_seq)
                u_v = u_seq.float()
                u_full = torch.cat([u0.float().unsqueeze(1), u_v], dim=1)
                du = u_full[:, 1:] - u_full[:, :-1]

                neg_ex = torch.relu(-u_v)[vm_seq]
                neg_m = neg_ex > violation_eps
                neg_total_cells += int(neg_ex.numel())
                neg_count += int(neg_m.sum().item())
                neg_mag_all_sum += float(neg_ex.sum().item())
                neg_viol_sum += float(neg_ex[neg_m].sum().item())

                inc_ex = torch.relu(du)[vm_seq]
                inc_m = inc_ex > violation_eps
                inc_total_trans += int(inc_ex.numel())
                inc_count += int(inc_m.sum().item())
                inc_mag_all_sum += float(inc_ex.sum().item())
                inc_viol_sum += float(inc_ex[inc_m].sum().item())

                # Spontaneous ignition across internal steps (>1e-4 neighborhood mask).
                f_prev = torch.cat(
                    [f0.float().unsqueeze(1), f_seq[:, :-1].float()], dim=1
                )
                B, K, C, H, W = f_prev.shape
                nb_max = F.max_pool2d(f_prev.reshape(B * K, C, H, W), 3, 1, 1).reshape(
                    B, K, C, H, W
                )
                far_m = (nb_max <= 1e-4) & vm_seq
                far_total += int(far_m.sum().item())
                spont_count += int((far_m & (f_seq.float() >= 0.15)).sum().item())

        preds.append(f_pred.float().cpu())

    all_preds = torch.cat(preds, dim=0)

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
        # Single-pass U-Net and Persistence have no internal fuel rollout dynamics -> N/A.
        phys = {
            "neg_fuel_rate": None,
            "neg_fuel_mag_all": None,
            "neg_fuel_mag_violating": None,
            "fuel_increase_rate": None,
            "fuel_inc_mag_all": None,
            "fuel_inc_mag_violating": None,
            "spontaneous_ignition_rate": None,
        }

    return all_preds, phys


def tune_threshold_on_val(
    val_probs: torch.Tensor,
    val_targets: torch.Tensor,
    val_valid: torch.Tensor,
    threshold_grid: Sequence[float],
) -> Tuple[float, Dict[str, float]]:
    """Select decision threshold strictly on the validation split maximizing F1 (and IoU)."""
    vm = val_valid.bool()
    p_v = val_probs[vm].float()
    y_v = val_targets[vm] >= 0.5

    best_t = float(threshold_grid[0])
    best_f1 = -1.0
    for t in threshold_grid:
        pred_bin = p_v >= float(t)
        tp = int((pred_bin & y_v).sum().item())
        fp = int((pred_bin & ~y_v).sum().item())
        fn = int((~pred_bin & y_v).sum().item())
        denom = 2 * tp + fp + fn
        f1 = 1.0 if denom == 0 else float(2 * tp) / float(denom)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    metrics = compute_masked_binary_metrics(
        val_probs, val_targets, val_valid, threshold=best_t
    )
    return best_t, metrics


def train_ndws_model(
    model_name: str,
    cfg: dict,
    train_ds: NDWSDataset,
    val_ds: NDWSDataset,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    epochs_override: Optional[int] = None,
) -> Dict[str, object]:
    set_seed(seed)
    model = build_ndws_model(model_name, cfg).to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
    internal_steps = int(cfg["ndws"]["internal_steps"])
    viol_eps = float(ecfg["violation_eps"])
    amp_dtype = (
        torch.bfloat16
        if tcfg.get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    lw = tcfg["loss_weights"]
    criterion = MaskedNDWSLoss(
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

    val_targets = val_ds.target_fire.float()
    val_valid = val_ds.target_valid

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
            static = batch["static"].to(device, non_blocking=True)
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
                    f_prob = model.predict_fire_prob(static, f0, u0)
                else:
                    f_seq, _ = model.rollout(static, f0, u0, steps=internal_steps)
                    f_prob = f_seq[:, -1]
                loss, parts = criterion(f_prob, target, v_mask)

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

        should_val = ((epoch + 1) % 5 == 0) or (epoch == epochs - 1) or (epoch == 0)
        if should_val:
            val_probs, _ = predict_split(
                model_name,
                model,
                val_ds,
                internal_steps,
                viol_eps,
                device,
                amp_dtype=amp_dtype,
            )
            tau, val_m = tune_threshold_on_val(
                val_probs, val_targets, val_valid, ecfg["threshold_grid"]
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
                f"[NDWS seed={seed} | {model_name:7s}] ep {epoch + 1:02d}/{epochs} | "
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


def compute_test_subset_masks(
    test_ds: NDWSDataset, internal_steps: int
) -> Dict[str, np.ndarray]:
    """Partition test chips into scientifically meaningful diagnostic subsets."""
    f0 = test_ds.f0.float()  # (N, 1, H, W)
    tgt = test_ds.target_fire.float()
    v_tgt = test_ds.target_valid.bool()
    v_prev = test_ds.prev_valid.bool()

    N = f0.shape[0]
    active_prev = (f0 >= 0.5).any(dim=(1, 2, 3)).numpy()
    zero_prev = ~active_prev

    tgt_pos = (tgt >= 0.5) & v_tgt
    has_tgt_fire = tgt_pos.any(dim=(1, 2, 3)).numpy()
    # True extinction requires clear visibility on day t+1 (>=80% valid pixels, not total cloud cover).
    tgt_clear = (v_tgt.float().mean(dim=(1, 2, 3)) >= 0.80).numpy()
    extinct = (~has_tgt_fire) & tgt_clear

    k_size = 2 * internal_steps + 1
    reach = F.max_pool2d(f0, kernel_size=k_size, stride=1, padding=internal_steps) > 0.5
    has_nonlocal_jump = (tgt_pos & (~reach)).any(dim=(1, 2, 3)).numpy()
    local_spread = has_tgt_fire & (~has_nonlocal_jump) & active_prev

    prev_cloud_frac = (~v_prev).float().mean(dim=(1, 2, 3)).numpy()
    heavy_cloud = prev_cloud_frac > 0.05

    return {
        "overall": np.ones(N, dtype=bool),
        "active_prev_fire": active_prev,
        "zero_prev_fire": zero_prev,
        "local_within_K": local_spread,
        "nonlocal_beyond_K": has_nonlocal_jump,
        "extinction_zero_tgt": extinct,
        "heavy_prev_cloud": heavy_cloud,
    }


def _render_ndws_chip(
    ndvi: np.ndarray,
    prev_fire: np.ndarray,
    fire_prob: np.ndarray,
    valid_mask: np.ndarray,
    is_gt: bool = False,
) -> np.ndarray:
    """Render NDVI background, cloud/nodata mask (slate), prev fire contour, and fire intensity."""
    rgb = np.zeros((*ndvi.shape, 3), dtype=np.float32)
    u = np.clip(ndvi, 0.0, 1.0)
    rgb[..., 0] = 0.14 + 0.14 * u
    rgb[..., 1] = 0.14 + 0.42 * u
    rgb[..., 2] = 0.12 + 0.08 * u

    # Cloud / nodata pixels (-1) rendered in distinct cool gray-blue.
    rgb[~valid_mask] = np.array([0.45, 0.50, 0.58], dtype=np.float32)

    fc = np.clip(fire_prob, 0.0, 1.0)
    alpha = (
        (fc >= 0.5).astype(np.float32) * 0.92 if is_gt else np.clip(fc * 1.4, 0.0, 1.0)
    )
    alpha = alpha * valid_mask.astype(np.float32)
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


def plot_ndws_comparison(
    agg_overall: Dict[str, dict],
    subset_rows: List[dict],
    out_path: Path,
    n_seeds: int,
    internal_steps: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))
    order = ("fc_nca", "unc_nca", "unet", "persistence")
    x = np.arange(len(order))

    # Panel 1: Overall PR-AUC, F1, IoU grouped bars.
    ax = axes[0]
    bw = 0.25
    for m_idx, (mk, label, col) in enumerate(
        [
            ("pr_auc", "PR-AUC", "#4c78a8"),
            ("f1", "F1", "#f58518"),
            ("iou", "IoU", "#54a24b"),
        ]
    ):
        means = [agg_overall[n][f"{mk}_mean"] for n in order]
        stds = [agg_overall[n][f"{mk}_std"] for n in order]
        ax.bar(
            x + (m_idx - 1) * bw,
            means,
            yerr=stds,
            width=bw,
            capsize=2.5,
            label=label,
            color=col,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_DISPLAY[n] for n in order], rotation=18, ha="right", fontsize=8.5
    )
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Score (Valid Pixels)")
    ax.set_title("Overall NDWS Test Performance", fontsize=9.8)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel 2: Local (within K steps) vs Non-Local (>K steps) PR-AUC breakdown.
    ax2 = axes[1]
    bw2 = 0.34
    loc_m = [
        next(
            r["pr_auc_mean"]
            for r in subset_rows
            if r["subset"] == "local_within_K" and r["model"] == n
        )
        for n in order
    ]
    loc_s = [
        next(
            r["pr_auc_std"]
            for r in subset_rows
            if r["subset"] == "local_within_K" and r["model"] == n
        )
        for n in order
    ]
    non_m = [
        next(
            r["pr_auc_mean"]
            for r in subset_rows
            if r["subset"] == "nonlocal_beyond_K" and r["model"] == n
        )
        for n in order
    ]
    non_s = [
        next(
            r["pr_auc_std"]
            for r in subset_rows
            if r["subset"] == "nonlocal_beyond_K" and r["model"] == n
        )
        for n in order
    ]
    ax2.bar(
        x - bw2 / 2,
        loc_m,
        yerr=loc_s,
        width=bw2,
        capsize=2.5,
        label=f"Local Spread (<= {internal_steps} km)",
        color="#2ca02c",
    )
    ax2.bar(
        x + bw2 / 2,
        non_m,
        yerr=non_s,
        width=bw2,
        capsize=2.5,
        label=f"Has Jump (> {internal_steps} km)",
        color="#d62728",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [MODEL_DISPLAY[n] for n in order], rotation=18, ha="right", fontsize=8.5
    )
    ax2.set_ylim(0, 0.65)
    ax2.set_ylabel("PR-AUC (Valid Pixels)")
    ax2.set_title(f"Local Reach vs. Non-Local Jumps (K={internal_steps})", fontsize=9.8)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(True, axis="y", alpha=0.25)

    # Panel 3: Internal K-step Physical Violations (FC-NCA vs Unconstrained NCA only; U-Net is single-step N/A).
    ax3 = axes[2]
    nca_models = ("fc_nca", "unc_nca")
    nx = np.arange(len(nca_models))
    bw3 = 0.28
    neg_m = [agg_overall[n]["neg_fuel_rate_mean"] * 100.0 for n in nca_models]
    neg_s = [agg_overall[n]["neg_fuel_rate_std"] * 100.0 for n in nca_models]
    inc_m = [agg_overall[n]["fuel_increase_rate_mean"] * 100.0 for n in nca_models]
    inc_s = [agg_overall[n]["fuel_increase_rate_std"] * 100.0 for n in nca_models]
    neg_err = [np.minimum(neg_m, neg_s), neg_s]
    inc_err = [np.minimum(inc_m, inc_s), inc_s]
    ax3.bar(
        nx - bw3 / 2,
        neg_m,
        yerr=neg_err,
        width=bw3,
        capsize=3,
        label="Neg Fuel (<-1e-3)",
        color="#17becf",
    )
    ax3.bar(
        nx + bw3 / 2,
        inc_m,
        yerr=inc_err,
        width=bw3,
        capsize=3,
        label="Fuel Inc (>1e-3)",
        color="#9467bd",
    )
    ax3.set_xticks(nx)
    ax3.set_xticklabels([MODEL_DISPLAY[n] for n in nca_models], fontsize=9)
    ax3.set_ylabel("Violation Rate (%)")
    ax3.set_title(
        f"Internal K={internal_steps} Fuel Violations (U-Net: N/A)", fontsize=9.8
    )
    ax3.legend(frameon=False, fontsize=8)
    ax3.grid(True, axis="y", alpha=0.25)
    top3 = max([m + s for m, s in zip(neg_m + inc_m, neg_s + inc_s)] + [1.0])
    ax3.set_ylim(0, top3 * 1.25)

    fig.suptitle(
        f"Next Day Wildfire Spread (NDWS) Satellite Benchmark (mean ± std over {n_seeds} seeds)",
        fontsize=11.2,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ndws_failure_cases(
    test_ds: NDWSDataset,
    seed0_preds: Dict[str, torch.Tensor],
    subsets: Dict[str, np.ndarray],
    internal_steps: int,
    out_path: Path,
) -> Dict[str, int]:
    """Select and visualize 4 concrete test chips: local success + 3 honest failure modes."""
    f0 = test_ds.f0.float()[:, 0]
    u0 = test_ds.u0.float()[:, 0]
    tgt = test_ds.target_fire.float()[:, 0]
    v_tgt = test_ds.target_valid[:, 0]
    v_prev = test_ds.prev_valid[:, 0]
    fc_p = seed0_preds["fc_nca"][:, 0]
    unc_p = seed0_preds["unc_nca"][:, 0]
    unet_p = seed0_preds["unet"][:, 0]

    # 1. Non-local jump >K steps: largest fire area outside K-step reach
    k_size = 2 * internal_steps + 1
    reach = F.max_pool2d(f0.unsqueeze(1), k_size, 1, internal_steps)[:, 0] > 0.5
    outside_area = ((tgt >= 0.5) & v_tgt & (~reach)).sum(dim=(1, 2)).numpy()
    idx_jump = int(np.argmax(outside_area))

    # 2. Extinction / suppression: clear day t+1 (>=95% unmasked), FireMask==0 everywhere, large PrevFireMask
    ext_idxs = np.where(
        subsets["extinction_zero_tgt"]
        & (v_tgt.float().mean(dim=(1, 2)).numpy() >= 0.95)
    )[0]
    if ext_idxs.size == 0:
        ext_idxs = np.where(subsets["extinction_zero_tgt"])[0]
    if ext_idxs.size > 0:
        prev_areas = (f0[ext_idxs] >= 0.5).sum(dim=(1, 2)).numpy()
        idx_ext = int(ext_idxs[np.argmax(prev_areas)])
    else:
        idx_ext = 0

    # 3. Heavy cloud occlusion on day t / t+1 with active fire
    cloud_score = (
        (~v_prev).float().mean(dim=(1, 2)) + (~v_tgt).float().mean(dim=(1, 2))
    ).numpy()
    has_fire = ((tgt >= 0.5) & v_tgt).sum(dim=(1, 2)).numpy() >= 15
    cloud_candidates = np.where(has_fire)[0]
    idx_cloud = (
        int(cloud_candidates[np.argmax(cloud_score[cloud_candidates])])
        if cloud_candidates.size > 0
        else 1
    )

    # 4. Clean local spread success (high FC-NCA overlap on a spreading fire within K steps)
    loc_idxs = np.where(subsets["local_within_K"])[0]
    best_loc_score = -1.0
    idx_loc = int(loc_idxs[0]) if loc_idxs.size > 0 else 2
    for idx in loc_idxs:
        t_area = int(((tgt[idx] >= 0.5) & v_tgt[idx]).sum().item())
        if t_area < 30:
            continue
        inter = (((fc_p[idx] >= 0.35) & (tgt[idx] >= 0.5)) & v_tgt[idx]).sum().item()
        union = (((fc_p[idx] >= 0.35) | (tgt[idx] >= 0.5)) & v_tgt[idx]).sum().item()
        sc = inter / max(1, union)
        if sc > best_loc_score:
            best_loc_score = sc
            idx_loc = int(idx)

    selected = [
        ("Local Spread (Success)", idx_loc),
        (f"Non-Local Jump (> {internal_steps} km)", idx_jump),
        ("Overnight Extinction", idx_ext),
        ("Cloud / Sensor Masking", idx_cloud),
    ]

    fig, axes = plt.subplots(4, 5, figsize=(12.8, 10.2))
    col_titles = [
        "Day t (PrevFire)",
        "Day t+1 (GT Fire)",
        "FC-NCA (Ours)",
        "Unconstrained NCA",
        "2D U-Net",
    ]

    for r, (row_label, idx) in enumerate(selected):
        ndvi_np = u0[idx].numpy()
        pf_np = f0[idx].numpy()
        gt_np = tgt[idx].numpy()
        vp_np = v_prev[idx].numpy()
        vt_np = v_tgt[idx].numpy()

        panels = [
            _render_ndws_chip(ndvi_np, pf_np, pf_np, vp_np, is_gt=True),
            _render_ndws_chip(ndvi_np, pf_np, gt_np, vt_np, is_gt=True),
            _render_ndws_chip(ndvi_np, pf_np, fc_p[idx].numpy(), vt_np, is_gt=False),
            _render_ndws_chip(ndvi_np, pf_np, unc_p[idx].numpy(), vt_np, is_gt=False),
            _render_ndws_chip(ndvi_np, pf_np, unet_p[idx].numpy(), vt_np, is_gt=False),
        ]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, interpolation="nearest")
            # Overlay white dashed contour of Day-t PrevFireMask on prediction panels for spatial reference.
            if c >= 1 and (pf_np >= 0.5).any():
                ax.contour(
                    (pf_np >= 0.5).astype(float),
                    levels=[0.5],
                    colors=["#ffffff"],
                    linestyles="--",
                    linewidths=0.75,
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f"{row_label}\n(chip #{idx})", fontsize=8.8)

    fig.suptitle(
        "NDWS Qualitative & Failure Case Analysis (Green=NDVI, Gray-Blue=Cloud/-1, White Dashed=Day t Fire)",
        fontsize=10.8,
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {label: idx for label, idx in selected}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate FC-NCA and baselines on NDWS."
    )
    parser.add_argument("--config", type=str, default="configs/ndws.yaml")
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

    data_dir = ensure_ndws_downloaded(cfg["data_dir"], cfg["ndws"]["repo_id"])
    out_dir = Path(args.output_dir or cfg["output_dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["seeds"]]
    internal_steps = int(cfg["ndws"]["internal_steps"])
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    amp_dtype = (
        torch.bfloat16
        if cfg["training"].get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    t0 = time.perf_counter()
    clip_bounds = cfg["ndws"]["clip_bounds"]
    train_ds = NDWSDataset(
        "train", data_dir=data_dir, clip_bounds=clip_bounds, max_samples=args.max_train
    )
    val_ds = NDWSDataset(
        "eval", data_dir=data_dir, clip_bounds=clip_bounds, max_samples=args.max_eval
    )
    test_ds = NDWSDataset(
        "test", data_dir=data_dir, clip_bounds=clip_bounds, max_samples=args.max_eval
    )
    print(
        f"Loaded NDWS splits in {time.perf_counter() - t0:.2f}s | "
        f"train={len(train_ds)}, eval={len(val_ds)}, test={len(test_ds)} | device={device} | K={internal_steps}",
        flush=True,
    )

    neural_models = ("fc_nca", "unc_nca", "unet")
    if not args.eval_only:
        for seed in seeds:
            for m in neural_models:
                ckpt_best = out_dir / "checkpoints" / f"seed_{seed}" / m / "best.pt"
                if args.skip_existing and ckpt_best.exists():
                    print(
                        f"[NDWS seed={seed} | {m}] skipping existing {ckpt_best}",
                        flush=True,
                    )
                    continue
                train_ndws_model(
                    model_name=m,
                    cfg=cfg,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    out_dir=out_dir,
                    device=device,
                    seed=seed,
                    epochs_override=args.epochs,
                )

    # Full multi-seed evaluation on test split + subset breakdowns.
    subsets = compute_test_subset_masks(test_ds, internal_steps=internal_steps)
    print("\n=== NDWS Test Subset Counts ===")
    for sname, smask in subsets.items():
        print(
            f"  {sname:22s}: {int(smask.sum()):4d} / {len(test_ds)} ({smask.mean() * 100:5.1f}%)"
        )

    val_targets = val_ds.target_fire.float()
    val_valid = val_ds.target_valid
    test_targets = test_ds.target_fire.float()
    test_valid = test_ds.target_valid

    all_models = ("persistence", "unet", "unc_nca", "fc_nca")
    per_model_runs: Dict[str, List[dict]] = {m: [] for m in all_models}
    per_subset_runs: Dict[Tuple[str, str], List[dict]] = {}
    seed0_preds: Dict[str, torch.Tensor] = {}

    for name in all_models:
        run_seeds = list(seeds) if name in neural_models else [seeds[0]]
        for s in run_seeds:
            if name == "persistence":
                model = None
                n_params = 0
                tau = 0.5
            else:
                model = build_ndws_model(name, cfg).to(device)
                n_params = model.count_parameters()
                ckpt_path = out_dir / "checkpoints" / f"seed_{s}" / name / "best.pt"
                payload = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(payload["state_dict"])
                val_probs, _ = predict_split(
                    name,
                    model,
                    val_ds,
                    internal_steps,
                    viol_eps,
                    device,
                    amp_dtype=amp_dtype,
                )
                tau, _ = tune_threshold_on_val(
                    val_probs, val_targets, val_valid, thresh_grid
                )

            test_probs, phys = predict_split(
                name,
                model,
                test_ds,
                internal_steps,
                viol_eps,
                device,
                amp_dtype=amp_dtype,
            )
            if s == seeds[0]:
                seed0_preds[name] = test_probs

            overall_m = compute_masked_binary_metrics(
                test_probs, test_targets, test_valid, threshold=tau
            )
            rec = {
                "seed": s,
                "param_count": n_params,
                "val_threshold": tau,
                **overall_m,
                **phys,
            }
            per_model_runs[name].append(rec)

            for sname, smask in subsets.items():
                idxs = np.where(smask)[0]
                key = (sname, name)
                per_subset_runs.setdefault(key, [])
                if idxs.size == 0:
                    per_subset_runs[key].append(
                        {
                            "iou": float("nan"),
                            "f1": float("nan"),
                            "pr_auc": float("nan"),
                            "fp_rate": float("nan"),
                        }
                    )
                else:
                    idx_t = torch.from_numpy(idxs)
                    sub_m = compute_masked_binary_metrics(
                        test_probs[idx_t],
                        test_targets[idx_t],
                        test_valid[idx_t],
                        threshold=tau,
                    )
                    # False-positive fire fraction (especially informative on extinction chips where target==0).
                    vm_s = test_valid[idx_t].bool()
                    fp_rate = float(
                        (
                            (test_probs[idx_t][vm_s] >= tau)
                            & (test_targets[idx_t][vm_s] < 0.5)
                        )
                        .float()
                        .mean()
                        .item()
                    )
                    sub_m["fp_rate"] = fp_rate
                    per_subset_runs[key].append(sub_m)

    # Aggregate overall metrics.
    agg_overall: Dict[str, dict] = {}
    summary_rows = []
    print(
        f"\n=== NDWS Test Evaluation ({len(seeds)} seeds: {seeds}, K={internal_steps}, eps={viol_eps:.0e}) ==="
    )
    for name in all_models:
        runs = per_model_runs[name]
        row: dict = {
            "model": name,
            "display_name": MODEL_DISPLAY[name],
            "n_seeds": len(runs),
            "param_count": runs[0]["param_count"],
        }
        for k in ("iou", "f1", "pr_auc", "val_threshold"):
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

        agg_overall[name] = row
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
            f"IoU={row['iou_mean']:.4f}±{row['iou_std']:.4f} (tau={row['val_threshold_mean']:.2f}) | {phys_str}"
        )

    # Aggregate subset breakdown.
    subset_rows = []
    print("\n=== NDWS Test Subset Breakdown (PR-AUC / IoU / FP-rate) ===")
    for sname, smask in subsets.items():
        n_chips = int(smask.sum())
        for name in all_models:
            runs = per_subset_runs[(sname, name)]
            srow: dict = {
                "subset": sname,
                "n_chips": n_chips,
                "model": name,
                "display_name": MODEL_DISPLAY[name],
            }
            for k in ("pr_auc", "f1", "iou", "fp_rate"):
                vals = [r[k] for r in runs if not np.isnan(r[k])]
                if not vals:
                    srow[f"{k}_mean"] = None
                    srow[f"{k}_std"] = None
                else:
                    m, sd = _mean_std(vals)
                    srow[f"{k}_mean"] = m
                    srow[f"{k}_std"] = sd
            subset_rows.append(srow)
            if (
                sname
                in (
                    "local_within_K",
                    "nonlocal_beyond_K",
                    "extinction_zero_tgt",
                    "heavy_prev_cloud",
                )
                and n_chips > 0
            ):
                print(
                    f"  [{sname:19s} n={n_chips:4d}] {MODEL_DISPLAY[name]:18s} | "
                    f"PR-AUC={srow['pr_auc_mean']:.4f}±{srow['pr_auc_std']:.4f} "
                    f"IoU={srow['iou_mean']:.4f}±{srow['iou_std']:.4f} "
                    f"FP_rate={srow['fp_rate_mean'] * 100:.3f}%"
                )

    # Save CSVs & JSON.
    with open(out_dir / "ndws_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(out_dir / "ndws_subsets.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(subset_rows[0].keys()))
        writer.writeheader()
        writer.writerows(subset_rows)

    failure_chips = plot_ndws_failure_cases(
        test_ds,
        seed0_preds,
        subsets,
        internal_steps=internal_steps,
        out_path=fig_dir / "ndws_failures.png",
    )
    plot_ndws_comparison(
        agg_overall,
        subset_rows,
        out_path=fig_dir / "ndws_comparison.png",
        n_seeds=len(seeds),
        internal_steps=internal_steps,
    )

    with open(out_dir / "ndws_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": seeds,
                "internal_steps": internal_steps,
                "violation_eps": viol_eps,
                "subset_counts": {k: int(v.sum()) for k, v in subsets.items()},
                "overall": agg_overall,
                "subsets": subset_rows,
                "per_seed": per_model_runs,
                "failure_case_chips": failure_chips,
            },
            f,
            indent=2,
        )
    print(f"\nSaved NDWS summaries and figures to {out_dir}")


if __name__ == "__main__":
    main()
