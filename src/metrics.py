"""Predictive, physical consistency, and efficiency metrics for wildfire spread models.

Pixel accuracy is intentionally never computed because wildfire masks are sparse (~5-10% active).
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


def compute_fire_mask_metrics(
    f_pred: torch.Tensor,
    f_true: torch.Tensor,
    fire_threshold: float = 0.15,
) -> Dict[str, float]:
    """Compute IoU, F1, and PR-AUC over active fire predictions.

    Args:
        f_pred: predicted fire intensity tensor (..., H, W) in [0, 1].
        f_true: ground-truth fire intensity tensor (..., H, W) in [0, 1].
        fire_threshold: binary threshold defining active fire cells.
    """
    pred_bin = f_pred >= fire_threshold
    true_bin = f_true >= fire_threshold

    tp = (pred_bin & true_bin).sum().item()
    fp = (pred_bin & ~true_bin).sum().item()
    fn = (~pred_bin & true_bin).sum().item()

    union = tp + fp + fn
    iou = 1.0 if union == 0 else float(tp) / float(union)
    denom_f1 = 2 * tp + fp + fn
    f1 = 1.0 if denom_f1 == 0 else float(2 * tp) / float(denom_f1)

    y_true = true_bin.detach().cpu().numpy().ravel().astype(np.uint8)
    y_score = f_pred.detach().float().cpu().numpy().ravel()
    if y_true.sum() == 0:
        pr_auc = 1.0 if (y_score >= fire_threshold).sum() == 0 else 0.0
    else:
        pr_auc = float(average_precision_score(y_true, y_score))

    return {
        "iou": iou,
        "f1": f1,
        "pr_auc": pr_auc,
        "fire_mae": float((f_pred - f_true).abs().mean().item()),
    }


def compute_physical_metrics(
    f_pred_seq: torch.Tensor,
    u_pred_seq: torch.Tensor,
    f_true_seq: torch.Tensor,
    u_true_seq: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    fire_threshold: float = 0.15,
    depleted_fuel_threshold: float = 0.05,
    fire_eps: float = 1.0e-4,
    violation_eps: float = 1.0e-3,
) -> Dict[str, float]:
    """Compute physical consistency metrics over a rollout sequence.

    All sequence tensors have shape (B, T, 1, H, W) covering steps t=1..T.
    f0 and u0 have shape (B, 1, H, W) at t=0.
    Violation rates use tolerance `violation_eps` (default 1e-3) to ignore sub-1e-3
    floating-point jitter, and are paired with mean violation magnitudes.
    """
    # 1. Negative fuel violations: u_pred < -violation_eps, plus magnitudes.
    neg_excess = torch.relu(-u_pred_seq)
    neg_mask = u_pred_seq < -violation_eps
    neg_fuel_rate = float(neg_mask.float().mean().item())
    neg_fuel_mag_all = float(neg_excess.mean().item())
    neg_fuel_mag_violating = (
        float(neg_excess[neg_mask].mean().item()) if neg_mask.any() else 0.0
    )

    # 2. Fuel monotonicity violations: (u_{t+1} - u_t) > violation_eps, plus magnitudes.
    u_full = torch.cat([u0.unsqueeze(1), u_pred_seq], dim=1)  # (B, T+1, 1, H, W)
    du = u_full[:, 1:] - u_full[:, :-1]
    inc_excess = torch.relu(du)
    fuel_inc = du > violation_eps
    fuel_increase_rate = float(fuel_inc.float().mean().item())
    fuel_inc_mag_all = float(inc_excess.mean().item())
    fuel_inc_mag_violating = (
        float(inc_excess[fuel_inc].mean().item()) if fuel_inc.any() else 0.0
    )

    # 3. Re-burn rate:
    #    (a) true_reburn_rate: fraction of depleted cells (u_0 > 0.15, u_pred[t-1] < depleted_thresh)
    #        that falsely re-ignite (f_pred[t] > f_pred[t-1] + 0.01).
    #    (b) gt_scar_fp_rate: fraction of ground-truth burned-out scar cells (u_0 > 0.15,
    #        u_true < depleted_thresh, f_true < fire_threshold) where f_pred >= fire_threshold.
    u0_exp = u0.unsqueeze(1).expand_as(u_true_seq)
    f_prev = torch.cat([f0.unsqueeze(1), f_pred_seq[:, :-1]], dim=1)
    u_prev = u_full[:, :-1]

    self_depleted = (u0_exp > 0.15) & (u_prev < depleted_fuel_threshold)
    self_dep_count = int(self_depleted.sum().item())
    if self_dep_count == 0:
        reburn_rate = 0.0
    else:
        false_reign = (self_depleted & ((f_pred_seq - f_prev) > 0.01)).sum().item()
        reburn_rate = float(false_reign) / float(self_dep_count)

    depleted_scar = (
        (u0_exp > 0.15)
        & (u_true_seq < depleted_fuel_threshold)
        & (f_true_seq < fire_threshold)
    )
    scar_count = int(depleted_scar.sum().item())
    if scar_count == 0:
        gt_scar_fp_rate = 0.0
    else:
        false_scar = (depleted_scar & (f_pred_seq >= fire_threshold)).sum().item()
        gt_scar_fp_rate = float(false_scar) / float(scar_count)

    # 4. Total fuel conservation drift: relative total fuel discrepancy normalized by initial fuel.
    init_fuel_total = u0.sum(dim=(1, 2, 3)).clamp_min(1e-6)  # (B,)
    pred_fuel_total = u_pred_seq.sum(dim=(2, 3, 4))  # (B, T)
    true_fuel_total = u_true_seq.sum(dim=(2, 3, 4))  # (B, T)
    rel_drift_all = (
        pred_fuel_total - true_fuel_total
    ).abs() / init_fuel_total.unsqueeze(1)
    fuel_drift_mean = float(rel_drift_all.mean().item())
    fuel_drift_final = float(rel_drift_all[:, -1].mean().item())

    # 5. Spontaneous ignition rate: far-from-fire cells jumping to active fire in one step.
    B, T, C, H, W = f_prev.shape
    nb_max = F.max_pool2d(
        f_prev.reshape(B * T, C, H, W), kernel_size=3, stride=1, padding=1
    )
    nb_max = nb_max.reshape(B, T, C, H, W)
    far_mask = nb_max <= fire_eps
    far_count = int(far_mask.sum().item())
    if far_count == 0:
        spont_rate = 0.0
    else:
        spont_ign = (far_mask & (f_pred_seq >= fire_threshold)).sum().item()
        spont_rate = float(spont_ign) / float(far_count)

    fuel_mae = float((u_pred_seq - u_true_seq).abs().mean().item())

    return {
        "reburn_rate": reburn_rate,
        "gt_scar_fp_rate": gt_scar_fp_rate,
        "neg_fuel_rate": neg_fuel_rate,
        "neg_fuel_mag_all": neg_fuel_mag_all,
        "neg_fuel_mag_violating": neg_fuel_mag_violating,
        "fuel_increase_rate": fuel_increase_rate,
        "fuel_inc_mag_all": fuel_inc_mag_all,
        "fuel_inc_mag_violating": fuel_inc_mag_violating,
        "fuel_conservation_drift": fuel_drift_final,
        "fuel_conservation_drift_mean": fuel_drift_mean,
        "spontaneous_ignition_rate": spont_rate,
        "fuel_mae": fuel_mae,
    }


def evaluate_rollout_horizons(
    f_pred_seq: torch.Tensor,
    u_pred_seq: torch.Tensor,
    f_true_seq: torch.Tensor,
    u_true_seq: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    horizons: Sequence[int] = (1, 4, 8, 16, 24, 32),
    fire_threshold: float = 0.15,
    depleted_fuel_threshold: float = 0.05,
    violation_eps: float = 1.0e-3,
) -> Dict[str, object]:
    """Compute per-step trajectories, headline horizon metrics, and physical consistency metrics."""
    T = f_pred_seq.shape[1]
    per_step: List[Dict[str, float]] = []

    for t in range(T):
        step_metrics = compute_fire_mask_metrics(
            f_pred_seq[:, t], f_true_seq[:, t], fire_threshold=fire_threshold
        )
        step_metrics["step"] = t + 1
        step_metrics["fuel_mae"] = float(
            (u_pred_seq[:, t] - u_true_seq[:, t]).abs().mean().item()
        )
        per_step.append(step_metrics)

    horizon_summary: Dict[str, Dict[str, float]] = {}
    for h in horizons:
        if 1 <= h <= T:
            horizon_summary[f"t={h}"] = per_step[h - 1]

    overall_pred = compute_fire_mask_metrics(
        f_pred_seq, f_true_seq, fire_threshold=fire_threshold
    )
    physical = compute_physical_metrics(
        f_pred_seq=f_pred_seq,
        u_pred_seq=u_pred_seq,
        f_true_seq=f_true_seq,
        u_true_seq=u_true_seq,
        f0=f0,
        u0=u0,
        fire_threshold=fire_threshold,
        depleted_fuel_threshold=depleted_fuel_threshold,
        violation_eps=violation_eps,
    )

    return {
        "overall": overall_pred,
        "physical": physical,
        "horizons": horizon_summary,
        "per_step": per_step,
    }


@torch.no_grad()
def benchmark_inference_latency(
    model: nn.Module,
    grid_size: int = 64,
    batch_size: int = 1,
    warmup_steps: int = 10,
    measure_steps: int = 50,
    device: torch.device | str = "cuda",
) -> float:
    """Measure single-step inference latency in milliseconds."""
    dev = torch.device(
        device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    model.eval()
    static = torch.rand(batch_size, 4, grid_size, grid_size, device=dev)
    f = torch.rand(batch_size, 1, grid_size, grid_size, device=dev)
    u = torch.rand(batch_size, 1, grid_size, grid_size, device=dev)

    # Warmup
    if hasattr(model, "init_hidden"):
        c = model.init_hidden(f)
        for _ in range(warmup_steps):
            f, u, c = model.step(static, f, u, c)
    else:
        for _ in range(warmup_steps):
            f, u = model.step(static, f, u)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    if hasattr(model, "init_hidden"):
        c = model.init_hidden(f)
        for _ in range(measure_steps):
            f, u, c = model.step(static, f, u, c)
    else:
        for _ in range(measure_steps):
            f, u = model.step(static, f, u)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / float(measure_steps)
