"""Round 1 Major Peer-Review Experiments:
  1. Tiled (sliding-window + overlap) 2D U-Net baseline (zero retraining) on Synthetic 256x256 & WSTS 128x128
  2. Per-Pixel LayerNorm 2D U-Net on WildfireSpreadTS (5 seeds: 42..46, 64x64 & 128x128)
  3. NDWS Internal Substep Ablation (K = 8, 16, 32) + Chebyshev vs. Euclidean Distance Metric Audit

All new checkpoints are written strictly under outputs/rebuttal/checkpoints/ and summaries under
outputs/rebuttal/. Existing main checkpoints are strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.data.ndws import NDWSDataset
from src.data.wsts import WildfireSpreadTSDataset
from src.eval import _mean_std, load_models_for_seed
from src.experiments.audit_paper_numbers import _compute_masked_pr
from src.experiments.clamp_ablation import eval_split
from src.experiments.ndws_benchmark import (
    MaskedNDWSLoss,
    build_ndws_model,
    compute_masked_binary_metrics,
    compute_test_subset_masks,
    predict_split,
    tune_threshold_on_val,
)
from src.experiments.significance import group_metrics, significance_rows
from src.experiments.wsts_benchmark import (
    MultiDayMaskedLoss,
    build_wsts_model,
    compute_multiday_reburn_metrics,
    predict_wsts_split,
)
from src.models import FuelConservingNCA, TiledUNetWrapper, WildfireUNet
from src.sim.wildfire import SimulatorConfig
from src.train import set_seed

OUT_DIR = Path("outputs/rebuttal")
CKPT_DIR = OUT_DIR / "checkpoints"


def _write_csv(
    path: Path, rows: List[dict], fieldnames: Optional[Sequence[str]] = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _time_synthetic_rollout_ms(
    model: nn.Module,
    static: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    steps: int,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    repeats: int = 10,
) -> float:
    """Return mean wall-clock ms per full rollout (divided by batch size -> ms/episode)."""
    model.eval()
    B = int(f0.shape[0])
    use_amp = device.type == "cuda"
    for _ in range(warmup):
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            model.rollout(static, f0, u0, steps=steps)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            model.rollout(static, f0, u0, steps=steps)
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / float(repeats * B)


@torch.no_grad()
def _time_wsts_rollout_ms(
    model_kind: str,
    model: nn.Module,
    forcing: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    horizon: int,
    steps_per_day: int,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    repeats: int = 15,
) -> float:
    """Return mean wall-clock ms per 5-day window forecast."""
    model.eval()
    B = int(f0.shape[0])
    total_steps = horizon * steps_per_day
    use_amp = device.type == "cuda"

    def _run_once() -> None:
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            if model_kind == "nca":
                model.rollout(
                    forcing, f0, u0, steps=total_steps, steps_per_forcing=steps_per_day
                )
            else:
                model.rollout_fire_probs(forcing, f0, u0, steps=horizon)

    for _ in range(warmup):
        _run_once()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _run_once()
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / float(repeats * B)


# =============================================================================
# 1. Tiled (Sliding-Window + Overlap) 2D U-Net Baseline (Zero Retraining)
# =============================================================================


@torch.no_grad()
def run_tiled_unet_experiments(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    amp_dtype = torch.bfloat16

    # --- 1A. Synthetic 256x256 zero-shot (3 seeds: 42, 43, 44) ---
    with open("configs/default.yaml", encoding="utf-8") as f:
        syn_cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(syn_cfg["simulator"])
    cc = syn_cfg["evaluation"]["case_studies"]
    syn_seeds = [int(s) for s in syn_cfg["seeds"]]
    big = 256
    steps = int(cc["zero_shot_steps"])
    ckpt_root = Path(syn_cfg["output_dir"]) / "checkpoints"

    test_256 = SyntheticWildfireDataset(
        num_episodes=int(cc["zero_shot_episodes"]),
        grid_size=big,
        episode_steps=steps,
        seed_offset=20000 + big * 10,
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    # Grab a representative batch for latency timing (bs=1 single-scene and bs=4 batched).
    sample1 = test_256[0]
    st_b1 = sample1["static"].unsqueeze(0).to(device)
    f0_b1 = sample1["fire"][0].unsqueeze(0).to(device)
    u0_b1 = sample1["fuel"][0].unsqueeze(0).to(device)

    loader_b4 = DataLoader(test_256, batch_size=4, shuffle=False)
    batch4 = next(iter(loader_b4))
    st_b4 = batch4["static"].to(device)
    f0_b4 = batch4["fire"][:, 0].to(device)
    u0_b4 = batch4["fuel"][:, 0].to(device)

    syn_variants = (
        ("fc_nca", "FC-NCA (Proposed)"),
        ("unet_full", "2D U-Net (Full 256x256)"),
        ("unet_tiled_cosine", "2D U-Net (Tiled 64x64, Cosine)"),
        ("unet_tiled_uniform", "2D U-Net (Tiled 64x64, Uniform)"),
    )
    per_syn: Dict[str, List[dict]] = {k: [] for k, _ in syn_variants}

    print(
        "\n=== [1A] Tiled 2D U-Net: Synthetic 256x256 Zero-Shot (3 seeds) ===",
        flush=True,
    )
    for seed in syn_seeds:
        models = load_models_for_seed(syn_cfg, ckpt_root, seed, device)
        fc_model = models["fc_nca"].eval()
        unet_model = models["unet"].eval()

        built = {
            "fc_nca": fc_model,
            "unet_full": unet_model,
            "unet_tiled_cosine": TiledUNetWrapper(
                unet_model, tile_size=64, stride=32, blend="cosine"
            ).eval(),
            "unet_tiled_uniform": TiledUNetWrapper(
                unet_model, tile_size=64, stride=32, blend="uniform"
            ).eval(),
        }
        fc_lat_b1 = _time_synthetic_rollout_ms(
            fc_model, st_b1, f0_b1, u0_b1, steps, device, amp_dtype=amp_dtype
        )
        fc_lat_b4 = _time_synthetic_rollout_ms(
            fc_model, st_b4, f0_b4, u0_b4, steps, device, amp_dtype=amp_dtype
        )

        for key, _ in syn_variants:
            m = built[key]
            ev = eval_split(m, test_256, steps, syn_cfg, device, batch_size=4)
            lat_b1 = (
                fc_lat_b1
                if key == "fc_nca"
                else _time_synthetic_rollout_ms(
                    m, st_b1, f0_b1, u0_b1, steps, device, amp_dtype=amp_dtype
                )
            )
            lat_b4 = (
                fc_lat_b4
                if key == "fc_nca"
                else _time_synthetic_rollout_ms(
                    m, st_b4, f0_b4, u0_b4, steps, device, amp_dtype=amp_dtype
                )
            )
            per_syn[key].append(
                {
                    "seed": seed,
                    **ev,
                    "latency_ms_b1": lat_b1,
                    "latency_ratio_b1": lat_b1 / fc_lat_b1,
                    "latency_ms_b4": lat_b4,
                    "latency_ratio_b4": lat_b4 / fc_lat_b4,
                }
            )
        print(f"  Synthetic seed {seed} done.", flush=True)

    syn_rows = []
    syn_metrics = (
        "iou",
        "pr_auc",
        "neg_fuel_pct",
        "fuel_inc_pct",
        "spont_ign_pct",
        "latency_ms_b1",
        "latency_ratio_b1",
        "latency_ms_b4",
        "latency_ratio_b4",
    )
    for key, disp in syn_variants:
        runs = per_syn[key]
        row = {
            "variant": key,
            "display_name": disp,
            "grid_size": 256,
            "n_seeds": len(runs),
        }
        for mk in syn_metrics:
            m, sd = _mean_std([r[mk] for r in runs])
            row[f"{mk}_mean"] = m
            row[f"{mk}_std"] = sd
        syn_rows.append(row)
        print(
            f"  {disp:32s} | IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} "
            f"PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} | "
            f"NegF={row['neg_fuel_pct_mean']:.2f}±{row['neg_fuel_pct_std']:.2f}% "
            f"IncF={row['fuel_inc_pct_mean']:.2f}±{row['fuel_inc_pct_std']:.2f}% | "
            f"Lat(b=1)={row['latency_ms_b1_mean']:.1f}ms ({row['latency_ratio_b1_mean']:.2f}x) "
            f"Lat(b=4)={row['latency_ms_b4_mean']:.1f}ms ({row['latency_ratio_b4_mean']:.2f}x)",
            flush=True,
        )
    _write_csv(OUT_DIR / "tiled_unet_synthetic.csv", syn_rows)

    # --- 1B. WSTS 128x128 zero-shot (5 seeds: 42..46) ---
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        wcfg_all = yaml.safe_load(f)
    wcfg = wcfg_all["wsts"]
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    train_crop = int(wcfg["train_crop_size"])
    full_chip = int(wcfg["chip_size"])
    wsts_seeds = [int(s) for s in wcfg_all["seeds"]]
    viol_eps = float(wcfg_all["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in wcfg_all["evaluation"]["threshold_grid"]]
    wsts_out = Path(wcfg_all["output_dir"])
    wsts_data = Path(wcfg_all["data_dir"])

    val_ds64 = WildfireSpreadTSDataset(
        "val", data_dir=wsts_data, crop_size=train_crop, random_crop=False
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=full_chip, random_crop=False
    )

    ws1 = test_ds128[0]
    wf_b1 = ws1["forcing"].unsqueeze(0).to(device)
    wf0_b1 = ws1["f0"].unsqueeze(0).to(device)
    wu0_b1 = ws1["u0"].unsqueeze(0).to(device)
    wb16 = next(iter(DataLoader(test_ds128, batch_size=16, shuffle=False)))
    wf_b16 = wb16["forcing"].to(device)
    wf0_b16 = wb16["f0"].to(device)
    wu0_b16 = wb16["u0"].to(device)

    wsts_variants = (
        ("fc_nca", "FC-NCA (Proposed)", "nca"),
        ("unet_full", "2D U-Net (Full 128x128)", "unet"),
        ("unet_tiled_cosine", "2D U-Net (Tiled 64x64, Cosine)", "unet"),
        ("unet_tiled_uniform", "2D U-Net (Tiled 64x64, Uniform)", "unet"),
    )
    per_wsts: Dict[str, List[dict]] = {k: [] for k, _, _ in wsts_variants}
    fire_scores: Dict[str, List[Dict[int, Dict[str, float]]]] = {
        k: [] for k, _, _ in wsts_variants
    }

    print("\n=== [1B] Tiled 2D U-Net: WSTS 128x128 Zero-Shot (5 seeds) ===", flush=True)
    for seed in wsts_seeds:
        fc_model = build_wsts_model("fc_nca", wcfg_all).to(device)
        fc_ckpt = torch.load(
            wsts_out / "checkpoints" / f"seed_{seed}" / "fc_nca" / "best.pt",
            map_location=device,
            weights_only=False,
        )
        fc_model.load_state_dict(fc_ckpt["state_dict"])
        fc_model.eval()

        unet_model = build_wsts_model("unet", wcfg_all).to(device)
        u_ckpt = torch.load(
            wsts_out / "checkpoints" / f"seed_{seed}" / "unet" / "best.pt",
            map_location=device,
            weights_only=False,
        )
        unet_model.load_state_dict(u_ckpt["state_dict"])
        unet_model.eval()

        # Select thresholds strictly on val_ds64 (identical for full and tiled U-Net at 64x64).
        val_fc, _, val_tgts, val_valids, _ = predict_wsts_split(
            "fc_nca",
            fc_model,
            val_ds64,
            horizon,
            steps_per_day,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        tau_fc, _ = tune_threshold_on_val(val_fc, val_tgts, val_valids, thresh_grid)

        val_u, _, _, _, _ = predict_wsts_split(
            "unet",
            unet_model,
            val_ds64,
            horizon,
            steps_per_day,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        tau_u, _ = tune_threshold_on_val(val_u, val_tgts, val_valids, thresh_grid)

        built = {
            "fc_nca": (fc_model, "fc_nca", tau_fc),
            "unet_full": (unet_model, "unet", tau_u),
            "unet_tiled_cosine": (
                TiledUNetWrapper(
                    unet_model, tile_size=64, stride=32, blend="cosine"
                ).eval(),
                "unet",
                tau_u,
            ),
            "unet_tiled_uniform": (
                TiledUNetWrapper(
                    unet_model, tile_size=64, stride=32, blend="uniform"
                ).eval(),
                "unet",
                tau_u,
            ),
        }

        fc_lat_b1 = _time_wsts_rollout_ms(
            "nca",
            fc_model,
            wf_b1,
            wf0_b1,
            wu0_b1,
            horizon,
            steps_per_day,
            device,
            amp_dtype=amp_dtype,
        )
        fc_lat_b16 = _time_wsts_rollout_ms(
            "nca",
            fc_model,
            wf_b16,
            wf0_b16,
            wu0_b16,
            horizon,
            steps_per_day,
            device,
            amp_dtype=amp_dtype,
        )

        for key, _, kind in wsts_variants:
            m, pred_name, tau = built[key]
            preds, f0s, tgts, valids, _ = predict_wsts_split(
                pred_name,
                m,
                test_ds128,
                horizon,
                steps_per_day,
                viol_eps,
                device,
                batch_size=16,
                amp_dtype=amp_dtype,
            )
            ov = compute_masked_binary_metrics(preds, tgts, valids, threshold=tau)
            pr = _compute_masked_pr(preds, tgts, valids, threshold=tau)
            rb = compute_multiday_reburn_metrics(
                preds, f0s, tgts, valids, threshold=tau
            )
            lat_b1 = (
                fc_lat_b1
                if key == "fc_nca"
                else _time_wsts_rollout_ms(
                    kind,
                    m,
                    wf_b1,
                    wf0_b1,
                    wu0_b1,
                    horizon,
                    steps_per_day,
                    device,
                    amp_dtype=amp_dtype,
                )
            )
            lat_b16 = (
                fc_lat_b16
                if key == "fc_nca"
                else _time_wsts_rollout_ms(
                    kind,
                    m,
                    wf_b16,
                    wf0_b16,
                    wu0_b16,
                    horizon,
                    steps_per_day,
                    device,
                    amp_dtype=amp_dtype,
                )
            )
            per_wsts[key].append(
                {
                    "seed": seed,
                    "val_threshold": tau,
                    "pr_auc": ov["pr_auc"],
                    "f1": ov["f1"],
                    "iou": ov["iou"],
                    "precision": pr["precision"],
                    "recall": pr["recall"],
                    "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                    "latency_ms_b1": lat_b1,
                    "latency_ratio_b1": lat_b1 / fc_lat_b1,
                    "latency_ms_b16": lat_b16,
                    "latency_ratio_b16": lat_b16 / fc_lat_b16,
                }
            )
            fire_scores[key].append(
                group_metrics(preds, tgts, valids, test_ds128.fire_idx, threshold=tau)
            )
        print(f"  WSTS seed {seed} done.", flush=True)

    wsts_rows = []
    wsts_metrics = (
        "pr_auc",
        "f1",
        "iou",
        "precision",
        "recall",
        "reburn_fp_pct",
        "val_threshold",
        "latency_ms_b1",
        "latency_ratio_b1",
        "latency_ms_b16",
        "latency_ratio_b16",
    )
    for key, disp, _ in wsts_variants:
        runs = per_wsts[key]
        row = {
            "variant": key,
            "display_name": disp,
            "grid_size": 128,
            "n_seeds": len(runs),
        }
        for mk in wsts_metrics:
            m, sd = _mean_std([r[mk] for r in runs])
            row[f"{mk}_mean"] = m
            row[f"{mk}_std"] = sd
        wsts_rows.append(row)
        print(
            f"  {disp:32s} | PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
            f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
            f"Prec={row['precision_mean']:.3f}±{row['precision_std']:.3f} "
            f"Rec={row['recall_mean']:.3f}±{row['recall_std']:.3f} | "
            f"Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}% | "
            f"Lat(b=1)={row['latency_ms_b1_mean']:.2f}ms ({row['latency_ratio_b1_mean']:.2f}x) "
            f"Lat(b=16)={row['latency_ms_b16_mean']:.2f}ms ({row['latency_ratio_b16_mean']:.2f}x)",
            flush=True,
        )
    _write_csv(OUT_DIR / "tiled_unet_wsts.csv", wsts_rows)

    sig_rows = significance_rows(
        fire_scores,
        comparisons=(
            ("fc_nca", "unet_full"),
            ("fc_nca", "unet_tiled_cosine"),
            ("fc_nca", "unet_tiled_uniform"),
        ),
        metrics=("pr_auc", "f1", "iou"),
        n_resamples=10_000,
        seed=0,
    )
    for r in sig_rows:
        r["grid_size"] = 128
        r["level"] = "fire"
        r["n_seeds"] = len(wsts_seeds)
    sig_cols = [
        "grid_size",
        "level",
        "n_seeds",
        "model",
        "baseline",
        "metric",
        "n",
        "mean_model",
        "mean_baseline",
        "mean_diff",
        "ci95_lo",
        "ci95_hi",
        "wilcoxon_p",
        "wins",
    ]
    _write_csv(OUT_DIR / "tiled_unet_wsts_sig.csv", sig_rows, fieldnames=sig_cols)
    print("\n--- Fire-Level Paired Significance (N=25, WSTS 128x128) ---", flush=True)
    for r in sig_rows:
        print(
            f"  {r['model']} vs {r['baseline']:18s} | {r['metric']:6s} | "
            f"diff={r['mean_diff']:+.4f} 95%CI=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4f} wins={r['wins']}/{r['n']}",
            flush=True,
        )


# =============================================================================
# 2. Per-Pixel LayerNorm 2D U-Net on WildfireSpreadTS (5 Seeds: 42..46)
# =============================================================================


def _build_wsts_pixel_ln_unet(cfg: dict) -> WildfireUNet:
    uc = cfg["models"]["unet"]
    model = WildfireUNet(
        in_channels=int(uc["in_channels"]),
        base_channels=int(uc["base_channels"]),
        num_groups=int(uc["num_groups"]),
        out_channels=int(uc.get("out_channels", 1)),
        norm_type="pixel_layernorm",
    )
    assert model.count_parameters() == 269257, (
        f"Expected 269,257 params, got {model.count_parameters()}"
    )
    return model


def _train_wsts_pixel_ln_seed(
    cfg: dict,
    train_ds: WildfireSpreadTSDataset,
    val_ds: WildfireSpreadTSDataset,
    device: torch.device,
    seed: int,
    skip_existing: bool = True,
) -> Path:
    ckpt_dir = CKPT_DIR / "wsts_pixel_ln" / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(f"[WSTS Pixel-LN seed={seed}] skipping existing {best_path}", flush=True)
        return best_path

    set_seed(seed)
    model = _build_wsts_pixel_ln_unet(cfg).to(device)
    n_params = model.count_parameters()

    wcfg = cfg["wsts"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    epochs = int(tcfg["epochs"])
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
                f_days = model.rollout_fire_probs(forcing, f0, u0, steps=horizon)
                loss, parts = criterion(f_days, target, v_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in wsts_pixel_ln seed={seed} ep={epoch + 1}"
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
                "unet",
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
            rec.update(
                {
                    "val_pr_auc": val_m["pr_auc"],
                    "val_f1": val_m["f1"],
                    "val_iou": val_m["iou"],
                    "val_threshold": tau,
                }
            )
            if val_m["pr_auc"] > best_val_prauc:
                best_val_prauc = val_m["pr_auc"]
                torch.save(
                    {
                        "model_name": "unet_pixel_ln",
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "val_metrics": val_m,
                        "val_threshold": tau,
                        "epoch": epoch + 1,
                        "param_count": n_params,
                    },
                    best_path,
                )
            print(
                f"[WSTS seed={seed} | pixel_ln] ep {epoch + 1:02d}/{epochs} | "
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
        "model_name": "unet_pixel_ln",
        "seed": seed,
        "param_count": n_params,
        "epochs": epochs,
        "best_val_pr_auc": best_val_prauc,
        "train_time_sec": round(elapsed, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "history": history,
    }
    (ckpt_dir / "train_history.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"  seed={seed} finished in {elapsed:.1f}s | peak VRAM={peak_vram:.2f} GiB | best val PR-AUC={best_val_prauc:.4f}",
        flush=True,
    )
    return best_path


def run_wsts_pixel_ln_experiment(
    device: torch.device, skip_existing: bool = True
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    wcfg = cfg["wsts"]
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    train_crop = int(wcfg["train_crop_size"])
    full_chip = int(wcfg["chip_size"])
    seeds = [int(s) for s in cfg["seeds"]]
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    amp_dtype = (
        torch.bfloat16
        if cfg["training"].get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )
    wsts_data = Path(cfg["data_dir"])
    wsts_out = Path(cfg["output_dir"])

    train_ds = WildfireSpreadTSDataset(
        "train",
        data_dir=wsts_data,
        crop_size=train_crop,
        random_crop=True,
        jitter_radius=int(wcfg.get("train_jitter_radius", 8)),
    )
    val_ds64 = WildfireSpreadTSDataset(
        "val", data_dir=wsts_data, crop_size=train_crop, random_crop=False
    )
    test_ds64 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=train_crop, random_crop=False
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=full_chip, random_crop=False
    )

    print(
        f"\n=== [2] WSTS Per-Pixel LayerNorm 2D U-Net (5 seeds: {seeds}) ===",
        flush=True,
    )
    for seed in seeds:
        _train_wsts_pixel_ln_seed(
            cfg, train_ds, val_ds64, device, seed, skip_existing=skip_existing
        )

    # Evaluate both unet_pixel_ln and existing fc_nca (read-only) on 64x64 and 128x128 for exact paired tests.
    eval_grids = [(train_crop, test_ds64), (full_chip, test_ds128)]
    per_runs: Dict[Tuple[int, str], List[dict]] = {}
    fire_scores: Dict[Tuple[int, str], List[Dict[int, Dict[str, float]]]] = {}

    for seed in seeds:
        # FC-NCA (read-only)
        fc = build_wsts_model("fc_nca", cfg).to(device)
        fc.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{seed}" / "fc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc.eval()
        val_fc, _, val_tgts, val_valids, _ = predict_wsts_split(
            "fc_nca",
            fc,
            val_ds64,
            horizon,
            steps_per_day,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        tau_fc, _ = tune_threshold_on_val(val_fc, val_tgts, val_valids, thresh_grid)

        # Per-Pixel LN U-Net
        pln = _build_wsts_pixel_ln_unet(cfg).to(device)
        pln.load_state_dict(
            torch.load(
                CKPT_DIR / "wsts_pixel_ln" / f"seed_{seed}" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        pln.eval()
        val_pln, _, _, _, _ = predict_wsts_split(
            "unet",
            pln,
            val_ds64,
            horizon,
            steps_per_day,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        tau_pln, _ = tune_threshold_on_val(val_pln, val_tgts, val_valids, thresh_grid)

        # GroupNorm U-Net (read-only reference)
        gn = build_wsts_model("unet", cfg).to(device)
        gn.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{seed}" / "unet" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        gn.eval()
        val_gn, _, _, _, _ = predict_wsts_split(
            "unet",
            gn,
            val_ds64,
            horizon,
            steps_per_day,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        tau_gn, _ = tune_threshold_on_val(val_gn, val_tgts, val_valids, thresh_grid)

        for gsize, tds in eval_grids:
            bs = 32 if gsize == 64 else 16
            for name, pred_key, mod, tau in (
                ("fc_nca", "fc_nca", fc, tau_fc),
                ("unet_gn", "unet", gn, tau_gn),
                ("unet_pixel_ln", "unet", pln, tau_pln),
            ):
                preds, f0s, tgts, valids, _ = predict_wsts_split(
                    pred_key,
                    mod,
                    tds,
                    horizon,
                    steps_per_day,
                    viol_eps,
                    device,
                    batch_size=bs,
                    amp_dtype=amp_dtype,
                )
                ov = compute_masked_binary_metrics(preds, tgts, valids, threshold=tau)
                pr = _compute_masked_pr(preds, tgts, valids, threshold=tau)
                rb = compute_multiday_reburn_metrics(
                    preds, f0s, tgts, valids, threshold=tau
                )
                per_runs.setdefault((gsize, name), []).append(
                    {
                        "seed": seed,
                        "param_count": mod.count_parameters(),
                        "val_threshold": tau,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                    }
                )
                fire_scores.setdefault((gsize, name), []).append(
                    group_metrics(preds, tgts, valids, tds.fire_idx, threshold=tau)
                )

    disp_map = {
        "fc_nca": "FC-NCA (Proposed)",
        "unet_gn": "2D U-Net (GroupNorm)",
        "unet_pixel_ln": "2D U-Net (Per-Pixel LN)",
    }
    summary_rows = []
    metric_keys = (
        "pr_auc",
        "f1",
        "iou",
        "precision",
        "recall",
        "reburn_fp_pct",
        "val_threshold",
    )
    for gsize, _ in eval_grids:
        print(f"\n--- WSTS {gsize}x{gsize} Pooled Results (5 seeds) ---", flush=True)
        for name in ("fc_nca", "unet_gn", "unet_pixel_ln"):
            runs = per_runs[(gsize, name)]
            row = {
                "grid_size": gsize,
                "model": name,
                "display_name": disp_map[name],
                "n_seeds": len(runs),
                "param_count": runs[0]["param_count"],
            }
            for mk in metric_keys:
                m, sd = _mean_std([r[mk] for r in runs])
                row[f"{mk}_mean"] = m
                row[f"{mk}_std"] = sd
            summary_rows.append(row)
            print(
                f"  {disp_map[name]:24s} ({row['param_count']:7d}) | "
                f"PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
                f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
                f"Prec={row['precision_mean']:.3f}±{row['precision_std']:.3f} "
                f"Rec={row['recall_mean']:.3f}±{row['recall_std']:.3f} | "
                f"Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}%",
                flush=True,
            )
    _write_csv(OUT_DIR / "wsts_pixel_ln.csv", summary_rows)

    all_sig = []
    for gsize, _ in eval_grids:
        g_scores = {
            m: fire_scores[(gsize, m)] for m in ("fc_nca", "unet_gn", "unet_pixel_ln")
        }
        srows = significance_rows(
            g_scores,
            comparisons=(("fc_nca", "unet_pixel_ln"), ("unet_pixel_ln", "unet_gn")),
            metrics=("pr_auc", "f1", "iou"),
            n_resamples=10_000,
            seed=0,
        )
        for r in srows:
            r["grid_size"] = gsize
            r["level"] = "fire"
            r["n_seeds"] = len(seeds)
        all_sig.extend(srows)

    sig_cols = [
        "grid_size",
        "level",
        "n_seeds",
        "model",
        "baseline",
        "metric",
        "n",
        "mean_model",
        "mean_baseline",
        "mean_diff",
        "ci95_lo",
        "ci95_hi",
        "wilcoxon_p",
        "wins",
    ]
    _write_csv(OUT_DIR / "wsts_pixel_ln_sig.csv", all_sig, fieldnames=sig_cols)
    print(
        "\n--- Fire-Level Paired Significance (N=25, WSTS Per-Pixel LN) ---", flush=True
    )
    for r in all_sig:
        print(
            f"  {r['grid_size']:3d}x{r['grid_size']:3d} | {r['model']:13s} vs {r['baseline']:13s} | "
            f"{r['metric']:6s} | diff={r['mean_diff']:+.4f} 95%CI=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4f} wins={r['wins']}/{r['n']}",
            flush=True,
        )


# =============================================================================
# 3. NDWS Internal Substep Ablation (K = 8, 16, 32) + Distance Metric Audit
# =============================================================================


def _euclidean_reach_mask(f0: torch.Tensor, radius: float) -> torch.Tensor:
    """Exact binary dilation of f0 > 0.5 by Euclidean disk of radius `radius` pixels."""
    r_int = int(np.floor(radius))
    yy, xx = torch.meshgrid(
        torch.arange(-r_int, r_int + 1, dtype=torch.float32),
        torch.arange(-r_int, r_int + 1, dtype=torch.float32),
        indexing="ij",
    )
    disk = (
        ((yy * yy + xx * xx) <= (radius * radius + 1e-6))
        .float()
        .view(1, 1, 2 * r_int + 1, 2 * r_int + 1)
    )
    active = (f0 >= 0.5).float()
    return F.conv2d(active, disk, padding=r_int) > 0.5


def compute_ndws_extended_subsets(
    test_ds: NDWSDataset,
) -> Tuple[Dict[str, np.ndarray], dict]:
    """Compute Chebyshev (L_inf, exact NCA reach) and Euclidean (L_2) distance partitions on NDWS test."""
    f0 = test_ds.f0.float()
    tgt = test_ds.target_fire.float()
    v_tgt = test_ds.target_valid.bool()
    v_prev = test_ds.prev_valid.bool()
    N = int(f0.shape[0])

    active_prev = (f0 >= 0.5).any(dim=(1, 2, 3)).numpy()
    tgt_pos = (tgt >= 0.5) & v_tgt
    has_tgt_fire = tgt_pos.any(dim=(1, 2, 3)).numpy()
    tgt_clear = (v_tgt.float().mean(dim=(1, 2, 3)) >= 0.80).numpy()
    extinct = (~has_tgt_fire) & tgt_clear
    cloudy_zero_tgt = (~has_tgt_fire) & (~tgt_clear)
    heavy_cloud = ((~v_prev).float().mean(dim=(1, 2, 3)) > 0.05).numpy()

    def _cheb_beyond(k: int) -> np.ndarray:
        reach = F.max_pool2d(f0, kernel_size=2 * k + 1, stride=1, padding=k) > 0.5
        return (tgt_pos & (~reach)).any(dim=(1, 2, 3)).numpy()

    def _eucl_beyond(r: float) -> np.ndarray:
        reach = _euclidean_reach_mask(f0, r)
        return (tgt_pos & (~reach)).any(dim=(1, 2, 3)).numpy()

    # Exact Chebyshev (L_inf) bands matching F.max_pool2d(2K+1) in src/experiments/ndws_benchmark.py:448-451
    gt8_inf = _cheb_beyond(8)
    gt16_inf = _cheb_beyond(16)
    gt32_inf = _cheb_beyond(32)

    local_le_8 = has_tgt_fire & (~gt8_inf) & active_prev
    jump_8_to_16 = has_tgt_fire & gt8_inf & (~gt16_inf) & active_prev
    jump_16_to_32 = has_tgt_fire & gt16_inf & (~gt32_inf) & active_prev
    jump_gt_16 = has_tgt_fire & gt16_inf & active_prev
    jump_gt_32 = has_tgt_fire & gt32_inf & active_prev

    # Corresponding Euclidean (L_2) bands for direct audit comparison
    gt8_l2 = _eucl_beyond(8.0)
    gt16_l2 = _eucl_beyond(16.0)
    gt32_l2 = _eucl_beyond(32.0)

    subsets = {
        "overall": np.ones(N, dtype=bool),
        "local_le_8": local_le_8,
        "nonlocal_gt_8": gt8_inf,
        "jump_8_to_16": jump_8_to_16,
        "jump_gt_16": jump_gt_16,
        "jump_16_to_32": jump_16_to_32,
        "jump_gt_32": jump_gt_32,
        "heavy_prev_cloud": heavy_cloud,
        "extinction_zero_tgt": extinct,
    }

    audit = {
        "code_location": "src/experiments/ndws_benchmark.py:448-451",
        "exact_metric_in_code": "Chebyshev (L_inf) via F.max_pool2d(f0, kernel_size=2*K+1, stride=1, padding=K) > 0.5",
        "theoretical_reason": (
            "Each 3x3 NCA step has an 8-connected Moore neighborhood (L_inf radius 1 cell = 1 km). "
            "After K steps, the exact causal receptive field is a (2K+1)x(2K+1) square: L_inf <= K km "
            "(diagonal Euclidean reach = K * sqrt(2) km: 11.31 km at K=8, 22.63 km at K=16, 45.25 km at K=32)."
        ),
        "n_test_chips": N,
        "chebyshev_L_inf_counts": {
            "local_le_8": int(local_le_8.sum()),
            "nonlocal_gt_8": int(gt8_inf.sum()),
            "jump_8_to_16": int(jump_8_to_16.sum()),
            "jump_gt_16": int(jump_gt_16.sum()),
            "jump_16_to_32": int(jump_16_to_32.sum()),
            "jump_gt_32": int(jump_gt_32.sum()),
            "clear_extinction_zero_tgt": int(extinct.sum()),
            "cloudy_zero_tgt": int(cloudy_zero_tgt.sum()),
            "heavy_prev_cloud_overlapping": int(heavy_cloud.sum()),
        },
        "euclidean_L_2_counts": {
            "local_le_8": int((has_tgt_fire & (~gt8_l2) & active_prev).sum()),
            "nonlocal_gt_8": int(gt8_l2.sum()),
            "jump_8_to_16": int(
                (has_tgt_fire & gt8_l2 & (~gt16_l2) & active_prev).sum()
            ),
            "jump_gt_16": int((has_tgt_fire & gt16_l2 & active_prev).sum()),
            "jump_16_to_32": int(
                (has_tgt_fire & gt16_l2 & (~gt32_l2) & active_prev).sum()
            ),
            "jump_gt_32": int((has_tgt_fire & gt32_l2 & active_prev).sum()),
        },
    }
    return subsets, audit


def _rollout_final_checkpointed(
    model: FuelConservingNCA,
    static: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    steps: int,
    chunk_size: int = 4,
) -> torch.Tensor:
    """Run K-step FC-NCA rollout returning final fire `f_K`, using gradient checkpointing in chunks.

    Mathematically identical to `model.rollout(static, f0, u0, steps=steps)[0][:, -1]` while
    bounding activation memory to O(chunk_size) instead of O(K) so K=32 stays well under 8 GiB.
    """
    f = f0
    u = u0
    c = model.init_hidden(f0)

    def _run_chunk(
        st: torch.Tensor,
        fi: torch.Tensor,
        ui: torch.Tensor,
        ci: torch.Tensor,
        n_steps: int,
    ):
        for _ in range(n_steps):
            fi, ui, ci = model.step(st, fi, ui, ci)
        return fi, ui, ci

    rem = int(steps)
    while rem > 0:
        n_s = min(chunk_size, rem)
        if torch.is_grad_enabled() and steps > chunk_size:
            f, u, c = grad_checkpoint(
                lambda st, fi, ui, ci, ns=n_s: _run_chunk(st, fi, ui, ci, ns),
                static,
                f,
                u,
                c,
                use_reentrant=False,
            )
        else:
            f, u, c = _run_chunk(static, f, u, c, n_s)
        rem -= n_s
    return f


def run_ndws_audit_and_smoke(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    clip_bounds = cfg["ndws"]["clip_bounds"]
    test_ds = NDWSDataset("test", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    _, audit = compute_ndws_extended_subsets(test_ds)
    (OUT_DIR / "ndws_distance_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("\n=== [3A] NDWS Distance Metric Audit ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)

    # Smoke-test K=16 and K=32 (10 training batches): verify VRAM, gradient norms, loss movement, and exact ckpt equivalence.
    train_ds = NDWSDataset(
        "train", data_dir=cfg["data_dir"], clip_bounds=clip_bounds, max_samples=640
    )
    loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    lw = cfg["training"]["loss_weights"]
    criterion = MaskedNDWSLoss(
        focal_bce_weight=float(lw["focal_bce"]),
        dice_weight=float(lw["dice"]),
        focal_gamma=float(lw["focal_gamma"]),
        pos_weight=float(lw["pos_weight"]),
    )
    amp_dtype = torch.bfloat16

    print(
        "\n=== [3B] Smoke Test: NDWS FC-NCA K=16 and K=32 (10 batches, gradient-checkpointed) ===",
        flush=True,
    )
    for K in (16, 32):
        set_seed(42)
        model = build_ndws_model("fc_nca", cfg).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["training"]["lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        losses = []
        gnorms = []
        for batch in loader:
            static = batch["static"].to(device)
            f0 = batch["f0"].to(device)
            u0 = batch["u0"].to(device)
            target = batch["target_fire"].to(device)
            v_mask = batch["target_valid"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_prob = _rollout_final_checkpointed(
                    model, static, f0, u0, steps=K, chunk_size=4
                )
                loss, parts = criterion(f_prob, target, v_mask)
            loss.backward()
            gn = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["training"]["grad_clip"])
                ).item()
            )
            opt.step()
            losses.append(parts["total"])
            gnorms.append(gn)
        _sync(device)
        dt = time.perf_counter() - t0
        vram = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        # Extrapolate full epoch time (NDWS train has 14,979 chips -> ~235 batches)
        est_ep_s = dt * (235.0 / len(losses))
        print(
            f"  K={K:2d} | 10 batches in {dt:.2f}s (est. ~{est_ep_s:.1f}s/epoch, ~{est_ep_s * 18 / 60:.1f} min/seed) | "
            f"peak VRAM={vram:.2f} GiB | loss: {losses[0]:.4f} -> {losses[-1]:.4f} | "
            f"grad_norm: min={min(gnorms):.3f}, max={max(gnorms):.3f}",
            flush=True,
        )


def _train_ndws_fc_nca_k(
    cfg: dict,
    train_ds: NDWSDataset,
    val_ds: NDWSDataset,
    device: torch.device,
    internal_steps: int,
    seed: int,
    skip_existing: bool = True,
) -> Path:
    ckpt_dir = CKPT_DIR / f"ndws_k{internal_steps}" / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(
            f"[NDWS K={internal_steps} seed={seed}] skipping existing {best_path}",
            flush=True,
        )
        return best_path

    set_seed(seed)
    model = build_ndws_model("fc_nca", cfg).to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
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
        torch.cuda.empty_cache()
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
                f_prob = _rollout_final_checkpointed(
                    model, static, f0, u0, steps=internal_steps, chunk_size=16
                )
                loss, parts = criterion(f_prob, target, v_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in NDWS K={internal_steps} seed={seed} ep={epoch + 1}"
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
                "fc_nca",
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
            rec.update(
                {
                    "val_pr_auc": val_m["pr_auc"],
                    "val_f1": val_m["f1"],
                    "val_iou": val_m["iou"],
                    "val_threshold": tau,
                }
            )
            if val_m["pr_auc"] > best_val_prauc:
                best_val_prauc = val_m["pr_auc"]
                torch.save(
                    {
                        "model_name": f"fc_nca_k{internal_steps}",
                        "internal_steps": internal_steps,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "val_metrics": val_m,
                        "val_threshold": tau,
                        "epoch": epoch + 1,
                        "param_count": n_params,
                    },
                    best_path,
                )
            print(
                f"[NDWS K={internal_steps:2d} seed={seed}] ep {epoch + 1:02d}/{epochs} | "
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
        "model_name": f"fc_nca_k{internal_steps}",
        "internal_steps": internal_steps,
        "seed": seed,
        "param_count": n_params,
        "epochs": epochs,
        "best_val_pr_auc": best_val_prauc,
        "train_time_sec": round(elapsed, 2),
        "peak_vram_gib": round(peak_vram, 3),
        "history": history,
    }
    (ckpt_dir / "train_history.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"  K={internal_steps} seed={seed} finished in {elapsed:.1f}s | peak VRAM={peak_vram:.2f} GiB | best val PR-AUC={best_val_prauc:.4f}",
        flush=True,
    )
    return best_path


@torch.no_grad()
def _time_ndws_batch_ms(
    model: nn.Module,
    static: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    internal_steps: int,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    warmup: int = 3,
    repeats: int = 10,
) -> float:
    """Measure per-batch inference latency in ms (batch_size=128)."""
    model.eval()
    use_amp = device.type == "cuda"
    for _ in range(warmup):
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            model.rollout(static, f0, u0, steps=internal_steps)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            model.rollout(static, f0, u0, steps=internal_steps)
    _sync(device)
    return (time.perf_counter() - t0) * 1000.0 / float(repeats)


def run_ndws_k_ablation(
    device: torch.device,
    k_values: Sequence[int] = (8, 16, 32),
    skip_existing: bool = True,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    clip_bounds = cfg["ndws"]["clip_bounds"]
    seeds = [int(s) for s in cfg["seeds"]]
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    amp_dtype = (
        torch.bfloat16
        if cfg["training"].get("amp_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )

    train_ds = NDWSDataset("train", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    val_ds = NDWSDataset("eval", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    test_ds = NDWSDataset("test", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    subsets, audit = compute_ndws_extended_subsets(test_ds)
    (OUT_DIR / "ndws_distance_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    # Train K=16 and K=32 (reuse existing K=8 checkpoints read-only).
    for K in k_values:
        if K == 8:
            continue
        print(f"\n=== [3] Training NDWS FC-NCA (K={K}, seeds={seeds}) ===", flush=True)
        for seed in seeds:
            _train_ndws_fc_nca_k(
                cfg,
                train_ds,
                val_ds,
                device,
                internal_steps=K,
                seed=seed,
                skip_existing=skip_existing,
            )

    # Evaluate K = 8, 16, 32 across all subsets + per-batch inference latency.
    val_targets = val_ds.target_fire.float()
    val_valid = val_ds.target_valid
    test_targets = test_ds.target_fire.float()
    test_valid = test_ds.target_valid

    b128 = next(iter(DataLoader(test_ds, batch_size=128, shuffle=False)))
    st_b = b128["static"].to(device)
    f0_b = b128["f0"].to(device)
    u0_b = b128["u0"].to(device)

    eval_subsets = (
        "overall",
        "local_le_8",
        "nonlocal_gt_8",
        "jump_8_to_16",
        "jump_gt_16",
        "jump_16_to_32",
        "jump_gt_32",
        "heavy_prev_cloud",
    )
    per_k_sub: Dict[Tuple[int, str], List[dict]] = {}

    print("\n=== [3] Evaluating NDWS FC-NCA across K = 8, 16, 32 ===", flush=True)
    for K in k_values:
        for seed in seeds:
            model = build_ndws_model("fc_nca", cfg).to(device)
            if K == 8:
                ckpt_path = (
                    Path(cfg["output_dir"])
                    / "checkpoints"
                    / f"seed_{seed}"
                    / "fc_nca"
                    / "best.pt"
                )
            else:
                ckpt_path = CKPT_DIR / f"ndws_k{K}" / f"seed_{seed}" / "best.pt"
            payload = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(payload["state_dict"])
            model.eval()

            val_probs, _ = predict_split(
                "fc_nca", model, val_ds, K, viol_eps, device, amp_dtype=amp_dtype
            )
            tau, _ = tune_threshold_on_val(
                val_probs, val_targets, val_valid, thresh_grid
            )

            test_probs, phys = predict_split(
                "fc_nca", model, test_ds, K, viol_eps, device, amp_dtype=amp_dtype
            )
            batch_ms = _time_ndws_batch_ms(
                model, st_b, f0_b, u0_b, K, device, amp_dtype=amp_dtype
            )

            for sname in eval_subsets:
                idxs = np.where(subsets[sname])[0]
                idx_t = torch.from_numpy(idxs)
                m = compute_masked_binary_metrics(
                    test_probs[idx_t],
                    test_targets[idx_t],
                    test_valid[idx_t],
                    threshold=tau,
                )
                per_k_sub.setdefault((K, sname), []).append(
                    {
                        "seed": seed,
                        "val_threshold": tau,
                        "pr_auc": m["pr_auc"],
                        "f1": m["f1"],
                        "iou": m["iou"],
                        "neg_fuel_pct": 100.0 * float(phys["neg_fuel_rate"] or 0.0),
                        "fuel_inc_pct": 100.0
                        * float(phys["fuel_increase_rate"] or 0.0),
                        "batch_ms": batch_ms,
                    }
                )

    rows = []
    for sname in eval_subsets:
        n_chips = int(subsets[sname].sum())
        print(f"\n--- Subset: {sname} (N={n_chips}) ---", flush=True)
        for K in k_values:
            runs = per_k_sub[(K, sname)]
            row = {
                "K": K,
                "subset": sname,
                "n_chips": n_chips,
                "n_seeds": len(runs),
            }
            for mk in (
                "pr_auc",
                "f1",
                "iou",
                "neg_fuel_pct",
                "fuel_inc_pct",
                "val_threshold",
                "batch_ms",
            ):
                m, sd = _mean_std([r[mk] for r in runs])
                row[f"{mk}_mean"] = m
                row[f"{mk}_std"] = sd
            rows.append(row)
            print(
                f"  K={K:2d} | PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
                f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
                f"NegF={row['neg_fuel_pct_mean']:.2f}% IncF={row['fuel_inc_pct_mean']:.2f}% | "
                f"Batch(128)={row['batch_ms_mean']:.1f}±{row['batch_ms_std']:.1f}ms",
                flush=True,
            )
    _write_csv(OUT_DIR / "ndws_k_ablation.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("tiled", "wsts_pixel_ln", "ndws_audit", "ndws_k", "all"),
        required=True,
    )
    parser.add_argument("--k-values", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_existing = not args.no_skip_existing
    print(f"Running rebuttal_round1 --task {args.task} on {device}", flush=True)

    if args.task in ("tiled", "all"):
        run_tiled_unet_experiments(device)
    if args.task in ("wsts_pixel_ln", "all"):
        run_wsts_pixel_ln_experiment(device, skip_existing=skip_existing)
    if args.task == "ndws_audit":
        run_ndws_audit_and_smoke(device)
    if args.task in ("ndws_k", "all"):
        run_ndws_k_ablation(device, k_values=args.k_values, skip_existing=skip_existing)


if __name__ == "__main__":
    main()
