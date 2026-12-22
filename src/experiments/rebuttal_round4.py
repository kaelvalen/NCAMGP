"""Round 4 Final Decisive Controls & Ablations:
  1. Synthetic 64x64 & 256x256 No-Norm 2D U-Net (3 seeds) + WSTS Native-128 No-Norm U-Net (5 seeds)
     + missing 64x64 fire-level paired significance vs. No-Norm U-Net
  2. Post-Hoc Geodesic Reachability-Masked Baselines across Synthetic, NDWS, and WSTS (zero retraining)
  3. Simulator-Agnostic Scar-Gated Hybrid FC-NCA on Misspecification Regime A and Regime B (3 seeds)
  4. Matched-Recall Re-burn vs. No-Norm U-Net + Unified Final FC-NCA specification summary

All new checkpoints and CSV/JSON outputs go strictly under outputs/rebuttal_v3/.
Existing checkpoints are strictly read-only.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.data.ndws import NDWSDataset
from src.data.wsts import WildfireSpreadTSDataset
from src.eval import _mean_std, load_models_for_seed
from src.experiments.audit_paper_numbers import _compute_masked_pr
from src.experiments.clamp_ablation import (
    eval_firebreak,
    eval_split,
    firebreak_scenarios,
)
from src.experiments.diagnose_step1 import confusion
from src.experiments.ndws_benchmark import (
    build_ndws_model,
    compute_masked_binary_metrics,
    predict_split as predict_ndws_split,
    tune_threshold_on_val,
)
from src.experiments.rebuttal_round1 import compute_ndws_extended_subsets
from src.experiments.rebuttal_round3 import (
    _build_wsts_downwind_firebreak,
    _compute_inside_scar_prauc,
    _eval_step1_dataset,
    _find_threshold_for_recall,
    _haze_stats,
    _measure_unburned_spontaneous_ignition,
    _per_chip_ndws_metrics,
    _rollout_wsts_single,
)
from src.experiments.significance import group_metrics, significance_rows
from src.experiments.wsts_benchmark import (
    MultiDayMaskedLoss,
    build_wsts_model,
    compute_multiday_reburn_metrics,
    predict_wsts_split,
)
from src.models import (
    AgnosticScarGatedHybridNCA,
    FuelConservingNCA,
    PostHocReachabilityWrapper,
    WildfireUNet,
    geodesic_reachability_mask,
)
from src.sim.misspecified import MisspecifiedConfig, MisspecifiedWildfireDataset
from src.sim.misspecified_b import MisspecifiedBConfig, MisspecifiedBDataset
from src.sim.wildfire import SimulatorConfig
from src.train import (
    WildfireLoss,
    evaluate_val_rollout,
    rollout_steps_for_epoch,
    set_seed,
)

OUT_DIR = Path("outputs/rebuttal_v3")
CKPT_DIR = OUT_DIR / "checkpoints"


def _write_csv(
    path: Path, rows: List[dict], fieldnames: Optional[Sequence[str]] = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is not None:
        cols = list(fieldnames)
    else:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


class _BurnHistoryWrapper:
    """Thin Dataset wrapper that attaches causal cumulative burn history `b0` to any episode dataset."""

    def __init__(self, base_ds) -> None:
        self.base_ds = base_ds

    def set_window_steps(self, k: Optional[int]) -> None:
        self.base_ds.set_window_steps(k)

    def get_episode(self, idx: int):
        return self.base_ds.get_episode(idx)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        ep = self.base_ds.get_episode(idx)
        ws = self.base_ds.window_steps
        if ws is None or ws >= self.base_ds.episode_steps:
            return {
                "static": ep.static,
                "fire": ep.fire,
                "fuel": ep.fuel,
                "b0": torch.zeros_like(ep.fuel[0]),
            }
        max_start = self.base_ds.episode_steps - ws
        p_t0 = float(getattr(self.base_ds, "p_t0", 0.0))
        if p_t0 > 0.0 and float(torch.rand(1).item()) < p_t0:
            t0 = 0
        else:
            t0 = int(torch.randint(0, max_start + 1, (1,)).item())
        t1 = t0 + ws + 1
        if t0 == 0:
            b0 = torch.zeros_like(ep.fuel[0])
        else:
            b0 = F.relu(ep.fuel[:t0] - ep.fuel[1 : t0 + 1]).sum(dim=0).clamp(0.0, 1.0)
        return {
            "static": ep.static,
            "fire": ep.fire[t0:t1],
            "fuel": ep.fuel[t0:t1],
            "b0": b0,
        }


def _train_synthetic_generic(
    model_fn,
    model_tag: str,
    cfg: dict,
    train_ds,
    val_ds,
    save_dir: Path,
    device: torch.device,
    seed: int,
    lambda_phys: float = 0.0,
    pass_b0: bool = False,
    skip_existing: bool = True,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(f"[{model_tag} seed={seed}] skipping existing {best_path}", flush=True)
        return best_path

    set_seed(seed)
    model = model_fn().to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
    amp_dtype = torch.bfloat16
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
    schedule = tcfg["rollout_schedule"]
    val_steps = min(32, int(cfg["simulator"]["episode_steps"]))
    fire_threshold = float(cfg["evaluation"]["fire_threshold"])

    best_val_iou = -1.0
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        k_steps = rollout_steps_for_epoch(epoch, schedule)
        train_ds.set_window_steps(k_steps)
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )
        model.train()
        ep_loss = 0.0
        n_b = 0
        for batch in loader:
            static = batch["static"].to(device)
            fire = batch["fire"].to(device)
            fuel = batch["fuel"].to(device)
            f0, u0 = fire[:, 0], fuel[:, 0]
            f_tgt, u_tgt = fire[:, 1 : k_steps + 1], fuel[:, 1 : k_steps + 1]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                if pass_b0:
                    b0 = batch["b0"].to(device)
                    f_pred, u_pred = model.rollout(static, f0, u0, steps=k_steps, b0=b0)
                else:
                    f_pred, u_pred = model.rollout(static, f0, u0, steps=k_steps)
                loss, _ = criterion(f_pred, u_pred, f_tgt, u_tgt)
                if lambda_phys > 0.0:
                    up_f = u_pred.float()
                    u_full = torch.cat([u0.float().unsqueeze(1), up_f], dim=1)
                    du = u_full[:, 1:] - u_full[:, :-1]
                    loss = loss + lambda_phys * (
                        torch.relu(-up_f).mean() + torch.relu(du).mean()
                    )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in {model_tag} seed={seed} ep={epoch + 1}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1

        scheduler.step()
        if ((epoch + 1) % 5 == 0) or (epoch == epochs - 1) or (epoch == 0):
            val_ds.set_window_steps(None)
            val_m = evaluate_val_rollout(
                model,
                val_ds,
                steps=val_steps,
                fire_threshold=fire_threshold,
                device=device,
                amp_dtype=amp_dtype,
            )
            if val_m["iou"] > best_val_iou:
                best_val_iou = val_m["iou"]
                extra = {}
                if hasattr(model, "learned_u_thresh"):
                    extra["learned_u_thresh"] = model.learned_u_thresh
                torch.save(
                    {
                        "model_name": model_tag,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "epoch": epoch + 1,
                        "val_metrics": val_m,
                        "param_count": n_params,
                        **extra,
                    },
                    best_path,
                )
            if (epoch + 1) in (1, 45, epochs):
                u_note = (
                    f" u_th={model.learned_u_thresh:.3f}"
                    if hasattr(model, "learned_u_thresh")
                    else ""
                )
                print(
                    f"[{model_tag:22s} seed={seed}] ep {epoch + 1:02d}/{epochs} (k={k_steps:2d}) | "
                    f"loss={ep_loss / max(1, n_b):.4f} | val_iou={val_m['iou']:.4f}{u_note}",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> {model_tag} seed={seed} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val IoU={best_val_iou:.4f}",
        flush=True,
    )
    return best_path


# =============================================================================
# 1A & 4B: Synthetic No-Norm 2D U-Net + Unified FC-NCA (Final: tau=1e-2, p_t0=0.25)
# =============================================================================


def run_synthetic_nonorm_and_unified(
    device: torch.device, skip_existing: bool = True
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    cc = cfg["evaluation"]["case_studies"]
    seeds = [int(s) for s in cfg["seeds"]]
    eps = float(cfg["evaluation"]["violation_eps"])
    thr = float(cfg["evaluation"]["fire_threshold"])
    widths = [int(w) for w in cc["firebreak_widths"]]

    train_clean = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
        p_t0=0.0,
    )
    train_t0 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
        p_t0=0.25,
    )
    val_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    test64 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    test256 = SyntheticWildfireDataset(
        num_episodes=int(cc["zero_shot_episodes"]),
        grid_size=256,
        episode_steps=int(cc["zero_shot_steps"]),
        seed_offset=20000 + 256 * 10,
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    scen = {w: firebreak_scenarios(cfg, w, device) for w in widths}

    uc = cfg["models"]["unet"]
    nc = cfg["models"]["fc_nca"]

    print("\n=== [1A] Synthetic 2D U-Net (No-Norm, 3 seeds) ===", flush=True)
    for s in seeds:
        _train_synthetic_generic(
            lambda: WildfireUNet(
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                norm_type="none",
            ),
            "syn_unet_nonorm",
            cfg,
            train_clean,
            val_ds,
            save_dir=CKPT_DIR / "syn_unet_nonorm" / f"seed_{s}",
            device=device,
            seed=s,
            skip_existing=skip_existing,
        )

    print(
        "\n=== [4B] Synthetic Unified FC-NCA (Final: tau=1e-2, p_t0=0.25, 3 seeds) ===",
        flush=True,
    )
    for s in seeds:
        _train_synthetic_generic(
            lambda: FuelConservingNCA(
                hidden_channels=int(nc["hidden_channels"]),
                hidden_dims=nc["hidden_dims"],
                use_physics_constraint=True,
                fire_eps=1e-2,
                hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
            ),
            "fc_nca_final_syn",
            cfg,
            train_t0,
            val_ds,
            save_dir=CKPT_DIR / "fc_nca_final_syn" / f"seed_{s}",
            device=device,
            seed=s,
            skip_existing=skip_existing,
        )

    # Evaluate syn_unet_nonorm alongside GN U-Net and FC-NCA (Final)
    rows_nonorm = []
    unified_syn_runs = []
    for tag, disp, loader_fn in (
        (
            "unet_nonorm",
            "2D U-Net (No-Norm)",
            lambda s: _load_syn_ckpt(
                WildfireUNet(
                    base_channels=int(uc["base_channels"]),
                    num_groups=int(uc["num_groups"]),
                    norm_type="none",
                ),
                CKPT_DIR / "syn_unet_nonorm" / f"seed_{s}" / "best.pt",
                device,
            ),
        ),
        (
            "unet_gn",
            "2D U-Net (GroupNorm)",
            lambda s: load_models_for_seed(
                cfg, Path(cfg["output_dir"]) / "checkpoints", s, device
            )["unet"],
        ),
        (
            "fc_nca_final",
            "FC-NCA (Final: tau=1e-2, p_t0=0.25)",
            lambda s: _load_syn_ckpt(
                FuelConservingNCA(
                    hidden_channels=int(nc["hidden_channels"]),
                    hidden_dims=nc["hidden_dims"],
                    use_physics_constraint=True,
                    fire_eps=1e-2,
                    hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                ),
                CKPT_DIR / "fc_nca_final_syn" / f"seed_{s}" / "best.pt",
                device,
            ),
        ),
    ):
        per_reg: Dict[str, List[dict]] = {}
        for s in seeds:
            mod = loader_fn(s)
            t1 = _eval_step1_dataset(mod, test64, thr, device)
            e64 = eval_split(mod, test64, 32, cfg, device, batch_size=16)
            e256 = eval_split(
                mod, test256, int(cc["zero_shot_steps"]), cfg, device, batch_size=4
            )
            fb = {w: eval_firebreak(mod, scen[w], cfg, eps) for w in widths}
            per_reg.setdefault("test64", []).append(
                {**e64, "t1_iou": t1, "param_count": mod.count_parameters()}
            )
            per_reg.setdefault("zeroshot256", []).append(
                {**e256, "t1_iou": t1, "param_count": mod.count_parameters()}
            )
            for w in widths:
                per_reg.setdefault(f"firebreak_w{w}", []).append(
                    {**fb[w], "param_count": mod.count_parameters()}
                )
            if tag == "fc_nca_final":
                unified_syn_runs.append(
                    {
                        "t1_iou": t1,
                        "iou_64": e64["iou"],
                        "prauc_64": e64["pr_auc"],
                        "neg_64": e64["neg_fuel_pct"],
                        "inc_64": e64["fuel_inc_pct"],
                        "iou_256": e256["iou"],
                        "prauc_256": e256["pr_auc"],
                        "neg_256": e256["neg_fuel_pct"],
                        "inc_256": e256["fuel_inc_pct"],
                        **{f"contain_w{w}": fb[w]["containment_pct"] for w in widths},
                        **{f"regrow_w{w}": fb[w]["break_regrowth_pct"] for w in widths},
                    }
                )
        for reg, runs in per_reg.items():
            row = {
                "regime": reg,
                "model": tag,
                "display_name": disp,
                "param_count": runs[0]["param_count"],
                "n_seeds": len(runs),
            }
            for k in runs[0]:
                if k == "param_count":
                    continue
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            rows_nonorm.append(row)

    _write_csv(OUT_DIR / "synthetic_nonorm_unet.csv", rows_nonorm)
    print(
        "\n--- Synthetic No-Norm U-Net & Unified FC-NCA Summary (3 seeds) ---",
        flush=True,
    )
    for r in rows_nonorm:
        if r["regime"] in ("test64", "zeroshot256"):
            print(
                f"  {r['regime']:11s} | {r['display_name']:36s} ({r['param_count']:6d}) | "
                f"IoU={r['iou_mean']:.3f}±{r['iou_std']:.3f} PR-AUC={r['pr_auc_mean']:.3f}±{r['pr_auc_std']:.3f} "
                f"t1={r['t1_iou_mean']:.3f} | NegF={r['neg_fuel_pct_mean']:.2f}% IncF={r['fuel_inc_pct_mean']:.2f}%",
                flush=True,
            )
        else:
            print(
                f"  {r['regime']:11s} | {r['display_name']:36s} | "
                f"Contain={r['containment_pct_mean']:5.1f}±{r['containment_pct_std']:4.1f}% "
                f"Regrow={r['break_regrowth_pct_mean']:5.1f}±{r['break_regrowth_pct_std']:4.1f}% "
                f"Bleed={r['bleed_cells_mean']:5.1f}",
                flush=True,
            )

    # Build unified_proposed_summary.csv across all 3 benchmarks (tau=1e-2 everywhere)
    unified_rows = []
    r_syn = {
        "benchmark": "Synthetic_64_and_256",
        "spec": "FC-NCA (Final: tau=1e-2, p_t0=0.25)",
        "params": 15048,
        "n_seeds": 3,
    }
    for k in unified_syn_runs[0]:
        m, sd = _mean_std([r[k] for r in unified_syn_runs])
        r_syn[f"{k}_mean"] = m
        r_syn[f"{k}_std"] = sd
    unified_rows.append(r_syn)

    # Pull verified cross_benchmark_tau.csv (tau=1e-2) for NDWS K=8 and WSTS Weak Fuel (64 & 128)
    cross_csv = Path("outputs/rebuttal_v2/cross_benchmark_tau.csv")
    if cross_csv.exists():
        with open(cross_csv, encoding="utf-8") as f:
            for cr in csv.DictReader(f):
                if abs(float(cr["tau"]) - 0.01) < 1e-9 and (
                    cr["benchmark"] == "NDWS_K8" or cr["model"] == "fc_nca_weak"
                ):
                    unified_rows.append(
                        {
                            "benchmark": cr["benchmark"],
                            "spec": f"FC-NCA (Final: tau=1e-2, {cr['model']})",
                            "params": 18632 if cr["benchmark"] == "NDWS_K8" else 21192,
                            "n_seeds": int(cr["n_seeds"]),
                            "pr_auc_mean": float(cr["pr_auc_mean"]),
                            "pr_auc_std": float(cr["pr_auc_std"]),
                            "f1_mean": float(cr["f1_mean"]),
                            "f1_std": float(cr["f1_std"]),
                            "iou_mean": float(cr["iou_mean"]),
                            "iou_std": float(cr["iou_std"]),
                            "neg_fuel_pct_mean": float(cr["neg_fuel_pct_mean"]),
                            "reburn_fp_pct_mean": cr["reburn_fp_pct_mean"],
                            "local_pr_auc_mean": cr["local_pr_auc_mean"],
                        }
                    )
    # Write with union of fieldnames
    all_keys: List[str] = []
    for ur in unified_rows:
        for k in ur:
            if k not in all_keys:
                all_keys.append(k)
    _write_csv(
        OUT_DIR / "unified_proposed_summary.csv", unified_rows, fieldnames=all_keys
    )


def _load_syn_ckpt(mod: nn.Module, path: Path, device: torch.device) -> nn.Module:
    mod = mod.to(device)
    mod.load_state_dict(
        torch.load(path, map_location=device, weights_only=False)["state_dict"]
    )
    return mod.eval()


# =============================================================================
# 1B: WSTS Native 128x128 No-Norm 2D U-Net (5 seeds) + 64x64 Fire-Level Sig
# =============================================================================


def run_wsts_native128_nonorm(device: torch.device, skip_existing: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    wcfg = cfg["wsts"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    uc = cfg["models"]["unet"]
    horizon = int(wcfg["horizon"])
    spd = int(wcfg["internal_steps_per_day"])
    seeds = [int(s) for s in cfg["seeds"]]
    viol_eps = float(ecfg["violation_eps"])
    thresh_grid = [float(t) for t in ecfg["threshold_grid"]]
    amp_dtype = torch.bfloat16
    wsts_data = Path(cfg["data_dir"])
    wsts_out = Path(cfg["output_dir"])

    train_ds128 = WildfireSpreadTSDataset(
        "train", data_dir=wsts_data, crop_size=128, random_crop=False
    )
    val_ds64 = WildfireSpreadTSDataset(
        "val", data_dir=wsts_data, crop_size=64, random_crop=False
    )
    val_ds128 = WildfireSpreadTSDataset(
        "val", data_dir=wsts_data, crop_size=128, random_crop=False
    )
    test_ds64 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=64, random_crop=False
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=128, random_crop=False
    )

    epochs = int(tcfg["epochs"])
    batch_size = 8
    grad_accum = 2
    print(
        f"\n=== [1B] Training Native 128x128 No-Norm 2D U-Net (5 seeds: {seeds}, "
        f"train_crops={len(train_ds128)}, val_crops={len(val_ds128)}, epochs={epochs}, eff_bs={batch_size * grad_accum}) ===",
        flush=True,
    )

    lw = tcfg["loss_weights"]
    criterion = MultiDayMaskedLoss(
        focal_bce_weight=float(lw["focal_bce"]),
        dice_weight=float(lw["dice"]),
        focal_gamma=float(lw["focal_gamma"]),
        pos_weight=float(lw["pos_weight"]),
    )

    for s in seeds:
        ckpt_dir = CKPT_DIR / "unet_native128_nonorm" / f"seed_{s}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best.pt"
        if skip_existing and best_path.exists():
            print(
                f"[WSTS native128_nonorm seed={s}] skipping existing {best_path}",
                flush=True,
            )
            continue

        set_seed(s)
        model = WildfireUNet(
            in_channels=int(uc["in_channels"]),
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            out_channels=int(uc.get("out_channels", 1)),
            norm_type="none",
        ).to(device)
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, epochs), eta_min=1e-4
        )
        loader = DataLoader(
            train_ds128,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        best_val = -1.0
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for ep in range(epochs):
            model.train()
            ep_loss = 0.0
            nb = 0
            opt.zero_grad(set_to_none=True)
            for si, batch in enumerate(loader):
                forcing = batch["forcing"].to(device, non_blocking=True)
                f0 = batch["f0"].to(device, non_blocking=True)
                u0 = batch["u0"].to(device, non_blocking=True)
                target = batch["target_fire"].to(device, non_blocking=True)
                v_mask = batch["target_valid"].to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=(device.type == "cuda"),
                ):
                    f_days = model.rollout_fire_probs(forcing, f0, u0, steps=horizon)
                    loss, parts = criterion(f_days, target, v_mask)
                    (loss / float(grad_accum)).backward()
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss in native128_nonorm seed={s} ep={ep + 1}"
                    )
                if (si + 1) % grad_accum == 0 or (si + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(tcfg["grad_clip"])
                    )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                ep_loss += parts["total"]
                nb += 1
            sched.step()
            if ((ep + 1) % 3 == 0) or (ep == epochs - 1) or (ep == 0):
                vp, _, vt, vv, _ = predict_wsts_split(
                    "unet",
                    model,
                    val_ds128,
                    horizon,
                    spd,
                    viol_eps,
                    device,
                    batch_size=16,
                    amp_dtype=amp_dtype,
                )
                tau, vm = tune_threshold_on_val(vp, vt, vv, thresh_grid)
                if vm["pr_auc"] > best_val:
                    best_val = vm["pr_auc"]
                    torch.save(
                        {
                            "model_name": "unet_native128_nonorm",
                            "norm_type": "none",
                            "train_crop": 128,
                            "train_crops_count": len(train_ds128),
                            "epochs": epochs,
                            "seed": s,
                            "state_dict": model.state_dict(),
                            "val_metrics": vm,
                            "val_threshold": tau,
                            "epoch": ep + 1,
                            "param_count": n_params,
                        },
                        best_path,
                    )
                if (ep + 1) in (1, 15, epochs):
                    print(
                        f"[WSTS nat128_nonorm seed={s}] ep {ep + 1:02d}/{epochs} | loss={ep_loss / max(1, nb):.4f} | "
                        f"val_prauc={vm['pr_auc']:.4f} val_f1={vm['f1']:.4f} (tau={tau:.2f})",
                        flush=True,
                    )
        dt = time.perf_counter() - t0
        vram = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"  -> native128_nonorm seed={s} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val PR-AUC={best_val:.4f}",
            flush=True,
        )

    # Evaluate FC-NCA (Base & Weak), No-Norm 64, Native-128 GN, Native-128 No-Norm + fire-level paired sig (both 64 & 128!)
    per_runs: Dict[Tuple[int, str], List[dict]] = {}
    fire_scores: Dict[Tuple[int, str], List[Dict[int, Dict[str, float]]]] = {}

    for s in seeds:
        fc_base = _load_syn_ckpt(
            build_wsts_model("fc_nca", cfg),
            wsts_out / "checkpoints" / f"seed_{s}" / "fc_nca" / "best.pt",
            device,
        )
        fc_weak = _load_syn_ckpt(
            build_wsts_model("fc_nca", cfg),
            Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
            / f"seed_{s}"
            / "best.pt",
            device,
        )
        u_nonorm64 = _load_syn_ckpt(
            WildfireUNet(
                in_channels=int(uc["in_channels"]),
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                out_channels=1,
                norm_type="none",
            ),
            Path("outputs/rebuttal_v2/checkpoints/unet_nonorm")
            / f"seed_{s}"
            / "best.pt",
            device,
        )
        u_nat128_gn = _load_syn_ckpt(
            WildfireUNet(
                in_channels=int(uc["in_channels"]),
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                out_channels=1,
                norm_type="group",
            ),
            Path("outputs/rebuttal_v2/checkpoints/unet_native128")
            / f"seed_{s}"
            / "best.pt",
            device,
        )
        u_nat128_nn = _load_syn_ckpt(
            WildfireUNet(
                in_channels=int(uc["in_channels"]),
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                out_channels=1,
                norm_type="none",
            ),
            CKPT_DIR / "unet_native128_nonorm" / f"seed_{s}" / "best.pt",
            device,
        )

        _, _, vt64, vv64, _ = predict_wsts_split(
            "fc_nca",
            fc_base,
            val_ds64,
            horizon,
            spd,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        _, _, vt128, vv128, _ = predict_wsts_split(
            "unet",
            u_nat128_nn,
            val_ds128,
            horizon,
            spd,
            viol_eps,
            device,
            batch_size=16,
            amp_dtype=amp_dtype,
        )
        taus = {}
        for mk, pk, mod, vds, vt, vv, bs in (
            ("fc_nca", "fc_nca", fc_base, val_ds64, vt64, vv64, 32),
            ("fc_nca_weak", "fc_nca", fc_weak, val_ds64, vt64, vv64, 32),
            ("unet_nonorm64", "unet", u_nonorm64, val_ds64, vt64, vv64, 32),
            ("unet_nat128_gn", "unet", u_nat128_gn, val_ds128, vt128, vv128, 16),
            ("unet_nat128_nonorm", "unet", u_nat128_nn, val_ds128, vt128, vv128, 16),
        ):
            vp, _, _, _, _ = predict_wsts_split(
                pk,
                mod,
                vds,
                horizon,
                spd,
                viol_eps,
                device,
                batch_size=bs,
                amp_dtype=amp_dtype,
            )
            taus[mk], _ = tune_threshold_on_val(vp, vt, vv, thresh_grid)

        for gsize, tds in ((64, test_ds64), (128, test_ds128)):
            bs = 32 if gsize == 64 else 16
            gmods = [
                ("fc_nca", "fc_nca", fc_base, taus["fc_nca"]),
                ("fc_nca_weak", "fc_nca", fc_weak, taus["fc_nca_weak"]),
                ("unet_nonorm64", "unet", u_nonorm64, taus["unet_nonorm64"]),
            ]
            if gsize == 128:
                gmods.extend(
                    [
                        ("unet_nat128_gn", "unet", u_nat128_gn, taus["unet_nat128_gn"]),
                        (
                            "unet_nat128_nonorm",
                            "unet",
                            u_nat128_nn,
                            taus["unet_nat128_nonorm"],
                        ),
                    ]
                )
            for mk, pk, mod, th in gmods:
                tp, f0s, tt, tv, _ = predict_wsts_split(
                    pk,
                    mod,
                    tds,
                    horizon,
                    spd,
                    viol_eps,
                    device,
                    batch_size=bs,
                    amp_dtype=amp_dtype,
                )
                ov = compute_masked_binary_metrics(tp, tt, tv, threshold=th)
                pr = _compute_masked_pr(tp, tt, tv, threshold=th)
                rb = compute_multiday_reburn_metrics(tp, f0s, tt, tv, threshold=th)
                per_runs.setdefault((gsize, mk), []).append(
                    {
                        "param_count": mod.count_parameters(),
                        "train_crops": len(train_ds128),
                        "epochs": epochs,
                        "val_threshold": th,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                    }
                )
                fire_scores.setdefault((gsize, mk), []).append(
                    group_metrics(tp, tt, tv, tds.fire_idx, threshold=th)
                )

    disp = {
        "fc_nca": "FC-NCA (Baseline, 64-trained)",
        "fc_nca_weak": "FC-NCA + Weak Fuel (64-trained)",
        "unet_nonorm64": "2D U-Net (No-Norm, 64-trained)",
        "unet_nat128_gn": "2D U-Net (GN, Native 128)",
        "unet_nat128_nonorm": "2D U-Net (No-Norm, Native 128)",
    }
    rows = []
    for gsize in (64, 128):
        print(
            f"\n--- WSTS {gsize}x{gsize} Native-128 No-Norm Comparison (5 seeds) ---",
            flush=True,
        )
        mkeys = ["fc_nca", "fc_nca_weak", "unet_nonorm64"] + (
            ["unet_nat128_gn", "unet_nat128_nonorm"] if gsize == 128 else []
        )
        for mk in mkeys:
            runs = per_runs[(gsize, mk)]
            row = {
                "grid_size": gsize,
                "model": mk,
                "display_name": disp[mk],
                "n_seeds": len(runs),
                "param_count": runs[0]["param_count"],
                "train_crops": runs[0]["train_crops"],
                "epochs": runs[0]["epochs"],
            }
            for k in (
                "pr_auc",
                "f1",
                "iou",
                "precision",
                "recall",
                "reburn_fp_pct",
                "val_threshold",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            rows.append(row)
            print(
                f"  {disp[mk]:32s} ({row['param_count']:6d}) | PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
                f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
                f"Prec={row['precision_mean']:.3f} Rec={row['recall_mean']:.3f} | Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}%",
                flush=True,
            )
    _write_csv(OUT_DIR / "wsts_native128_nonorm.csv", rows)

    all_sig = []
    for gsize, comps in (
        (64, (("fc_nca", "unet_nonorm64"), ("fc_nca_weak", "unet_nonorm64"))),
        (
            128,
            (
                ("fc_nca", "unet_nat128_nonorm"),
                ("fc_nca_weak", "unet_nat128_nonorm"),
                ("unet_nat128_nonorm", "unet_nonorm64"),
                ("unet_nat128_nonorm", "unet_nat128_gn"),
            ),
        ),
    ):
        g_sc = {
            m: fire_scores[(gsize, m)]
            for m in {c[0] for c in comps} | {c[1] for c in comps}
        }
        srows = significance_rows(
            g_sc,
            comparisons=comps,
            metrics=("pr_auc", "f1", "iou"),
            n_resamples=10_000,
            seed=0,
        )
        for r in srows:
            r["grid_size"] = gsize
            r["n_seeds"] = len(seeds)
        all_sig.extend(srows)
    _write_csv(OUT_DIR / "wsts_native128_nonorm_sig.csv", all_sig)
    print(
        "\n--- Fire-Level Paired Significance (N=25, 64x64 No-Norm & 128x128 Native No-Norm) ---",
        flush=True,
    )
    for r in all_sig:
        print(
            f"  {r['grid_size']:3d}x{r['grid_size']:3d} | {r['model']:18s} vs {r['baseline']:18s} | "
            f"{r['metric']:6s} | diff={r['mean_diff']:+.4f} 95%CI=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4f} wins={r['wins']}/{r['n']}",
            flush=True,
        )


# =============================================================================
# 2: Post-Hoc Geodesic Reachability-Masked Baselines Across All 3 Benchmarks
# =============================================================================


@torch.no_grad()
def _predict_ndws_masked(
    model_type: str,
    model: nn.Module,
    ds: NDWSDataset,
    K: int,
    tau_reach: float,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds = []
    for batch in loader:
        st = batch["static"].to(device)
        f0 = batch["f0"].to(device)
        u0 = batch["u0"].to(device)
        reach = geodesic_reachability_mask(f0, u0, steps=K, tau=tau_reach)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            if model_type == "unet":
                p = torch.sigmoid(model.forward_logits(st, f0, u0))
            else:
                fp, _ = model.rollout(st, f0, u0, steps=K)
                p = fp[:, -1]
        preds.append((p.float() * reach.float()).cpu())
    return torch.cat(preds, dim=0)


@torch.no_grad()
def _predict_wsts_reach(
    model_type: str,
    wrapped: PostHocReachabilityWrapper,
    ds: WildfireSpreadTSDataset,
    horizon: int,
    steps_per_day: int,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    wrapped.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    ps, f0s, ts, vs = [], [], [], []
    for batch in loader:
        forcing = batch["forcing"].to(device)
        f0 = batch["f0"].to(device)
        u0 = batch["u0"].to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            if model_type == "unet":
                f_days = wrapped.rollout_fire_probs(forcing, f0, u0, steps=horizon)
            else:
                f_seq, _ = wrapped.rollout(
                    forcing,
                    f0,
                    u0,
                    steps=horizon * steps_per_day,
                    steps_per_forcing=steps_per_day,
                )
                f_days = f_seq[:, steps_per_day - 1 :: steps_per_day]
        ps.append(f_days.float().cpu())
        f0s.append(batch["f0"])
        ts.append(batch["target_fire"])
        vs.append(batch["target_valid"])
    return (
        torch.cat(ps, dim=0),
        torch.cat(f0s, dim=0),
        torch.cat(ts, dim=0),
        torch.cat(vs, dim=0),
    )


def run_reachability_mask_ablation(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: List[dict] = []

    # --- 2A: Synthetic (64x64, 256x256, Firebreak W1/W2/W3; tau in {1e-2, 1e-4}) ---
    with open("configs/default.yaml", encoding="utf-8") as f:
        scfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(scfg["simulator"])
    dcfg = scfg["data"]
    cc = scfg["evaluation"]["case_studies"]
    s_seeds = [int(s) for s in scfg["seeds"]]
    eps = float(scfg["evaluation"]["violation_eps"])
    uc = scfg["models"]["unet"]
    widths = [int(w) for w in cc["firebreak_widths"]]

    test64 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    test256 = SyntheticWildfireDataset(
        num_episodes=int(cc["zero_shot_episodes"]),
        grid_size=256,
        episode_steps=int(cc["zero_shot_steps"]),
        seed_offset=20000 + 256 * 10,
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    scen = {w: firebreak_scenarios(scfg, w, device) for w in widths}

    print(
        "\n=== [2A] Post-Hoc Geodesic Reachability Masking: Synthetic (3 seeds) ===",
        flush=True,
    )
    for tau in (1e-2, 1e-4):
        for bkey, disp in (
            ("unc_nca", "Unc. NCA + Reach. Mask"),
            ("unet_nonorm", "2D U-Net (No-Norm) + Reach. Mask"),
            ("unet_gn", "2D U-Net (GN) + Reach. Mask"),
        ):
            runs = []
            for s in s_seeds:
                if bkey == "unet_nonorm":
                    base = _load_syn_ckpt(
                        WildfireUNet(
                            base_channels=int(uc["base_channels"]),
                            num_groups=int(uc["num_groups"]),
                            norm_type="none",
                        ),
                        CKPT_DIR / "syn_unet_nonorm" / f"seed_{s}" / "best.pt",
                        device,
                    )
                else:
                    bm = load_models_for_seed(
                        scfg, Path(scfg["output_dir"]) / "checkpoints", s, device
                    )
                    base = bm["unc_nca" if bkey == "unc_nca" else "unet"]
                wrapped = PostHocReachabilityWrapper(
                    base, tau=tau, monotonic_fuel=True
                ).eval()
                e64 = eval_split(wrapped, test64, 32, scfg, device, batch_size=16)
                e256 = eval_split(
                    wrapped,
                    test256,
                    int(cc["zero_shot_steps"]),
                    scfg,
                    device,
                    batch_size=4,
                )
                fb = {w: eval_firebreak(wrapped, scen[w], scfg, eps) for w in widths}
                runs.append(
                    {
                        "iou_64": e64["iou"],
                        "pr_auc_64": e64["pr_auc"],
                        "neg_64": e64["neg_fuel_pct"],
                        "inc_64": e64["fuel_inc_pct"],
                        "iou_256": e256["iou"],
                        "pr_auc_256": e256["pr_auc"],
                        "contain_w1": fb[1]["containment_pct"],
                        "contain_w2": fb[2]["containment_pct"],
                        "contain_w3": fb[3]["containment_pct"],
                        "regrow_w2": fb[2]["break_regrowth_pct"],
                    }
                )
            row = {
                "benchmark": "Synthetic",
                "model": bkey,
                "display_name": disp,
                "tau": tau,
                "K": 1,
                "n_seeds": len(runs),
            }
            for k in runs[0]:
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            all_rows.append(row)
            print(
                f"  tau={tau:<6g} | {disp:34s} | 64 IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} "
                f"256 IoU={row['iou_256_mean']:.3f}±{row['iou_256_std']:.3f} | "
                f"FB W1/2/3={row['contain_w1_mean']:.1f}/{row['contain_w2_mean']:.1f}/{row['contain_w3_mean']:.1f}% "
                f"Neg/Inc={row['neg_64_mean']:.2f}/{row['inc_64_mean']:.2f}%",
                flush=True,
            )

    # --- 2B: NDWS (K=8 & K=32; tau=1e-2) ---
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        ncfg = yaml.safe_load(f)
    n_seeds = [int(s) for s in ncfg["seeds"]]
    n_clip = ncfg["ndws"]["clip_bounds"]
    n_val = NDWSDataset("eval", data_dir=ncfg["data_dir"], clip_bounds=n_clip)
    n_test = NDWSDataset("test", data_dir=ncfg["data_dir"], clip_bounds=n_clip)
    n_grid = [float(t) for t in ncfg["evaluation"]["threshold_grid"]]
    f0_n = n_test.f0.float()
    v_tgt_n = n_test.target_valid.bool()
    t_tgt_n = n_test.target_fire.float()

    print(
        "\n=== [2B] Post-Hoc Geodesic Reachability Masking: NDWS (K=8 & K=32, 3 seeds) ===",
        flush=True,
    )
    ndws_specs = (
        (
            "unc_nca_k8",
            "unc_nca",
            8,
            Path(ncfg["output_dir"])
            / "checkpoints"
            / "seed_{s}"
            / "unc_nca"
            / "best.pt",
            "Unc. NCA (K=8) + Reach. Mask",
        ),
        (
            "unc_nca_k32",
            "unc_nca",
            32,
            Path("outputs/rebuttal_v2/checkpoints/ndws_unc_k32")
            / "seed_{s}"
            / "best.pt",
            "Unc. NCA (K=32) + Reach. Mask",
        ),
        (
            "unet_k8",
            "unet",
            8,
            Path(ncfg["output_dir"]) / "checkpoints" / "seed_{s}" / "unet" / "best.pt",
            "2D U-Net (GN) + Reach. Mask (K=8)",
        ),
        (
            "unet_k32",
            "unet",
            32,
            Path(ncfg["output_dir"]) / "checkpoints" / "seed_{s}" / "unet" / "best.pt",
            "2D U-Net (GN) + Reach. Mask (K=32)",
        ),
    )
    for mkey, bkey, K, ckpt_tpl, disp in ndws_specs:
        cone_out = (
            F.max_pool2d(f0_n, kernel_size=2 * K + 1, stride=1, padding=K) <= 0.5
        ) & v_tgt_n
        runs = []
        for s in n_seeds:
            mod = _load_syn_ckpt(
                build_ndws_model(bkey, ncfg), Path(str(ckpt_tpl).format(s=s)), device
            )
            vp = _predict_ndws_masked(
                bkey, mod, n_val, K, tau_reach=1e-2, device=device
            )
            th_val, _ = tune_threshold_on_val(
                vp, n_val.target_fire.float(), n_val.target_valid, n_grid
            )
            tp = _predict_ndws_masked(
                bkey, mod, n_test, K, tau_reach=1e-2, device=device
            )
            ov = compute_masked_binary_metrics(tp, t_tgt_n, v_tgt_n, threshold=th_val)
            cm = _per_chip_ndws_metrics(tp, t_tgt_n, v_tgt_n, th_val)
            hz = _haze_stats(tp, cone_out, th_val)
            runs.append(
                {
                    "pr_auc": ov["pr_auc"],
                    "macro_pr_auc": float(np.nanmean(cm["pr_auc"])),
                    "f1": ov["f1"],
                    "iou": ov["iou"],
                    "outside_cone_mean_p": hz["mean_prob"],
                }
            )
        row = {
            "benchmark": "NDWS",
            "model": mkey,
            "display_name": disp,
            "tau": 1e-2,
            "K": K,
            "n_seeds": len(runs),
        }
        for k in runs[0]:
            m, sd = _mean_std([r[k] for r in runs])
            row[f"{k}_mean"] = m
            row[f"{k}_std"] = sd
        all_rows.append(row)
        print(
            f"  {disp:36s} | Pooled PR-AUC={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} "
            f"Macro PR-AUC={row['macro_pr_auc_mean']:.4f} F1={row['f1_mean']:.4f} IoU={row['iou_mean']:.4f} | "
            f"Haze={row['outside_cone_mean_p_mean']:.5f}",
            flush=True,
        )

    # --- 2C: WSTS (64x64, 128x128, and 128x128 Counterfactual Firebreaks W2/W3; 5 seeds) ---
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        wcfg = yaml.safe_load(f)
    w_seeds = [int(s) for s in wcfg["seeds"]]
    horizon = int(wcfg["wsts"]["horizon"])
    spd = int(wcfg["wsts"]["internal_steps_per_day"])
    w_grid = [float(t) for t in wcfg["evaluation"]["threshold_grid"]]
    wsts_out = Path(wcfg["output_dir"])
    w_uc = wcfg["models"]["unet"]

    val64 = WildfireSpreadTSDataset(
        "val", data_dir=wcfg["data_dir"], crop_size=64, random_crop=False
    )
    test64_w = WildfireSpreadTSDataset(
        "test", data_dir=wcfg["data_dir"], crop_size=64, random_crop=False
    )
    test128_w = WildfireSpreadTSDataset(
        "test", data_dir=wcfg["data_dir"], crop_size=128, random_crop=False
    )

    # Precompute WSTS 128x128 downwind firebreak geometries (same as Round 3)
    geom_w: Dict[int, list] = {2: [], 3: []}
    for idx in range(len(test128_w)):
        item = test128_w[idx]
        f0_1 = item["f0"].unsqueeze(0).to(device)
        forcing_1 = item["forcing"].unsqueeze(0).to(device)
        for w in (2, 3):
            g = _build_wsts_downwind_firebreak(
                f0_1, forcing_1, width=float(w), margin_cells=3.5
            )
            if g is not None:
                geom_w[w].append((idx, g[0].cpu(), g[1].cpu()))

    print(
        "\n=== [2C] Post-Hoc Geodesic Reachability Masking: WSTS (64, 128, & Counterfactual FB, 5 seeds) ===",
        flush=True,
    )
    wsts_specs = (
        (
            "unc_nca",
            "unc_nca",
            lambda s: _load_syn_ckpt(
                build_wsts_model("unc_nca", wcfg),
                wsts_out / "checkpoints" / f"seed_{s}" / "unc_nca" / "best.pt",
                device,
            ),
            "Unc. NCA + Reach. Mask",
        ),
        (
            "unet_nonorm",
            "unet",
            lambda s: _load_syn_ckpt(
                WildfireUNet(
                    in_channels=int(w_uc["in_channels"]),
                    base_channels=int(w_uc["base_channels"]),
                    num_groups=int(w_uc["num_groups"]),
                    out_channels=1,
                    norm_type="none",
                ),
                Path("outputs/rebuttal_v2/checkpoints/unet_nonorm")
                / f"seed_{s}"
                / "best.pt",
                device,
            ),
            "2D U-Net (No-Norm) + Reach. Mask",
        ),
        (
            "unet_gn",
            "unet",
            lambda s: _load_syn_ckpt(
                build_wsts_model("unet", wcfg),
                wsts_out / "checkpoints" / f"seed_{s}" / "unet" / "best.pt",
                device,
            ),
            "2D U-Net (GN) + Reach. Mask",
        ),
    )
    for mkey, pkey, loader_fn, disp in wsts_specs:
        runs_by_g: Dict[int, List[dict]] = {64: [], 128: []}
        for s in w_seeds:
            base = loader_fn(s)
            wrapped = PostHocReachabilityWrapper(
                base, tau=1e-2, steps_per_day=spd, monotonic_fuel=True
            ).eval()
            vp, _, vt, vv = _predict_wsts_reach(
                pkey, wrapped, val64, horizon, spd, device, batch_size=32
            )
            th_val, _ = tune_threshold_on_val(vp, vt, vv, w_grid)

            for gsize, tds in ((64, test64_w), (128, test128_w)):
                bs = 32 if gsize == 64 else 16
                tp, f0s, tt, tv = _predict_wsts_reach(
                    pkey, wrapped, tds, horizon, spd, device, batch_size=bs
                )
                ov = compute_masked_binary_metrics(tp, tt, tv, threshold=th_val)
                pr = _compute_masked_pr(tp, tt, tv, threshold=th_val)
                rb = compute_multiday_reburn_metrics(tp, f0s, tt, tv, threshold=th_val)
                rec = {
                    "pr_auc": ov["pr_auc"],
                    "f1": ov["f1"],
                    "iou": ov["iou"],
                    "precision": pr["precision"],
                    "recall": pr["recall"],
                    "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                }
                if gsize == 128:
                    # Counterfactual firebreak W2 & W3 on real 128x128 windows
                    for w in (2, 3):
                        br_all = []
                        for idx, fb_cpu, prot_cpu in geom_w[w]:
                            item = test128_w[idx]
                            forcing = item["forcing"].unsqueeze(0).to(device)
                            f0 = item["f0"].unsqueeze(0).to(device)
                            u0 = item["u0"].unsqueeze(0).to(device)
                            fb = fb_cpu.to(device)
                            prot = prot_cpu.to(device)
                            u0_fb = torch.where(fb, torch.zeros_like(u0), u0)
                            f0_fb = torch.where(fb, torch.zeros_like(f0), f0)
                            forcing_fb = forcing.clone()
                            fb_ch = fb.expand(1, horizon, 1, 128, 128)
                            forcing_fb[:, :, 4:5] = torch.where(
                                fb_ch,
                                torch.zeros_like(forcing_fb[:, :, 4:5]),
                                forcing_fb[:, :, 4:5],
                            )
                            forcing_fb[:, :, 5:6] = torch.where(
                                fb_ch,
                                torch.zeros_like(forcing_fb[:, :, 5:6]),
                                forcing_fb[:, :, 5:6],
                            )
                            forcing_fb[:, :, 6:7] = torch.where(
                                fb_ch,
                                torch.ones_like(forcing_fb[:, :, 6:7]),
                                forcing_fb[:, :, 6:7],
                            )
                            with torch.amp.autocast(
                                device_type=device.type,
                                dtype=torch.bfloat16,
                                enabled=(device.type == "cuda"),
                            ):
                                if pkey == "unet":
                                    f_blk = wrapped.rollout_fire_probs(
                                        forcing_fb, f0_fb, u0_fb, steps=horizon
                                    ).float()
                                else:
                                    f_seq, _ = wrapped.rollout(
                                        forcing_fb,
                                        f0_fb,
                                        u0_fb,
                                        steps=horizon * spd,
                                        steps_per_forcing=spd,
                                    )
                                    f_blk = f_seq[:, spd - 1 :: spd].float()
                            br_all.append(
                                float(
                                    int(
                                        ((f_blk.max(dim=1).values >= th_val) & prot)
                                        .sum()
                                        .item()
                                    )
                                    > 0
                                )
                            )
                        rec[f"fb_w{w}_breach_pct"] = 100.0 * float(np.mean(br_all))
                runs_by_g[gsize].append(rec)

        for gsize in (64, 128):
            runs = runs_by_g[gsize]
            row = {
                "benchmark": f"WSTS_{gsize}",
                "model": mkey,
                "display_name": disp,
                "tau": 1e-2,
                "K": spd,
                "n_seeds": len(runs),
            }
            for k in runs[0]:
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            all_rows.append(row)
            fb_str = (
                f" | FB W2/W3 breach={row['fb_w2_breach_pct_mean']:.1f}/{row['fb_w3_breach_pct_mean']:.1f}%"
                if gsize == 128
                else ""
            )
            print(
                f"  WSTS {gsize:3d} | {disp:34s} | PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
                f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f} | "
                f"Reburn={row['reburn_fp_pct_mean']:.1f}%{fb_str}",
                flush=True,
            )

    all_cols: List[str] = []
    for r in all_rows:
        for k in r:
            if k not in all_cols:
                all_cols.append(k)
    _write_csv(
        OUT_DIR / "reachability_mask_ablation.csv", all_rows, fieldnames=all_cols
    )


# =============================================================================
# 3: Simulator-Agnostic Scar-Gated Hybrid FC-NCA on Regimes A & B (3 seeds)
# =============================================================================


def run_hybrid_agnostic_misspec(
    device: torch.device, skip_existing: bool = True
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    seeds = [int(s) for s in cfg["seeds"]]
    eps = float(cfg["evaluation"]["violation_eps"])
    thr = float(cfg["evaluation"]["fire_threshold"])
    nc = cfg["models"]["fc_nca"]
    uc = cfg["models"]["unet"]

    # Datasets for Regime A (existing src/sim/misspecified.py) and Regime B (src/sim/misspecified_b.py)
    train_a_raw = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=MisspecifiedConfig(),
        device=device,
    )
    train_a_b0 = _BurnHistoryWrapper(train_a_raw)
    val_a = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=MisspecifiedConfig(),
        device=device,
    )
    test_a = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=MisspecifiedConfig(),
        device=device,
    )

    train_b = MisspecifiedBDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=MisspecifiedBConfig(),
        device=device,
    )
    val_b = MisspecifiedBDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=MisspecifiedBConfig(),
        device=device,
    )
    test_b = MisspecifiedBDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=MisspecifiedBConfig(),
        device=device,
    )
    clean_test64 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    scen_w2 = firebreak_scenarios(cfg, 2, device)
    scen_w3 = firebreak_scenarios(cfg, 3, device)

    # Measure exact GT fuel increase % on both test splits
    gt_inc = {}
    for rname, tds in (("regime_a", test_a), ("regime_b", test_b)):
        u_all = torch.stack([tds.get_episode(i).fuel for i in range(len(tds))])
        gt_inc[rname] = 100.0 * float(
            ((u_all[:, 1:] - u_all[:, :-1]) > eps).float().mean().item()
        )
    print(
        f"\n=== [3] Simulator-Agnostic Hybrid FC-NCA | GT Fuel Inc: Regime A={gt_inc['regime_a']:.2f}%, Regime B={gt_inc['regime_b']:.2f}% ===",
        flush=True,
    )

    # Train Agnostic Hybrid on Regime A (reusing Round 2 checkpoints for the other 4 models on Regime A)
    for s in seeds:
        _train_synthetic_generic(
            lambda: AgnosticScarGatedHybridNCA(
                static_channels=4,
                hidden_channels=int(nc["hidden_channels"]),
                hidden_dims=nc["hidden_dims"],
                fire_eps=float(nc["fire_eps"]),
                hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                init_theta_u=0.0,
            ),
            "regime_a_agnostic_hyb",
            cfg,
            train_a_b0,
            val_a,
            save_dir=CKPT_DIR / "misspec_a_agnostic" / f"seed_{s}",
            device=device,
            seed=s,
            pass_b0=True,
            skip_existing=skip_existing,
        )

    # Train all 5 models on Regime B (3 seeds each)
    regime_b_factories = (
        (
            "fc_nca_strict",
            lambda: FuelConservingNCA(
                hidden_channels=int(nc["hidden_channels"]),
                hidden_dims=nc["hidden_dims"],
                use_physics_constraint=True,
                fire_eps=float(nc["fire_eps"]),
                hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
            ),
            0.0,
            False,
        ),
        (
            "fc_nca_agnostic_hybrid",
            lambda: AgnosticScarGatedHybridNCA(
                static_channels=4,
                hidden_channels=int(nc["hidden_channels"]),
                hidden_dims=nc["hidden_dims"],
                fire_eps=float(nc["fire_eps"]),
                hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                init_theta_u=0.0,
            ),
            0.0,
            True,
        ),
        (
            "unc_nca",
            lambda: FuelConservingNCA(
                hidden_channels=int(nc["hidden_channels"]),
                hidden_dims=nc["hidden_dims"],
                use_physics_constraint=False,
                fire_eps=float(nc["fire_eps"]),
                hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
            ),
            0.0,
            False,
        ),
        (
            "unc_nca_pinn",
            lambda: FuelConservingNCA(
                hidden_channels=int(nc["hidden_channels"]),
                hidden_dims=nc["hidden_dims"],
                use_physics_constraint=False,
                fire_eps=float(nc["fire_eps"]),
                hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
            ),
            1.0,
            False,
        ),
        (
            "unet_gn",
            lambda: WildfireUNet(
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                norm_type="group",
            ),
            0.0,
            False,
        ),
    )
    for mkey, fn, lphys, pb0 in regime_b_factories:
        for s in seeds:
            _train_synthetic_generic(
                fn,
                f"regime_b_{mkey}",
                cfg,
                train_b,
                val_b,
                save_dir=CKPT_DIR / "misspec_b" / f"seed_{s}" / mkey,
                device=device,
                seed=s,
                lambda_phys=lphys,
                pass_b0=pb0,
                skip_existing=skip_existing,
            )

    # Evaluate all models cleanly on Regime A and Regime B
    rows = []
    reb_a_dir = Path("outputs/rebuttal/checkpoints/misspec")
    for rname, tds in (("regime_a", test_a), ("regime_b", test_b)):
        print(
            f"\n--- {rname.upper()} Results (GT Fuel Inc. = {gt_inc[rname]:.2f}%, 3 seeds) ---",
            flush=True,
        )
        for mkey, disp, build_and_path in (
            (
                "fc_nca_strict",
                "FC-NCA (Strict)",
                lambda s, rn=rname: (
                    FuelConservingNCA(
                        hidden_channels=int(nc["hidden_channels"]),
                        hidden_dims=nc["hidden_dims"],
                        use_physics_constraint=True,
                        fire_eps=float(nc["fire_eps"]),
                        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                    ),
                    (reb_a_dir / f"seed_{s}" / "fc_nca" / "best.pt")
                    if rn == "regime_a"
                    else (
                        CKPT_DIR
                        / "misspec_b"
                        / f"seed_{s}"
                        / "fc_nca_strict"
                        / "best.pt"
                    ),
                ),
            ),
            (
                "fc_nca_agnostic_hybrid",
                "Agnostic Scar-Gated Hybrid FC-NCA",
                lambda s, rn=rname: (
                    AgnosticScarGatedHybridNCA(
                        static_channels=4,
                        hidden_channels=int(nc["hidden_channels"]),
                        hidden_dims=nc["hidden_dims"],
                        fire_eps=float(nc["fire_eps"]),
                        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                        init_theta_u=0.0,
                    ),
                    (CKPT_DIR / "misspec_a_agnostic" / f"seed_{s}" / "best.pt")
                    if rn == "regime_a"
                    else (
                        CKPT_DIR
                        / "misspec_b"
                        / f"seed_{s}"
                        / "fc_nca_agnostic_hybrid"
                        / "best.pt"
                    ),
                ),
            ),
            (
                "unc_nca",
                "Unconstrained NCA",
                lambda s, rn=rname: (
                    FuelConservingNCA(
                        hidden_channels=int(nc["hidden_channels"]),
                        hidden_dims=nc["hidden_dims"],
                        use_physics_constraint=False,
                        fire_eps=float(nc["fire_eps"]),
                        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                    ),
                    (reb_a_dir / f"seed_{s}" / "unc_nca" / "best.pt")
                    if rn == "regime_a"
                    else (CKPT_DIR / "misspec_b" / f"seed_{s}" / "unc_nca" / "best.pt"),
                ),
            ),
            (
                "unc_nca_pinn",
                "Unc. NCA + Soft-Penalty (lam=1.0)",
                lambda s, rn=rname: (
                    FuelConservingNCA(
                        hidden_channels=int(nc["hidden_channels"]),
                        hidden_dims=nc["hidden_dims"],
                        use_physics_constraint=False,
                        fire_eps=float(nc["fire_eps"]),
                        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                    ),
                    (reb_a_dir / f"seed_{s}" / "unc_nca_pinn" / "best.pt")
                    if rn == "regime_a"
                    else (
                        CKPT_DIR
                        / "misspec_b"
                        / f"seed_{s}"
                        / "unc_nca_pinn"
                        / "best.pt"
                    ),
                ),
            ),
            (
                "unet_gn",
                "2D U-Net (GroupNorm)",
                lambda s, rn=rname: (
                    WildfireUNet(
                        base_channels=int(uc["base_channels"]),
                        num_groups=int(uc["num_groups"]),
                        norm_type="group",
                    ),
                    (reb_a_dir / f"seed_{s}" / "unet" / "best.pt")
                    if rn == "regime_a"
                    else (CKPT_DIR / "misspec_b" / f"seed_{s}" / "unet_gn" / "best.pt"),
                ),
            ),
        ):
            runs = []
            for s in seeds:
                mod_raw, pth = build_and_path(s)
                mod = _load_syn_ckpt(mod_raw, pth, device)
                ev = eval_split(mod, tds, 32, cfg, device, batch_size=16)
                spont = _measure_unburned_spontaneous_ignition(
                    mod, clean_test64, 32, thr, device
                )
                fb2 = eval_firebreak(mod, scen_w2, cfg, eps)
                fb3 = eval_firebreak(mod, scen_w3, cfg, eps)
                runs.append(
                    {
                        "param_count": mod.count_parameters(),
                        "learned_u_thresh": mod.learned_u_thresh
                        if hasattr(mod, "learned_u_thresh")
                        else float("nan"),
                        "iou_64": ev["iou"],
                        "pr_auc_64": ev["pr_auc"],
                        "neg_fuel_pct": ev["neg_fuel_pct"],
                        "fuel_inc_pct": ev["fuel_inc_pct"],
                        "unburned_spont_ign_pct": spont,
                        "fb_w2_regrowth_pct": fb2["break_regrowth_pct"],
                        "fb_w3_regrowth_pct": fb3["break_regrowth_pct"],
                    }
                )
            row = {
                "regime": rname,
                "gt_fuel_inc_pct": gt_inc[rname],
                "model": mkey,
                "display_name": disp,
                "param_count": runs[0]["param_count"],
                "n_seeds": len(runs),
            }
            for k in (
                "iou_64",
                "pr_auc_64",
                "neg_fuel_pct",
                "fuel_inc_pct",
                "unburned_spont_ign_pct",
                "fb_w2_regrowth_pct",
                "fb_w3_regrowth_pct",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            ut_vals = [
                r["learned_u_thresh"]
                for r in runs
                if np.isfinite(r["learned_u_thresh"])
            ]
            if ut_vals:
                m, sd = _mean_std(ut_vals)
                row["learned_u_thresh_mean"] = m
                row["learned_u_thresh_std"] = sd
                ut_s = f" | u_th={m:.3f}±{sd:.3f}"
            else:
                row["learned_u_thresh_mean"] = None
                row["learned_u_thresh_std"] = None
                ut_s = ""
            rows.append(row)
            print(
                f"  {disp:36s} ({row['param_count']:6d}) | IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} "
                f"PR-AUC={row['pr_auc_64_mean']:.3f}±{row['pr_auc_64_std']:.3f} | "
                f"NegF={row['neg_fuel_pct_mean']:.2f}% IncF={row['fuel_inc_pct_mean']:.2f}% "
                f"Spont={row['unburned_spont_ign_pct_mean']:.2f}% FBreg={row['fb_w2_regrowth_pct_mean']:.1f}/{row['fb_w3_regrowth_pct_mean']:.1f}%{ut_s}",
                flush=True,
            )
    _write_csv(OUT_DIR / "hybrid_agnostic_misspec.csv", rows)


# =============================================================================
# 4A: Matched-Recall Re-burn vs. No-Norm U-Net (Zero Retraining)
# =============================================================================


def run_reburn_vs_nonorm(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    horizon = int(cfg["wsts"]["horizon"])
    spd = int(cfg["wsts"]["internal_steps_per_day"])
    eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    wsts_out = Path(cfg["output_dir"])
    uc = cfg["models"]["unet"]

    val64 = WildfireSpreadTSDataset(
        "val", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    test64 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    test128 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=128, random_crop=False
    )

    print(
        "\n=== [4A] Matched-Recall Re-burn vs. No-Norm U-Net & Baseline FC-NCA (WSTS, 5 seeds) ===",
        flush=True,
    )
    per: Dict[Tuple[int, str], List[dict]] = {}

    for s in seeds:
        fc_base = _load_syn_ckpt(
            build_wsts_model("fc_nca", cfg),
            wsts_out / "checkpoints" / f"seed_{s}" / "fc_nca" / "best.pt",
            device,
        )
        fc_weak = _load_syn_ckpt(
            build_wsts_model("fc_nca", cfg),
            Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
            / f"seed_{s}"
            / "best.pt",
            device,
        )
        u_nn = _load_syn_ckpt(
            WildfireUNet(
                in_channels=int(uc["in_channels"]),
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                out_channels=1,
                norm_type="none",
            ),
            Path("outputs/rebuttal_v2/checkpoints/unet_nonorm")
            / f"seed_{s}"
            / "best.pt",
            device,
        )

        _, _, vt, vv, _ = predict_wsts_split(
            "fc_nca",
            fc_base,
            val64,
            horizon,
            spd,
            eps,
            device,
            amp_dtype=torch.bfloat16,
        )
        taus = {}
        for mk, pk, mod in (
            ("fc_nca", "fc_nca", fc_base),
            ("fc_nca_weak", "fc_nca", fc_weak),
            ("unet_nonorm", "unet", u_nn),
        ):
            vp, _, _, _, _ = predict_wsts_split(
                pk, mod, val64, horizon, spd, eps, device, amp_dtype=torch.bfloat16
            )
            taus[mk], _ = tune_threshold_on_val(vp, vt, vv, thresh_grid)

        for gsize, tds in ((64, test64), (128, test128)):
            bs = 32 if gsize == 64 else 16
            preds_m = {}
            f0s_ref = tgts_ref = valids_ref = None
            for mk, pk, mod in (
                ("unet_nonorm", "unet", u_nn),
                ("fc_nca", "fc_nca", fc_base),
                ("fc_nca_weak", "fc_nca", fc_weak),
            ):
                tp, f0s, tt, tv, _ = predict_wsts_split(
                    pk,
                    mod,
                    tds,
                    horizon,
                    spd,
                    eps,
                    device,
                    batch_size=bs,
                    amp_dtype=torch.bfloat16,
                )
                preds_m[mk] = tp
                if f0s_ref is None:
                    f0s_ref, tgts_ref, valids_ref = f0s, tt, tv

            rec_targets = {}
            for mk in ("unet_nonorm", "fc_nca", "fc_nca_weak"):
                tp = preds_m[mk]
                th = taus[mk]
                ov = compute_masked_binary_metrics(
                    tp, tgts_ref, valids_ref, threshold=th
                )
                pr = _compute_masked_pr(tp, tgts_ref, valids_ref, threshold=th)
                rb = compute_multiday_reburn_metrics(
                    tp, f0s_ref, tgts_ref, valids_ref, threshold=th
                )
                sc = _compute_inside_scar_prauc(tp, f0s_ref, tgts_ref, valids_ref)
                rec_targets[mk] = pr["recall"]
                per.setdefault((gsize, mk), []).append(
                    {
                        "threshold": th,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                        "inside_scar_pr_auc": sc["inside_scar_pr_auc"],
                    }
                )

            # Match FC-NCA + Weak Fuel to baseline FC-NCA recall AND to No-Norm U-Net recall
            tp_w = preds_m["fc_nca_weak"]
            sc_w = _compute_inside_scar_prauc(tp_w, f0s_ref, tgts_ref, valids_ref)
            for tag_m, ref_key in (
                ("fc_nca_weak_match_fc_base", "fc_nca"),
                ("fc_nca_weak_match_nonorm", "unet_nonorm"),
            ):
                th_m = _find_threshold_for_recall(
                    tp_w, tgts_ref, valids_ref, rec_targets[ref_key]
                )
                ov = compute_masked_binary_metrics(
                    tp_w, tgts_ref, valids_ref, threshold=th_m
                )
                pr = _compute_masked_pr(tp_w, tgts_ref, valids_ref, threshold=th_m)
                rb = compute_multiday_reburn_metrics(
                    tp_w, f0s_ref, tgts_ref, valids_ref, threshold=th_m
                )
                per.setdefault((gsize, tag_m), []).append(
                    {
                        "threshold": th_m,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                        "inside_scar_pr_auc": sc_w["inside_scar_pr_auc"],
                    }
                )

    order = (
        ("unet_nonorm", "2D U-Net (No-Norm, val-thresh)"),
        ("fc_nca", "FC-NCA (Baseline, val-thresh)"),
        ("fc_nca_weak", "FC-NCA + Weak Fuel (val-thresh)"),
        ("fc_nca_weak_match_fc_base", "FC-NCA + Weak Fuel (matched to FC-NCA recall)"),
        ("fc_nca_weak_match_nonorm", "FC-NCA + Weak Fuel (matched to No-Norm recall)"),
    )
    rows = []
    for gsize in (64, 128):
        print(
            f"\n--- WSTS {gsize}x{gsize} Matched-Recall vs. No-Norm U-Net (5 seeds) ---",
            flush=True,
        )
        for mk, disp in order:
            runs = per[(gsize, mk)]
            row = {
                "grid_size": gsize,
                "model": mk,
                "display_name": disp,
                "n_seeds": len(runs),
            }
            for k in (
                "threshold",
                "pr_auc",
                "f1",
                "iou",
                "precision",
                "recall",
                "reburn_fp_pct",
                "inside_scar_pr_auc",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            rows.append(row)
            print(
                f"  {disp:46s} | thr={row['threshold_mean']:.3f} | Rec={row['recall_mean']:.3f} Prec={row['precision_mean']:.3f} | "
                f"F1={row['f1_mean']:.3f} IoU={row['iou_mean']:.3f} | Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}% | "
                f"Scar PR-AUC={row['inside_scar_pr_auc_mean']:.3f}±{row['inside_scar_pr_auc_std']:.3f}",
                flush=True,
            )
    _write_csv(OUT_DIR / "reburn_vs_nonorm.csv", rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--task",
        choices=(
            "syn_nonorm_and_unified",
            "wsts_nat128_nonorm",
            "reachability",
            "hybrid_agnostic",
            "reburn_vs_nonorm",
            "all",
        ),
        required=True,
    )
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_existing = not args.no_skip_existing
    print(f"Running rebuttal_round4 --task {args.task} on {device}", flush=True)

    if args.task in ("syn_nonorm_and_unified", "all"):
        run_synthetic_nonorm_and_unified(device, skip_existing=skip_existing)
    if args.task in ("reburn_vs_nonorm", "all"):
        run_reburn_vs_nonorm(device)
    if args.task in ("reachability", "all"):
        run_reachability_mask_ablation(device)
    if args.task in ("hybrid_agnostic", "all"):
        run_hybrid_agnostic_misspec(device, skip_existing=skip_existing)
    if args.task in ("wsts_nat128_nonorm", "all"):
        run_wsts_native128_nonorm(device, skip_existing=skip_existing)


if __name__ == "__main__":
    main()
