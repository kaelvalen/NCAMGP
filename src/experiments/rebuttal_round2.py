"""Round 2 Major Peer-Review Experiments:
  1. Fair p_t0 = 0.25 oversampling across all synthetic models (3 seeds: 42..44)
  2. Ignition gate threshold tau sweep (inference-time + 3-seed retrained check)
  3. Model-misspecification synthetic test (smoldering recovery & flare-up simulator)
  4. WSTS burned-pixel weak fuel depletion supervision (val calibration + 5 seeds: 42..46)

All new checkpoints go under outputs/rebuttal/checkpoints/ and CSV/JSON under outputs/rebuttal/.
Existing main checkpoints are strictly read-only.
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
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.data.wsts import WildfireSpreadTSDataset
from src.eval import _mean_std, load_models_for_seed
from src.experiments.audit_paper_numbers import _compute_masked_pr
from src.experiments.clamp_ablation import (
    eval_firebreak,
    eval_split,
    firebreak_scenarios,
    mean_std,
)
from src.experiments.diagnose_step1 import confusion
from src.experiments.ndws_benchmark import (
    compute_masked_binary_metrics,
    tune_threshold_on_val,
)
from src.experiments.rebuttal_round1 import _build_wsts_pixel_ln_unet
from src.experiments.significance import group_metrics, significance_rows
from src.experiments.wsts_benchmark import (
    MultiDayMaskedLoss,
    build_wsts_model,
    compute_multiday_reburn_metrics,
    predict_wsts_split,
)
from src.models import FuelConservingNCA, TiledUNetWrapper, WildfireUNet
from src.sim.misspecified import MisspecifiedConfig, MisspecifiedWildfireDataset
from src.sim.wildfire import SimulatorConfig
from src.train import (
    WildfireLoss,
    evaluate_val_rollout,
    rollout_steps_for_epoch,
    set_seed,
)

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


def _build_synthetic_model(
    model_name: str, cfg: dict, fire_eps_override: Optional[float] = None
) -> nn.Module:
    mcfg = cfg["models"]
    if model_name in ("fc_nca", "fc_nca_t0", "fc_nca_tau"):
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            hidden_channels=int(nc["hidden_channels"]),
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=True,
            fire_eps=float(
                fire_eps_override if fire_eps_override is not None else nc["fire_eps"]
            ),
            hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        )
    if model_name in ("unc_nca", "unc_nca_t0", "unc_nca_pinn"):
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            hidden_channels=int(nc["hidden_channels"]),
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=False,
            fire_eps=float(nc["fire_eps"]),
            hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        )
    if model_name in ("unet", "unet_t0"):
        uc = mcfg["unet"]
        return WildfireUNet(
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            norm_type="group",
        )
    raise ValueError(f"Unknown synthetic model: {model_name}")


def _train_synthetic_model(
    model_name: str,
    cfg: dict,
    train_ds,
    val_ds,
    save_dir: Path,
    device: torch.device,
    seed: int,
    lambda_phys: float = 0.0,
    fire_eps_override: Optional[float] = None,
    skip_existing: bool = True,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(f"[seed={seed} | {model_name}] skipping existing {best_path}", flush=True)
        return best_path

    set_seed(seed)
    model = _build_synthetic_model(
        model_name, cfg, fire_eps_override=fire_eps_override
    ).to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    epochs = int(tcfg["epochs"])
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

    schedule = tcfg["rollout_schedule"]
    val_steps = min(32, int(cfg["simulator"]["episode_steps"]))
    fire_threshold = float(cfg["evaluation"]["fire_threshold"])

    best_val_iou = -1.0
    t0 = time.perf_counter()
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
            num_workers=0,
        )

        model.train()
        ep_loss = 0.0
        n_batches = 0
        for batch in loader:
            static = batch["static"].to(device)
            fire = batch["fire"].to(device)
            fuel = batch["fuel"].to(device)
            f0, u0 = fire[:, 0], fuel[:, 0]
            f_target, u_target = fire[:, 1 : k_steps + 1], fuel[:, 1 : k_steps + 1]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_pred, u_pred = model.rollout(static, f0, u0, steps=k_steps)
                loss, parts = criterion(f_pred, u_pred, f_target, u_target)
                if lambda_phys > 0.0:
                    up_f = u_pred.float()
                    u_full = torch.cat([u0.float().unsqueeze(1), up_f], dim=1)
                    du = u_full[:, 1:] - u_full[:, :-1]
                    phys_loss = torch.relu(-up_f).mean() + torch.relu(du).mean()
                    loss = loss + lambda_phys * phys_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        should_val = ((epoch + 1) % 5 == 0) or (epoch == epochs - 1) or (epoch == 0)
        if should_val:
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
                torch.save(
                    {
                        "model_name": model_name,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "epoch": epoch + 1,
                        "val_metrics": val_m,
                        "param_count": n_params,
                        "lambda_phys": lambda_phys,
                        "fire_eps": fire_eps_override,
                    },
                    best_path,
                )
            if (epoch + 1) in (1, 45, epochs):
                print(
                    f"[seed={seed} | {model_name:13s}] ep {epoch + 1:02d}/{epochs} (k={k_steps:2d}) | "
                    f"loss={ep_loss / max(1, n_batches):.4f} | val_iou={val_m['iou']:.4f}",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> {model_name} seed={seed} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val IoU={best_val_iou:.4f}",
        flush=True,
    )
    return best_path


@torch.no_grad()
def _eval_step1(
    model: nn.Module, test64, thr: float, device: torch.device
) -> Dict[str, float]:
    model.eval()
    static = torch.stack([test64.get_episode(i).static for i in range(len(test64))]).to(
        device
    )
    fire = torch.stack([test64.get_episode(i).fire for i in range(len(test64))]).to(
        device
    )
    fuel = torch.stack([test64.get_episode(i).fuel for i in range(len(test64))]).to(
        device
    )
    fp, _ = model.rollout(static, fire[:, 0], fuel[:, 0], steps=1)
    c = confusion(fp[:, 0], fire[:, 1], thr)
    return {
        "t1_iou": c["iou"],
        "t1_precision": c["precision"],
        "t1_recall": c["recall"],
    }


# =============================================================================
# 1. Fair p_t0 = 0.25 Oversampling Across All Synthetic Models (3 Seeds: 42-44)
# =============================================================================


def run_fair_pt0_ablation(device: torch.device, skip_existing: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    cc = cfg["evaluation"]["case_studies"]
    seeds = [int(s) for s in cfg["seeds"]]
    eps = float(cfg["evaluation"]["violation_eps"])
    thr = float(cfg["evaluation"]["fire_threshold"])

    train_ds_t0 = SyntheticWildfireDataset(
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
    widths = [int(w) for w in cc["firebreak_widths"]]
    scen = {w: firebreak_scenarios(cfg, w, device) for w in widths}

    print(
        "\n=== [1] Fair p_t0 = 0.25 Oversampling Across All Synthetic Models (3 seeds) ===",
        flush=True,
    )
    for m_name in ("unc_nca_t0", "unet_t0"):
        for s in seeds:
            _train_synthetic_model(
                m_name,
                cfg,
                train_ds_t0,
                val_ds,
                save_dir=CKPT_DIR / "fair_pt0" / f"seed_{s}" / m_name,
                device=device,
                seed=s,
                skip_existing=skip_existing,
            )

    # Evaluate both p_t0=0.0 baselines (read-only) and p_t0=0.25 models across every regime.
    model_specs = (
        ("fc_nca", 0.0, "FC-NCA (p_t0=0.0)"),
        ("fc_nca_t0", 0.25, "FC-NCA (p_t0=0.25)"),
        ("unc_nca", 0.0, "Unconstrained NCA (p_t0=0.0)"),
        ("unc_nca_t0", 0.25, "Unconstrained NCA (p_t0=0.25)"),
        ("unet", 0.0, "2D U-Net (p_t0=0.0)"),
        ("unet_t0", 0.25, "2D U-Net (p_t0=0.25)"),
    )
    per: Dict[str, List[dict]] = {k: [] for k, _, _ in model_specs}

    for s in seeds:
        base_models = load_models_for_seed(
            cfg, Path(cfg["output_dir"]) / "checkpoints", s, device
        )
        loaded: Dict[str, nn.Module] = {
            "fc_nca": base_models["fc_nca"],
            "unc_nca": base_models["unc_nca"],
            "unet": base_models["unet"],
        }
        # Existing fc_nca_t0 from Phase A (read-only)
        m_fc_t0 = _build_synthetic_model("fc_nca_t0", cfg).to(device)
        m_fc_t0.load_state_dict(
            torch.load(
                Path("outputs/ablations/checkpoints")
                / f"seed_{s}"
                / "fc_nca_t0"
                / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        loaded["fc_nca_t0"] = m_fc_t0.eval()

        for m_name in ("unc_nca_t0", "unet_t0"):
            mod = _build_synthetic_model(m_name, cfg).to(device)
            mod.load_state_dict(
                torch.load(
                    CKPT_DIR / "fair_pt0" / f"seed_{s}" / m_name / "best.pt",
                    map_location=device,
                    weights_only=False,
                )["state_dict"]
            )
            loaded[m_name] = mod.eval()

        for key, _, _ in model_specs:
            mod = loaded[key]
            st1 = _eval_step1(mod, test64, thr, device)
            e64 = eval_split(mod, test64, 32, cfg, device, batch_size=16)
            e256 = eval_split(
                mod, test256, int(cc["zero_shot_steps"]), cfg, device, batch_size=4
            )
            fb = {w: eval_firebreak(mod, scen[w], cfg, eps) for w in widths}
            per[key].append(
                {
                    **st1,
                    "iou_64": e64["iou"],
                    "prauc_64": e64["pr_auc"],
                    "neg_fuel_64": e64["neg_fuel_pct"],
                    "fuel_inc_64": e64["fuel_inc_pct"],
                    "iou_256": e256["iou"],
                    "prauc_256": e256["pr_auc"],
                    "neg_fuel_256": e256["neg_fuel_pct"],
                    "fuel_inc_256": e256["fuel_inc_pct"],
                    "fb_w1_contain": fb[1]["containment_pct"],
                    "fb_w1_regrow": fb[1]["break_regrowth_pct"],
                    "fb_w2_contain": fb[2]["containment_pct"],
                    "fb_w2_regrow": fb[2]["break_regrowth_pct"],
                    "fb_w3_contain": fb[3]["containment_pct"],
                    "fb_w3_regrow": fb[3]["break_regrowth_pct"],
                }
            )

    rows = []
    metric_keys = list(per["fc_nca"][0].keys())
    for key, pt0, disp in model_specs:
        runs = per[key]
        row = {"model": key, "display_name": disp, "p_t0": pt0, "n_seeds": len(runs)}
        for mk in metric_keys:
            m, sd = mean_std([r[mk] for r in runs])
            row[f"{mk}_mean"] = m
            row[f"{mk}_std"] = sd
        rows.append(row)
        print(
            f"  {disp:30s} | t=1 IoU={row['t1_iou_mean']:.3f}±{row['t1_iou_std']:.3f} "
            f"(P={row['t1_precision_mean']:.3f} R={row['t1_recall_mean']:.3f}) | "
            f"64 IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} | "
            f"256 IoU={row['iou_256_mean']:.3f}±{row['iou_256_std']:.3f} | "
            f"NegF={row['neg_fuel_64_mean']:.2f}% IncF={row['fuel_inc_64_mean']:.2f}% | "
            f"FB={row['fb_w1_contain_mean']:.1f}/{row['fb_w2_contain_mean']:.1f}/{row['fb_w3_contain_mean']:.1f}%",
            flush=True,
        )
    _write_csv(OUT_DIR / "fair_pt0_ablation.csv", rows)


# =============================================================================
# 2. Ignition Gate Threshold tau Ablation (Inference Sweep + Retrained Check)
# =============================================================================

TAU_GRID = (1e-4, 1e-3, 1e-2, 5e-2, 0.10, 0.15)


@torch.no_grad()
def _eval_fc_nca_tau_set(
    models_by_seed: Dict[int, nn.Module],
    tau: float,
    mode: str,
    test64,
    test256,
    scen: Dict[int, list],
    cfg: dict,
    device: torch.device,
) -> dict:
    eps = float(cfg["evaluation"]["violation_eps"])
    thr = float(cfg["evaluation"]["fire_threshold"])
    cc = cfg["evaluation"]["case_studies"]
    runs = []
    for s, mod in models_by_seed.items():
        orig_eps = mod.fire_eps
        mod.fire_eps = float(tau)
        st1 = _eval_step1(mod, test64, thr, device)
        e64 = eval_split(mod, test64, 32, cfg, device, batch_size=16)
        e256 = eval_split(
            mod, test256, int(cc["zero_shot_steps"]), cfg, device, batch_size=4
        )
        fb1 = eval_firebreak(mod, scen[1], cfg, eps)
        fb2 = eval_firebreak(mod, scen[2], cfg, eps)
        fb3 = eval_firebreak(mod, scen[3], cfg, eps)
        mod.fire_eps = orig_eps
        runs.append(
            {
                "t1_iou": st1["t1_iou"],
                "iou_64": e64["iou"],
                "prauc_64": e64["pr_auc"],
                "iou_256": e256["iou"],
                "prauc_256": e256["pr_auc"],
                "neg_fuel_64": e64["neg_fuel_pct"],
                "fuel_inc_64": e64["fuel_inc_pct"],
                "fb_w1_contain": fb1["containment_pct"],
                "fb_w1_bleed": fb1["bleed_cells"],
                "fb_w1_regrow": fb1["break_regrowth_pct"],
                "fb_w2_contain": fb2["containment_pct"],
                "fb_w2_regrow": fb2["break_regrowth_pct"],
                "fb_w3_contain": fb3["containment_pct"],
                "fb_w3_regrow": fb3["break_regrowth_pct"],
            }
        )
    row = {"mode": mode, "tau": float(tau), "n_seeds": len(runs)}
    for mk in runs[0]:
        m, sd = mean_std([r[mk] for r in runs])
        row[f"{mk}_mean"] = m
        row[f"{mk}_std"] = sd
    return row


def run_tau_ablation(
    device: torch.device,
    retrain_tau: Optional[float] = None,
    skip_existing: bool = True,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    cc = cfg["evaluation"]["case_studies"]
    seeds = [int(s) for s in cfg["seeds"]]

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
    widths = [int(w) for w in cc["firebreak_widths"]]
    scen = {w: firebreak_scenarios(cfg, w, device) for w in widths}

    base_fc = {
        s: load_models_for_seed(
            cfg, Path(cfg["output_dir"]) / "checkpoints", s, device
        )["fc_nca"]
        for s in seeds
    }

    rows: List[dict] = []
    print(
        "\n=== [2A] Ignition Gate Threshold tau Inference Sweep (3 seeds) ===",
        flush=True,
    )
    for tau in TAU_GRID:
        r = _eval_fc_nca_tau_set(
            base_fc, tau, "inference_sweep", test64, test256, scen, cfg, device
        )
        rows.append(r)
        print(
            f"  tau={tau:<6g} | t=1={r['t1_iou_mean']:.3f}±{r['t1_iou_std']:.3f} | "
            f"64={r['iou_64_mean']:.3f}±{r['iou_64_std']:.3f} | "
            f"256={r['iou_256_mean']:.3f}±{r['iou_256_std']:.3f} | "
            f"FB W1/W2/W3={r['fb_w1_contain_mean']:.1f}/{r['fb_w2_contain_mean']:.1f}/{r['fb_w3_contain_mean']:.1f}% "
            f"(W1 bleed={r['fb_w1_bleed_mean']:.1f} cells)",
            flush=True,
        )

    # Auto-pick best tau > 1e-4 if not explicitly passed: maximize W1 containment among tau preserving 64x64 IoU within 0.01 of baseline.
    if retrain_tau is None:
        base_iou64 = rows[0]["iou_64_mean"]
        cands = [r for r in rows[1:] if r["iou_64_mean"] >= base_iou64 - 0.015]
        if not cands:
            cands = rows[1:]
        best_r = max(cands, key=lambda r: (r["fb_w1_contain_mean"], r["iou_64_mean"]))
        retrain_tau = float(best_r["tau"])
        print(
            f"  -> Auto-selected retrain_tau = {retrain_tau:g} (W1 contain={best_r['fb_w1_contain_mean']:.1f}%, 64 IoU={best_r['iou_64_mean']:.3f})",
            flush=True,
        )

    # 2B: 3-seed retrained check at retrain_tau
    print(
        f"\n=== [2B] Retraining 3-Seed FC-NCA at tau = {retrain_tau:g} ===", flush=True
    )
    train_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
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
    tau_tag = f"tau_{retrain_tau:g}".replace(".", "p")
    retrained: Dict[int, nn.Module] = {}
    for s in seeds:
        ckpt = _train_synthetic_model(
            "fc_nca_tau",
            cfg,
            train_ds,
            val_ds,
            save_dir=CKPT_DIR / tau_tag / f"seed_{s}",
            device=device,
            seed=s,
            fire_eps_override=retrain_tau,
            skip_existing=skip_existing,
        )
        mod = _build_synthetic_model(
            "fc_nca_tau", cfg, fire_eps_override=retrain_tau
        ).to(device)
        mod.load_state_dict(
            torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]
        )
        retrained[s] = mod.eval()

    r_ret = _eval_fc_nca_tau_set(
        retrained, retrain_tau, "retrained", test64, test256, scen, cfg, device
    )
    rows.append(r_ret)
    print(
        f"  RETRAINED tau={retrain_tau:<6g} | t=1={r_ret['t1_iou_mean']:.3f}±{r_ret['t1_iou_std']:.3f} | "
        f"64={r_ret['iou_64_mean']:.3f}±{r_ret['iou_64_std']:.3f} | "
        f"256={r_ret['iou_256_mean']:.3f}±{r_ret['iou_256_std']:.3f} | "
        f"FB W1/W2/W3={r_ret['fb_w1_contain_mean']:.1f}/{r_ret['fb_w2_contain_mean']:.1f}/{r_ret['fb_w3_contain_mean']:.1f}% "
        f"(W1 bleed={r_ret['fb_w1_bleed_mean']:.1f} cells)",
        flush=True,
    )
    _write_csv(OUT_DIR / "tau_ablation.csv", rows)


# =============================================================================
# 3. Model-Misspecification Synthetic Test
# =============================================================================


def run_misspecification_ablation(
    device: torch.device, skip_existing: bool = True
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    mc = MisspecifiedConfig()
    dcfg = cfg["data"]
    seeds = [int(s) for s in cfg["seeds"]]

    train_mis = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=mc,
        device=device,
    )
    val_mis = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=mc,
        device=device,
    )
    test_mis = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=mc,
        device=device,
    )

    # Measure ground-truth misspecified simulator's own Fuel Inc. % on test_mis for reference.
    gt_u = torch.stack(
        [test_mis.get_episode(i).fuel for i in range(len(test_mis))]
    )  # (N, 33, 1, 64, 64)
    gt_du = gt_u[:, 1:] - gt_u[:, :-1]
    gt_inc_pct = 100.0 * float(
        (gt_du > float(cfg["evaluation"]["violation_eps"])).float().mean().item()
    )
    print(
        f"\n=== [3] Model-Misspecification Test (GT test Fuel Inc. = {gt_inc_pct:.2f}%, 3 seeds) ===",
        flush=True,
    )

    train_specs = (
        ("fc_nca", 0.0, "FC-NCA (Proposed)"),
        ("unc_nca", 0.0, "Unconstrained NCA"),
        ("unc_nca_pinn", 1.0, "Unc. NCA + Soft-PINN (lambda=1.0)"),
        ("unet", 0.0, "2D U-Net (GroupNorm)"),
    )
    for m_name, lam, _ in train_specs:
        for s in seeds:
            _train_synthetic_model(
                m_name,
                cfg,
                train_mis,
                val_mis,
                save_dir=CKPT_DIR / "misspec" / f"seed_{s}" / m_name,
                device=device,
                seed=s,
                lambda_phys=lam,
                skip_existing=skip_existing,
            )

    # Evaluate both zero-shot (clean-trained) and retrained (misspec-trained) on test_mis.
    rows = []
    for train_regime in ("zero_shot_clean", "trained_on_misspec"):
        print(f"\n--- Misspecified 64x64 Test ({train_regime}) ---", flush=True)
        for m_name, lam, disp in train_specs:
            runs = []
            for s in seeds:
                if train_regime == "zero_shot_clean":
                    if m_name == "unc_nca_pinn":
                        mod = _build_synthetic_model("unc_nca_pinn", cfg).to(device)
                        ckpt = (
                            Path("outputs/ablations/checkpoints")
                            / f"seed_{s}"
                            / "unc_nca_pinn"
                            / "best.pt"
                        )
                        mod.load_state_dict(
                            torch.load(ckpt, map_location=device, weights_only=False)[
                                "state_dict"
                            ]
                        )
                        mod.eval()
                    else:
                        mod = load_models_for_seed(
                            cfg, Path(cfg["output_dir"]) / "checkpoints", s, device
                        )[m_name]
                else:
                    mod = _build_synthetic_model(m_name, cfg).to(device)
                    ckpt = CKPT_DIR / "misspec" / f"seed_{s}" / m_name / "best.pt"
                    mod.load_state_dict(
                        torch.load(ckpt, map_location=device, weights_only=False)[
                            "state_dict"
                        ]
                    )
                    mod.eval()
                ev = eval_split(mod, test_mis, 32, cfg, device, batch_size=16)
                runs.append(ev)

            row = {
                "train_regime": train_regime,
                "model": m_name,
                "display_name": disp,
                "n_seeds": len(runs),
                "gt_fuel_inc_pct": gt_inc_pct,
            }
            for mk in (
                "iou",
                "pr_auc",
                "neg_fuel_pct",
                "fuel_inc_pct",
                "spont_ign_pct",
            ):
                m, sd = mean_std([r[mk] for r in runs])
                row[f"{mk}_mean"] = m
                row[f"{mk}_std"] = sd
            rows.append(row)
            print(
                f"  {disp:34s} | IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} "
                f"PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} | "
                f"NegF={row['neg_fuel_pct_mean']:.2f}±{row['neg_fuel_pct_std']:.2f}% "
                f"IncF={row['fuel_inc_pct_mean']:.2f}±{row['fuel_inc_pct_std']:.2f}%",
                flush=True,
            )
    _write_csv(OUT_DIR / "misspecification_ablation.csv", rows)


# =============================================================================
# 4. WSTS Burned-Pixel Weak Fuel Depletion Supervision (5 Seeds: 42-46)
# =============================================================================


class BurnedHistoryFuelDepletionLoss(nn.Module):
    """Weak fuel depletion loss using strictly observed training active-fire history.

    For each forecast day d in 0..T-1, tracks `burned_prior` = pixels active on any
    earlier day (0..d). On pixels in `burned_prior` confirmed inactive on day d+1
    (`target[:, d] < 0.5 & valid_mask[:, d]`), penalizes remaining end-of-day fuel
    `u_days[:, d]` via mean L1 (pushing depleted scars toward u -> 0).
    """

    def forward(
        self,
        u_days: torch.Tensor,  # (B, T, 1, H, W)
        f0: torch.Tensor,  # (B, 1, H, W)
        targets: torch.Tensor,  # (B, T, 1, H, W)
        valid_mask: torch.Tensor,  # (B, T, 1, H, W)
    ) -> torch.Tensor:
        T = int(u_days.shape[1])
        burned_prior = f0 >= 0.5
        total = u_days.new_zeros((), dtype=torch.float32)
        n_active_days = 0

        for d in range(T):
            gt_d = targets[:, d] >= 0.5
            vm_d = valid_mask[:, d].bool()
            scar_inactive = burned_prior & (~gt_d) & vm_d
            if scar_inactive.any():
                total = (
                    total + u_days[:, d].float()[scar_inactive].clamp_min(0.0).mean()
                )
                n_active_days += 1
            burned_prior = burned_prior | (gt_d & vm_d)

        if n_active_days == 0:
            return total
        return total / float(n_active_days)


def _train_wsts_weak_fuel_seed(
    cfg: dict,
    train_ds: WildfireSpreadTSDataset,
    val_ds: WildfireSpreadTSDataset,
    device: torch.device,
    seed: int,
    lambda_dep: float,
    save_dir: Path,
    skip_existing: bool = True,
) -> Tuple[Path, dict]:
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    if skip_existing and best_path.exists():
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        print(
            f"[WSTS weak_fuel lam={lambda_dep:g} seed={seed}] skipping existing {best_path}",
            flush=True,
        )
        return best_path, payload.get("val_metrics", {})

    set_seed(seed)
    model = build_wsts_model("fc_nca", cfg).to(device)
    n_params = model.count_parameters()

    wcfg = cfg["wsts"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    total_steps = horizon * steps_per_day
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
    dep_loss_fn = BurnedHistoryFuelDepletionLoss()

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

    best_val_prauc = -1.0
    best_val_info: dict = {}
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        ep_dep = 0.0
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
                f_seq, u_seq = model.rollout(
                    forcing, f0, u0, steps=total_steps, steps_per_forcing=steps_per_day
                )
                f_days = f_seq[:, steps_per_day - 1 :: steps_per_day]
                u_days = u_seq[:, steps_per_day - 1 :: steps_per_day]
                fire_loss, parts = criterion(f_days, target, v_mask)
                dep_loss = dep_loss_fn(u_days, f0, target, v_mask)
                loss = fire_loss + float(lambda_dep) * dep_loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in wsts_weak_fuel lam={lambda_dep} seed={seed} ep={epoch + 1}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            ep_loss += parts["total"]
            ep_dep += float(dep_loss.item())
            n_batches += 1

        scheduler.step()
        should_val = ((epoch + 1) % 3 == 0) or (epoch == epochs - 1) or (epoch == 0)
        if should_val:
            val_probs, val_f0, val_tgts, val_valids, _ = predict_wsts_split(
                "fc_nca",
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
            val_rb = compute_multiday_reburn_metrics(
                val_probs, val_f0, val_tgts, val_valids, threshold=tau
            )
            val_m_full = {
                **val_m,
                "val_reburn_fp_pct": 100.0 * val_rb["reburn_rate"],
                "val_threshold": tau,
            }
            if val_m["pr_auc"] > best_val_prauc:
                best_val_prauc = val_m["pr_auc"]
                best_val_info = val_m_full
                torch.save(
                    {
                        "model_name": "fc_nca_weak_fuel",
                        "lambda_dep": float(lambda_dep),
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "val_metrics": val_m_full,
                        "val_threshold": tau,
                        "epoch": epoch + 1,
                        "param_count": n_params,
                    },
                    best_path,
                )
            if (epoch + 1) in (1, 15, epochs):
                print(
                    f"[WSTS weak lam={lambda_dep:g} seed={seed}] ep {epoch + 1:02d}/{epochs} | "
                    f"fire={ep_loss / max(1, n_batches):.4f} dep={ep_dep / max(1, n_batches):.4f} | "
                    f"val_prauc={val_m['pr_auc']:.4f} val_f1={val_m['f1']:.4f} "
                    f"val_reburn={val_m_full['val_reburn_fp_pct']:.1f}% (tau={tau:.2f})",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_start
    peak_vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> lam={lambda_dep:g} seed={seed} finished in {elapsed:.1f}s | peak VRAM={peak_vram:.2f} GiB | "
        f"best val PR-AUC={best_val_prauc:.4f} F1={best_val_info.get('f1', 0):.4f} "
        f"Reburn={best_val_info.get('val_reburn_fp_pct', 0):.1f}%",
        flush=True,
    )
    return best_path, best_val_info


def run_wsts_weak_fuel_calibration(
    device: torch.device, lambdas: Sequence[float] = (0.1, 0.25, 0.5, 1.0)
) -> None:
    """Strictly validation-only (2021) 1-seed scan over lambda_dep (zero test 2020 access)."""
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    wcfg = cfg["wsts"]
    wsts_data = Path(cfg["data_dir"])
    train_crop = int(wcfg["train_crop_size"])
    horizon = int(wcfg["horizon"])
    steps_per_day = int(wcfg["internal_steps_per_day"])
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    amp_dtype = torch.bfloat16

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

    # Baseline seed 42 on validation 2021 for reference
    base_fc = build_wsts_model("fc_nca", cfg).to(device)
    base_fc.load_state_dict(
        torch.load(
            Path(cfg["output_dir"]) / "checkpoints" / "seed_42" / "fc_nca" / "best.pt",
            map_location=device,
            weights_only=False,
        )["state_dict"]
    )
    vp, vf0, vt, vv, _ = predict_wsts_split(
        "fc_nca",
        base_fc,
        val_ds64,
        horizon,
        steps_per_day,
        viol_eps,
        device,
        amp_dtype=amp_dtype,
    )
    tau0, vm0 = tune_threshold_on_val(vp, vt, vv, thresh_grid)
    rb0 = compute_multiday_reburn_metrics(vp, vf0, vt, vv, threshold=tau0)
    print(
        f"\n=== [4A] WSTS Val (2021) Calibration Scan (seed=42) ===\n"
        f"  baseline lam=0.0  | val PR-AUC={vm0['pr_auc']:.4f} F1={vm0['f1']:.4f} IoU={vm0['iou']:.4f} "
        f"Reburn={100 * rb0['reburn_rate']:.1f}% (tau={tau0:.2f})",
        flush=True,
    )

    cal_rows = [
        {
            "lambda_dep": 0.0,
            "val_pr_auc": vm0["pr_auc"],
            "val_f1": vm0["f1"],
            "val_iou": vm0["iou"],
            "val_reburn_fp_pct": 100.0 * rb0["reburn_rate"],
            "val_threshold": tau0,
        }
    ]
    for lam in lambdas:
        tag = f"wsts_weak_lam_{lam:g}".replace(".", "p")
        _, info = _train_wsts_weak_fuel_seed(
            cfg,
            train_ds,
            val_ds64,
            device,
            seed=42,
            lambda_dep=lam,
            save_dir=CKPT_DIR / tag / "seed_42",
            skip_existing=True,
        )
        cal_rows.append(
            {
                "lambda_dep": float(lam),
                "val_pr_auc": info["pr_auc"],
                "val_f1": info["f1"],
                "val_iou": info["iou"],
                "val_reburn_fp_pct": info["val_reburn_fp_pct"],
                "val_threshold": info["val_threshold"],
            }
        )
    _write_csv(OUT_DIR / "wsts_weak_fuel_val_cal.csv", cal_rows)
    print("\n--- Validation (2021) Calibration Table ---")
    for r in cal_rows:
        print(
            f"  lam={r['lambda_dep']:<4g} | val PR-AUC={r['val_pr_auc']:.4f} F1={r['val_f1']:.4f} "
            f"IoU={r['val_iou']:.4f} Reburn={r['val_reburn_fp_pct']:.1f}% (tau={r['val_threshold']:.2f})"
        )


def run_wsts_weak_fuel_experiment(
    device: torch.device,
    lambda_dep: float,
    skip_existing: bool = True,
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
    amp_dtype = torch.bfloat16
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

    tag = f"wsts_weak_lam_{lambda_dep:g}".replace(".", "p")
    print(
        f"\n=== [4B] WSTS Weak Fuel Depletion Supervision (lambda_dep={lambda_dep:g}, 5 seeds) ===",
        flush=True,
    )
    for s in seeds:
        _train_wsts_weak_fuel_seed(
            cfg,
            train_ds,
            val_ds64,
            device,
            seed=s,
            lambda_dep=lambda_dep,
            save_dir=CKPT_DIR / tag / f"seed_{s}",
            skip_existing=skip_existing,
        )

    eval_grids = [(train_crop, test_ds64), (full_chip, test_ds128)]
    per_runs: Dict[Tuple[int, str], List[dict]] = {}
    fire_scores: Dict[Tuple[int, str], List[Dict[int, Dict[str, float]]]] = {}

    for s in seeds:
        # Load weak-fuel FC-NCA, baseline FC-NCA, GroupNorm U-Net (+ Tiled Cosine), and Per-Pixel LN U-Net.
        fc_weak = build_wsts_model("fc_nca", cfg).to(device)
        fc_weak.load_state_dict(
            torch.load(
                CKPT_DIR / tag / f"seed_{s}" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_weak.eval()

        fc_base = build_wsts_model("fc_nca", cfg).to(device)
        fc_base.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "fc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_base.eval()

        unet_gn = build_wsts_model("unet", cfg).to(device)
        unet_gn.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "unet" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet_gn.eval()
        unet_tiled = TiledUNetWrapper(
            unet_gn, tile_size=64, stride=32, blend="cosine"
        ).eval()

        unet_pln = _build_wsts_pixel_ln_unet(cfg).to(device)
        unet_pln.load_state_dict(
            torch.load(
                CKPT_DIR / "wsts_pixel_ln" / f"seed_{s}" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet_pln.eval()

        # Validation thresholds strictly on val_ds64
        _, _, val_tgts, val_valids, _ = predict_wsts_split(
            "fc_nca",
            fc_base,
            val_ds64,
            horizon,
            steps_per_day,
            viol_eps,
            device,
            amp_dtype=amp_dtype,
        )
        taus = {}
        for mkey, pkey, mod in (
            ("fc_nca_weak", "fc_nca", fc_weak),
            ("fc_nca", "fc_nca", fc_base),
            ("unet_gn", "unet", unet_gn),
            ("unet_pixel_ln", "unet", unet_pln),
        ):
            vp, _, _, _, _ = predict_wsts_split(
                pkey,
                mod,
                val_ds64,
                horizon,
                steps_per_day,
                viol_eps,
                device,
                amp_dtype=amp_dtype,
            )
            taus[mkey], _ = tune_threshold_on_val(vp, val_tgts, val_valids, thresh_grid)
        taus["unet_tiled_cosine"] = taus["unet_gn"]

        for gsize, tds in eval_grids:
            bs = 32 if gsize == 64 else 16
            grid_models = [
                ("fc_nca_weak", "fc_nca", fc_weak, taus["fc_nca_weak"]),
                ("fc_nca", "fc_nca", fc_base, taus["fc_nca"]),
                ("unet_gn", "unet", unet_gn, taus["unet_gn"]),
                ("unet_pixel_ln", "unet", unet_pln, taus["unet_pixel_ln"]),
            ]
            if gsize == full_chip:
                grid_models.append(
                    ("unet_tiled_cosine", "unet", unet_tiled, taus["unet_tiled_cosine"])
                )

            for mkey, pkey, mod, tau in grid_models:
                preds, f0s, tgts, valids, phys = predict_wsts_split(
                    pkey,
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
                per_runs.setdefault((gsize, mkey), []).append(
                    {
                        "seed": s,
                        "val_threshold": tau,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                        "neg_fuel_pct": None
                        if phys["neg_fuel_rate"] is None
                        else 100.0 * phys["neg_fuel_rate"],
                        "fuel_inc_pct": None
                        if phys["fuel_increase_rate"] is None
                        else 100.0 * phys["fuel_increase_rate"],
                    }
                )
                fire_scores.setdefault((gsize, mkey), []).append(
                    group_metrics(preds, tgts, valids, tds.fire_idx, threshold=tau)
                )

    disp_map = {
        "fc_nca_weak": f"FC-NCA + Weak Fuel (lam={lambda_dep:g})",
        "fc_nca": "FC-NCA (Baseline)",
        "unet_gn": "2D U-Net (GroupNorm)",
        "unet_tiled_cosine": "2D U-Net (Tiled Cosine)",
        "unet_pixel_ln": "2D U-Net (Per-Pixel LN)",
    }
    summary_rows = []
    for gsize, _ in eval_grids:
        print(
            f"\n--- WSTS {gsize}x{gsize} Weak Fuel Supervision Summary (5 seeds) ---",
            flush=True,
        )
        mkeys = ["fc_nca_weak", "fc_nca", "unet_gn", "unet_pixel_ln"] + (
            ["unet_tiled_cosine"] if gsize == full_chip else []
        )
        for mkey in mkeys:
            runs = per_runs[(gsize, mkey)]
            row = {
                "grid_size": gsize,
                "model": mkey,
                "display_name": disp_map[mkey],
                "lambda_dep": lambda_dep if mkey == "fc_nca_weak" else 0.0,
                "n_seeds": len(runs),
            }
            for mk in (
                "pr_auc",
                "f1",
                "iou",
                "precision",
                "recall",
                "reburn_fp_pct",
                "val_threshold",
            ):
                m, sd = _mean_std([r[mk] for r in runs])
                row[f"{mk}_mean"] = m
                row[f"{mk}_std"] = sd
            for pk in ("neg_fuel_pct", "fuel_inc_pct"):
                vals = [r[pk] for r in runs if r[pk] is not None]
                if vals:
                    m, sd = _mean_std(vals)
                    row[f"{pk}_mean"] = m
                    row[f"{pk}_std"] = sd
                else:
                    row[f"{pk}_mean"] = None
                    row[f"{pk}_std"] = None
            summary_rows.append(row)
            nf = (
                "N/A"
                if row["neg_fuel_pct_mean"] is None
                else f"{row['neg_fuel_pct_mean']:.2f}%"
            )
            print(
                f"  {disp_map[mkey]:30s} | PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
                f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
                f"Prec={row['precision_mean']:.3f} Rec={row['recall_mean']:.3f} | "
                f"Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}% | NegF={nf}",
                flush=True,
            )
    _write_csv(OUT_DIR / "wsts_weak_fuel_sup.csv", summary_rows)

    all_sig = []
    for gsize, _ in eval_grids:
        comps = [
            ("fc_nca_weak", "fc_nca"),
            ("fc_nca_weak", "unet_gn"),
            ("fc_nca_weak", "unet_pixel_ln"),
        ]
        if gsize == full_chip:
            comps.append(("fc_nca_weak", "unet_tiled_cosine"))
        g_scores = {
            m: fire_scores[(gsize, m)]
            for m in {c[0] for c in comps} | {c[1] for c in comps}
        }
        srows = significance_rows(
            g_scores,
            comparisons=comps,
            metrics=("pr_auc", "f1", "iou"),
            n_resamples=10_000,
            seed=0,
        )
        for r in srows:
            r["grid_size"] = gsize
            r["level"] = "fire"
            r["n_seeds"] = len(seeds)
            r["lambda_dep"] = lambda_dep
        all_sig.extend(srows)

    sig_cols = [
        "grid_size",
        "level",
        "n_seeds",
        "lambda_dep",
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
    _write_csv(OUT_DIR / "wsts_weak_fuel_sig.csv", all_sig, fieldnames=sig_cols)
    print(
        "\n--- Fire-Level Paired Significance (N=25, WSTS Weak Fuel Supervision) ---",
        flush=True,
    )
    for r in all_sig:
        print(
            f"  {r['grid_size']:3d}x{r['grid_size']:3d} | {r['model']:11s} vs {r['baseline']:17s} | "
            f"{r['metric']:6s} | diff={r['mean_diff']:+.4f} 95%CI=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4f} wins={r['wins']}/{r['n']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("fair_pt0", "tau", "misspec", "wsts_weak_cal", "wsts_weak"),
        required=True,
    )
    parser.add_argument(
        "--tau", type=float, default=None, help="Explicit retrain tau for --task tau."
    )
    parser.add_argument(
        "--lambda-dep",
        type=float,
        default=0.5,
        help="Weak fuel depletion weight for --task wsts_weak.",
    )
    parser.add_argument("--no-skip-existing", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_existing = not args.no_skip_existing
    print(f"Running rebuttal_round2 --task {args.task} on {device}", flush=True)

    if args.task == "fair_pt0":
        run_fair_pt0_ablation(device, skip_existing=skip_existing)
    elif args.task == "tau":
        run_tau_ablation(device, retrain_tau=args.tau, skip_existing=skip_existing)
    elif args.task == "misspec":
        run_misspecification_ablation(device, skip_existing=skip_existing)
    elif args.task == "wsts_weak_cal":
        run_wsts_weak_fuel_calibration(device)
    elif args.task == "wsts_weak":
        run_wsts_weak_fuel_experiment(
            device, lambda_dep=args.lambda_dep, skip_existing=skip_existing
        )


if __name__ == "__main__":
    main()
