"""Phase A synthetic technical ablations (all checkpoints under outputs/ablations/checkpoints/):

1. unc_nca_pinn   : Unconstrained NCA + soft physics penalty lambda_phys * (relu(-u) + relu(u_{t+1} - u_t))
2. unet_pixel_ln  : 2D U-Net with channel-only per-pixel LayerNorm (100% H,W-invariant)
3. unet_bn        : 2D U-Net with BatchNorm2d (eval() frozen running stats)
4. fc_nca_t0      : FC-NCA trained with p_t0=0.25 oversampling of t_0=0 windows

Evaluates every trained model on 64x64 test, 256x256 zero-shot, Firebreak Width 1/2/3,
and (for fc_nca_t0) full step-1 diagnosis curves matching diagnose_step1.py.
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
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import SyntheticWildfireDataset
from src.experiments.clamp_ablation import (
    eval_firebreak,
    eval_split,
    firebreak_scenarios,
    mean_std,
)
from src.experiments.diagnose_step1 import START_TIMES, STEPS_REPORTED, confusion
from src.models import FuelConservingNCA, WildfireUNet
from src.sim.wildfire import SimulatorConfig
from src.train import (
    WildfireLoss,
    evaluate_val_rollout,
    rollout_steps_for_epoch,
    set_seed,
)


def build_ablation_model(name: str, cfg: dict) -> nn.Module:
    mcfg = cfg["models"]
    if name == "unc_nca_pinn":
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            hidden_channels=nc["hidden_channels"],
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=False,
            fire_eps=nc["fire_eps"],
            hidden_alpha=nc.get("hidden_alpha", 0.30),
        )
    if name == "fc_nca_t0":
        nc = mcfg["fc_nca"]
        return FuelConservingNCA(
            hidden_channels=nc["hidden_channels"],
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=True,
            fire_eps=nc["fire_eps"],
            hidden_alpha=nc.get("hidden_alpha", 0.30),
        )
    if name == "unet_pixel_ln":
        uc = mcfg["unet"]
        return WildfireUNet(
            base_channels=uc["base_channels"],
            num_groups=uc["num_groups"],
            norm_type="pixel_layernorm",
        )
    if name == "unet_bn":
        uc = mcfg["unet"]
        return WildfireUNet(
            base_channels=uc["base_channels"],
            num_groups=uc["num_groups"],
            norm_type="batch",
        )
    raise ValueError(f"Unknown ablation model: {name}")


def _rollout_with_optional_checkpoint(
    model: nn.Module,
    static: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    steps: int,
    use_checkpoint: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not use_checkpoint:
        return model.rollout(static, f0, u0, steps=steps)
    f, u = f0, u0
    fires, fuels = [], []
    if hasattr(model, "init_hidden"):
        c = model.init_hidden(f0)
        for _ in range(steps):
            f, u, c = grad_checkpoint(model.step, static, f, u, c, use_reentrant=False)
            fires.append(f)
            fuels.append(u)
    else:
        for _ in range(steps):
            f, u = grad_checkpoint(model.step, static, f, u, use_reentrant=False)
            fires.append(f)
            fuels.append(u)
    return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)


def train_ablation_model(
    model_name: str,
    cfg: dict,
    train_ds: SyntheticWildfireDataset,
    val_ds: SyntheticWildfireDataset,
    ckpt_root: Path,
    device: torch.device,
    seed: int,
    lambda_phys: float = 0.0,
    epochs_override: Optional[int] = None,
    micro_batch_size: Optional[int] = None,
    use_grad_checkpoint: bool = False,
) -> Dict[str, object]:
    set_seed(seed)
    model = build_ablation_model(model_name, cfg).to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    target_batch_size = int(tcfg["batch_size"])
    mb_size = (
        int(micro_batch_size) if micro_batch_size is not None else target_batch_size
    )
    accum_steps = max(1, target_batch_size // mb_size)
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

    ckpt_dir = ckpt_root / f"seed_{seed}" / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    schedule = tcfg["rollout_schedule"]
    val_steps = min(32, int(cfg["simulator"]["episode_steps"]))
    fire_threshold = float(cfg["evaluation"]["fire_threshold"])

    best_val_iou = -1.0
    t_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        k_steps = rollout_steps_for_epoch(epoch, schedule)
        train_ds.set_window_steps(k_steps)
        loader = DataLoader(
            train_ds,
            batch_size=mb_size,
            shuffle=True,
            drop_last=False,
            num_workers=int(tcfg.get("num_workers", 0)),
        )

        model.train()
        ep_loss = 0.0
        ep_phys = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(loader):
            static = batch["static"].to(device)
            fire = batch["fire"].to(device)
            fuel = batch["fuel"].to(device)

            f0 = fire[:, 0]
            u0 = fuel[:, 0]
            f_target = fire[:, 1 : k_steps + 1]
            u_target = fuel[:, 1 : k_steps + 1]

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_pred, u_pred = _rollout_with_optional_checkpoint(
                    model,
                    static,
                    f0,
                    u0,
                    steps=k_steps,
                    use_checkpoint=use_grad_checkpoint,
                )
                loss, parts = criterion(f_pred, u_pred, f_target, u_target)
                phys_val = 0.0
                if lambda_phys > 0.0:
                    up_f = u_pred.float()
                    u_full = torch.cat([u0.float().unsqueeze(1), up_f], dim=1)
                    du = u_full[:, 1:] - u_full[:, :-1]
                    phys_loss = torch.relu(-up_f).mean() + torch.relu(du).mean()
                    loss = loss + lambda_phys * phys_loss
                    phys_val = float(phys_loss.item())

            (loss / float(accum_steps)).backward()
            if (b_idx + 1) % accum_steps == 0 or (b_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            ep_loss += parts["total"] + lambda_phys * phys_val
            ep_phys += phys_val
            n_batches += 1

        scheduler.step()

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
                        "lambda_phys": lambda_phys,
                        "p_t0": train_ds.p_t0,
                    },
                    ckpt_dir / "best.pt",
                )
            if (epoch + 1) in (1, 30, 60, epochs):
                extra = (
                    f" phys={ep_phys / max(1, n_batches):.5f}"
                    if lambda_phys > 0
                    else ""
                )
                print(
                    f"[seed={seed} | {model_name:13s}] ep {epoch + 1:02d}/{epochs} (k={k_steps:2d}) | "
                    f"loss={ep_loss / max(1, n_batches):.4f}{extra} | val_iou={val_metrics['iou']:.4f}",
                    flush=True,
                )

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
            "lambda_phys": lambda_phys,
            "p_t0": train_ds.p_t0,
        },
        ckpt_dir / "last.pt",
    )
    return {
        "model_name": model_name,
        "seed": seed,
        "param_count": n_params,
        "best_val_iou": best_val_iou,
        "train_time_sec": round(elapsed_s, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "lambda_phys": lambda_phys,
        "p_t0": train_ds.p_t0,
    }


@torch.no_grad()
def evaluate_t0_step1_curves(
    models_by_seed: Dict[int, nn.Module],
    test64: SyntheticWildfireDataset,
    cfg: dict,
    device: torch.device,
) -> Tuple[List[dict], List[dict]]:
    thr = float(cfg["evaluation"]["fire_threshold"])
    steps = max(STEPS_REPORTED)
    static = torch.stack([test64.get_episode(i).static for i in range(len(test64))]).to(
        device
    )
    fire = torch.stack([test64.get_episode(i).fire for i in range(len(test64))]).to(
        device
    )
    fuel = torch.stack([test64.get_episode(i).fuel for i in range(len(test64))]).to(
        device
    )

    per_step: Dict[int, List[dict]] = {t: [] for t in STEPS_REPORTED}
    first_step: Dict[int, List[float]] = {t0: [] for t0 in START_TIMES}

    for seed, model in models_by_seed.items():
        model.eval()
        fp, _ = model.rollout(static, fire[:, 0], fuel[:, 0], steps=steps)
        for t in STEPS_REPORTED:
            row = confusion(fp[:, t - 1], fire[:, t], thr)
            p_lo, t_hi = fp[:, t - 1] >= 0.10, fire[:, t] >= thr
            row["iou_pred_thr_0.10"] = int((p_lo & t_hi).sum()) / max(
                1, int((p_lo | t_hi).sum())
            )
            per_step[t].append(row)
        for t0 in START_TIMES:
            f1, _ = model.rollout(static, fire[:, t0], fuel[:, t0], steps=1)
            first_step[t0].append(confusion(f1[:, 0], fire[:, t0 + 1], thr)["iou"])

    step_rows = []
    for t in STEPS_REPORTED:
        rec: dict = {
            "model": "fc_nca_t0",
            "display_name": "FC-NCA (p_t0=0.25)",
            "step": t,
            "n_seeds": len(models_by_seed),
        }
        for k in per_step[t][0]:
            m, sd = mean_std([r[k] for r in per_step[t]])
            rec[f"{k}_mean"], rec[f"{k}_std"] = m, sd
        step_rows.append(rec)

    fs_rows = []
    for t0 in START_TIMES:
        m, sd = mean_std(first_step[t0])
        fs_rows.append(
            {
                "model": "fc_nca_t0",
                "start_t0": t0,
                "one_step_iou_mean": m,
                "one_step_iou_std": sd,
            }
        )

    return step_rows, fs_rows


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys = sorted(
        {k for r in rows for k in r},
        key=lambda k: (k not in ("regime", "model", "n_seeds", "param_count"), k),
    )
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["unc_nca_pinn", "fc_nca_t0", "unet_pixel_ln", "unet_bn"],
        choices=["unc_nca_pinn", "fc_nca_t0", "unet_pixel_ln", "unet_bn"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--lambda-phys", type=float, default=1.0)
    ap.add_argument("--p-t0", type=float, default=0.25)
    ap.add_argument("--out", default="outputs/ablations")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument(
        "--low-vram",
        action="store_true",
        help="Keep peak VRAM < 0.6 GiB on shared GPUs.",
    )
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out = Path(args.out)
    ckpt_root = out / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    seeds = args.seeds or [int(s) for s in cfg["seeds"]]
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    cc = cfg["evaluation"]["case_studies"]
    eps = float(cfg["evaluation"].get("violation_eps", 1.0e-3))

    train_ds_std = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
        p_t0=0.0,
    )
    train_ds_t0 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
        p_t0=float(args.p_t0),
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
    big = max(int(s) for s in cc["zero_shot_sizes"])
    test256 = SyntheticWildfireDataset(
        num_episodes=int(cc["zero_shot_episodes"]),
        grid_size=big,
        episode_steps=int(cc["zero_shot_steps"]),
        seed_offset=20000 + big * 10,
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    widths = [int(w) for w in cc["firebreak_widths"]]
    scen = {w: firebreak_scenarios(cfg, w, device) for w in widths}

    train_meta: Dict[str, List[dict]] = {}
    all_eval_rows: List[dict] = []

    for m_name in args.models:
        ds_use = train_ds_t0 if m_name == "fc_nca_t0" else train_ds_std
        lam = float(args.lambda_phys) if m_name == "unc_nca_pinn" else 0.0
        train_meta[m_name] = []
        loaded_models: Dict[int, nn.Module] = {}

        for s in seeds:
            best_path = ckpt_root / f"seed_{s}" / m_name / "best.pt"
            if args.skip_existing and best_path.exists():
                print(f"[seed={s} | {m_name}] using existing {best_path}", flush=True)
            else:
                use_gc = bool(args.low_vram and m_name == "unet_pixel_ln")
                mb = 4 if (args.low_vram and m_name == "unet_bn") else None
                meta = train_ablation_model(
                    model_name=m_name,
                    cfg=cfg,
                    train_ds=ds_use,
                    val_ds=val_ds,
                    ckpt_root=ckpt_root,
                    device=device,
                    seed=s,
                    lambda_phys=lam,
                    epochs_override=args.epochs,
                    micro_batch_size=mb,
                    use_grad_checkpoint=use_gc,
                )
                train_meta[m_name].append(meta)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            model = build_ablation_model(m_name, cfg).to(device)
            payload = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            loaded_models[s] = model

        # Evaluate across all regimes
        n_params = loaded_models[seeds[0]].count_parameters()
        per_reg: Dict[str, List[Dict[str, float]]] = {}
        eval_bs64 = 8 if args.low_vram else 16
        eval_bs256 = 1 if args.low_vram else 4
        for s in seeds:
            m = loaded_models[s]
            per_reg.setdefault("test64", []).append(
                eval_split(m, test64, 32, cfg, device, eval_bs64)
            )
            per_reg.setdefault(f"zeroshot{big}", []).append(
                eval_split(
                    m, test256, int(cc["zero_shot_steps"]), cfg, device, eval_bs256
                )
            )
            for w in widths:
                per_reg.setdefault(f"firebreak_w{w}", []).append(
                    eval_firebreak(m, scen[w], cfg, eps)
                )

        model_rows = []
        for reg, runs in per_reg.items():
            row: dict = {
                "regime": reg,
                "model": m_name,
                "n_seeds": len(runs),
                "param_count": n_params,
            }
            for k in runs[0]:
                row[f"{k}_mean"], row[f"{k}_std"] = mean_std([r[k] for r in runs])
            model_rows.append(row)
            all_eval_rows.append(row)

        print(
            f"\n=== Evaluation Summary: {m_name} (params={n_params}, seeds={seeds}) ===",
            flush=True,
        )
        for r in model_rows:
            if r["regime"] in ("test64", f"zeroshot{big}"):
                print(
                    f"  {r['regime']:12s} | IoU={r['iou_mean']:.4f}±{r['iou_std']:.4f} "
                    f"PR-AUC={r['pr_auc_mean']:.4f}±{r['pr_auc_std']:.4f} | "
                    f"NegFuel={r['neg_fuel_pct_mean']:.2f}±{r['neg_fuel_pct_std']:.2f}% "
                    f"FuelInc={r['fuel_inc_pct_mean']:.2f}±{r['fuel_inc_pct_std']:.2f}%",
                    flush=True,
                )
            else:
                print(
                    f"  {r['regime']:12s} | Contain={r['containment_pct_mean']:.1f}±{r['containment_pct_std']:.1f}% "
                    f"Regrow={r['break_regrowth_pct_mean']:.1f}±{r['break_regrowth_pct_std']:.1f}% "
                    f"PostIoU={r['post_break_iou_mean']:.4f}±{r['post_break_iou_std']:.4f}",
                    flush=True,
                )

        if m_name == "fc_nca_t0":
            step_rows, fs_rows = evaluate_t0_step1_curves(
                loaded_models, test64, cfg, device
            )
            t1_row = next(r for r in step_rows if r["step"] == 1)
            print(
                f"  step t=1     | IoU={t1_row['iou_mean']:.4f}±{t1_row['iou_std']:.4f} "
                f"Prec={t1_row['precision_mean']:.4f}±{t1_row['precision_std']:.4f} "
                f"Rec={t1_row['recall_mean']:.4f}±{t1_row['recall_std']:.4f}",
                flush=True,
            )
            _write_csv(out / "t0_fix_step1_curves.csv", step_rows)
            _write_csv(out / "t0_fix_first_step.csv", fs_rows)
            # Attach t=1 row into t0_fix_summary.csv
            t0_summary = list(model_rows) + [
                {
                    "regime": "step1_t1",
                    "model": m_name,
                    "n_seeds": len(seeds),
                    "param_count": n_params,
                    "iou_mean": t1_row["iou_mean"],
                    "iou_std": t1_row["iou_std"],
                    "precision_mean": t1_row["precision_mean"],
                    "precision_std": t1_row["precision_std"],
                    "recall_mean": t1_row["recall_mean"],
                    "recall_std": t1_row["recall_std"],
                }
            ]
            _write_csv(out / "t0_fix_summary.csv", t0_summary)

    # Save per-group CSVs and combined JSON
    pinn_rows = [r for r in all_eval_rows if r["model"] == "unc_nca_pinn"]
    norm_rows = [r for r in all_eval_rows if r["model"] in ("unet_pixel_ln", "unet_bn")]
    if pinn_rows:
        _write_csv(out / "pinn_ablation.csv", pinn_rows)
    if norm_rows:
        _write_csv(out / "unet_norm_ablation.csv", norm_rows)

    summary_path = out / "synthetic_ablations_summary.json"
    existing = {}
    if summary_path.exists():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
    for m_name in args.models:
        existing[m_name] = {
            "train_meta": train_meta.get(m_name, []),
            "eval": [r for r in all_eval_rows if r["model"] == m_name],
        }
    summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nSaved synthetic ablation outputs to {out}", flush=True)


if __name__ == "__main__":
    main()
