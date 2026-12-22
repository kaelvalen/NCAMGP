"""Audit and reconcile all manuscript tables, missing statistics, subset counts,
WSTS 5-seed precision/recall, and exact reproducibility specifications.

Writes outputs/ablations/paper_numbers_audit.json (zero retraining, read-only on checkpoints).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.ndws import NDWSDataset
from src.data.wsts import (
    DAILY_FORCING_CHANNELS,
    STATIC_TERRAIN_CHANNELS,
    WildfireSpreadTSDataset,
)
from src.eval import _mean_std
from src.experiments.ndws_benchmark import (
    compute_masked_binary_metrics,
    compute_test_subset_masks,
    tune_threshold_on_val,
)
from src.experiments.wsts_benchmark import (
    build_wsts_model,
    compute_multiday_reburn_metrics,
    predict_wsts_split,
)
from src.models import FuelConservingNCA, WildfireUNet


def _read_csv(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _compute_masked_pr(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    threshold: float,
) -> Dict[str, float]:
    vm = valid_mask.bool()
    if not vm.any():
        return {"precision": 0.0, "recall": 0.0, "mean_prob": 0.0, "pos_pred_rate": 0.0}
    p_v = probs[vm].float()
    y_v = targets[vm] >= 0.5
    pred_bin = p_v >= threshold
    tp = int((pred_bin & y_v).sum().item())
    fp = int((pred_bin & ~y_v).sum().item())
    fn = int((~pred_bin & y_v).sum().item())
    precision = 1.0 if (tp + fp) == 0 else float(tp) / float(tp + fp)
    recall = 1.0 if (tp + fn) == 0 else float(tp) / float(tp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "mean_prob": float(p_v.mean().item()),
        "pos_pred_rate": float(pred_bin.float().mean().item()),
    }


def audit_tables_1_and_2() -> dict:
    eval_json = json.loads(
        Path("outputs/eval_summary.json").read_text(encoding="utf-8")
    )
    clamp_rows = _read_csv(Path("outputs/ablations/clamp_ablation.csv"))
    zs_rows = _read_csv(Path("outputs/case_studies/zero_shot_scaling.csv"))

    # Table 1: 64x64 from eval_summary.json (includes rule_ca) + clamp_ablation.csv; 256x256 from clamp_ablation.csv
    t1_64 = {}
    for m_key, m_data in eval_json["models"].items():
        t1_64[m_key] = {
            "n_seeds": m_data["n_seeds"],
            "param_count": m_data["param_count"],
            "iou_mean": m_data["overall"]["iou"]["mean"],
            "iou_std": m_data["overall"]["iou"]["std"],
            "f1_mean": m_data["overall"]["f1"]["mean"],
            "f1_std": m_data["overall"]["f1"]["std"],
            "pr_auc_mean": m_data["overall"]["pr_auc"]["mean"],
            "pr_auc_std": m_data["overall"]["pr_auc"]["std"],
            "neg_fuel_pct_mean": 100.0 * m_data["physical"]["neg_fuel_rate"]["mean"],
            "neg_fuel_pct_std": 100.0 * m_data["physical"]["neg_fuel_rate"]["std"],
            "fuel_inc_pct_mean": 100.0
            * m_data["physical"]["fuel_increase_rate"]["mean"],
            "fuel_inc_pct_std": 100.0 * m_data["physical"]["fuel_increase_rate"]["std"],
            "spont_ign_pct_mean": 100.0
            * m_data["physical"]["spontaneous_ignition_rate"]["mean"],
            "spont_ign_pct_std": 100.0
            * m_data["physical"]["spontaneous_ignition_rate"]["std"],
        }

    t1_clamp = {}
    t2_firebreak = {}
    for r in clamp_rows:
        reg = r["regime"]
        var = r["variant"]
        if reg in ("test64", "zeroshot256"):
            t1_clamp.setdefault(reg, {})[var] = {
                "display_name": r["display_name"],
                "n_seeds": int(r["n_seeds"]),
                "iou_mean": float(r["iou_mean"]),
                "iou_std": float(r["iou_std"]),
                "pr_auc_mean": float(r["pr_auc_mean"]),
                "pr_auc_std": float(r["pr_auc_std"]),
                "neg_fuel_pct_mean": float(r["neg_fuel_pct_mean"]),
                "neg_fuel_pct_std": float(r["neg_fuel_pct_std"]),
                "fuel_inc_pct_mean": float(r["fuel_inc_pct_mean"]),
                "fuel_inc_pct_std": float(r["fuel_inc_pct_std"]),
            }
        elif reg.startswith("firebreak_w"):
            t2_firebreak.setdefault(reg, {})[var] = {
                "display_name": r["display_name"],
                "n_seeds": int(r["n_seeds"]),
                "containment_pct_mean": float(r["containment_pct_mean"]),
                "containment_pct_std": float(r["containment_pct_std"]),
                "break_regrowth_pct_mean": float(r["break_regrowth_pct_mean"]),
                "break_regrowth_pct_std": float(r["break_regrowth_pct_std"]),
                "bleed_cells_mean": float(r["bleed_cells_mean"]),
                "bleed_cells_std": float(r["bleed_cells_std"]),
                "post_break_iou_mean": float(r["post_break_iou_mean"]),
                "post_break_iou_std": float(r["post_break_iou_std"]),
            }

    # Also capture rule_ca on 256x256 from zero_shot_scaling.csv
    zs_256_rule = next(
        (r for r in zs_rows if int(r["grid_size"]) == 256 and r["model"] == "rule_ca"),
        None,
    )
    if zs_256_rule is not None:
        t1_clamp.setdefault("zeroshot256", {})["rule_ca"] = {
            "display_name": "Rule-Based CA",
            "n_seeds": int(zs_256_rule["n_seeds"]),
            "iou_mean": float(zs_256_rule["overall_iou_mean"]),
            "iou_std": float(zs_256_rule["overall_iou_std"]),
            "neg_fuel_pct_mean": 100.0 * float(zs_256_rule["neg_fuel_rate_mean"]),
            "neg_fuel_pct_std": 100.0 * float(zs_256_rule["neg_fuel_rate_std"]),
            "fuel_inc_pct_mean": 100.0 * float(zs_256_rule["fuel_increase_rate_mean"]),
            "fuel_inc_pct_std": 100.0 * float(zs_256_rule["fuel_increase_rate_std"]),
        }

    return {
        "iou_aggregation_method": (
            "Pooled micro-IoU across all test episodes, all T=32 rollout steps, and all spatial pixels "
            "(src/metrics.py:compute_fire_mask_metrics called on full (N, T, 1, H, W) tensor; "
            "tp/fp/fn summed globally before computing tp/(tp+fp+fn))."
        ),
        "table1_eval_summary_64": t1_64,
        "table1_clamp_regimes": t1_clamp,
        "table2_firebreak": t2_firebreak,
    }


def audit_spotting() -> dict:
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spot_rows = _read_csv(Path("outputs/case_studies/spotting_failure.csv"))
    parsed = {}
    for r in spot_rows:
        parsed[r["model"]] = {
            "display_name": r["display_name"],
            "n_seeds": int(r["n_seeds"]),
            "clean_iou_mean": float(r["clean_iou_mean"]),
            "clean_iou_std": float(r["clean_iou_std"]),
            "spotting_iou_mean": float(r["spotting_iou_mean"]),
            "spotting_iou_std": float(r["spotting_iou_std"]),
            "iou_drop_mean": float(r["iou_drop_mean"]),
            "iou_drop_std": float(r["iou_drop_std"]),
            "clean_f1_mean": float(r["clean_f1_mean"]),
            "clean_f1_std": float(r["clean_f1_std"]),
            "spotting_f1_mean": float(r["spotting_f1_mean"]),
            "spotting_f1_std": float(r["spotting_f1_std"]),
            "spot_fire_miss_rate_pct_mean": 100.0
            * float(r["spot_fire_miss_rate_mean"]),
            "spot_fire_miss_rate_pct_std": 100.0 * float(r["spot_fire_miss_rate_std"]),
        }
    cc = cfg["evaluation"]["case_studies"]
    return {
        "reconciliation_explanation": (
            f"The pre-spotting clean IoUs (0.844 / 0.848 / 0.775) are already 3-seed means (seeds 42, 43, 44), "
            f"not single-seed numbers. They differ slightly from Table 1 (0.841 / 0.841 / 0.763) because Case Study 3 "
            f"evaluates a separate paired {cc['spotting_episodes']}-episode suite (seed_offset=40000, clean vs. "
            f"spotting_rate=0.04, dist 5-10 cells) whereas Table 1 uses the {cfg['data']['n_test']}-episode test "
            f"split (seed_offset={cfg['data']['test_seed_offset']})."
        ),
        "n_episodes": int(cc["spotting_episodes"]),
        "seed_offset": 40000,
        "spotting_rate_eval": 0.04,
        "models": parsed,
    }


def audit_ndws() -> dict:
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    summary_rows = _read_csv(Path("outputs/ndws/ndws_summary.csv"))
    subset_rows = _read_csv(Path("outputs/ndws/ndws_subsets.csv"))

    # Load test set directly to compute exact mutually exclusive partition of all 1,689 test chips.
    test_ds = NDWSDataset(
        split="test",
        data_dir=cfg["data_dir"],
        clip_bounds=cfg["ndws"].get("clip_bounds"),
    )
    k = int(cfg["ndws"]["internal_steps"])
    masks = compute_test_subset_masks(test_ds, internal_steps=k)

    f0 = test_ds.f0.float()
    tgt = test_ds.target_fire.float()
    v_tgt = test_ds.target_valid.bool()
    tgt_pos = (tgt >= 0.5) & v_tgt
    has_tgt_fire = tgt_pos.any(dim=(1, 2, 3)).numpy()
    tgt_clear = (v_tgt.float().mean(dim=(1, 2, 3)) >= 0.80).numpy()

    local = masks["local_within_K"]
    nonlocal_j = masks["nonlocal_beyond_K"]
    extinct_clear = masks["extinction_zero_tgt"]  # (~has_tgt_fire) & tgt_clear
    zero_tgt_cloudy = (~has_tgt_fire) & (~tgt_clear)
    heavy_prev_cloud = masks["heavy_prev_cloud"]

    n_total = len(test_ds)
    disjoint_check = int(
        (
            local.astype(int)
            + nonlocal_j.astype(int)
            + extinct_clear.astype(int)
            + zero_tgt_cloudy.astype(int)
            == 1
        ).sum()
    )
    assert disjoint_check == n_total, (
        f"Partition not exact: {disjoint_check} vs {n_total}"
    )

    partition = {
        "total_test_chips": n_total,
        "mutually_exclusive_partition": {
            "local_within_8km": {
                "n": int(local.sum()),
                "pct": round(100.0 * float(local.mean()), 2),
            },
            "nonlocal_jump_gt_8km": {
                "n": int(nonlocal_j.sum()),
                "pct": round(100.0 * float(nonlocal_j.mean()), 2),
            },
            "clear_extinction_zero_next_day_fire": {
                "n": int(extinct_clear.sum()),
                "pct": round(100.0 * float(extinct_clear.mean()), 2),
            },
            "cloudy_target_zero_visible_fire": {
                "n": int(zero_tgt_cloudy.sum()),
                "pct": round(100.0 * float(zero_tgt_cloudy.mean()), 2),
            },
            "sum_n": int(
                local.sum()
                + nonlocal_j.sum()
                + extinct_clear.sum()
                + zero_tgt_cloudy.sum()
            ),
            "sum_pct": round(
                100.0
                * float(
                    local.mean()
                    + nonlocal_j.mean()
                    + extinct_clear.mean()
                    + zero_tgt_cloudy.mean()
                ),
                2,
            ),
        },
        "overlapping_heavy_prev_cloud_gt_5pct": {
            "n": int(heavy_prev_cloud.sum()),
            "pct": round(100.0 * float(heavy_prev_cloud.mean()), 2),
            "overlap_with_local": int((heavy_prev_cloud & local).sum()),
            "overlap_with_jump": int((heavy_prev_cloud & nonlocal_j).sum()),
            "overlap_with_clear_extinction": int(
                (heavy_prev_cloud & extinct_clear).sum()
            ),
            "overlap_with_cloudy_target_zero_fire": int(
                (heavy_prev_cloud & zero_tgt_cloudy).sum()
            ),
        },
        "note": (
            "Previously quoted percentages (45% jumps + 43% local + 5.9% heavy day-t cloud = 93.9%) mixed "
            "disjoint next-day outcome categories with an overlapping day-t cloud mask. The exact 100.0% "
            "mutually exclusive partition of the 1,689 test chips is: 727 (43.04%) local spread <=8 km, "
            "760 (45.00%) non-local jump >8 km, 157 (9.30%) clear-sky overnight extinction (zero next-day fire, "
            ">=80% valid target pixels), and 45 (2.66%) heavily clouded day t+1 chips (<80% valid, zero visible fire). "
            "Separately, 99 chips (5.86%) have >5% cloud cover on day t (overlapping across all four categories)."
        ),
    }

    overall_models = {}
    for r in summary_rows:
        m = r["model"]
        overall_models[m] = {
            "display_name": r["display_name"],
            "n_seeds": int(r["n_seeds"]),
            "param_count": int(r["param_count"]),
            "pr_auc_mean": float(r["pr_auc_mean"]),
            "pr_auc_std": float(r["pr_auc_std"]),
            "f1_mean": float(r["f1_mean"]),
            "f1_std": float(r["f1_std"]),
            "iou_mean": float(r["iou_mean"]),
            "iou_std": float(r["iou_std"]),
            "val_threshold_mean": float(r["val_threshold_mean"]),
            "val_threshold_std": float(r["val_threshold_std"]),
            "neg_fuel_pct_mean": None
            if r["neg_fuel_rate_mean"] == ""
            else 100.0 * float(r["neg_fuel_rate_mean"]),
            "neg_fuel_pct_std": None
            if r["neg_fuel_rate_std"] == ""
            else 100.0 * float(r["neg_fuel_rate_std"]),
            "fuel_inc_pct_mean": None
            if r["fuel_increase_rate_mean"] == ""
            else 100.0 * float(r["fuel_increase_rate_mean"]),
            "fuel_inc_pct_std": None
            if r["fuel_increase_rate_std"] == ""
            else 100.0 * float(r["fuel_increase_rate_std"]),
        }

    subsets_table: Dict[str, dict] = {}
    for r in subset_rows:
        sub = r["subset"]
        if r["pr_auc_mean"] == "":
            continue
        subsets_table.setdefault(sub, {"n_chips": int(r["n_chips"]), "models": {}})[
            "models"
        ][r["model"]] = {
            "pr_auc_mean": float(r["pr_auc_mean"]),
            "pr_auc_std": float(r["pr_auc_std"]),
            "f1_mean": float(r["f1_mean"]),
            "f1_std": float(r["f1_std"]),
            "iou_mean": float(r["iou_mean"]),
            "iou_std": float(r["iou_std"]),
            "fp_rate_pct_mean": 100.0 * float(r["fp_rate_mean"]),
            "fp_rate_pct_std": 100.0 * float(r["fp_rate_std"]),
        }

    return {
        "seeds": [int(s) for s in cfg["seeds"]],
        "partition": partition,
        "overall": overall_models,
        "subsets": subsets_table,
    }


@torch.no_grad()
def audit_wsts_precision_recall(device: torch.device) -> dict:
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
    out_dir = Path(cfg["output_dir"])
    data_dir = Path(cfg["data_dir"])

    val_ds64 = WildfireSpreadTSDataset(
        "val", data_dir=data_dir, crop_size=train_crop, random_crop=False
    )
    test_ds64 = WildfireSpreadTSDataset(
        "test", data_dir=data_dir, crop_size=train_crop, random_crop=False
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test", data_dir=data_dir, crop_size=full_chip, random_crop=False
    )

    neural_models = ("fc_nca", "unc_nca", "unet")
    all_models = ("persistence", "unet", "unc_nca", "fc_nca")
    eval_grids = [(train_crop, test_ds64), (full_chip, test_ds128)]

    per_grid_model: Dict[Tuple[int, str], List[dict]] = {}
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
                overall_m = compute_masked_binary_metrics(
                    preds, tgts, valids, threshold=tau
                )
                pr_m = _compute_masked_pr(preds, tgts, valids, threshold=tau)
                reburn_m = compute_multiday_reburn_metrics(
                    preds, f0s, tgts, valids, threshold=tau
                )
                per_grid_model.setdefault((gsize, name), []).append(
                    {
                        "seed": s,
                        "param_count": n_params,
                        "val_threshold": tau,
                        **overall_m,
                        **pr_m,
                        **reburn_m,
                        **phys,
                    }
                )

    result: Dict[str, Dict[str, dict]] = {}
    for gsize, _ in eval_grids:
        gkey = f"{gsize}x{gsize}"
        result[gkey] = {}
        for name in all_models:
            runs = per_grid_model[(gsize, name)]
            entry: dict = {
                "n_seeds": len(runs),
                "param_count": int(runs[0]["param_count"]),
            }
            for k in (
                "pr_auc",
                "f1",
                "iou",
                "precision",
                "recall",
                "val_threshold",
                "mean_prob",
                "pos_pred_rate",
                "reburn_rate",
                "reburn_mean_prob",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                if k in ("reburn_rate", "pos_pred_rate"):
                    entry[f"{k}_pct_mean"] = 100.0 * m
                    entry[f"{k}_pct_std"] = 100.0 * sd
                else:
                    entry[f"{k}_mean"] = m
                    entry[f"{k}_std"] = sd
            for pk in (
                "neg_fuel_rate",
                "fuel_increase_rate",
                "spontaneous_ignition_rate",
            ):
                vals = [r[pk] for r in runs if r[pk] is not None]
                if vals:
                    m, sd = _mean_std(vals)
                    entry[f"{pk}_pct_mean"] = 100.0 * m
                    entry[f"{pk}_pct_std"] = 100.0 * sd
                else:
                    entry[f"{pk}_pct_mean"] = None
                    entry[f"{pk}_pct_std"] = None
            result[gkey][name] = entry

    return {"seeds": seeds, "grids": result}


def build_reproducibility_spec() -> dict:
    with open("configs/default.yaml", encoding="utf-8") as f:
        syn_cfg = yaml.safe_load(f)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        ndws_cfg = yaml.safe_load(f)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        wsts_cfg = yaml.safe_load(f)
    manifest = json.loads(
        Path("configs/wsts_manifest.json").read_text(encoding="utf-8")
    )

    # Verify exact parameter counts directly from instantiated modules.
    params = {
        "fc_nca_synthetic": FuelConservingNCA(
            static_channels=4, hidden_channels=6, hidden_dims=(128, 64)
        ).count_parameters(),
        "fc_nca_ndws": FuelConservingNCA(
            static_channels=11, hidden_channels=6, hidden_dims=(128, 64)
        ).count_parameters(),
        "fc_nca_wsts": FuelConservingNCA(
            static_channels=16, hidden_channels=6, hidden_dims=(128, 64)
        ).count_parameters(),
        "unet_synthetic": WildfireUNet(
            in_channels=6, base_channels=24, num_groups=8, out_channels=2
        ).count_parameters(),
        "unet_ndws": WildfireUNet(
            in_channels=13, base_channels=24, num_groups=8, out_channels=1
        ).count_parameters(),
        "unet_wsts": WildfireUNet(
            in_channels=18, base_channels=24, num_groups=8, out_channels=1
        ).count_parameters(),
    }

    return {
        "parameter_counts": params,
        "fc_nca_architecture": {
            "perception_kernels": "4 fixed 3x3 depthwise filters per channel: Identity, Sobel_x/8, Sobel_y/8, Laplacian/8",
            "perception_channels": {"synthetic": 48, "ndws": 76, "wsts": 96},
            "padding_mode": "replicate for static forcing and fuel channels; constant zero (0.0) for fire and hidden channels",
            "mlp_structure": "1x1 Conv(perception -> 128) -> SiLU -> 1x1 Conv(128 -> 64) -> SiLU -> 1x1 Conv(64 -> 2 + 6)",
            "hidden_channels": 6,
            "hidden_state_init": "c_0 = 0 (zeros tensor)",
            "hidden_state_update": "c_{t+1} = 0.7 * c_t + 0.3 * tanh(delta_c_t)",
            "conservation_layer_activations": {
                "r_t": "sigmoid(out[:, 0:1]) in (0, 1)",
                "delta_t": "sigmoid(out[:, 1:2]) in (0, 1)",
                "m_t": "detached binary stop-gradient gate: (max_pool2d(f_t, k=3, s=1, p=1) > 1e-4).to(dtype)",
                "fuel_update": "u_safe = clamp_min(u_t, 0); du_t = m_t * r_t * u_safe; u_{t+1} = clamp_min(u_safe - du_t, 0)",
                "fire_update": "f_{t+1} = clamp((1 - delta_t) * f_t + du_t, 0, 1)",
            },
            "weight_init": {
                "mlp_conv": "Kaiming normal (nonlinearity='linear'), zero bias",
                "head": "Normal(0, 0.02); FC-NCA bias[0]=-2.0, bias[1]=-0.8; Unc-NCA bias[0]=+0.01, bias[1]=0.0",
            },
        },
        "unet_architecture": {
            "structure": "2 encoder levels + bottleneck + 2 decoder levels (channels 24 -> 48 -> 96 -> 48 -> 24)",
            "conv_block": "2 x [Conv2d(3x3, padding=1, bias=False) -> GroupNorm(num_groups=8) -> SiLU]",
            "downsampling": "MaxPool2d(2)",
            "upsampling": "Bilinear interpolation (align_corners=False) + skip concatenation",
            "head": "1x1 Conv2d (out=2 synthetic with bias=[0.01, 0.0]; out=1 satellite with bias=-3.5)",
        },
        "training_protocols": {
            "synthetic": {
                "seeds": syn_cfg["seeds"],
                "optimizer": "AdamW",
                "lr": syn_cfg["training"]["lr"],
                "weight_decay": syn_cfg["training"]["weight_decay"],
                "scheduler": "CosineAnnealingLR(T_max=90, eta_min=1e-4)",
                "epochs": syn_cfg["training"]["epochs"],
                "batch_size": syn_cfg["training"]["batch_size"],
                "grad_clip": syn_cfg["training"]["grad_clip"],
                "amp_dtype": syn_cfg["training"]["amp_dtype"],
                "bptt_schedule": syn_cfg["training"]["rollout_schedule"],
                "loss_weights": syn_cfg["training"]["loss_weights"],
            },
            "ndws": {
                "seeds": ndws_cfg["seeds"],
                "optimizer": "AdamW",
                "lr": ndws_cfg["training"]["lr"],
                "weight_decay": ndws_cfg["training"]["weight_decay"],
                "scheduler": "CosineAnnealingLR(T_max=18, eta_min=1e-4)",
                "epochs": ndws_cfg["training"]["epochs"],
                "batch_size": ndws_cfg["training"]["batch_size"],
                "grad_clip": ndws_cfg["training"]["grad_clip"],
                "amp_dtype": ndws_cfg["training"]["amp_dtype"],
                "internal_steps_K": ndws_cfg["ndws"]["internal_steps"],
                "loss_weights": ndws_cfg["training"]["loss_weights"],
                "forcing_protocol": "11 static day-t channels held constant across all K=8 internal NCA substeps.",
            },
            "wsts": {
                "seeds": wsts_cfg["seeds"],
                "optimizer": "AdamW",
                "lr": wsts_cfg["training"]["lr"],
                "weight_decay": wsts_cfg["training"]["weight_decay"],
                "scheduler": "CosineAnnealingLR(T_max=30, eta_min=1e-4)",
                "epochs": wsts_cfg["training"]["epochs"],
                "batch_size": wsts_cfg["training"]["batch_size"],
                "grad_clip": wsts_cfg["training"]["grad_clip"],
                "amp_dtype": wsts_cfg["training"]["amp_dtype"],
                "horizon_days": wsts_cfg["wsts"]["horizon"],
                "internal_steps_per_day_K": wsts_cfg["wsts"]["internal_steps_per_day"],
                "loss_weights": wsts_cfg["training"]["loss_weights"],
                "static_terrain_channels": list(STATIC_TERRAIN_CHANNELS),
                "daily_forcing_channels": list(DAILY_FORCING_CHANNELS),
                "forcing_protocol": (
                    "Observed daily gridMET meteorology for days t0..t0+4 (oracle observed weather forcing; "
                    "uncalibrated GFS forecast wind direction and inconsistent GFS forecast precipitation excluded). "
                    "Each day's 16-channel forcing frame is held constant across its K=6 internal NCA substeps."
                ),
                "manifest_selection_rule": manifest["selection_rule"],
                "eligible_by_year": manifest["eligible_by_year"],
                "selected_by_year": manifest["selected_by_year"],
                "window_extraction": {
                    "train_stride": wsts_cfg["wsts"]["train_stride"],
                    "eval_stride": wsts_cfg["wsts"]["eval_stride"],
                    "max_windows_train": wsts_cfg["wsts"]["max_windows_train"],
                    "max_windows_eval": wsts_cfg["wsts"]["max_windows_eval"],
                    "min_init_fire_px": 5,
                    "min_valid_frac": 0.85,
                    "min_center64_init_fire_px": 3,
                    "train_jitter_radius": wsts_cfg["wsts"]["train_jitter_radius"],
                },
            },
        },
    }


def main() -> None:
    out_path = Path("outputs/ablations/paper_numbers_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[1/5] Auditing Tables 1 & 2...", flush=True)
    t12 = audit_tables_1_and_2()
    print("[2/5] Auditing Spotting reconciliation...", flush=True)
    spot = audit_spotting()
    print("[3/5] Auditing NDWS complete partition & subsets...", flush=True)
    ndws = audit_ndws()
    print(
        "[4/5] Computing 5-seed WSTS Precision, Recall, and Neg Fuel std...", flush=True
    )
    wsts = audit_wsts_precision_recall(device)
    print("[5/5] Extracting reproducibility spec...", flush=True)
    spec = build_reproducibility_spec()

    payload = {
        "tables_1_and_2": t12,
        "spotting": spot,
        "ndws": ndws,
        "wsts": wsts,
        "reproducibility_spec": spec,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete audit to {out_path}", flush=True)

    # Print key highlights for quick inspection
    print("\n--- NDWS Mutually Exclusive Partition (N=1689) ---")
    for k, v in ndws["partition"]["mutually_exclusive_partition"].items():
        print(f"  {k}: {v}")
    print(
        "  heavy_prev_cloud (overlapping):",
        ndws["partition"]["overlapping_heavy_prev_cloud_gt_5pct"],
    )

    print("\n--- WSTS 5-seed Precision / Recall / Re-burn / Neg Fuel ---")
    for gkey, gmodels in wsts["grids"].items():
        print(f"Grid {gkey}:")
        for m, vals in gmodels.items():
            nf = (
                "N/A"
                if vals["neg_fuel_rate_pct_mean"] is None
                else f"{vals['neg_fuel_rate_pct_mean']:.2f}±{vals['neg_fuel_rate_pct_std']:.2f}%"
            )
            print(
                f"  {m:12s} | PR-AUC={vals['pr_auc_mean']:.3f}±{vals['pr_auc_std']:.3f} "
                f"F1={vals['f1_mean']:.3f}±{vals['f1_std']:.3f} IoU={vals['iou_mean']:.3f}±{vals['iou_std']:.3f} | "
                f"Prec={vals['precision_mean']:.3f}±{vals['precision_std']:.3f} "
                f"Rec={vals['recall_mean']:.3f}±{vals['recall_std']:.3f} | "
                f"Reburn={vals['reburn_rate_pct_mean']:.1f}±{vals['reburn_rate_pct_std']:.1f}% | "
                f"NegFuel={nf}"
            )


if __name__ == "__main__":
    main()
