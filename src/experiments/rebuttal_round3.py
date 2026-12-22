"""Round 3 Final Reviewer Rebuttal Experiments & Diagnostics:
  1. Disjoint validation firebreak split for tau selection + cross-benchmark tau=1e-2 check
  2. Re-burn FP at matched recall & threshold-free Inside-Scar PR-AUC on WSTS (zero retraining)
  3. Stronger WSTS U-Net baselines: Native 128x128-trained GN U-Net & 64x64-trained No-Norm U-Net (5 seeds)
  4. Scar-Gated Hybrid FC-NCA extension on misspecified simulator (3 seeds)
  5. Four diagnostics:
     5.1 Counterfactual firebreak intervention on real WSTS 128x128 windows (zero retraining)
     5.2 Unconstrained NCA at K=32 on NDWS (3 seeds)
     5.3 Off-front probability haze measurement on NDWS & WSTS (zero retraining)
     5.4 NDWS paired statistical significance across test chips (metadata audit + Wilcoxon/bootstrap)

All new checkpoints and outputs go strictly under outputs/rebuttal_v2/.
Existing main/ablation/rebuttal checkpoints are strictly read-only.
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
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.data.ndws import NDWSDataset
from src.data.wsts import WildfireSpreadTSDataset
from src.eval import _mean_std, load_models_for_seed
from src.experiments.audit_paper_numbers import _compute_masked_pr
from src.experiments.case_studies import _place_downwind_firebreak
from src.experiments.clamp_ablation import (
    eval_firebreak,
    eval_split,
    firebreak_scenarios,
)
from src.experiments.diagnose_step1 import confusion
from src.experiments.ndws_benchmark import (
    MaskedNDWSLoss,
    build_ndws_model,
    compute_masked_binary_metrics,
    predict_split as predict_ndws_split,
    tune_threshold_on_val,
)
from src.experiments.rebuttal_round1 import (
    _rollout_final_checkpointed,
    compute_ndws_extended_subsets,
)
from src.experiments.significance import (
    group_metrics,
    paired_bootstrap_ci,
    paired_wilcoxon_p,
    significance_rows,
)
from src.experiments.wsts_benchmark import (
    MultiDayMaskedLoss,
    build_wsts_model,
    compute_multiday_reburn_metrics,
    predict_wsts_split,
)
from src.models import FuelConservingNCA, ScarGatedHybridNCA, WildfireUNet
from src.sim.misspecified import MisspecifiedConfig, MisspecifiedWildfireDataset
from src.sim.wildfire import SimulatorConfig, WildfireSimulator
from src.train import (
    WildfireLoss,
    evaluate_val_rollout,
    rollout_steps_for_epoch,
    set_seed,
)

OUT_DIR = Path("outputs/rebuttal_v2")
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


def _holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(np.asarray(pvals, dtype=np.float64))
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(pvals[idx]) * float(m - rank)
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


@torch.no_grad()
def _eval_step1_dataset(
    model: nn.Module, ds, thr: float, device: torch.device
) -> float:
    model.eval()
    static = torch.stack([ds.get_episode(i).static for i in range(len(ds))]).to(device)
    fire = torch.stack([ds.get_episode(i).fire for i in range(len(ds))]).to(device)
    fuel = torch.stack([ds.get_episode(i).fuel for i in range(len(ds))]).to(device)
    fp, _ = model.rollout(static, fire[:, 0], fuel[:, 0], steps=1)
    return float(confusion(fp[:, 0], fire[:, 1], thr)["iou"])


@torch.no_grad()
def _build_val_firebreak_scenarios(
    cfg: dict,
    width: int,
    device: torch.device,
    seed_offset: int = 50000,
    target_count: int = 16,
) -> list:
    """Disjoint validation firebreak suite (seed_offset=50000, never overlapping train/val/test/case-study seeds)."""
    cc = cfg["evaluation"]["case_studies"]
    sim = WildfireSimulator(SimulatorConfig.from_dict(cfg["simulator"]))
    size, steps, fb_step = (
        int(cc["firebreak_grid_size"]),
        int(cc["firebreak_steps"]),
        int(cc["firebreak_step"]),
    )
    out = []
    i = 0
    while len(out) < target_count and i < target_count * 4:
        seed = seed_offset + i
        i += 1
        init = sim.generate_initial_state(
            height=size,
            width=size,
            batch_size=1,
            seed=seed,
            device=device,
            n_ignitions=1,
            ignition_margin=size // 3,
        )
        pre_f, _, _ = sim.rollout(init, steps=fb_step, seed=seed)
        spec, protected = _place_downwind_firebreak(
            pre_f[:, -1], init.static, width=float(width), margin_cells=3.5
        )
        if protected.float().mean().item() < 0.05:
            continue
        gt_f, _, fb_mask = sim.rollout(
            init, steps=steps, seed=seed, firebreak_at=(fb_step, spec)
        )
        out.append((init, gt_f, fb_mask, protected))
    return out


# =============================================================================
# 1. Validation Firebreak Split for tau Selection + Cross-Benchmark tau=1e-2
# =============================================================================


def run_val_tau_selection(device: torch.device) -> None:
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

    val64 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    val_scen = {
        w: _build_val_firebreak_scenarios(
            cfg, w, device, seed_offset=50000, target_count=16
        )
        for w in widths
    }
    print(
        f"\n=== [1A] Disjoint Validation Firebreak Suite (seed_offset=50000): "
        f"{ {w: len(val_scen[w]) for w in widths} } scenarios ===",
        flush=True,
    )

    tau_grid = (1e-4, 1e-3, 1e-2, 5e-2, 0.10, 0.15)
    rows: List[dict] = []

    for tau in tau_grid:
        runs = []
        for s in seeds:
            fc = load_models_for_seed(
                cfg, Path(cfg["output_dir"]) / "checkpoints", s, device
            )["fc_nca"]
            fc.fire_eps = float(tau)
            v64 = eval_split(fc, val64, 32, cfg, device, batch_size=16)
            vt1 = _eval_step1_dataset(fc, val64, thr, device)
            vfb = {w: eval_firebreak(fc, val_scen[w], cfg, eps) for w in widths}
            runs.append(
                {
                    "val_iou_64": v64["iou"],
                    "val_prauc_64": v64["pr_auc"],
                    "val_t1_iou": vt1,
                    **{f"val_contain_w{w}": vfb[w]["containment_pct"] for w in widths},
                    **{f"val_bleed_w{w}": vfb[w]["bleed_cells"] for w in widths},
                    **{f"val_post_iou_w{w}": vfb[w]["post_break_iou"] for w in widths},
                }
            )
        row = {
            "benchmark": "synthetic_val",
            "mode": "inference_sweep",
            "tau": tau,
            "n_seeds": len(runs),
        }
        for k in runs[0]:
            m, sd = _mean_std([r[k] for r in runs])
            row[f"{k}_mean"] = m
            row[f"{k}_std"] = sd
        rows.append(row)
        print(
            f"  [val sweep] tau={tau:<6g} | val64 IoU={row['val_iou_64_mean']:.4f}±{row['val_iou_64_std']:.4f} "
            f"t1={row['val_t1_iou_mean']:.4f} | val contain w1/2/3="
            f"{row['val_contain_w1_mean']:.1f}/{row['val_contain_w2_mean']:.1f}/{row['val_contain_w3_mean']:.1f}% | "
            f"bleed w1={row['val_bleed_w1_mean']:.1f}",
            flush=True,
        )

    # Also evaluate already-retrained tau=1e-2 checkpoints on this disjoint val suite (read-only)
    ret_runs = []
    nc = cfg["models"]["fc_nca"]
    for s in seeds:
        mod = FuelConservingNCA(
            hidden_channels=int(nc["hidden_channels"]),
            hidden_dims=nc["hidden_dims"],
            use_physics_constraint=True,
            fire_eps=1e-2,
            hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        ).to(device)
        ckpt_p = Path("outputs/rebuttal/checkpoints/tau_0p01") / f"seed_{s}" / "best.pt"
        mod.load_state_dict(
            torch.load(ckpt_p, map_location=device, weights_only=False)["state_dict"]
        )
        mod.eval()
        v64 = eval_split(mod, val64, 32, cfg, device, batch_size=16)
        vt1 = _eval_step1_dataset(mod, val64, thr, device)
        vfb = {w: eval_firebreak(mod, val_scen[w], cfg, eps) for w in widths}
        ret_runs.append(
            {
                "val_iou_64": v64["iou"],
                "val_prauc_64": v64["pr_auc"],
                "val_t1_iou": vt1,
                **{f"val_contain_w{w}": vfb[w]["containment_pct"] for w in widths},
                **{f"val_bleed_w{w}": vfb[w]["bleed_cells"] for w in widths},
                **{f"val_post_iou_w{w}": vfb[w]["post_break_iou"] for w in widths},
            }
        )
    r_ret = {
        "benchmark": "synthetic_val",
        "mode": "retrained_tau_1e-2",
        "tau": 1e-2,
        "n_seeds": len(ret_runs),
    }
    for k in ret_runs[0]:
        m, sd = _mean_std([r[k] for r in ret_runs])
        r_ret[f"{k}_mean"] = m
        r_ret[f"{k}_std"] = sd
    rows.append(r_ret)
    print(
        f"  [retrained] tau=0.01   | val64 IoU={r_ret['val_iou_64_mean']:.4f}±{r_ret['val_iou_64_std']:.4f} "
        f"t1={r_ret['val_t1_iou_mean']:.4f} | val contain w1/2/3="
        f"{r_ret['val_contain_w1_mean']:.1f}/{r_ret['val_contain_w2_mean']:.1f}/{r_ret['val_contain_w3_mean']:.1f}% | "
        f"bleed w1={r_ret['val_bleed_w1_mean']:.1f}",
        flush=True,
    )
    _write_csv(OUT_DIR / "val_firebreak_tau.csv", rows)

    # Cross-benchmark verification: evaluate tau=1e-4 vs tau=1e-2 on NDWS (K=8) & WSTS (64x64, 128x128)
    print(
        "\n=== [1B] Cross-Benchmark Gate Sensitivity (tau=1e-4 vs tau=1e-2 on NDWS & WSTS) ===",
        flush=True,
    )
    cross_rows: List[dict] = []

    # NDWS K=8 (3 seeds)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        ncfg = yaml.safe_load(f)
    ndws_seeds = [int(s) for s in ncfg["seeds"]]
    n_clip = ncfg["ndws"]["clip_bounds"]
    n_val = NDWSDataset("eval", data_dir=ncfg["data_dir"], clip_bounds=n_clip)
    n_test = NDWSDataset("test", data_dir=ncfg["data_dir"], clip_bounds=n_clip)
    n_subsets, _ = compute_ndws_extended_subsets(n_test)
    n_grid = [float(t) for t in ncfg["evaluation"]["threshold_grid"]]
    n_eps = float(ncfg["evaluation"]["violation_eps"])

    for tau in (1e-4, 1e-2):
        runs = []
        for s in ndws_seeds:
            mod = build_ndws_model("fc_nca", ncfg).to(device)
            mod.load_state_dict(
                torch.load(
                    Path(ncfg["output_dir"])
                    / "checkpoints"
                    / f"seed_{s}"
                    / "fc_nca"
                    / "best.pt",
                    map_location=device,
                    weights_only=False,
                )["state_dict"]
            )
            mod.fire_eps = float(tau)
            mod.eval()
            vp, _ = predict_ndws_split(
                "fc_nca", mod, n_val, 8, n_eps, device, amp_dtype=torch.bfloat16
            )
            th_val, _ = tune_threshold_on_val(
                vp, n_val.target_fire.float(), n_val.target_valid, n_grid
            )
            tp, phys = predict_ndws_split(
                "fc_nca", mod, n_test, 8, n_eps, device, amp_dtype=torch.bfloat16
            )
            ov = compute_masked_binary_metrics(
                tp, n_test.target_fire.float(), n_test.target_valid, threshold=th_val
            )
            loc_m = n_subsets["local_le_8"]
            loc = compute_masked_binary_metrics(
                tp[loc_m],
                n_test.target_fire.float()[loc_m],
                n_test.target_valid[loc_m],
                threshold=th_val,
            )
            runs.append(
                {
                    "pr_auc": ov["pr_auc"],
                    "f1": ov["f1"],
                    "iou": ov["iou"],
                    "local_pr_auc": loc["pr_auc"],
                    "val_threshold": th_val,
                    "neg_fuel_pct": 100.0 * phys["neg_fuel_rate"],
                    "reburn_fp_pct": float("nan"),
                }
            )
        cr = {
            "benchmark": "NDWS_K8",
            "model": "fc_nca",
            "tau": tau,
            "n_seeds": len(runs),
        }
        for k in (
            "pr_auc",
            "f1",
            "iou",
            "local_pr_auc",
            "val_threshold",
            "neg_fuel_pct",
        ):
            m, sd = _mean_std([r[k] for r in runs])
            cr[f"{k}_mean"] = m
            cr[f"{k}_std"] = sd
        cr["reburn_fp_pct_mean"] = None
        cr["reburn_fp_pct_std"] = None
        cross_rows.append(cr)
        print(
            f"  NDWS K=8   | tau={tau:<6g} | PR-AUC={cr['pr_auc_mean']:.4f}±{cr['pr_auc_std']:.4f} "
            f"F1={cr['f1_mean']:.4f} IoU={cr['iou_mean']:.4f} Local={cr['local_pr_auc_mean']:.4f} "
            f"NegF={cr['neg_fuel_pct_mean']:.2f}%",
            flush=True,
        )

    # WSTS 64x64 and 128x128 (5 seeds, both baseline FC-NCA and Weak Fuel FC-NCA)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        wcfg = yaml.safe_load(f)
    w_seeds = [int(s) for s in wcfg["seeds"]]
    horizon = int(wcfg["wsts"]["horizon"])
    spd = int(wcfg["wsts"]["internal_steps_per_day"])
    w_eps = float(wcfg["evaluation"]["violation_eps"])
    w_grid = [float(t) for t in wcfg["evaluation"]["threshold_grid"]]
    w_val64 = WildfireSpreadTSDataset(
        "val", data_dir=wcfg["data_dir"], crop_size=64, random_crop=False
    )
    w_test64 = WildfireSpreadTSDataset(
        "test", data_dir=wcfg["data_dir"], crop_size=64, random_crop=False
    )
    w_test128 = WildfireSpreadTSDataset(
        "test", data_dir=wcfg["data_dir"], crop_size=128, random_crop=False
    )

    wsts_specs = (
        (
            "fc_nca",
            Path(wcfg["output_dir"])
            / "checkpoints"
            / "seed_{s}"
            / "fc_nca"
            / "best.pt",
        ),
        (
            "fc_nca_weak",
            Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
            / "seed_{s}"
            / "best.pt",
        ),
    )
    for mkey, ckpt_tpl in wsts_specs:
        for tau in (1e-4, 1e-2):
            per_grid = {64: [], 128: []}
            for s in w_seeds:
                mod = build_wsts_model("fc_nca", wcfg).to(device)
                mod.load_state_dict(
                    torch.load(
                        Path(str(ckpt_tpl).format(s=s)),
                        map_location=device,
                        weights_only=False,
                    )["state_dict"]
                )
                mod.fire_eps = float(tau)
                mod.eval()
                vp, _, vt, vv, _ = predict_wsts_split(
                    "fc_nca",
                    mod,
                    w_val64,
                    horizon,
                    spd,
                    w_eps,
                    device,
                    amp_dtype=torch.bfloat16,
                )
                th_val, _ = tune_threshold_on_val(vp, vt, vv, w_grid)
                for gsize, tds in ((64, w_test64), (128, w_test128)):
                    tp, f0s, tt, tv, phys = predict_wsts_split(
                        "fc_nca",
                        mod,
                        tds,
                        horizon,
                        spd,
                        w_eps,
                        device,
                        batch_size=(32 if gsize == 64 else 16),
                        amp_dtype=torch.bfloat16,
                    )
                    ov = compute_masked_binary_metrics(tp, tt, tv, threshold=th_val)
                    rb = compute_multiday_reburn_metrics(
                        tp, f0s, tt, tv, threshold=th_val
                    )
                    per_grid[gsize].append(
                        {
                            "pr_auc": ov["pr_auc"],
                            "f1": ov["f1"],
                            "iou": ov["iou"],
                            "val_threshold": th_val,
                            "neg_fuel_pct": 100.0 * phys["neg_fuel_rate"],
                            "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                        }
                    )
            for gsize in (64, 128):
                runs = per_grid[gsize]
                cr = {
                    "benchmark": f"WSTS_{gsize}",
                    "model": mkey,
                    "tau": tau,
                    "n_seeds": len(runs),
                }
                for k in (
                    "pr_auc",
                    "f1",
                    "iou",
                    "val_threshold",
                    "neg_fuel_pct",
                    "reburn_fp_pct",
                ):
                    m, sd = _mean_std([r[k] for r in runs])
                    cr[f"{k}_mean"] = m
                    cr[f"{k}_std"] = sd
                cr["local_pr_auc_mean"] = None
                cr["local_pr_auc_std"] = None
                cross_rows.append(cr)
                print(
                    f"  WSTS {gsize:3d} {mkey:11s} | tau={tau:<6g} | PR-AUC={cr['pr_auc_mean']:.4f}±{cr['pr_auc_std']:.4f} "
                    f"F1={cr['f1_mean']:.4f} IoU={cr['iou_mean']:.4f} Reburn={cr['reburn_fp_pct_mean']:.1f}%",
                    flush=True,
                )

    _write_csv(OUT_DIR / "cross_benchmark_tau.csv", cross_rows)


# =============================================================================
# 2. Re-burn FP at Matched Recall & Threshold-Free Inside-Scar PR-AUC
# =============================================================================


def _compute_inside_scar_prauc(
    pred_probs: torch.Tensor,
    f0: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Dict[str, float]:
    """PR-AUC strictly on previously burned valid pixels (active re-burns vs inactive scars)."""
    T = int(pred_probs.shape[1])
    burned_prior = f0 >= 0.5
    p_list, y_list = [], []
    for d in range(T):
        gt_d = targets[:, d] >= 0.5
        vm_d = valid_mask[:, d].bool()
        scar_valid = burned_prior & vm_d
        if bool(scar_valid.any()):
            p_list.append(pred_probs[:, d][scar_valid].float().cpu().numpy())
            y_list.append(gt_d[scar_valid].float().cpu().numpy())
        burned_prior = burned_prior | (gt_d & vm_d)
    if not p_list:
        return {
            "inside_scar_pr_auc": 0.0,
            "inside_scar_base_rate": 0.0,
            "scar_valid_pixels": 0,
        }
    p_all = np.concatenate(p_list)
    y_all = np.concatenate(y_list)
    ap = float(average_precision_score(y_all, p_all)) if y_all.sum() > 0 else 0.0
    return {
        "inside_scar_pr_auc": ap,
        "inside_scar_base_rate": float(y_all.mean()),
        "scar_valid_pixels": int(y_all.size),
    }


def _find_threshold_for_recall(
    pred_probs: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    target_recall: float,
) -> float:
    """Exact quantile threshold matching `target_recall` on valid positive test pixels."""
    vm = valid_mask.bool()
    pos_mask = vm & (targets >= 0.5)
    pos_probs = pred_probs[pos_mask].float().cpu().numpy()
    if pos_probs.size == 0:
        return 0.5
    q = float(np.clip(1.0 - target_recall, 0.0, 1.0))
    return float(np.quantile(pos_probs, q))


def run_reburn_matched_recall(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    horizon = int(cfg["wsts"]["horizon"])
    spd = int(cfg["wsts"]["internal_steps_per_day"])
    eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    wsts_out = Path(cfg["output_dir"])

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
        "\n=== [2] Re-burn FP at Matched Recall & Inside-Scar PR-AUC (WSTS, 5 seeds) ===",
        flush=True,
    )
    per_grid_model: Dict[Tuple[int, str], List[dict]] = {}

    for s in seeds:
        fc_base = build_wsts_model("fc_nca", cfg).to(device)
        fc_base.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "fc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_base.eval()

        fc_weak = build_wsts_model("fc_nca", cfg).to(device)
        fc_weak.load_state_dict(
            torch.load(
                Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
                / f"seed_{s}"
                / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_weak.eval()

        unc = build_wsts_model("unc_nca", cfg).to(device)
        unc.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "unc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unc.eval()

        unet = build_wsts_model("unet", cfg).to(device)
        unet.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "unet" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet.eval()

        # Validation thresholds on 2021 val64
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
        taus = {"persistence": 0.5}
        for mk, pk, mod in (
            ("fc_nca", "fc_nca", fc_base),
            ("fc_nca_weak", "fc_nca", fc_weak),
            ("unc_nca", "unc_nca", unc),
            ("unet_gn", "unet", unet),
        ):
            vp, _, _, _, _ = predict_wsts_split(
                pk, mod, val64, horizon, spd, eps, device, amp_dtype=torch.bfloat16
            )
            taus[mk], _ = tune_threshold_on_val(vp, vt, vv, thresh_grid)

        for gsize, tds in ((64, test64), (128, test128)):
            bs = 32 if gsize == 64 else 16
            # Predict all models
            preds_map = {}
            f0s_ref = tgts_ref = valids_ref = None
            for mk, pk, mod in (
                ("persistence", "persistence", None),
                ("unet_gn", "unet", unet),
                ("unc_nca", "unc_nca", unc),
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
                preds_map[mk] = tp
                if f0s_ref is None:
                    f0s_ref, tgts_ref, valids_ref = f0s, tt, tv

            # Evaluate every model at its standard val threshold + Inside-Scar PR-AUC
            base_recall_s = None
            for mk in ("persistence", "unet_gn", "unc_nca", "fc_nca", "fc_nca_weak"):
                tp = preds_map[mk]
                th = taus[mk]
                ov = compute_masked_binary_metrics(
                    tp, tgts_ref, valids_ref, threshold=th
                )
                pr = _compute_masked_pr(tp, tgts_ref, valids_ref, threshold=th)
                rb = compute_multiday_reburn_metrics(
                    tp, f0s_ref, tgts_ref, valids_ref, threshold=th
                )
                sc = _compute_inside_scar_prauc(tp, f0s_ref, tgts_ref, valids_ref)
                if mk == "fc_nca":
                    base_recall_s = pr["recall"]
                per_grid_model.setdefault((gsize, mk), []).append(
                    {
                        "threshold": th,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                        "inside_scar_pr_auc": sc["inside_scar_pr_auc"],
                        "inside_scar_base_rate": sc["inside_scar_base_rate"],
                    }
                )

            # Matched-recall evaluation for fc_nca_weak matching fc_nca's exact per-seed recall
            tp_w = preds_map["fc_nca_weak"]
            th_match = _find_threshold_for_recall(
                tp_w, tgts_ref, valids_ref, base_recall_s
            )
            ov_m = compute_masked_binary_metrics(
                tp_w, tgts_ref, valids_ref, threshold=th_match
            )
            pr_m = _compute_masked_pr(tp_w, tgts_ref, valids_ref, threshold=th_match)
            rb_m = compute_multiday_reburn_metrics(
                tp_w, f0s_ref, tgts_ref, valids_ref, threshold=th_match
            )
            sc_m = _compute_inside_scar_prauc(tp_w, f0s_ref, tgts_ref, valids_ref)
            per_grid_model.setdefault((gsize, "fc_nca_weak_matched_recall"), []).append(
                {
                    "threshold": th_match,
                    "pr_auc": ov_m["pr_auc"],
                    "f1": ov_m["f1"],
                    "iou": ov_m["iou"],
                    "precision": pr_m["precision"],
                    "recall": pr_m["recall"],
                    "reburn_fp_pct": 100.0 * rb_m["reburn_rate"],
                    "inside_scar_pr_auc": sc_m["inside_scar_pr_auc"],
                    "inside_scar_base_rate": sc_m["inside_scar_base_rate"],
                }
            )

    order = (
        ("persistence", "Persistence"),
        ("unet_gn", "2D U-Net (GN)"),
        ("unc_nca", "Unconstrained NCA"),
        ("fc_nca", "FC-NCA (Baseline)"),
        ("fc_nca_weak", "FC-NCA + Weak Fuel (val-thresh)"),
        ("fc_nca_weak_matched_recall", "FC-NCA + Weak Fuel (matched recall)"),
    )
    rows = []
    for gsize in (64, 128):
        print(
            f"\n--- WSTS {gsize}x{gsize} Matched-Recall Re-burn & Inside-Scar PR-AUC ---",
            flush=True,
        )
        for mk, disp in order:
            runs = per_grid_model[(gsize, mk)]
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
                "inside_scar_base_rate",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            rows.append(row)
            print(
                f"  {disp:36s} | thr={row['threshold_mean']:.3f} | Rec={row['recall_mean']:.3f}±{row['recall_std']:.3f} "
                f"Prec={row['precision_mean']:.3f}±{row['precision_std']:.3f} | F1={row['f1_mean']:.3f} IoU={row['iou_mean']:.3f} | "
                f"Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}% | "
                f"Scar PR-AUC={row['inside_scar_pr_auc_mean']:.3f}±{row['inside_scar_pr_auc_std']:.3f} "
                f"(base={row['inside_scar_base_rate_mean']:.3f})",
                flush=True,
            )
    _write_csv(OUT_DIR / "reburn_matched_recall.csv", rows)


# =============================================================================
# 3. Stronger WSTS U-Net Baselines: Native 128x128 GN U-Net & 64x64 No-Norm U-Net
# =============================================================================


def _train_wsts_unet_variant(
    cfg: dict,
    train_ds: WildfireSpreadTSDataset,
    val_ds: WildfireSpreadTSDataset,
    device: torch.device,
    seed: int,
    variant_name: str,
    norm_type: str,
    batch_size: int,
    grad_accum: int,
    skip_existing: bool = True,
) -> Path:
    ckpt_dir = CKPT_DIR / variant_name / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(
            f"[WSTS {variant_name} seed={seed}] skipping existing {best_path}",
            flush=True,
        )
        return best_path

    set_seed(seed)
    uc = cfg["models"]["unet"]
    model = WildfireUNet(
        in_channels=int(uc["in_channels"]),
        base_channels=int(uc["base_channels"]),
        num_groups=int(uc["num_groups"]),
        out_channels=int(uc.get("out_channels", 1)),
        norm_type=norm_type,
    ).to(device)
    n_params = model.count_parameters()

    wcfg = cfg["wsts"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    horizon = int(wcfg["horizon"])
    spd = int(wcfg["internal_steps_per_day"])
    epochs = int(tcfg["epochs"])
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

    best_val_prauc = -1.0
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader):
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
                loss_scaled = loss / float(grad_accum)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in {variant_name} seed={seed} ep={epoch + 1}"
                )
            loss_scaled.backward()
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            ep_loss += parts["total"]
            n_batches += 1

        scheduler.step()
        should_val = ((epoch + 1) % 3 == 0) or (epoch == epochs - 1) or (epoch == 0)
        if should_val:
            val_bs = 16 if val_ds.crop_size == 128 else 32
            vp, _, vt, vv, _ = predict_wsts_split(
                "unet",
                model,
                val_ds,
                horizon,
                spd,
                viol_eps,
                device,
                batch_size=val_bs,
                amp_dtype=amp_dtype,
            )
            tau, val_m = tune_threshold_on_val(vp, vt, vv, ecfg["threshold_grid"])
            if val_m["pr_auc"] > best_val_prauc:
                best_val_prauc = val_m["pr_auc"]
                torch.save(
                    {
                        "model_name": variant_name,
                        "norm_type": norm_type,
                        "train_crop": train_ds.crop_size,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "val_metrics": val_m,
                        "val_threshold": tau,
                        "epoch": epoch + 1,
                        "param_count": n_params,
                    },
                    best_path,
                )
            if (epoch + 1) in (1, 15, epochs):
                print(
                    f"[WSTS {variant_name:16s} seed={seed}] ep {epoch + 1:02d}/{epochs} | "
                    f"loss={ep_loss / max(1, n_batches):.4f} | val_prauc={val_m['pr_auc']:.4f} "
                    f"val_f1={val_m['f1']:.4f} (tau={tau:.2f})",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> {variant_name} seed={seed} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val PR-AUC={best_val_prauc:.4f}",
        flush=True,
    )
    return best_path


def run_wsts_strong_unet(device: torch.device, skip_existing: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    wcfg = cfg["wsts"]
    horizon = int(wcfg["horizon"])
    spd = int(wcfg["internal_steps_per_day"])
    seeds = [int(s) for s in cfg["seeds"]]
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    amp_dtype = torch.bfloat16
    wsts_data = Path(cfg["data_dir"])
    wsts_out = Path(cfg["output_dir"])

    train_ds64 = WildfireSpreadTSDataset(
        "train",
        data_dir=wsts_data,
        crop_size=64,
        random_crop=True,
        jitter_radius=int(wcfg.get("train_jitter_radius", 8)),
    )
    val_ds64 = WildfireSpreadTSDataset(
        "val", data_dir=wsts_data, crop_size=64, random_crop=False
    )
    test_ds64 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=64, random_crop=False
    )

    train_ds128 = WildfireSpreadTSDataset(
        "train", data_dir=wsts_data, crop_size=128, random_crop=False
    )
    val_ds128 = WildfireSpreadTSDataset(
        "val", data_dir=wsts_data, crop_size=128, random_crop=False
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test", data_dir=wsts_data, crop_size=128, random_crop=False
    )

    print(
        f"\n=== [3A] Training Native 128x128 2D U-Net (GroupNorm, 5 seeds: {seeds}) ===",
        flush=True,
    )
    for s in seeds:
        _train_wsts_unet_variant(
            cfg,
            train_ds128,
            val_ds128,
            device,
            seed=s,
            variant_name="unet_native128",
            norm_type="group",
            batch_size=8,
            grad_accum=2,
            skip_existing=skip_existing,
        )

    print(
        f"\n=== [3B] Training 64x64 2D U-Net (No-Norm, 5 seeds: {seeds}) ===",
        flush=True,
    )
    for s in seeds:
        _train_wsts_unet_variant(
            cfg,
            train_ds64,
            val_ds64,
            device,
            seed=s,
            variant_name="unet_nonorm",
            norm_type="none",
            batch_size=16,
            grad_accum=1,
            skip_existing=skip_existing,
        )

    # Evaluate all models cleanly on 64x64 and 128x128 + fire-level paired tests
    uc = cfg["models"]["unet"]
    per_runs: Dict[Tuple[int, str], List[dict]] = {}
    fire_scores: Dict[Tuple[int, str], List[Dict[int, Dict[str, float]]]] = {}

    for s in seeds:
        fc_base = build_wsts_model("fc_nca", cfg).to(device)
        fc_base.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "fc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_base.eval()

        fc_weak = build_wsts_model("fc_nca", cfg).to(device)
        fc_weak.load_state_dict(
            torch.load(
                Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
                / f"seed_{s}"
                / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_weak.eval()

        unet_gn64 = build_wsts_model("unet", cfg).to(device)
        unet_gn64.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "unet" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet_gn64.eval()

        unet_nonorm = WildfireUNet(
            in_channels=int(uc["in_channels"]),
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            out_channels=int(uc.get("out_channels", 1)),
            norm_type="none",
        ).to(device)
        unet_nonorm.load_state_dict(
            torch.load(
                CKPT_DIR / "unet_nonorm" / f"seed_{s}" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet_nonorm.eval()

        unet_nat128 = WildfireUNet(
            in_channels=int(uc["in_channels"]),
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            out_channels=int(uc.get("out_channels", 1)),
            norm_type="group",
        ).to(device)
        unet_nat128.load_state_dict(
            torch.load(
                CKPT_DIR / "unet_native128" / f"seed_{s}" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet_nat128.eval()

        # Validation thresholds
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
        taus = {}
        for mkey, pkey, mod in (
            ("fc_nca", "fc_nca", fc_base),
            ("fc_nca_weak", "fc_nca", fc_weak),
            ("unet_gn64", "unet", unet_gn64),
            ("unet_nonorm", "unet", unet_nonorm),
        ):
            vp, _, _, _, _ = predict_wsts_split(
                pkey, mod, val_ds64, horizon, spd, viol_eps, device, amp_dtype=amp_dtype
            )
            taus[mkey], _ = tune_threshold_on_val(vp, vt64, vv64, thresh_grid)

        vp128, _, vt128, vv128, _ = predict_wsts_split(
            "unet",
            unet_nat128,
            val_ds128,
            horizon,
            spd,
            viol_eps,
            device,
            batch_size=16,
            amp_dtype=amp_dtype,
        )
        taus["unet_native128"], _ = tune_threshold_on_val(
            vp128, vt128, vv128, thresh_grid
        )

        for gsize, tds in ((64, test_ds64), (128, test_ds128)):
            bs = 32 if gsize == 64 else 16
            g_models = [
                ("fc_nca", "fc_nca", fc_base, taus["fc_nca"]),
                ("fc_nca_weak", "fc_nca", fc_weak, taus["fc_nca_weak"]),
                ("unet_gn64", "unet", unet_gn64, taus["unet_gn64"]),
                ("unet_nonorm", "unet", unet_nonorm, taus["unet_nonorm"]),
            ]
            if gsize == 128:
                g_models.append(
                    ("unet_native128", "unet", unet_nat128, taus["unet_native128"])
                )
            for mkey, pkey, mod, th in g_models:
                tp, f0s, tt, tv, _ = predict_wsts_split(
                    pkey,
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
                per_runs.setdefault((gsize, mkey), []).append(
                    {
                        "seed": s,
                        "param_count": mod.count_parameters(),
                        "val_threshold": th,
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "precision": pr["precision"],
                        "recall": pr["recall"],
                        "reburn_fp_pct": 100.0 * rb["reburn_rate"],
                    }
                )
                fire_scores.setdefault((gsize, mkey), []).append(
                    group_metrics(tp, tt, tv, tds.fire_idx, threshold=th)
                )

    disp_map = {
        "fc_nca": "FC-NCA (Baseline, 64-trained)",
        "fc_nca_weak": "FC-NCA + Weak Fuel (64-trained)",
        "unet_gn64": "2D U-Net (GN, 64-trained)",
        "unet_nonorm": "2D U-Net (No-Norm, 64-trained)",
        "unet_native128": "2D U-Net (GN, Native 128-trained)",
    }
    summary_rows = []
    for gsize in (64, 128):
        print(
            f"\n--- WSTS {gsize}x{gsize} Strong U-Net Comparison (5 seeds) ---",
            flush=True,
        )
        mkeys = ["fc_nca", "fc_nca_weak", "unet_gn64", "unet_nonorm"] + (
            ["unet_native128"] if gsize == 128 else []
        )
        for mk in mkeys:
            runs = per_runs[(gsize, mk)]
            row = {
                "grid_size": gsize,
                "model": mk,
                "display_name": disp_map[mk],
                "n_seeds": len(runs),
                "param_count": runs[0]["param_count"],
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
            summary_rows.append(row)
            print(
                f"  {disp_map[mk]:34s} ({row['param_count']:7d}) | "
                f"PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
                f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
                f"Prec={row['precision_mean']:.3f} Rec={row['recall_mean']:.3f} | "
                f"Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}%",
                flush=True,
            )
    _write_csv(OUT_DIR / "wsts_strong_unet.csv", summary_rows)

    all_sig = []
    for gsize in (64, 128):
        comps = [("fc_nca", "unet_nonorm"), ("fc_nca_weak", "unet_nonorm")]
        if gsize == 128:
            comps.extend(
                [("fc_nca", "unet_native128"), ("fc_nca_weak", "unet_native128")]
            )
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
    _write_csv(OUT_DIR / "wsts_strong_unet_sig.csv", all_sig, fieldnames=sig_cols)
    print(
        "\n--- Fire-Level Paired Significance (N=25, Strong U-Net Baselines) ---",
        flush=True,
    )
    for r in all_sig:
        print(
            f"  {r['grid_size']:3d}x{r['grid_size']:3d} | {r['model']:11s} vs {r['baseline']:14s} | "
            f"{r['metric']:6s} | diff={r['mean_diff']:+.4f} 95%CI=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4f} wins={r['wins']}/{r['n']}",
            flush=True,
        )


# =============================================================================
# 4. Scar-Gated Hybrid FC-NCA on Misspecified Simulator (3 Seeds: 42-44)
# =============================================================================


def _train_hybrid_misspec_seed(
    cfg: dict,
    train_ds: MisspecifiedWildfireDataset,
    val_ds: MisspecifiedWildfireDataset,
    save_dir: Path,
    device: torch.device,
    seed: int,
    skip_existing: bool = True,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(f"[misspec hybrid seed={seed}] skipping existing {best_path}", flush=True)
        return best_path

    set_seed(seed)
    nc = cfg["models"]["fc_nca"]
    model = ScarGatedHybridNCA(
        static_channels=4,
        hidden_channels=int(nc["hidden_channels"]),
        hidden_dims=nc["hidden_dims"],
        fire_eps=float(nc["fire_eps"]),
        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        u_scar=0.25,
    ).to(device)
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
                f_pred, u_pred = model.rollout(static, f0, u0, steps=k_steps)
                loss, _ = criterion(f_pred, u_pred, f_tgt, u_tgt)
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
                torch.save(
                    {
                        "model_name": "fc_nca_hybrid",
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "epoch": epoch + 1,
                        "val_metrics": val_m,
                        "param_count": n_params,
                    },
                    best_path,
                )
            if (epoch + 1) in (1, 45, epochs):
                print(
                    f"[misspec hybrid seed={seed}] ep {epoch + 1:02d}/{epochs} (k={k_steps:2d}) | "
                    f"loss={ep_loss / max(1, n_b):.4f} | val_iou={val_m['iou']:.4f}",
                    flush=True,
                )
    dt = time.perf_counter() - t0
    vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> fc_nca_hybrid seed={seed} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val IoU={best_val_iou:.4f}",
        flush=True,
    )
    return best_path


@torch.no_grad()
def _measure_unburned_spontaneous_ignition(
    model: nn.Module, test_ds, steps: int, thr: float, device: torch.device
) -> float:
    """Fraction of zero-fire unburned synthetic maps that spontaneously ignite (must be 0.00% for Hybrid FC-NCA)."""
    model.eval()
    static = torch.stack(
        [test_ds.get_episode(i).static for i in range(len(test_ds))]
    ).to(device)
    u0 = torch.stack([test_ds.get_episode(i).fuel[0] for i in range(len(test_ds))]).to(
        device
    )
    # Zero out fire everywhere and test on unburned fuel (u0 >= 0.25 or bare rock u0 == 0)
    f0 = torch.zeros_like(u0)
    fp, _ = model.rollout(static, f0, u0, steps=steps)
    return 100.0 * float((fp > 1e-4).float().mean().item())


def run_hybrid_misspec(device: torch.device, skip_existing: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    mc = MisspecifiedConfig()
    dcfg = cfg["data"]
    seeds = [int(s) for s in cfg["seeds"]]
    eps = float(cfg["evaluation"]["violation_eps"])
    thr = float(cfg["evaluation"]["fire_threshold"])

    train_m = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=mc,
        device=device,
    )
    val_m = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=64,
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=mc,
        device=device,
    )
    test_m = MisspecifiedWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        misspec_config=mc,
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

    print(
        "\n=== [4] Scar-Gated Hybrid FC-NCA on Misspecified Simulator (3 seeds) ===",
        flush=True,
    )
    for s in seeds:
        _train_hybrid_misspec_seed(
            cfg,
            train_m,
            val_m,
            save_dir=CKPT_DIR / "misspec_hybrid" / f"seed_{s}",
            device=device,
            seed=s,
            skip_existing=skip_existing,
        )

    nc = cfg["models"]["fc_nca"]
    uc = cfg["models"]["unet"]
    rebuttal_misspec_dir = Path("outputs/rebuttal/checkpoints/misspec")

    specs = (
        ("fc_nca", "FC-NCA (Strict)"),
        ("fc_nca_hybrid", "Scar-Gated Hybrid FC-NCA"),
        ("unc_nca", "Unconstrained NCA"),
        ("unc_nca_pinn", "Unconstrained NCA + Soft-Penalty (lam=1.0)"),
        ("unet", "2D U-Net (GroupNorm)"),
    )
    rows = []
    for key, disp in specs:
        runs = []
        for s in seeds:
            if key == "fc_nca_hybrid":
                mod = ScarGatedHybridNCA(
                    static_channels=4,
                    hidden_channels=int(nc["hidden_channels"]),
                    hidden_dims=nc["hidden_dims"],
                    fire_eps=float(nc["fire_eps"]),
                    hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                    u_scar=0.25,
                ).to(device)
                ckpt = CKPT_DIR / "misspec_hybrid" / f"seed_{s}" / "best.pt"
            elif key == "fc_nca":
                mod = FuelConservingNCA(
                    hidden_channels=int(nc["hidden_channels"]),
                    hidden_dims=nc["hidden_dims"],
                    use_physics_constraint=True,
                    fire_eps=float(nc["fire_eps"]),
                    hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                ).to(device)
                ckpt = rebuttal_misspec_dir / f"seed_{s}" / "fc_nca" / "best.pt"
            elif key in ("unc_nca", "unc_nca_pinn"):
                mod = FuelConservingNCA(
                    hidden_channels=int(nc["hidden_channels"]),
                    hidden_dims=nc["hidden_dims"],
                    use_physics_constraint=False,
                    fire_eps=float(nc["fire_eps"]),
                    hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                ).to(device)
                ckpt = rebuttal_misspec_dir / f"seed_{s}" / key / "best.pt"
            else:
                mod = WildfireUNet(
                    base_channels=int(uc["base_channels"]),
                    num_groups=int(uc["num_groups"]),
                    norm_type="group",
                ).to(device)
                ckpt = rebuttal_misspec_dir / f"seed_{s}" / "unet" / "best.pt"
            mod.load_state_dict(
                torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]
            )
            mod.eval()
            ev = eval_split(mod, test_m, 32, cfg, device, batch_size=16)
            spont_unburned = _measure_unburned_spontaneous_ignition(
                mod, clean_test64, 32, thr, device
            )
            fb2 = eval_firebreak(mod, scen_w2, cfg, eps)
            fb3 = eval_firebreak(mod, scen_w3, cfg, eps)
            runs.append(
                {
                    "param_count": mod.count_parameters(),
                    "iou_64": ev["iou"],
                    "pr_auc_64": ev["pr_auc"],
                    "neg_fuel_pct": ev["neg_fuel_pct"],
                    "fuel_inc_pct": ev["fuel_inc_pct"],
                    "unburned_spont_ign_pct": spont_unburned,
                    "fb_w2_regrowth_pct": fb2["break_regrowth_pct"],
                    "fb_w3_regrowth_pct": fb3["break_regrowth_pct"],
                    "fb_w2_contain_pct": fb2["containment_pct"],
                    "fb_w3_contain_pct": fb3["containment_pct"],
                }
            )
        row = {
            "model": key,
            "display_name": disp,
            "n_seeds": len(runs),
            "param_count": runs[0]["param_count"],
        }
        for k in (
            "iou_64",
            "pr_auc_64",
            "neg_fuel_pct",
            "fuel_inc_pct",
            "unburned_spont_ign_pct",
            "fb_w2_regrowth_pct",
            "fb_w3_regrowth_pct",
            "fb_w2_contain_pct",
            "fb_w3_contain_pct",
        ):
            m, sd = _mean_std([r[k] for r in runs])
            row[f"{k}_mean"] = m
            row[f"{k}_std"] = sd
        rows.append(row)
        print(
            f"  {disp:44s} ({row['param_count']:6d}) | IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} "
            f"PR-AUC={row['pr_auc_64_mean']:.3f}±{row['pr_auc_64_std']:.3f} | "
            f"NegF={row['neg_fuel_pct_mean']:.2f}% IncF={row['fuel_inc_pct_mean']:.2f}% | "
            f"UnburnSpont={row['unburned_spont_ign_pct_mean']:.2f}% | "
            f"FB-w2/w3 regrow={row['fb_w2_regrowth_pct_mean']:.1f}/{row['fb_w3_regrowth_pct_mean']:.1f}%",
            flush=True,
        )
    _write_csv(OUT_DIR / "hybrid_misspec.csv", rows)


# =============================================================================
# 5.1 WSTS Counterfactual Firebreak Intervention & 5.3 Off-Front Probability Haze
# =============================================================================


def _build_wsts_downwind_firebreak(
    f0_1: torch.Tensor,
    forcing_1: torch.Tensor,
    width: float,
    margin_cells: float = 3.5,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Build a downwind zero-fuel barrier mask on a 128x128 WSTS window using day-0 wind (ch 7, 8)."""
    # Adapt _place_downwind_firebreak: expects static with wx at ch 1, wy at ch 2
    H, W = int(f0_1.shape[-2]), int(f0_1.shape[-1])
    if float(f0_1.max().item()) < 0.5:
        return None
    wx = forcing_1[:, 0, 7:8]  # (1, 1, H, W)
    wy = forcing_1[:, 0, 8:9]
    dummy_static = torch.cat(
        [torch.zeros_like(wx), wx, wy, torch.zeros_like(wx)], dim=1
    )
    spec, protected = _place_downwind_firebreak(
        f0_1, dummy_static, width=float(width), margin_cells=margin_cells
    )
    if float(protected.float().mean().item()) < 0.05:
        return None
    fb_mask = WildfireSimulator.build_firebreak_mask(H, W, spec, device=f0_1.device)
    return fb_mask, protected


@torch.no_grad()
def _rollout_wsts_single(
    model_type: str,
    model: nn.Module,
    forcing: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    horizon: int,
    steps_per_day: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one 5-day WSTS window returning (f_days (1, T, 1, H, W), u_seq (1, T*K, 1, H, W) or None)."""
    use_amp = f0.device.type == "cuda"
    with torch.amp.autocast(
        device_type=f0.device.type, dtype=torch.bfloat16, enabled=use_amp
    ):
        if model_type in ("fc_nca", "unc_nca"):
            f_seq, u_seq = model.rollout(
                forcing,
                f0,
                u0,
                steps=horizon * steps_per_day,
                steps_per_forcing=steps_per_day,
            )
            f_days = f_seq[:, steps_per_day - 1 :: steps_per_day].float()
            return f_days, u_seq.float()
        f_days = model.rollout_fire_probs(forcing, f0, u0, steps=horizon).float()
        return f_days, None


def run_wsts_counterfactual_firebreak(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    horizon = int(cfg["wsts"]["horizon"])
    spd = int(cfg["wsts"]["internal_steps_per_day"])
    eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    wsts_out = Path(cfg["output_dir"])

    val64 = WildfireSpreadTSDataset(
        "val", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    test128 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=128, random_crop=False
    )

    # Precompute downwind firebreak geometries for widths 2 and 3 on all valid 128x128 test windows
    widths = (2, 3)
    geom_by_w: Dict[int, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {
        w: [] for w in widths
    }
    for idx in range(len(test128)):
        item = test128[idx]
        f0_1 = item["f0"].unsqueeze(0).to(device)
        forcing_1 = item["forcing"].unsqueeze(0).to(device)
        for w in widths:
            g = _build_wsts_downwind_firebreak(
                f0_1, forcing_1, width=float(w), margin_cells=3.5
            )
            if g is not None:
                geom_by_w[w].append((idx, g[0].cpu(), g[1].cpu()))

    print(
        f"\n=== [5.1] WSTS 128x128 Counterfactual Firebreak Intervention (5 seeds): "
        f"{ {w: len(geom_by_w[w]) for w in widths} } valid windows ===",
        flush=True,
    )

    per: Dict[Tuple[int, str], List[dict]] = {}
    for s in seeds:
        fc_base = build_wsts_model("fc_nca", cfg).to(device)
        fc_base.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "fc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_base.eval()

        fc_weak = build_wsts_model("fc_nca", cfg).to(device)
        fc_weak.load_state_dict(
            torch.load(
                Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
                / f"seed_{s}"
                / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        fc_weak.eval()

        unc = build_wsts_model("unc_nca", cfg).to(device)
        unc.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "unc_nca" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unc.eval()

        unet = build_wsts_model("unet", cfg).to(device)
        unet.load_state_dict(
            torch.load(
                wsts_out / "checkpoints" / f"seed_{s}" / "unet" / "best.pt",
                map_location=device,
                weights_only=False,
            )["state_dict"]
        )
        unet.eval()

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
            ("unc_nca", "unc_nca", unc),
            ("unet_gn", "unet", unet),
        ):
            vp, _, _, _, _ = predict_wsts_split(
                pk, mod, val64, horizon, spd, eps, device, amp_dtype=torch.bfloat16
            )
            taus[mk], _ = tune_threshold_on_val(vp, vt, vv, thresh_grid)

        for mk, pk, mod in (
            ("fc_nca", "fc_nca", fc_base),
            ("fc_nca_weak", "fc_nca", fc_weak),
            ("unc_nca", "unc_nca", unc),
            ("unet_gn", "unet", unet),
        ):
            th = taus[mk]
            for w in widths:
                breach_all = []
                breach_active = []
                bleed_all = []
                bleed_active = []
                regrow_list = []
                for idx, fb_cpu, prot_cpu in geom_by_w[w]:
                    item = test128[idx]
                    forcing = item["forcing"].unsqueeze(0).to(device)
                    f0 = item["f0"].unsqueeze(0).to(device)
                    u0 = item["u0"].unsqueeze(0).to(device)
                    fb = fb_cpu.to(device)
                    prot = prot_cpu.to(device)

                    # Unblocked rollout (to identify windows that actually reach protected zone)
                    f_unblk, _ = _rollout_wsts_single(
                        pk, mod, forcing, f0, u0, horizon, spd
                    )
                    unblk_hit = (
                        int(((f_unblk.max(dim=1).values >= th) & prot).sum().item()) > 0
                    )

                    # Counterfactual zero-fuel + non-burnable landcover firebreak at t=0
                    u0_fb = torch.where(fb, torch.zeros_like(u0), u0)
                    f0_fb = torch.where(fb, torch.zeros_like(f0), f0)
                    forcing_fb = forcing.clone()
                    fb_ch = fb.expand(1, horizon, 1, 128, 128)
                    # static_topo ch 4=forest, 5=shrub_grass, 6=nonburn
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

                    f_blk, u_blk = _rollout_wsts_single(
                        pk, mod, forcing_fb, f0_fb, u0_fb, horizon, spd
                    )
                    n_bleed = int(((f_blk.max(dim=1).values >= th) & prot).sum().item())
                    breached = float(n_bleed > 0)
                    breach_all.append(breached)
                    bleed_all.append(float(n_bleed))
                    if unblk_hit:
                        breach_active.append(breached)
                        bleed_active.append(float(n_bleed))
                    if u_blk is not None:
                        in_fb = fb.unsqueeze(1).expand_as(u_blk)
                        regrow_list.append(
                            100.0 * float((u_blk[in_fb] > eps).float().mean().item())
                        )

                per.setdefault((w, mk), []).append(
                    {
                        "n_windows": len(breach_all),
                        "n_active_windows": len(breach_active),
                        "breach_rate_all_pct": 100.0 * float(np.mean(breach_all)),
                        "breach_rate_active_pct": 100.0 * float(np.mean(breach_active))
                        if breach_active
                        else 0.0,
                        "mean_bleed_cells_all": float(np.mean(bleed_all)),
                        "mean_bleed_cells_active": float(np.mean(bleed_active))
                        if bleed_active
                        else 0.0,
                        "strip_regrowth_pct": float(np.mean(regrow_list))
                        if regrow_list
                        else None,
                    }
                )

    disp = {
        "fc_nca": "FC-NCA (Baseline)",
        "fc_nca_weak": "FC-NCA + Weak Fuel (lam=1.0)",
        "unc_nca": "Unconstrained NCA",
        "unet_gn": "2D U-Net (GroupNorm)",
    }
    rows = []
    for w in widths:
        print(f"\n--- WSTS 128x128 Firebreak Width = {w} (5 seeds) ---", flush=True)
        for mk in ("fc_nca", "fc_nca_weak", "unc_nca", "unet_gn"):
            runs = per[(w, mk)]
            row = {
                "width": w,
                "model": mk,
                "display_name": disp[mk],
                "n_seeds": len(runs),
                "n_windows": runs[0]["n_windows"],
            }
            for k in (
                "n_active_windows",
                "breach_rate_all_pct",
                "breach_rate_active_pct",
                "mean_bleed_cells_all",
                "mean_bleed_cells_active",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            reg = [
                r["strip_regrowth_pct"]
                for r in runs
                if r["strip_regrowth_pct"] is not None
            ]
            if reg:
                m, sd = _mean_std(reg)
                row["strip_regrowth_pct_mean"] = m
                row["strip_regrowth_pct_std"] = sd
                reg_str = f"{m:.2f}±{sd:.2f}%"
            else:
                row["strip_regrowth_pct_mean"] = None
                row["strip_regrowth_pct_std"] = None
                reg_str = "N/A"
            rows.append(row)
            print(
                f"  {disp[mk]:30s} | breach(all)={row['breach_rate_all_pct_mean']:5.1f}±{row['breach_rate_all_pct_std']:4.1f}% "
                f"breach(active, n={row['n_active_windows_mean']:.0f})={row['breach_rate_active_pct_mean']:5.1f}±{row['breach_rate_active_pct_std']:4.1f}% | "
                f"bleed(active)={row['mean_bleed_cells_active_mean']:6.1f} | regrowth={reg_str}",
                flush=True,
            )
    _write_csv(OUT_DIR / "wsts_counterfactual_firebreak.csv", rows)


@torch.no_grad()
def _haze_stats(
    probs: torch.Tensor, mask: torch.Tensor, tau: float
) -> Dict[str, float]:
    sel = probs[mask].float()
    if sel.numel() == 0:
        return {
            "mean_prob": 0.0,
            "frac_gt_0p01_pct": 0.0,
            "frac_ge_tau_pct": 0.0,
            "fp_prob_mass_per_sample": 0.0,
        }
    n_samples = int(probs.shape[0])
    return {
        "mean_prob": float(sel.mean().item()),
        "frac_gt_0p01_pct": 100.0 * float((sel > 0.01).float().mean().item()),
        "frac_ge_tau_pct": 100.0 * float((sel >= tau).float().mean().item()),
        "fp_prob_mass_per_sample": float(sel.sum().item()) / float(n_samples),
    }


def run_probability_haze(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, dict] = {"ndws": {}, "wsts_64": {}, "wsts_128": {}}

    # --- NDWS Off-Front Probability Haze (3 seeds) ---
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        ncfg = yaml.safe_load(f)
    n_seeds = [int(s) for s in ncfg["seeds"]]
    n_clip = ncfg["ndws"]["clip_bounds"]
    n_val = NDWSDataset("eval", data_dir=ncfg["data_dir"], clip_bounds=n_clip)
    n_test = NDWSDataset("test", data_dir=ncfg["data_dir"], clip_bounds=n_clip)
    n_eps = float(ncfg["evaluation"]["violation_eps"])
    n_grid = [float(t) for t in ncfg["evaluation"]["threshold_grid"]]

    f0_n = n_test.f0.float()
    v_tgt_n = n_test.target_valid.bool()
    neg_tgt_n = (n_test.target_fire < 0.5) & v_tgt_n
    outside_3x3_n = (
        F.max_pool2d(f0_n, kernel_size=3, stride=1, padding=1) <= 0.5
    ) & neg_tgt_n
    outside_k8_n = (
        F.max_pool2d(f0_n, kernel_size=17, stride=1, padding=8) <= 0.5
    ) & v_tgt_n
    outside_k32_n = (
        F.max_pool2d(f0_n, kernel_size=65, stride=1, padding=32) <= 0.5
    ) & v_tgt_n

    ndws_models = [
        (
            "fc_nca_k8",
            "fc_nca",
            8,
            Path(ncfg["output_dir"])
            / "checkpoints"
            / "seed_{s}"
            / "fc_nca"
            / "best.pt",
            outside_k8_n,
        ),
        (
            "unc_nca_k8",
            "unc_nca",
            8,
            Path(ncfg["output_dir"])
            / "checkpoints"
            / "seed_{s}"
            / "unc_nca"
            / "best.pt",
            outside_k8_n,
        ),
        (
            "unet",
            "unet",
            8,
            Path(ncfg["output_dir"]) / "checkpoints" / "seed_{s}" / "unet" / "best.pt",
            outside_k8_n,
        ),
        (
            "fc_nca_k32",
            "fc_nca",
            32,
            Path("outputs/rebuttal/checkpoints/ndws_k32") / "seed_{s}" / "best.pt",
            outside_k32_n,
        ),
    ]
    # Include unc_nca_k32 if already trained
    if all(
        (CKPT_DIR / "ndws_unc_k32" / f"seed_{s}" / "best.pt").exists() for s in n_seeds
    ):
        ndws_models.append(
            (
                "unc_nca_k32",
                "unc_nca",
                32,
                CKPT_DIR / "ndws_unc_k32" / "seed_{s}" / "best.pt",
                outside_k32_n,
            )
        )

    print("\n=== [5.3] Off-Front Probability Haze Measurement ===", flush=True)
    for mkey, bkey, K, ckpt_tpl, cone_mask in ndws_models:
        r_cone, r_nb = [], []
        for s in n_seeds:
            mod = build_ndws_model(bkey, ncfg).to(device)
            mod.load_state_dict(
                torch.load(
                    Path(str(ckpt_tpl).format(s=s)),
                    map_location=device,
                    weights_only=False,
                )["state_dict"]
            )
            mod.eval()
            vp, _ = predict_ndws_split(
                bkey, mod, n_val, K, n_eps, device, amp_dtype=torch.bfloat16
            )
            th_val, _ = tune_threshold_on_val(
                vp, n_val.target_fire.float(), n_val.target_valid, n_grid
            )
            tp, _ = predict_ndws_split(
                bkey, mod, n_test, K, n_eps, device, amp_dtype=torch.bfloat16
            )
            r_cone.append(_haze_stats(tp, cone_mask, th_val))
            r_nb.append(_haze_stats(tp, outside_3x3_n, th_val))
        agg_cone = {
            f"{k}_{st}": v
            for k in r_cone[0]
            for st, v in zip(("mean", "std"), _mean_std([r[k] for r in r_cone]))
        }
        agg_nb = {
            f"{k}_{st}": v
            for k in r_nb[0]
            for st, v in zip(("mean", "std"), _mean_std([r[k] for r in r_nb]))
        }
        out["ndws"][mkey] = {
            "K": K,
            "outside_K_cone_all_valid": agg_cone,
            "outside_3x3_neg_valid": agg_nb,
        }
        print(
            f"  NDWS {mkey:12s} | outside K={K:2d} cone: mean_p={agg_cone['mean_prob_mean']:.5f} "
            f"(>0.01: {agg_cone['frac_gt_0p01_pct_mean']:.2f}%, FP mass={agg_cone['fp_prob_mass_per_sample_mean']:.2f}/chip) | "
            f"outside 3x3 neg: mean_p={agg_nb['mean_prob_mean']:.5f} (FP mass={agg_nb['fp_prob_mass_per_sample_mean']:.2f}/chip)",
            flush=True,
        )

    # --- WSTS Off-Front Probability Haze (64x64 & 128x128, 5 seeds) ---
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        wcfg = yaml.safe_load(f)
    w_seeds = [int(s) for s in wcfg["seeds"]]
    horizon = int(wcfg["wsts"]["horizon"])
    spd = int(wcfg["wsts"]["internal_steps_per_day"])
    w_eps = float(wcfg["evaluation"]["violation_eps"])
    w_grid = [float(t) for t in wcfg["evaluation"]["threshold_grid"]]
    wsts_out = Path(wcfg["output_dir"])
    val64 = WildfireSpreadTSDataset(
        "val", data_dir=wcfg["data_dir"], crop_size=64, random_crop=False
    )
    test64 = WildfireSpreadTSDataset(
        "test", data_dir=wcfg["data_dir"], crop_size=64, random_crop=False
    )
    test128 = WildfireSpreadTSDataset(
        "test", data_dir=wcfg["data_dir"], crop_size=128, random_crop=False
    )

    wsts_models = (
        (
            "fc_nca",
            "fc_nca",
            wsts_out / "checkpoints" / "seed_{s}" / "fc_nca" / "best.pt",
        ),
        (
            "fc_nca_weak",
            "fc_nca",
            Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
            / "seed_{s}"
            / "best.pt",
        ),
        (
            "unc_nca",
            "unc_nca",
            wsts_out / "checkpoints" / "seed_{s}" / "unc_nca" / "best.pt",
        ),
        ("unet_gn", "unet", wsts_out / "checkpoints" / "seed_{s}" / "unet" / "best.pt"),
    )
    for gsize, tds in ((64, test64), (128, test128)):
        bs = 32 if gsize == 64 else 16
        # Precompute f0, targets, valid, and masks once
        _, f0s, tgts, valids, _ = predict_wsts_split(
            "persistence", None, tds, horizon, spd, w_eps, device, batch_size=bs
        )
        neg_mask = (tgts < 0.5) & valids.bool()
        nb0 = (
            (F.max_pool2d(f0s.float(), kernel_size=3, stride=1, padding=1) <= 0.5)
            .unsqueeze(1)
            .expand_as(neg_mask)
        )
        outside_3x3_w = nb0 & neg_mask
        # Per-day causal cone exterior: Chebyshev d > 6*(d+1) from f0
        cone_days = []
        for d in range(horizon):
            rad = spd * (d + 1)
            reach = (
                F.max_pool2d(
                    f0s.float(), kernel_size=2 * rad + 1, stride=1, padding=rad
                )
                > 0.5
            )
            cone_days.append((~reach) & valids[:, d].bool())
        outside_cone_w = torch.stack(cone_days, dim=1)

        for mkey, pkey, ckpt_tpl in wsts_models:
            r_cone, r_nb = [], []
            for s in w_seeds:
                mod = build_wsts_model(pkey, wcfg).to(device)
                mod.load_state_dict(
                    torch.load(
                        Path(str(ckpt_tpl).format(s=s)),
                        map_location=device,
                        weights_only=False,
                    )["state_dict"]
                )
                mod.eval()
                vp, _, vt, vv, _ = predict_wsts_split(
                    pkey,
                    mod,
                    val64,
                    horizon,
                    spd,
                    w_eps,
                    device,
                    amp_dtype=torch.bfloat16,
                )
                th_val, _ = tune_threshold_on_val(vp, vt, vv, w_grid)
                tp, _, _, _, _ = predict_wsts_split(
                    pkey,
                    mod,
                    tds,
                    horizon,
                    spd,
                    w_eps,
                    device,
                    batch_size=bs,
                    amp_dtype=torch.bfloat16,
                )
                r_cone.append(_haze_stats(tp, outside_cone_w, th_val))
                r_nb.append(_haze_stats(tp, outside_3x3_w, th_val))
            agg_cone = {
                f"{k}_{st}": v
                for k in r_cone[0]
                for st, v in zip(("mean", "std"), _mean_std([r[k] for r in r_cone]))
            }
            agg_nb = {
                f"{k}_{st}": v
                for k in r_nb[0]
                for st, v in zip(("mean", "std"), _mean_std([r[k] for r in r_nb]))
            }
            out[f"wsts_{gsize}"][mkey] = {
                "outside_6d_cone_all_valid": agg_cone,
                "outside_3x3_neg_valid": agg_nb,
            }
            print(
                f"  WSTS {gsize:3d} {mkey:11s} | outside 6d cone: mean_p={agg_cone['mean_prob_mean']:.5f} "
                f"(>0.01: {agg_cone['frac_gt_0p01_pct_mean']:.2f}%, FP mass={agg_cone['fp_prob_mass_per_sample_mean']:.2f}/win) | "
                f"outside 3x3 neg: mean_p={agg_nb['mean_prob_mean']:.5f} (FP mass={agg_nb['fp_prob_mass_per_sample_mean']:.2f}/win)",
                flush=True,
            )

    (OUT_DIR / "probability_haze.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


# =============================================================================
# 5.2 Unconstrained NCA at K=32 on NDWS (3 seeds) + 5.4 NDWS Paired Significance
# =============================================================================


def _train_ndws_unc_k32_seed(
    cfg: dict,
    train_ds: NDWSDataset,
    val_ds: NDWSDataset,
    device: torch.device,
    seed: int,
    skip_existing: bool = True,
) -> Path:
    ckpt_dir = CKPT_DIR / "ndws_unc_k32" / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    if skip_existing and best_path.exists():
        print(f"[NDWS Unc K=32 seed={seed}] skipping existing {best_path}", flush=True)
        return best_path

    set_seed(seed)
    model = build_ndws_model("unc_nca", cfg).to(device)
    n_params = model.count_parameters()

    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
    viol_eps = float(ecfg["violation_eps"])
    amp_dtype = torch.bfloat16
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

    best_val_prauc = -1.0
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        n_b = 0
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
                    model, static, f0, u0, steps=32, chunk_size=16
                )
                loss, parts = criterion(f_prob, target, v_mask)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss in NDWS Unc K=32 seed={seed} ep={epoch + 1}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            ep_loss += parts["total"]
            n_b += 1

        scheduler.step()
        if ((epoch + 1) % 5 == 0) or (epoch == epochs - 1) or (epoch == 0):
            vp, _ = predict_ndws_split(
                "unc_nca", model, val_ds, 32, viol_eps, device, amp_dtype=amp_dtype
            )
            tau, val_m = tune_threshold_on_val(
                vp, val_targets, val_valid, ecfg["threshold_grid"]
            )
            if val_m["pr_auc"] > best_val_prauc:
                best_val_prauc = val_m["pr_auc"]
                torch.save(
                    {
                        "model_name": "unc_nca_k32",
                        "internal_steps": 32,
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
                f"[NDWS Unc K=32 seed={seed}] ep {epoch + 1:02d}/{epochs} | "
                f"loss={ep_loss / max(1, n_b):.4f} | val_prauc={val_m['pr_auc']:.4f} "
                f"val_f1={val_m['f1']:.4f} (tau={tau:.2f})",
                flush=True,
            )

    dt = time.perf_counter() - t0
    vram = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    print(
        f"  -> NDWS Unc K=32 seed={seed} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val PR-AUC={best_val_prauc:.4f}",
        flush=True,
    )
    return best_path


def _per_chip_ndws_metrics(
    probs: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    threshold: float,
) -> Dict[str, np.ndarray]:
    """Per-chip PR-AUC (NaN when chip has 0 positive target pixels), F1, and IoU across all N chips."""
    N = int(probs.shape[0])
    pr_auc = np.full(N, np.nan, dtype=np.float64)
    f1 = np.zeros(N, dtype=np.float64)
    iou = np.zeros(N, dtype=np.float64)
    p_np = probs.float().cpu().numpy()
    t_np = targets.float().cpu().numpy() >= 0.5
    v_np = valid.bool().cpu().numpy()
    for i in range(N):
        vm = v_np[i]
        if not vm.any():
            continue
        p = p_np[i][vm]
        y = t_np[i][vm]
        pred = p >= threshold
        tp = float(np.logical_and(pred, y).sum())
        fp = float(np.logical_and(pred, ~y).sum())
        fn = float(np.logical_and(~pred, y).sum())
        denom_f1 = 2.0 * tp + fp + fn
        denom_iou = tp + fp + fn
        f1[i] = (2.0 * tp / denom_f1) if denom_f1 > 0 else 1.0
        iou[i] = (tp / denom_iou) if denom_iou > 0 else 1.0
        if y.any():
            pr_auc[i] = float(average_precision_score(y.astype(np.int32), p))
    return {"pr_auc": pr_auc, "f1": f1, "iou": iou}


def run_ndws_unc_k32_and_significance(
    device: torch.device, skip_existing: bool = True
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    clip_bounds = cfg["ndws"]["clip_bounds"]
    seeds = [int(s) for s in cfg["seeds"]]
    viol_eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]

    train_ds = NDWSDataset("train", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    val_ds = NDWSDataset("eval", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    test_ds = NDWSDataset("test", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    subsets, _ = compute_ndws_extended_subsets(test_ds)

    print(
        f"\n=== [5.2] Training NDWS Unconstrained NCA (K=32, seeds={seeds}) ===",
        flush=True,
    )
    for s in seeds:
        _train_ndws_unc_k32_seed(
            cfg, train_ds, val_ds, device, seed=s, skip_existing=skip_existing
        )

    # Evaluate all 5 NDWS models across all distance bands + cache per-chip metrics for significance
    eval_subsets = (
        "overall",
        "local_le_8",
        "nonlocal_gt_8",
        "jump_8_to_16",
        "jump_16_to_32",
        "jump_gt_32",
        "heavy_prev_cloud",
    )
    model_specs = (
        (
            "fc_nca_k8",
            "fc_nca",
            8,
            Path(cfg["output_dir"]) / "checkpoints" / "seed_{s}" / "fc_nca" / "best.pt",
        ),
        (
            "unc_nca_k8",
            "unc_nca",
            8,
            Path(cfg["output_dir"])
            / "checkpoints"
            / "seed_{s}"
            / "unc_nca"
            / "best.pt",
        ),
        (
            "fc_nca_k32",
            "fc_nca",
            32,
            Path("outputs/rebuttal/checkpoints/ndws_k32") / "seed_{s}" / "best.pt",
        ),
        (
            "unc_nca_k32",
            "unc_nca",
            32,
            CKPT_DIR / "ndws_unc_k32" / "seed_{s}" / "best.pt",
        ),
        (
            "unet",
            "unet",
            8,
            Path(cfg["output_dir"]) / "checkpoints" / "seed_{s}" / "unet" / "best.pt",
        ),
    )
    val_t, val_v = val_ds.target_fire.float(), val_ds.target_valid
    test_t, test_v = test_ds.target_fire.float(), test_ds.target_valid

    per_sub: Dict[Tuple[str, str], List[dict]] = {}
    chip_metrics_by_model: Dict[str, List[Dict[str, np.ndarray]]] = {
        m[0]: [] for m in model_specs
    }

    for mkey, bkey, K, ckpt_tpl in model_specs:
        for s in seeds:
            mod = build_ndws_model(bkey, cfg).to(device)
            mod.load_state_dict(
                torch.load(
                    Path(str(ckpt_tpl).format(s=s)),
                    map_location=device,
                    weights_only=False,
                )["state_dict"]
            )
            mod.eval()
            vp, _ = predict_ndws_split(
                bkey, mod, val_ds, K, viol_eps, device, amp_dtype=torch.bfloat16
            )
            th_val, _ = tune_threshold_on_val(vp, val_t, val_v, thresh_grid)
            tp, phys = predict_ndws_split(
                bkey, mod, test_ds, K, viol_eps, device, amp_dtype=torch.bfloat16
            )
            chip_metrics_by_model[mkey].append(
                _per_chip_ndws_metrics(tp, test_t, test_v, th_val)
            )
            for sname in eval_subsets:
                sm = subsets[sname]
                ov = compute_masked_binary_metrics(
                    tp[sm], test_t[sm], test_v[sm], threshold=th_val
                )
                per_sub.setdefault((mkey, sname), []).append(
                    {
                        "pr_auc": ov["pr_auc"],
                        "f1": ov["f1"],
                        "iou": ov["iou"],
                        "neg_fuel_pct": None
                        if phys["neg_fuel_rate"] is None
                        else 100.0 * phys["neg_fuel_rate"],
                        "fuel_inc_pct": None
                        if phys["fuel_increase_rate"] is None
                        else 100.0 * phys["fuel_increase_rate"],
                        "val_threshold": th_val,
                    }
                )

    rows = []
    print(
        "\n--- NDWS Distance-Band Comparison (including Unconstrained NCA K=32, 3 seeds) ---",
        flush=True,
    )
    for sname in eval_subsets:
        print(f"  [{sname} (n={int(subsets[sname].sum())})]", flush=True)
        for mkey, _, K, _ in model_specs:
            runs = per_sub[(mkey, sname)]
            row = {
                "subset": sname,
                "n_chips": int(subsets[sname].sum()),
                "model": mkey,
                "K": K,
                "n_seeds": len(runs),
            }
            for k in ("pr_auc", "f1", "iou", "val_threshold"):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            for pk in ("neg_fuel_pct", "fuel_inc_pct"):
                vals = [r[pk] for r in runs if r[pk] is not None]
                if vals:
                    m, sd = _mean_std(vals)
                    row[f"{pk}_mean"] = m
                    row[f"{pk}_std"] = sd
                else:
                    row[f"{pk}_mean"] = None
                    row[f"{pk}_std"] = None
            rows.append(row)
            nf = (
                "N/A"
                if row["neg_fuel_pct_mean"] is None
                else f"{row['neg_fuel_pct_mean']:.2f}%"
            )
            fi = (
                "N/A"
                if row["fuel_inc_pct_mean"] is None
                else f"{row['fuel_inc_pct_mean']:.2f}%"
            )
            print(
                f"    {mkey:12s} | PR-AUC={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} "
                f"F1={row['f1_mean']:.4f} IoU={row['iou_mean']:.4f} | NegF={nf} IncF={fi}",
                flush=True,
            )
    _write_csv(OUT_DIR / "ndws_unc_k32.csv", rows)

    # Refresh probability_haze.json so unc_nca_k32 is included
    run_probability_haze(device)

    # 5.4 NDWS Paired Chip-Level Significance (note: test.zarr.zip contains no fire/event IDs)
    print(
        "\n=== [5.4] NDWS Paired Chip-Level Statistical Significance (no fire IDs in NDWS metadata) ===",
        flush=True,
    )
    seed_avg: Dict[str, Dict[str, np.ndarray]] = {}
    for mkey, runs in chip_metrics_by_model.items():
        seed_avg[mkey] = {
            mk: np.mean(np.stack([r[mk] for r in runs], axis=0), axis=0)
            for mk in ("pr_auc", "f1", "iou")
        }

    comps = (
        ("fc_nca_k8", "unc_nca_k8"),
        ("fc_nca_k8", "unet"),
        ("fc_nca_k32", "unc_nca_k32"),
        ("fc_nca_k32", "unet"),
        ("fc_nca_k32", "fc_nca_k8"),
    )
    sig_rows = []
    for sname in ("overall", "local_le_8"):
        sm = subsets[sname]
        for m_a, m_b in comps:
            for mk in ("pr_auc", "f1", "iou"):
                va = seed_avg[m_a][mk][sm]
                vb = seed_avg[m_b][mk][sm]
                valid_pair = np.isfinite(va) & np.isfinite(vb)
                a = va[valid_pair]
                b = vb[valid_pair]
                mean_d, lo, hi = paired_bootstrap_ci(a, b, n_resamples=10_000, seed=0)
                pval = paired_wilcoxon_p(a, b)
                wins = int((a > b).sum())
                sig_rows.append(
                    {
                        "subset": sname,
                        "unit": "chip (no fire_id in NDWS zarr metadata)",
                        "n_seeds": len(seeds),
                        "model": m_a,
                        "baseline": m_b,
                        "metric": mk,
                        "n": int(a.size),
                        "mean_model": float(a.mean()),
                        "mean_baseline": float(b.mean()),
                        "mean_diff": mean_d,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "wilcoxon_p": pval,
                        "wins": wins,
                    }
                )
    # Holm adjust across all rows in each subset separately (M=15 per subset) and overall (M=30)
    for sname in ("overall", "local_le_8"):
        idxs = [i for i, r in enumerate(sig_rows) if r["subset"] == sname]
        padj = _holm_adjust([sig_rows[i]["wilcoxon_p"] for i in idxs])
        for i, pa in zip(idxs, padj):
            sig_rows[i]["holm_p_subset"] = pa
    padj_all = _holm_adjust([r["wilcoxon_p"] for r in sig_rows])
    for r, pa in zip(sig_rows, padj_all):
        r["holm_p_all"] = pa

    _write_csv(OUT_DIR / "ndws_significance.csv", sig_rows)
    for r in sig_rows:
        print(
            f"  {r['subset']:10s} | {r['model']:10s} vs {r['baseline']:11s} | {r['metric']:6s} (n={r['n']:4d}) | "
            f"diff={r['mean_diff']:+.4f} 95%CI=[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] "
            f"p={r['wilcoxon_p']:.4g} holm(M=15)={r['holm_p_subset']:.4g} wins={r['wins']}/{r['n']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--task",
        choices=(
            "val_tau",
            "reburn_recall",
            "wsts_strong_unet",
            "hybrid_misspec",
            "diag_firebreak_haze",
            "ndws_unc_k32",
            "all",
        ),
        required=True,
    )
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_existing = not args.no_skip_existing
    print(f"Running rebuttal_round3 --task {args.task} on {device}", flush=True)

    if args.task in ("val_tau", "all"):
        run_val_tau_selection(device)
    if args.task in ("reburn_recall", "all"):
        run_reburn_matched_recall(device)
    if args.task in ("diag_firebreak_haze", "all"):
        run_wsts_counterfactual_firebreak(device)
        run_probability_haze(device)
    if args.task in ("hybrid_misspec", "all"):
        run_hybrid_misspec(device, skip_existing=skip_existing)
    if args.task in ("wsts_strong_unet", "all"):
        run_wsts_strong_unet(device, skip_existing=skip_existing)
    if args.task in ("ndws_unc_k32", "all"):
        run_ndws_unc_k32_and_significance(device, skip_existing=skip_existing)


if __name__ == "__main__":
    main()
