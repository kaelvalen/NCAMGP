"""Multi-seed case-study experiments (mean ± std across trained seeds):
1. Zero-Shot Spatial Generalization (trained on 64x64 -> evaluated on 64x64, 128x128, 256x256).
2. Interactive Firebreak Counterfactual Width Sweep (mid-rollout widths 1, 2, 3 at t=8).
3. Failure Mode: Long-Range Windborne Spotting (5-10 cell downwind ember jumps).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.eval import (
    ALL_MODEL_ORDER,
    MODEL_COLORS,
    MODEL_DISPLAY,
    NEURAL_MODELS,
    _mean_std,
    discover_seeds,
    load_models_for_seed,
    load_rule_based_ca,
    run_model_on_dataset,
)
from src.metrics import (
    benchmark_inference_latency,
    compute_fire_mask_metrics,
    evaluate_rollout_horizons,
)
from src.models import PersistenceBaseline
from src.sim.wildfire import FirebreakSpec, SimulatorConfig, WildfireSimulator


def _render_fire_fuel_rgb(
    fire: np.ndarray,
    fuel: np.ndarray,
    fb_mask: np.ndarray | None = None,
) -> np.ndarray:
    rgb = np.zeros((*fuel.shape, 3), dtype=np.float32)
    u = np.clip(fuel, 0.0, 1.0)
    rgb[..., 0] = 0.14 + 0.16 * u
    rgb[..., 1] = 0.14 + 0.44 * u
    rgb[..., 2] = 0.12 + 0.08 * u

    rgb[fuel < -0.02] = np.array([0.0, 0.85, 1.0], dtype=np.float32)

    if fb_mask is not None:
        rgb[fb_mask] = np.array([0.78, 0.78, 0.82], dtype=np.float32)

    f = np.clip(fire, 0.0, 1.0)
    alpha = np.clip(f * 1.45, 0.0, 1.0)[..., None]
    fire_rgb = np.stack(
        [
            np.clip(0.96 + 0.04 * f, 0.0, 1.0),
            np.clip(0.22 + 0.76 * f, 0.0, 1.0),
            np.clip(0.05 + 0.25 * (f**2), 0.0, 1.0),
        ],
        axis=-1,
    )
    return np.clip((1.0 - alpha) * rgb + alpha * fire_rgb, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Case Study 1: Zero-Shot Spatial Generalization (Multi-Seed)
# ---------------------------------------------------------------------------
def run_zero_shot_scaling(
    seed_models: Dict[int, Dict[str, torch.nn.Module]],
    seeds: Sequence[int],
    cfg: dict,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
) -> List[dict]:
    ccfg = cfg["evaluation"]["case_studies"]
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    sizes = [int(s) for s in ccfg["zero_shot_sizes"]]
    n_eps = int(ccfg["zero_shot_episodes"])
    steps = int(ccfg["zero_shot_steps"])
    fire_thresh = float(cfg["evaluation"]["fire_threshold"])
    dep_thresh = float(cfg["evaluation"]["depleted_fuel_threshold"])
    viol_eps = float(cfg["evaluation"].get("violation_eps", 1.0e-3))

    rows: List[dict] = []
    vis_256: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    first_seed = seeds[0]

    for size in sizes:
        ds = SyntheticWildfireDataset(
            num_episodes=n_eps,
            grid_size=size,
            episode_steps=steps,
            seed_offset=20000 + size * 10,
            sim_config=sim_cfg,
            precompute=True,
            device=device,
        )
        batch_size = 8 if size <= 128 else 4

        for name in ALL_MODEL_ORDER:
            run_seeds = list(seeds) if name in NEURAL_MODELS else [first_seed]
            per_seed_vals: Dict[str, List[float]] = {
                k: []
                for k in (
                    "overall_iou",
                    "overall_f1",
                    "overall_pr_auc",
                    "final_iou",
                    "final_f1",
                    "reburn_rate",
                    "neg_fuel_rate",
                    "neg_fuel_mag_violating",
                    "fuel_increase_rate",
                    "fuel_inc_mag_violating",
                    "fuel_conservation_drift",
                    "latency_ms_per_step",
                )
            }

            for s in run_seeds:
                model = seed_models[s][name]
                fp, up, ft, ut, f0, u0 = run_model_on_dataset(
                    model, ds, steps=steps, device=device, batch_size=batch_size
                )
                ev = evaluate_rollout_horizons(
                    fp,
                    up,
                    ft,
                    ut,
                    f0,
                    u0,
                    horizons=(steps,),
                    fire_threshold=fire_thresh,
                    depleted_fuel_threshold=dep_thresh,
                    violation_eps=viol_eps,
                )
                lat = benchmark_inference_latency(
                    model, grid_size=size, batch_size=1, device=device
                )

                per_seed_vals["overall_iou"].append(ev["overall"]["iou"])
                per_seed_vals["overall_f1"].append(ev["overall"]["f1"])
                per_seed_vals["overall_pr_auc"].append(ev["overall"]["pr_auc"])
                per_seed_vals["final_iou"].append(ev["horizons"][f"t={steps}"]["iou"])
                per_seed_vals["final_f1"].append(ev["horizons"][f"t={steps}"]["f1"])
                per_seed_vals["reburn_rate"].append(ev["physical"]["reburn_rate"])
                per_seed_vals["neg_fuel_rate"].append(ev["physical"]["neg_fuel_rate"])
                per_seed_vals["neg_fuel_mag_violating"].append(
                    ev["physical"]["neg_fuel_mag_violating"]
                )
                per_seed_vals["fuel_increase_rate"].append(
                    ev["physical"]["fuel_increase_rate"]
                )
                per_seed_vals["fuel_inc_mag_violating"].append(
                    ev["physical"]["fuel_inc_mag_violating"]
                )
                per_seed_vals["fuel_conservation_drift"].append(
                    ev["physical"]["fuel_conservation_drift"]
                )
                per_seed_vals["latency_ms_per_step"].append(lat)

                if size == max(sizes) and s == first_seed:
                    if "gt" not in vis_256:
                        vis_256["gt"] = (ft[0, -1, 0].numpy(), ut[0, -1, 0].numpy())
                    if name in NEURAL_MODELS:
                        vis_256[name] = (fp[0, -1, 0].numpy(), up[0, -1, 0].numpy())

            row: dict = {
                "grid_size": size,
                "model": name,
                "display_name": MODEL_DISPLAY[name],
                "n_seeds": len(run_seeds),
            }
            for k, vals in per_seed_vals.items():
                m, sd = _mean_std(vals)
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            rows.append(row)

            print(
                f"[Case 1 | {size:3d}x{size:3d}] {MODEL_DISPLAY[name]:18s} | "
                f"IoU={row['overall_iou_mean']:.4f}±{row['overall_iou_std']:.4f} "
                f"PR-AUC={row['overall_pr_auc_mean']:.4f}±{row['overall_pr_auc_std']:.4f} | "
                f"neg_u={row['neg_fuel_rate_mean'] * 100:5.2f}% u_inc={row['fuel_increase_rate_mean'] * 100:5.2f}% "
                f"drift={row['fuel_conservation_drift_mean'] * 100:5.2f}% | {row['latency_ms_per_step_mean']:.3f} ms"
            )

    with open(
        out_dir / "zero_shot_scaling.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(13.8, 7.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.28)
    handles, labels = [], []

    for idx, (m_key, ylabel) in enumerate(
        [
            ("overall_iou", "Mean IoU (32 steps)"),
            ("overall_pr_auc", "Mean PR-AUC (32 steps)"),
            ("fuel_increase_rate", "Fuel Increase Violation (%)"),
            ("neg_fuel_rate", "Negative Fuel Rate (%)"),
        ]
    ):
        ax = fig.add_subplot(gs[0, idx])
        scale = 100.0 if "rate" in m_key else 1.0
        for name in ("fc_nca", "unc_nca", "unet", "rule_ca"):
            sub = [r for r in rows if r["model"] == name]
            xs = np.array([r["grid_size"] for r in sub])
            ys = np.array([r[f"{m_key}_mean"] * scale for r in sub])
            sd = np.array([r[f"{m_key}_std"] * scale for r in sub])
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.2 if name == "fc_nca" else 1.6,
                label=MODEL_DISPLAY[name],
                color=MODEL_COLORS[name],
            )
            if np.any(sd > 0):
                ax.fill_between(
                    xs,
                    np.maximum(0.0, ys - sd),
                    ys + sd,
                    color=MODEL_COLORS[name],
                    alpha=0.16,
                )
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s}x{s}" for s in sizes], fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()

    vis_order = [
        ("gt", "Ground Truth (256x256)"),
        ("fc_nca", "FC-NCA"),
        ("unc_nca", "Unconstrained NCA"),
        ("unet", "2D U-Net"),
    ]
    for idx, (key, title) in enumerate(vis_order):
        ax = fig.add_subplot(gs[1, idx])
        f_img, u_img = vis_256[key]
        ax.imshow(_render_fire_fuel_rgb(f_img, u_img), interpolation="nearest")
        ax.set_title(f"{title} (t={steps})", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        f"Case Study 1: Zero-Shot Spatial Generalization (Trained on 64x64, mean ± std over {len(seeds)} seeds)",
        fontsize=11.2,
        y=1.00,
    )
    fig.savefig(fig_dir / "case1_zero_shot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# Case Study 2: Interactive Firebreak Counterfactual Width Sweep [1, 2, 3]
# ---------------------------------------------------------------------------
def _place_downwind_firebreak(
    fire_t: torch.Tensor,
    static: torch.Tensor,
    width: float = 3.0,
    margin_cells: float = 3.5,
) -> Tuple[FirebreakSpec, torch.Tensor]:
    """Place a full-span perpendicular firebreak strictly ahead of the advancing fire front."""
    _, _, H, W = fire_t.shape
    f = fire_t[0, 0]
    active = f >= 0.05
    coords = torch.nonzero(active, as_tuple=False).float()
    if coords.numel() == 0:
        cy, cx = H / 2.0, W / 2.0
    else:
        cy = float(coords[:, 0].mean().item())
        cx = float(coords[:, 1].mean().item())

    wx = static[0, 1]
    wy = static[0, 2]
    if active.any():
        mx = float(wx[active].mean().item())
        my = float(wy[active].mean().item())
    else:
        mx = float(wx.mean().item())
        my = float(wy.mean().item())
    mag = math.hypot(mx, my)
    ux, uy = (1.0, 0.0) if mag < 1e-4 else (mx / mag, my / mag)

    if coords.numel() > 0:
        proj = (coords[:, 1] - cx) * ux + (coords[:, 0] - cy) * uy
        front_dist = float(proj.max().item())
    else:
        front_dist = 2.0

    l1_norm = abs(ux) + abs(uy)
    eff_half = 0.5 * width * l1_norm
    offset = front_dist + margin_cells + eff_half
    px = max(6.0, min(W - 7.0, cx + offset * ux))
    py = max(6.0, min(H - 7.0, cy + offset * uy))

    tx, ty = -uy, ux
    span = float(max(H, W)) * 1.5
    spec = FirebreakSpec(
        y0=py - span * ty,
        x0=px - span * tx,
        y1=py + span * ty,
        x1=px + span * tx,
        width=width,
    )

    yy = torch.arange(H, device=fire_t.device, dtype=torch.float32).view(H, 1)
    xx = torch.arange(W, device=fire_t.device, dtype=torch.float32).view(1, W)
    signed_dist = (xx - px) * ux + (yy - py) * uy
    # Strictly past the far edge of the 8-connected firebreak strip.
    protected = (signed_dist > (eff_half + 0.75)).view(1, 1, H, W)
    return spec, protected


@torch.no_grad()
def run_firebreak_counterfactual(
    seed_models: Dict[int, Dict[str, torch.nn.Module]],
    seeds: Sequence[int],
    cfg: dict,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
) -> List[dict]:
    ccfg = cfg["evaluation"]["case_studies"]
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    sim = WildfireSimulator(sim_cfg)

    n_eps = int(ccfg["firebreak_episodes"])
    size = int(ccfg["firebreak_grid_size"])
    steps = int(ccfg["firebreak_steps"])
    fb_step = int(ccfg["firebreak_step"])
    widths = [int(w) for w in ccfg.get("firebreak_widths", [1, 2, 3])]
    fire_thresh = float(cfg["evaluation"]["fire_threshold"])

    model_names = ("fc_nca", "unc_nca", "unet", "rule_ca")
    first_seed = seeds[0]
    rows: List[dict] = []
    vis_w1 = None

    for width in widths:
        # Pre-generate all valid episodes & GT rollouts for this width once.
        scenarios = []
        for i in range(n_eps):
            ep_seed = 30000 + i
            init = sim.generate_initial_state(
                height=size,
                width=size,
                batch_size=1,
                seed=ep_seed,
                device=device,
                n_ignitions=1,
                ignition_margin=size // 3,
            )
            pre_f, _, _ = sim.rollout(init, steps=fb_step, seed=ep_seed)
            spec, protected_mask = _place_downwind_firebreak(
                pre_f[:, -1], init.static, width=float(width), margin_cells=3.5
            )
            if protected_mask.float().mean().item() < 0.05:
                continue
            gt_f_full, gt_u_full, fb_mask = sim.rollout(
                init, steps=steps, seed=ep_seed, firebreak_at=(fb_step, spec)
            )
            assert fb_mask is not None
            scenarios.append(
                (init, gt_f_full, gt_u_full, fb_mask, protected_mask.cpu())
            )

        # Ground truth stats for this width.
        gt_contained, gt_bleed, gt_bleed_frac, gt_max_f = [], [], [], []
        for _, gt_f_full, _, _, prot_cpu in scenarios:
            gt_post_f = gt_f_full[:, 1:][:, fb_step:].cpu()
            bleed_mask = (gt_post_f.max(dim=1).values >= fire_thresh) & prot_cpu
            n_b = float(bleed_mask.sum().item())
            gt_contained.append(1.0 if n_b == 0 else 0.0)
            gt_bleed.append(n_b)
            gt_bleed_frac.append(n_b / float(prot_cpu.sum().item()))
            gt_max_f.append(float(gt_post_f[:, :, :, prot_cpu[0, 0]].max().item()))

        gt_row = {
            "width": width,
            "model": "gt",
            "display_name": "Ground Truth",
            "n_seeds": 1,
            "containment_rate_mean": float(np.mean(gt_contained)),
            "containment_rate_std": 0.0,
            "bleed_cells_mean": float(np.mean(gt_bleed)),
            "bleed_cells_std": 0.0,
            "bleed_frac_mean": float(np.mean(gt_bleed_frac)),
            "bleed_frac_std": 0.0,
            "downwind_max_fire_mean": float(np.mean(gt_max_f)),
            "downwind_max_fire_std": 0.0,
            "post_firebreak_iou_mean": 1.0,
            "post_firebreak_iou_std": 0.0,
            "post_firebreak_f1_mean": 1.0,
            "post_firebreak_f1_std": 0.0,
        }
        rows.append(gt_row)
        print(
            f"[Case 2 | w={width}] {'Ground Truth':18s} | "
            f"contained={gt_row['containment_rate_mean'] * 100:5.1f}% | "
            f"bleed={gt_row['bleed_cells_mean']:5.1f} | post_IoU=1.0000"
        )

        # Evaluate each model across seeds.
        ep_vis_store: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {
            idx: {} for idx in range(len(scenarios))
        }
        ep_bleed_score = np.zeros(len(scenarios), dtype=np.float64)

        for name in model_names:
            run_seeds = list(seeds) if name in NEURAL_MODELS else [first_seed]
            seed_agg: Dict[str, List[float]] = {
                k: []
                for k in (
                    "containment_rate",
                    "bleed_cells",
                    "bleed_frac",
                    "downwind_max_fire",
                    "post_firebreak_iou",
                    "post_firebreak_f1",
                )
            }

            for s in run_seeds:
                model = seed_models[s][name]
                s_cont, s_bleed, s_bfrac, s_maxf, s_iou, s_f1 = [], [], [], [], [], []
                for idx_ep, (
                    init,
                    gt_f_full,
                    gt_u_full,
                    fb_mask,
                    prot_cpu,
                ) in enumerate(scenarios):
                    fp, up = model.rollout(
                        init.static,
                        init.fire,
                        init.fuel,
                        steps=steps,
                        firebreak_at=(fb_step, fb_mask),
                    )
                    fp_cpu = fp.float().cpu()
                    up_cpu = up.float().cpu()
                    post_f = fp_cpu[:, fb_step:]
                    gt_post_f = gt_f_full[:, 1:][:, fb_step:].cpu()

                    bleed_mask = (post_f.max(dim=1).values >= fire_thresh) & prot_cpu
                    n_bleed = float(bleed_mask.sum().item())
                    m_post = compute_fire_mask_metrics(
                        post_f, gt_post_f, fire_threshold=fire_thresh
                    )

                    s_cont.append(1.0 if n_bleed == 0 else 0.0)
                    s_bleed.append(n_bleed)
                    s_bfrac.append(n_bleed / float(prot_cpu.sum().item()))
                    s_maxf.append(float(post_f[:, :, :, prot_cpu[0, 0]].max().item()))
                    s_iou.append(m_post["iou"])
                    s_f1.append(m_post["f1"])

                    if (
                        width == min(widths)
                        and s == first_seed
                        and name in NEURAL_MODELS
                    ):
                        ep_vis_store[idx_ep][name] = (
                            fp_cpu[0, -1, 0].numpy(),
                            up_cpu[0, -1, 0].numpy(),
                        )
                        if name in ("unc_nca", "unet"):
                            ep_bleed_score[idx_ep] += n_bleed

                seed_agg["containment_rate"].append(float(np.mean(s_cont)))
                seed_agg["bleed_cells"].append(float(np.mean(s_bleed)))
                seed_agg["bleed_frac"].append(float(np.mean(s_bfrac)))
                seed_agg["downwind_max_fire"].append(float(np.mean(s_maxf)))
                seed_agg["post_firebreak_iou"].append(float(np.mean(s_iou)))
                seed_agg["post_firebreak_f1"].append(float(np.mean(s_f1)))

            row = {
                "width": width,
                "model": name,
                "display_name": MODEL_DISPLAY[name],
                "n_seeds": len(run_seeds),
            }
            for k, vals in seed_agg.items():
                m, sd = _mean_std(vals)
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            rows.append(row)
            print(
                f"[Case 2 | w={width}] {MODEL_DISPLAY[name]:18s} | "
                f"contained={row['containment_rate_mean'] * 100:5.1f}±{row['containment_rate_std'] * 100:4.1f}% | "
                f"bleed={row['bleed_cells_mean']:5.1f}±{row['bleed_cells_std']:4.1f} | "
                f"post_IoU={row['post_firebreak_iou_mean']:.4f}±{row['post_firebreak_iou_std']:.4f}"
            )

        if width == min(widths):
            best_idx = int(np.argmax(ep_bleed_score))
            _, gt_f_full, gt_u_full, fb_mask, _ = scenarios[best_idx]
            vis_w1 = {
                "width": width,
                "gt": (
                    gt_f_full[0, -1, 0].cpu().numpy(),
                    gt_u_full[0, -1, 0].cpu().numpy(),
                ),
                "fb_mask": fb_mask[0, 0].cpu().numpy(),
                "preds": ep_vis_store[best_idx],
            }

    with open(
        out_dir / "firebreak_counterfactual.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot Case 2: Top row visual snapshots on width=1; bottom row width sweep [1, 2, 3] metrics with std bars.
    fig = plt.figure(figsize=(14.0, 7.2))
    gs_top = fig.add_gridspec(
        1, 4, top=0.89, bottom=0.49, left=0.05, right=0.97, wspace=0.14
    )
    gs_bot = fig.add_gridspec(
        1, 3, top=0.39, bottom=0.09, left=0.07, right=0.97, wspace=0.28
    )

    assert vis_w1 is not None
    fb_np = vis_w1["fb_mask"]
    vis_items = [
        (f"Ground Truth (w={vis_w1['width']})", vis_w1["gt"]),
        ("FC-NCA (Ours)", vis_w1["preds"]["fc_nca"]),
        ("Unconstrained NCA", vis_w1["preds"]["unc_nca"]),
        ("2D U-Net", vis_w1["preds"]["unet"]),
    ]
    for idx, (title, (f_img, u_img)) in enumerate(vis_items):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(
            _render_fire_fuel_rgb(f_img, u_img, fb_mask=fb_np), interpolation="nearest"
        )
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    plot_models = ("fc_nca", "unc_nca", "unet", "rule_ca")
    x = np.arange(len(widths))
    bw = 0.19
    metric_panels = [
        ("containment_rate", "Containment Rate (%)", 100.0, (0, 112)),
        ("bleed_cells", "Mean Bleed-Through Cells", 1.0, None),
        ("post_firebreak_iou", "Post-Firebreak IoU", 1.0, (0, 1.02)),
    ]
    for p_idx, (m_key, ylabel, scale, ylim) in enumerate(metric_panels):
        ax = fig.add_subplot(gs_bot[0, p_idx])
        for m_idx, name in enumerate(plot_models):
            means = []
            stds = []
            for w in widths:
                rec = next(r for r in rows if r["width"] == w and r["model"] == name)
                means.append(rec[f"{m_key}_mean"] * scale)
                stds.append(rec[f"{m_key}_std"] * scale)
            offset = (m_idx - 1.5) * bw
            ax.bar(
                x + offset,
                means,
                yerr=stds,
                width=bw,
                capsize=2.5,
                label=MODEL_DISPLAY[name],
                color=MODEL_COLORS[name],
                error_kw={"elinewidth": 1.0},
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"Width {w}" for w in widths], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, axis="y", alpha=0.25)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if p_idx == 0:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.455),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        f"Case Study 2: Mid-Rollout Zero-Fuel Firebreak Width Sweep (Inserted at t={fb_step}, mean ± std over {len(seeds)} seeds)",
        fontsize=11.2,
        y=0.97,
    )
    fig.savefig(fig_dir / "case2_firebreak.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# Case Study 3: Failure Mode (Long-Range Spotting, Multi-Seed)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_spotting_failure_mode(
    seed_models: Dict[int, Dict[str, torch.nn.Module]],
    seeds: Sequence[int],
    cfg: dict,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
) -> List[dict]:
    ccfg = cfg["evaluation"]["case_studies"]
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    sim_cfg_spot = SimulatorConfig.from_dict(
        {**cfg["simulator"], "spotting_rate": 0.04}
    )

    n_eps = int(ccfg["spotting_episodes"])
    size = int(ccfg["spotting_grid_size"])
    steps = int(ccfg["spotting_steps"])
    fire_thresh = float(cfg["evaluation"]["fire_threshold"])
    dep_thresh = float(cfg["evaluation"]["depleted_fuel_threshold"])
    viol_eps = float(cfg["evaluation"].get("violation_eps", 1.0e-3))

    ds_clean = SyntheticWildfireDataset(
        num_episodes=n_eps,
        grid_size=size,
        episode_steps=steps,
        seed_offset=40000,
        sim_config=sim_cfg,
        enable_spotting=False,
        precompute=True,
        device=device,
    )
    ds_spot = SyntheticWildfireDataset(
        num_episodes=n_eps,
        grid_size=size,
        episode_steps=steps,
        seed_offset=40000,
        sim_config=sim_cfg_spot,
        enable_spotting=True,
        precompute=True,
        device=device,
    )

    ft_clean_all = torch.stack(
        [ds_clean.get_episode(i).fire[1:] for i in range(n_eps)], dim=0
    )
    ft_spot_all = torch.stack(
        [ds_spot.get_episode(i).fire[1:] for i in range(n_eps)], dim=0
    )
    spot_only_mask = (ft_spot_all >= fire_thresh) & (ft_clean_all < 0.05)
    spot_pixel_total = int(spot_only_mask.sum().item())
    vis_idx = int(torch.argmax(spot_only_mask.sum(dim=(1, 2, 3, 4))).item())

    first_seed = seeds[0]
    rows: List[dict] = []
    vis_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for name in ("fc_nca", "unc_nca", "unet", "rule_ca"):
        run_seeds = list(seeds) if name in NEURAL_MODELS else [first_seed]
        vals: Dict[str, List[float]] = {
            k: []
            for k in (
                "clean_iou",
                "spotting_iou",
                "iou_drop",
                "clean_f1",
                "spotting_f1",
                "clean_pr_auc",
                "spotting_pr_auc",
                "spot_fire_recall",
                "spot_fire_miss_rate",
            )
        }

        for s in run_seeds:
            model = seed_models[s][name]
            fp_c, up_c, ft_c, ut_c, f0_c, u0_c = run_model_on_dataset(
                model, ds_clean, steps=steps, device=device
            )
            fp_s, up_s, ft_s, ut_s, f0_s, u0_s = run_model_on_dataset(
                model, ds_spot, steps=steps, device=device
            )

            ev_c = evaluate_rollout_horizons(
                fp_c,
                up_c,
                ft_c,
                ut_c,
                f0_c,
                u0_c,
                horizons=(steps,),
                fire_threshold=fire_thresh,
                depleted_fuel_threshold=dep_thresh,
                violation_eps=viol_eps,
            )
            ev_s = evaluate_rollout_horizons(
                fp_s,
                up_s,
                ft_s,
                ut_s,
                f0_s,
                u0_s,
                horizons=(steps,),
                fire_threshold=fire_thresh,
                depleted_fuel_threshold=dep_thresh,
                violation_eps=viol_eps,
            )

            spot_recall = (
                0.0
                if spot_pixel_total == 0
                else float(((fp_s >= fire_thresh) & spot_only_mask).sum().item())
                / float(spot_pixel_total)
            )
            vals["clean_iou"].append(ev_c["overall"]["iou"])
            vals["spotting_iou"].append(ev_s["overall"]["iou"])
            vals["iou_drop"].append(ev_c["overall"]["iou"] - ev_s["overall"]["iou"])
            vals["clean_f1"].append(ev_c["overall"]["f1"])
            vals["spotting_f1"].append(ev_s["overall"]["f1"])
            vals["clean_pr_auc"].append(ev_c["overall"]["pr_auc"])
            vals["spotting_pr_auc"].append(ev_s["overall"]["pr_auc"])
            vals["spot_fire_recall"].append(spot_recall)
            vals["spot_fire_miss_rate"].append(1.0 - spot_recall)

            if s == first_seed:
                vis_preds[name] = (
                    fp_s[vis_idx, -1, 0].numpy(),
                    up_s[vis_idx, -1, 0].numpy(),
                )

        row = {
            "model": name,
            "display_name": MODEL_DISPLAY[name],
            "n_seeds": len(run_seeds),
        }
        for k, vlist in vals.items():
            m, sd = _mean_std(vlist)
            row[f"{k}_mean"] = m
            row[f"{k}_std"] = sd
        rows.append(row)

        print(
            f"[Case 3 | Spotting] {MODEL_DISPLAY[name]:18s} | "
            f"IoU: {row['clean_iou_mean']:.4f}±{row['clean_iou_std']:.4f} -> "
            f"{row['spotting_iou_mean']:.4f}±{row['spotting_iou_std']:.4f} "
            f"(drop {row['iou_drop_mean']:+.4f}) | "
            f"spot_miss={row['spot_fire_miss_rate_mean'] * 100:.1f}±{row['spot_fire_miss_rate_std'] * 100:.1f}%"
        )

    with open(out_dir / "spotting_failure.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(13.8, 3.9))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.48, 1, 1, 1], wspace=0.25)

    ax_b = fig.add_subplot(gs[0, 0])
    x = np.arange(len(rows))
    w = 0.36
    ax_b.bar(
        x - w / 2,
        [r["clean_iou_mean"] for r in rows],
        yerr=[r["clean_iou_std"] for r in rows],
        capsize=3,
        width=w,
        label="Local Spread Only",
        color="#4c78a8",
    )
    ax_b.bar(
        x + w / 2,
        [r["spotting_iou_mean"] for r in rows],
        yerr=[r["spotting_iou_std"] for r in rows],
        capsize=3,
        width=w,
        label="+ Long-Range Spotting",
        color="#e45756",
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(
        [r["display_name"] for r in rows], rotation=20, ha="right", fontsize=8.5
    )
    ax_b.set_ylabel("Mean IoU (32 steps)")
    ax_b.set_ylim(0, 1.05)
    ax_b.set_title("Performance Drop Under Non-Local Spotting", fontsize=9.5)
    ax_b.legend(frameon=False, fontsize=8)
    ax_b.grid(True, axis="y", alpha=0.25)

    gt_spot_ep = ds_spot.get_episode(vis_idx)
    gt_clean_ep = ds_clean.get_episode(vis_idx)
    panels = [
        (
            "GT w/ Spotting (t=32)",
            gt_spot_ep.fire[-1, 0].numpy(),
            gt_spot_ep.fuel[-1, 0].numpy(),
        ),
        ("FC-NCA (Local 3x3)", vis_preds["fc_nca"][0], vis_preds["fc_nca"][1]),
        ("2D U-Net", vis_preds["unet"][0], vis_preds["unet"][1]),
    ]
    spot_contour = (gt_spot_ep.fire[-1, 0].numpy() >= fire_thresh) & (
        gt_clean_ep.fire[-1, 0].numpy() < 0.05
    )
    for idx, (title, f_img, u_img) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx + 1])
        ax.imshow(_render_fire_fuel_rgb(f_img, u_img), interpolation="nearest")
        if spot_contour.any():
            ax.contour(
                spot_contour.astype(float),
                levels=[0.5],
                colors=["#ffffff"],
                linestyles="--",
                linewidths=1.0,
            )
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Case Study 3: Failure Mode on Long-Range Spotting (White Dashed = Ember Spot Fires, {len(seeds)} seeds)",
        fontsize=10.8,
        y=1.03,
    )
    fig.savefig(fig_dir / "case3_spotting.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all three multi-seed wildfire case studies."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_out = Path(args.output_dir or cfg["output_dir"])
    ckpt_root = base_out / "checkpoints"
    cs_dir = base_out / "case_studies"
    fig_dir = base_out / "figures"
    cs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = args.seeds if args.seeds is not None else discover_seeds(cfg, ckpt_root)
    print(f"Running case studies over seeds: {seeds}")

    seed_models: Dict[int, Dict[str, torch.nn.Module]] = {
        s: load_models_for_seed(cfg, ckpt_root, s, device) for s in seeds
    }

    print("\n=== Case Study 1: Zero-Shot Spatial Generalization ===")
    c1 = run_zero_shot_scaling(seed_models, seeds, cfg, cs_dir, fig_dir, device)

    print("\n=== Case Study 2: Interactive Firebreak Width Sweep ===")
    c2 = run_firebreak_counterfactual(seed_models, seeds, cfg, cs_dir, fig_dir, device)

    print("\n=== Case Study 3: Failure Mode (Long-Range Spotting) ===")
    c3 = run_spotting_failure_mode(seed_models, seeds, cfg, cs_dir, fig_dir, device)

    with open(cs_dir / "all_case_studies.json", "w", encoding="utf-8") as f:
        json.dump(
            {"seeds": list(seeds), "zero_shot": c1, "firebreak": c2, "spotting": c3},
            f,
            indent=2,
        )
    print(
        f"\nSaved all multi-seed case study outputs to {cs_dir} and figures to {fig_dir}"
    )


if __name__ == "__main__":
    main()
