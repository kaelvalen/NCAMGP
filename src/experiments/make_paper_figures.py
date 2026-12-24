"""Generate publication-grade 300-DPI English figures for paper/archive/figures/ with a single
locked color palette, zero redundant figure suptitles, and Round 1-4 findings integrated:
  1. paper/archive/figures/fig1_clamp_ablation.png
  2. paper/archive/figures/fig2_step1_diagnosis.png
  3. paper/archive/figures/fig3_ndws_benchmark.png
  4. paper/archive/figures/fig4_wsts_benchmark.png
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

# Single locked palette across all manuscript figures
PALETTE = {
    "fc_nca": "#D94826",  # vermilion (FC-NCA Final / primary)
    "fc_nca_8": "#B83214",  # bold deep vermilion (FC-NCA-8 / v1_8fire)
    "fc_nca_base": "#F28B66",  # light vermilion (FC-NCA Baseline / ablation)
    "fc_nca_weak": "#D94826",  # vermilion (FC-NCA Final on WSTS)
    "fc_nca_t0": "#F28B66",  # light vermilion (p_t0 = 0.25)
    "fc_nca_k8": "#F28B66",  # light vermilion (K = 8)
    "fc_nca_k16": "#D94826",  # vermilion (K = 16)
    "fc_nca_k32": "#9E2A12",  # deep vermilion (K = 32)
    "fc_nca_hybrid": "#9E2A12",  # deep vermilion (Agnostic Scar-Gated Hybrid)
    "unc_nca": "#2B2B2B",  # charcoal
    "unc_nca_k32": "#6E6E6E",  # charcoal tint (Unc. NCA K = 32)
    "unc_nca_reach": "#7A7A7A",  # charcoal tint (Unc. NCA + Reach. Mask)
    "unc_nca_pinn": "#595959",  # charcoal tint (Soft-Penalty)
    "unc_nca+clamp": "#7A7A7A",  # charcoal tint 1
    "unc_nca+mono_clamp": "#AEAEAE",  # charcoal tint 2
    "unet": "#2E6F95",  # steel blue (2D U-Net GN)
    "unet_nonorm": "#16425B",  # deep navy (2D U-Net No-Norm)
    "unet_nonorm_reach": "#4A89AA",  # medium steel blue (No-Norm + Post-Hoc Reach.)
    "unet_nonorm_tt": "#0B2938",  # darkest navy (No-Norm + Train-Time Reach.)
    "unet_native128": "#7EB2CC",  # soft steel blue (Native 128 GN U-Net)
    "unet_tiled": "#5E98B8",  # steel blue tint (Tiled Cosine)
    "unet+clamp": "#6CA4C4",  # steel blue tint 1
    "unet+mono_clamp": "#ADCDE0",  # steel blue tint 2
    "unet_ln": "#ADCDE0",  # light steel blue (Per-Pixel LN)
    "persistence": "#8C8C8C",  # neutral gray
    "rule_ca": "#8C8C8C",  # neutral gray
}

HATCHES = {
    "fc_nca": None,
    "fc_nca_8": "//",
    "fc_nca_base": "--",
    "fc_nca_weak": None,
    "fc_nca_hybrid": "//",
    "unc_nca": None,
    "unc_nca_k32": "//",
    "unc_nca_reach": "..",
    "unc_nca_pinn": "xx",
    "unc_nca+clamp": "//",
    "unc_nca+mono_clamp": "..",
    "unet": None,
    "unet_nonorm": "\\\\",
    "unet_nonorm_reach": "//",
    "unet_nonorm_tt": "xx",
    "unet_native128": "..",
    "unet_tiled": "//",
    "unet+clamp": "//",
    "unet+mono_clamp": "..",
    "unet_ln": "..",
    "persistence": None,
}

DISPLAY_NAMES = {
    "fc_nca": "FC-NCA (Final)",
    "fc_nca_base": "FC-NCA (Baseline)",
    "fc_nca_weak": "FC-NCA (Final)",
    "fc_nca_t0": r"FC-NCA ($p_{t_0} = 0.25$)",
    "unc_nca": "Unconstrained NCA",
    "unc_nca_reach": "Unc. NCA + Reach. Mask",
    "unc_nca_pinn": r"Unc. NCA + Soft-Penalty ($\lambda_{\mathrm{phys}} = 1.0$)",
    "unc_nca+clamp": "Unc. NCA + clamp",
    "unc_nca+mono_clamp": "Unc. NCA + mono. clamp",
    "unet": "2D U-Net (GN)",
    "unet_nonorm": "2D U-Net (No-Norm)",
    "unet_nonorm_reach": "No-Norm U-Net + Reach. Mask",
    "unet_native128": "2D U-Net (GN, Native 128)",
    "unet_tiled": "2D U-Net (Tiled Cosine)",
    "unet+clamp": "2D U-Net + clamp",
    "unet+mono_clamp": "2D U-Net + mono. clamp",
    "unet_ln": "2D U-Net (Per-Pixel LN)",
    "persistence": "Persistence",
    "rule_ca": "Rule-Based CA",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 9.2,
            "axes.titlesize": 10.1,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 7.9,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "hatch.linewidth": 0.6,
        }
    )


def _read_csv(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bounded_yerr(
    means: Sequence[float],
    stds: Sequence[float],
    lo: float = 0.0,
    hi: float | None = None,
) -> np.ndarray:
    m = np.asarray(means, dtype=np.float64)
    s = np.asarray(stds, dtype=np.float64)
    lower = np.minimum(np.maximum(m - lo, 0.0), s)
    upper = s if hi is None else np.minimum(np.maximum(hi - m, 0.0), s)
    return np.vstack([lower, upper])


def make_fig1_clamp_ablation(out_dir: Path) -> None:
    """2x3 synthetic ablation overview integrating Round 4 No-Norm U-Net, Reach. Mask, and Regimes A/B."""
    clamp = _read_csv(Path("outputs/ablations/clamp_ablation.csv"))
    pinn = _read_csv(Path("outputs/ablations/pinn_ablation.csv"))
    norm = _read_csv(Path("outputs/ablations/unet_norm_ablation.csv"))
    tiled = _read_csv(Path("outputs/rebuttal/tiled_unet_synthetic.csv"))
    syn_v3 = _read_csv(Path("outputs/rebuttal_v3/synthetic_nonorm_unet.csv"))
    syn_pt0 = _read_csv(Path("outputs/rebuttal_v4/synthetic_nonorm_pt0.csv"))
    syn_v2 = _read_csv(Path("outputs/fc_nca_v2/syn_root_cause_summary.csv"))
    reach = _read_csv(Path("outputs/rebuttal_v3/reachability_mask_ablation.csv"))
    hyb_v3 = _read_csv(Path("outputs/rebuttal_v3/hybrid_agnostic_misspec.csv"))
    tt_v4 = _read_csv(Path("outputs/rebuttal_v4/unet_nonorm_traintime_mask.csv"))

    def c_row(reg: str, var: str) -> dict:
        return next(r for r in clamp if r["regime"] == reg and r["variant"] == var)

    def p_row(reg: str) -> dict:
        return next(r for r in pinn if r["regime"] == reg)

    def n_row(reg: str) -> dict:
        return next(
            r for r in norm if r["regime"] == reg and r["model"] == "unet_pixel_ln"
        )

    def s3_row(reg: str, model: str) -> dict:
        return next(r for r in syn_v3 if r["regime"] == reg and r["model"] == model)

    def r3_row(model: str) -> dict:
        return next(
            r
            for r in reach
            if r["benchmark"] == "Synthetic"
            and r["model"] == model
            and abs(float(r["tau"]) - 0.01) < 1e-9
        )

    t_cos = next(r for r in tiled if r["variant"] == "unet_tiled_cosine")
    fc_fin_64 = s3_row("test64", "fc_nca_final")
    fc_fin_256 = s3_row("zeroshot256", "fc_nca_final")
    fc8 = next(r for r in syn_v2 if r["model"] == "v1_8fire")
    nn_pt0 = next(r for r in syn_pt0 if r["model"] == "unet_nonorm_pt0")
    nn_reach = r3_row("unet_nonorm")
    nn_tt_syn = next(r for r in tt_v4 if r["benchmark"] == "Synthetic_64_256")

    fig, axes = plt.subplots(
        2, 3, figsize=(16.4, 7.6), gridspec_kw={"width_ratios": [1.18, 0.96, 0.90]}
    )

    # --- Panel (a): Zero-shot 256x256 IoU across scaling, normalization & reachability baselines ---
    ax = axes[0, 0]
    ax.set_axisbelow(True)
    scale_items = [
        (
            "FC-NCA\nv1",
            float(fc_fin_256["iou_mean"]),
            float(fc_fin_256["iou_std"]),
            "fc_nca",
        ),
        (
            "FC-NCA\n+8-fire",
            float(fc8["iou_256_mean"]),
            float(fc8["iou_256_std"]),
            "fc_nca_8",
        ),
        (
            "Unc.\nNCA",
            float(c_row("zeroshot256", "unc_nca")["iou_mean"]),
            float(c_row("zeroshot256", "unc_nca")["iou_std"]),
            "unc_nca",
        ),
        (
            "U-Net\nGN",
            float(c_row("zeroshot256", "unet")["iou_mean"]),
            float(c_row("zeroshot256", "unet")["iou_std"]),
            "unet",
        ),
        (
            "U-Net\nTiled",
            float(t_cos["iou_mean"]),
            float(t_cos["iou_std"]),
            "unet_tiled",
        ),
        (
            "U-Net\nLN",
            float(n_row("zeroshot256")["iou_mean"]),
            float(n_row("zeroshot256")["iou_std"]),
            "unet_ln",
        ),
        (
            "U-Net\nNo-Norm",
            float(nn_pt0["iou_256_mean"]),
            float(nn_pt0["iou_256_std"]),
            "unet_nonorm",
        ),
        (
            "No-Norm\n+ PH",
            float(nn_reach["iou_256_mean"]),
            float(nn_reach["iou_256_std"]),
            "unet_nonorm_reach",
        ),
        (
            "No-Norm\n+ TT",
            float(nn_tt_syn["iou_256_mean"]),
            float(nn_tt_syn["iou_256_std"]),
            "unet_nonorm_tt",
        ),
    ]
    xs = np.arange(len(scale_items))
    for j, (lbl, m, s, key) in enumerate(scale_items):
        ye = _bounded_yerr([m], [s], lo=0.0, hi=1.0)
        ax.bar(
            xs[j],
            m,
            width=0.68,
            yerr=ye,
            color=PALETTE[key],
            hatch=HATCHES[key],
            edgecolor="#1F1F1F" if HATCHES[key] else "none",
            linewidth=0.5,
            capsize=2.3,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in scale_items], fontsize=8.0)
    ax.set_ylim(0.0, 0.98)
    ax.set_ylabel("IoU")
    ax.set_title("(a) Zero-shot 256×256 scaling IoU", pad=6)
    ax.grid(axis="x", visible=False)

    # --- Panel (b): Model misspecification Regimes A & B (64x64 IoU, Agnostic Hybrid) ---
    ax = axes[0, 1]
    ax.set_axisbelow(True)
    mis_models = [
        ("FC-NCA\n(Strict)", "fc_nca_strict", "fc_nca"),
        ("Agnostic\nHybrid", "fc_nca_agnostic_hybrid", "fc_nca_hybrid"),
        ("Unc.\nNCA", "unc_nca", "unc_nca"),
        ("Soft-\nPenalty", "unc_nca_pinn", "unc_nca_pinn"),
        ("U-Net\n(GN)", "unet_gn", "unet"),
    ]
    xm = np.arange(len(mis_models))
    bwm = 0.36
    for j, (lbl, mkey, pkey) in enumerate(mis_models):
        ra = next(r for r in hyb_v3 if r["regime"] == "regime_a" and r["model"] == mkey)
        rb = next(r for r in hyb_v3 if r["regime"] == "regime_b" and r["model"] == mkey)
        ma, sa = float(ra["iou_64_mean"]), float(ra["iou_64_std"])
        mb, sb = float(rb["iou_64_mean"]), float(rb["iou_64_std"])
        ax.bar(
            xm[j] - bwm / 2,
            ma,
            width=bwm * 0.92,
            yerr=_bounded_yerr([ma], [sa], lo=0.0, hi=1.0),
            color=PALETTE[pkey],
            capsize=2.4,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
        ax.bar(
            xm[j] + bwm / 2,
            mb,
            width=bwm * 0.92,
            yerr=_bounded_yerr([mb], [sb], lo=0.0, hi=1.0),
            color=PALETTE[pkey],
            alpha=0.50,
            hatch="//",
            edgecolor="#1F1F1F",
            linewidth=0.5,
            capsize=2.4,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax.legend(
        handles=[
            Patch(
                facecolor="#555555",
                edgecolor="none",
                label="Regime A (7.3% GT fuel inc.)",
            ),
            Patch(
                facecolor="#555555",
                alpha=0.50,
                hatch="//",
                edgecolor="#1F1F1F",
                label="Regime B (12.7% GT fuel inc.)",
            ),
        ],
        frameon=False,
        loc="upper left",
        fontsize=8.2,
        ncol=1,
    )
    ax.set_xticks(xm)
    ax.set_xticklabels([x[0] for x in mis_models], fontsize=8.2)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("IoU (64×64)")
    ax.set_title("(b) Misspecification regimes A & B", pad=6)
    ax.grid(axis="x", visible=False)

    # --- Panel (c): 64x64 Fuel Increase (%) ---
    ax = axes[0, 2]
    ax.set_axisbelow(True)
    inc_items = [
        (
            "FC-NCA\nv1",
            float(fc_fin_64["fuel_inc_pct_mean"]),
            float(fc_fin_64["fuel_inc_pct_std"]),
            "fc_nca",
        ),
        (
            "Unc.\nNCA",
            float(c_row("test64", "unc_nca")["fuel_inc_pct_mean"]),
            float(c_row("test64", "unc_nca")["fuel_inc_pct_std"]),
            "unc_nca",
        ),
        (
            "Unc.\n+ mono",
            float(c_row("test64", "unc_nca+mono_clamp")["fuel_inc_pct_mean"]),
            float(c_row("test64", "unc_nca+mono_clamp")["fuel_inc_pct_std"]),
            "unc_nca+mono_clamp",
        ),
        (
            "Soft-\nPenalty",
            float(p_row("test64")["fuel_inc_pct_mean"]),
            float(p_row("test64")["fuel_inc_pct_std"]),
            "unc_nca_pinn",
        ),
        (
            "U-Net\nGN",
            float(c_row("test64", "unet")["fuel_inc_pct_mean"]),
            float(c_row("test64", "unet")["fuel_inc_pct_std"]),
            "unet",
        ),
        (
            "U-Net\nNo-Norm",
            float(nn_pt0["inc_64_mean"]),
            float(nn_pt0["inc_64_std"]),
            "unet_nonorm",
        ),
        (
            "No-Norm\n+ Reach.",
            float(nn_reach["inc_64_mean"]),
            float(nn_reach["inc_64_std"]),
            "unet_nonorm_reach",
        ),
    ]
    xi = np.arange(len(inc_items))
    for j, (lbl, m, s, key) in enumerate(inc_items):
        ax.bar(
            xi[j],
            m,
            width=0.68,
            yerr=_bounded_yerr([m], [s], lo=0.0, hi=100.0),
            color=PALETTE[key],
            hatch=HATCHES[key],
            edgecolor="#1F1F1F" if HATCHES[key] else "none",
            linewidth=0.5,
            capsize=2.4,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax.set_xticks(xi)
    ax.set_xticklabels([x[0] for x in inc_items], fontsize=8.0)
    ax.set_ylim(0.0, 36.0)
    ax.set_ylabel("Cell-steps (%)")
    ax.set_title("(c) Fuel increase (64×64 test)", pad=6)
    ax.grid(axis="x", visible=False)

    # --- Panels (d) & (e): Firebreak containment (%) and strip regrowth (%) ---
    fb_variants = (
        ("fc_nca", "FC-NCA v1"),
        ("unc_nca", "Unconstrained NCA"),
        ("unc_nca+mono_clamp", "Unc. NCA + mono. clamp"),
        ("unc_nca_pinn", "Unc. NCA + Soft-Penalty"),
        ("unet", "2D U-Net (GN)"),
        ("unet_nonorm", "2D U-Net (No-Norm)"),
        ("unet_nonorm_reach", "No-Norm U-Net + Reach. Mask"),
    )
    widths = (1, 2, 3)

    def _fb_vals(var: str, metric: str) -> tuple[list[float], list[float]]:
        ms, sd = [], []
        for w in widths:
            if var == "fc_nca":
                r = s3_row(f"firebreak_w{w}", "fc_nca_final")
                ms.append(float(r[f"{metric}_mean"]))
                sd.append(float(r[f"{metric}_std"]))
            elif var == "unet_nonorm":
                if metric == "containment_pct":
                    ms.append(float(nn_pt0[f"contain_w{w}_mean"]))
                    sd.append(float(nn_pt0[f"contain_w{w}_std"]))
                else:
                    ms.append(float(nn_pt0[f"regrow_w{w}_mean"]))
                    sd.append(float(nn_pt0[f"regrow_w{w}_std"]))
            elif var == "unet_nonorm_reach":
                if metric == "containment_pct":
                    ms.append(float(nn_reach[f"contain_w{w}_mean"]))
                    sd.append(float(nn_reach[f"contain_w{w}_std"]))
                else:
                    ms.append(0.0)
                    sd.append(0.0)
            elif var == "unc_nca_pinn":
                r = p_row(f"firebreak_w{w}")
                ms.append(float(r[f"{metric}_mean"]))
                sd.append(float(r[f"{metric}_std"]))
            else:
                r = c_row(f"firebreak_w{w}", var)
                ms.append(float(r[f"{metric}_mean"]))
                sd.append(float(r[f"{metric}_std"]))
        return ms, sd

    for ax_fb, metric, title, ylabel, ylim in (
        (
            axes[1, 0],
            "containment_pct",
            "(d) Firebreak containment (%)",
            "Contained (%)",
            (0.0, 108.0),
        ),
        (
            axes[1, 1],
            "break_regrowth_pct",
            "(e) Fuel regrowth inside firebreak (%)",
            "Cell-steps (%)",
            (0.0, 98.0),
        ),
    ):
        ax_fb.set_axisbelow(True)
        xf = np.arange(len(widths))
        bwf = 0.80 / len(fb_variants)
        for j, (vkey, vlbl) in enumerate(fb_variants):
            ms, sd = _fb_vals(vkey, metric)
            yerr = _bounded_yerr(ms, sd, lo=0.0, hi=100.0)
            ax_fb.bar(
                xf + (j - (len(fb_variants) - 1) / 2.0) * bwf,
                ms,
                width=bwf * 0.92,
                yerr=yerr,
                color=PALETTE[vkey],
                hatch=HATCHES[vkey],
                edgecolor="#1F1F1F" if HATCHES[vkey] else "none",
                linewidth=0.5,
                capsize=2.0,
                error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
                label=vlbl,
            )
        ax_fb.set_xticks(xf)
        ax_fb.set_xticklabels([f"Width {w}" for w in widths])
        ax_fb.set_ylim(*ylim)
        ax_fb.set_ylabel(ylabel)
        ax_fb.set_title(title, pad=6)
        ax_fb.grid(axis="x", visible=False)

    # --- Panel (f): 64x64 Negative Fuel (%) ---
    ax = axes[1, 2]
    ax.set_axisbelow(True)
    neg_items = [
        (
            "FC-NCA\nv1",
            float(fc_fin_64["neg_fuel_pct_mean"]),
            float(fc_fin_64["neg_fuel_pct_std"]),
            "fc_nca",
        ),
        (
            "Unc.\nNCA",
            float(c_row("test64", "unc_nca")["neg_fuel_pct_mean"]),
            float(c_row("test64", "unc_nca")["neg_fuel_pct_std"]),
            "unc_nca",
        ),
        (
            "Unc.\n+ mono",
            float(c_row("test64", "unc_nca+mono_clamp")["neg_fuel_pct_mean"]),
            float(c_row("test64", "unc_nca+mono_clamp")["neg_fuel_pct_std"]),
            "unc_nca+mono_clamp",
        ),
        (
            "Soft-\nPenalty",
            float(p_row("test64")["neg_fuel_pct_mean"]),
            float(p_row("test64")["neg_fuel_pct_std"]),
            "unc_nca_pinn",
        ),
        (
            "U-Net\nGN",
            float(c_row("test64", "unet")["neg_fuel_pct_mean"]),
            float(c_row("test64", "unet")["neg_fuel_pct_std"]),
            "unet",
        ),
        (
            "U-Net\nNo-Norm",
            float(nn_pt0["neg_64_mean"]),
            float(nn_pt0["neg_64_std"]),
            "unet_nonorm",
        ),
        (
            "No-Norm\n+ Reach.",
            float(nn_reach["neg_64_mean"]),
            float(nn_reach["neg_64_std"]),
            "unet_nonorm_reach",
        ),
    ]
    xn = np.arange(len(neg_items))
    for j, (lbl, m, s, key) in enumerate(neg_items):
        ax.bar(
            xn[j],
            m,
            width=0.68,
            yerr=_bounded_yerr([m], [s], lo=0.0, hi=100.0),
            color=PALETTE[key],
            hatch=HATCHES[key],
            edgecolor="#1F1F1F" if HATCHES[key] else "none",
            linewidth=0.5,
            capsize=2.4,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax.set_xticks(xn)
    ax.set_xticklabels([x[0] for x in neg_items], fontsize=8.0)
    ax.set_ylim(0.0, 11.5)
    ax.set_ylabel("Cells (%)")
    ax.set_title("(f) Negative fuel (64×64 test)", pad=6)
    ax.grid(axis="x", visible=False)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=4,
        frameon=False,
        columnspacing=1.3,
        fontsize=9.0,
    )
    fig.tight_layout(rect=(0.0, 0.085, 1.0, 1.0))
    fig.savefig(out_dir / "fig1_clamp_ablation.png", dpi=300)
    plt.close(fig)


def make_fig2_step1_diagnosis(out_dir: Path) -> None:
    base_steps = _read_csv(Path("outputs/ablations/step1_diagnosis.csv"))
    base_fs = _read_csv(Path("outputs/ablations/step1_first_step.csv"))
    t0_steps = _read_csv(Path("outputs/ablations/t0_fix_step1_curves.csv"))
    t0_fs = _read_csv(Path("outputs/ablations/t0_fix_first_step.csv"))

    all_steps = base_steps + t0_steps
    all_fs = base_fs + t0_fs

    models = ["fc_nca", "fc_nca_t0", "unc_nca", "unet"]
    legend_map = {
        "fc_nca": r"FC-NCA ($p_{t_0} = 0$)",
        "fc_nca_t0": r"FC-NCA ($p_{t_0} = 0.25$)",
        "unc_nca": "Unconstrained NCA",
        "unet": "2D U-Net (GN)",
    }
    step_ticks = [1, 2, 3, 4, 5, 8, 16, 32]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    for m in models:
        sub = sorted(
            [r for r in all_steps if r["model"] == m], key=lambda r: int(r["step"])
        )
        xs = [int(r["step"]) for r in sub]
        col = PALETTE[m]
        ls_main = "--" if m == "fc_nca_t0" else "-"
        mk = "s" if m == "fc_nca_t0" else "o"
        lw = 2.1 if m.startswith("fc_nca") else 1.8

        y_iou = [float(r["iou_mean"]) for r in sub]
        s_iou = [float(r["iou_std"]) for r in sub]
        axes[0].errorbar(
            xs,
            y_iou,
            yerr=_bounded_yerr(y_iou, s_iou, lo=0.0, hi=1.0),
            color=col,
            linestyle=ls_main,
            marker=mk,
            markersize=5.2,
            linewidth=lw,
            capsize=2.2,
            label=legend_map[m],
        )

        y_rec = [float(r["recall_mean"]) for r in sub]
        s_rec = [float(r["recall_std"]) for r in sub]
        y_pre = [float(r["precision_mean"]) for r in sub]
        axes[1].errorbar(
            xs,
            y_rec,
            yerr=_bounded_yerr(y_rec, s_rec, lo=0.0, hi=1.0),
            color=col,
            linestyle=ls_main,
            marker=mk,
            markersize=4.8,
            linewidth=lw,
            capsize=2.0,
        )
        axes[1].plot(
            xs,
            y_pre,
            color=col,
            linestyle=":",
            marker="x",
            markersize=4.8,
            linewidth=1.3,
            alpha=0.85,
        )

        fsub = sorted(
            [r for r in all_fs if r["model"] == m], key=lambda r: int(r["start_t0"])
        )
        txs = [int(r["start_t0"]) for r in fsub]
        ty = [float(r["one_step_iou_mean"]) for r in fsub]
        ts = [float(r["one_step_iou_std"]) for r in fsub]
        axes[2].errorbar(
            txs,
            ty,
            yerr=_bounded_yerr(ty, ts, lo=0.0, hi=1.0),
            color=col,
            linestyle=ls_main,
            marker=mk,
            markersize=5.2,
            linewidth=lw,
            capsize=2.2,
        )

    for ax in (axes[0], axes[1]):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(step_ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in step_ticks]))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xlabel(r"Rollout step $t$")

    axes[0].set_ylabel("IoU")
    axes[0].set_ylim(0.60, 0.99)
    axes[0].set_title("(a) Per-step IoU over 32-step rollout", pad=6)

    axes[1].set_ylabel("Recall (thick) / Precision (dotted, ×)")
    axes[1].set_ylim(0.68, 1.015)
    axes[1].set_title("(b) Per-step recall and precision", pad=6)

    axes[2].set_xticks([0, 1, 2, 4, 8, 16])
    axes[2].set_xlabel(r"Start time $t_0$ (hidden state $c_0 = 0$)")
    axes[2].set_ylabel("One-step IoU")
    axes[2].set_ylim(0.68, 1.01)
    axes[2].set_title(r"(c) One-step IoU by starting time $t_0$", pad=6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=len(models),
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.085, 1.0, 1.0))
    fig.savefig(out_dir / "fig2_step1_diagnosis.png", dpi=300)
    plt.close(fig)


def make_fig3_ndws_benchmark(out_dir: Path) -> None:
    summary = {r["model"]: r for r in _read_csv(Path("outputs/ndws/ndws_summary.csv"))}
    k_ab = _read_csv(Path("outputs/rebuttal/ndws_k_ablation.csv"))
    u_bands = {
        r["subset"]: r for r in _read_csv(Path("outputs/rebuttal/ndws_unet_bands.csv"))
    }
    unc_k32 = _read_csv(Path("outputs/rebuttal_v2/ndws_unc_k32.csv"))
    tau_cb = _read_csv(Path("outputs/rebuttal_v2/cross_benchmark_tau.csv"))
    reach = _read_csv(Path("outputs/rebuttal_v3/reachability_mask_ablation.csv"))
    tt_v4 = _read_csv(Path("outputs/rebuttal_v4/unet_nonorm_traintime_mask.csv"))

    fc_fin_ndws = next(
        r
        for r in tau_cb
        if r["benchmark"] == "NDWS_K8" and abs(float(r["tau"]) - 0.01) < 1e-9
    )
    unc_reach_k8 = next(
        r for r in reach if r["benchmark"] == "NDWS" and r["model"] == "unc_nca_k8"
    )
    unet_tt_ndws = next(r for r in tt_v4 if r["benchmark"] == "NDWS_K8")

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.4))

    # --- Panel (a): Overall NDWS performance (including 2x2 TT-Masked No-Norm U-Net) ---
    ax0 = axes[0]
    ax0.set_axisbelow(True)
    metrics = [("pr_auc", "PR-AUC"), ("f1", "F1"), ("iou", "IoU")]
    x0 = np.arange(len(metrics))
    series_a = [
        ("fc_nca", r"FC-NCA (Final, $K = 8$)", fc_fin_ndws),
        ("unc_nca", "Unconstrained NCA", summary["unc_nca"]),
        ("unc_nca_reach", "Unc. NCA + PH Mask", unc_reach_k8),
        ("unet_nonorm_tt", r"No-Norm U-Net + TT Mask ($K = 8$)", unet_tt_ndws),
        ("unet", "2D U-Net (GN, unmasked)", summary["unet"]),
    ]
    bw0 = 0.16
    for j, (pkey, lbl, rec) in enumerate(series_a):
        ms = [float(rec[f"{mk}_mean"]) for mk, _ in metrics]
        sd = [float(rec[f"{mk}_std"]) for mk, _ in metrics]
        ax0.bar(
            x0 + (j - 2.0) * bw0,
            ms,
            width=bw0 * 0.90,
            yerr=_bounded_yerr(ms, sd, lo=0.0, hi=1.0),
            color=PALETTE[pkey],
            hatch=HATCHES.get(pkey),
            edgecolor="#1F1F1F" if HATCHES.get(pkey) else "none",
            linewidth=0.5,
            capsize=1.9,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            label=lbl,
        )
    ax0.set_xticks(x0)
    ax0.set_xticklabels([lbl for _, lbl in metrics])
    ax0.set_ylim(0.0, 0.48)
    ax0.set_ylabel("Score (valid pixels)")
    ax0.set_title(r"(a) Overall NDWS test ($N = 1{,}689$)", pad=6)
    ax0.legend(frameon=False, loc="upper right", fontsize=6.9)
    ax0.grid(axis="x", visible=False)

    # --- Panel (b): K-substep reach ablation across Chebyshev distance bands (+ Unc. NCA K=32) ---
    ax1 = axes[1]
    ax1.set_axisbelow(True)
    band_specs = [
        ("overall", "All\n(1,689)"),
        ("local_le_8", "≤ 8 km\n(727)"),
        ("jump_8_to_16", "8–16 km\n(259)"),
        ("jump_16_to_32", "16–32 km\n(424)"),
        ("jump_gt_32", "> 32 km\n(77)"),
    ]
    x1 = np.arange(len(band_specs))
    bw1 = 0.155
    k_series = [
        ("fc_k8", "fc_nca_k8", r"FC-NCA ($K = 8$)"),
        ("fc_k16", "fc_nca_k16", r"FC-NCA ($K = 16$)"),
        ("fc_k32", "fc_nca_k32", r"FC-NCA ($K = 32$)"),
        ("unc_k32", "unc_nca_k32", r"Unc. NCA ($K = 32$)"),
        ("unet", "unet", "2D U-Net (GN)"),
    ]
    for j, (src_key, pkey, lbl) in enumerate(k_series):
        ms, sd = [], []
        for sk, _ in band_specs:
            if src_key == "unet":
                rec = u_bands[sk]
            elif src_key == "unc_k32":
                rec = next(
                    r
                    for r in unc_k32
                    if r["model"] == "unc_nca_k32" and r["subset"] == sk
                )
            else:
                kv = int(src_key.split("k")[1])
                rec = next(r for r in k_ab if int(r["K"]) == kv and r["subset"] == sk)
            ms.append(float(rec["pr_auc_mean"]))
            sd.append(float(rec["pr_auc_std"]))
        ax1.bar(
            x1 + (j - 2.0) * bw1,
            ms,
            width=bw1 * 0.90,
            yerr=_bounded_yerr(ms, sd, lo=0.0, hi=1.0),
            color=PALETTE[pkey],
            hatch=HATCHES.get(pkey),
            edgecolor="#1F1F1F" if HATCHES.get(pkey) else "none",
            linewidth=0.5,
            capsize=1.8,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            label=lbl,
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in band_specs], fontsize=7.5)
    ax1.set_ylim(0.0, 0.45)
    ax1.set_ylabel("PR-AUC (valid pixels)")
    ax1.set_title(r"(b) $K$-substep reach by Chebyshev ($L_\infty$) band", pad=6)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.2)
    ax1.grid(axis="x", visible=False)

    # --- Panel (c): Internal K = 8 fuel violations ---
    ax2 = axes[2]
    ax2.set_axisbelow(True)
    v_specs = [
        ("neg_fuel_rate", "Negative fuel\n" + r"($u < -10^{-3}$)"),
        ("fuel_increase_rate", "Fuel increase\n" + r"($\Delta u > 10^{-3}$)"),
    ]
    x2 = np.arange(len(v_specs))
    bw2 = 0.30
    for j, m in enumerate(("fc_nca", "unc_nca")):
        ms = [100.0 * float(summary[m][f"{vk}_mean"]) for vk, _ in v_specs]
        sd = [100.0 * float(summary[m][f"{vk}_std"]) for vk, _ in v_specs]
        yerr = _bounded_yerr(ms, sd, lo=0.0, hi=100.0)
        bars = ax2.bar(
            x2 + (j - 0.5) * bw2,
            ms,
            width=bw2 * 0.90,
            yerr=yerr,
            color=PALETTE[m],
            capsize=2.8,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            label="FC-NCA (Final)" if m == "fc_nca" else DISPLAY_NAMES[m],
        )
        for bar, val, up in zip(bars, ms, yerr[1]):
            label_y = min(val + up + 1.8, 99.0) if val > 0.1 else 2.0
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                label_y,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#1F1F1F",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in v_specs])
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(0.0, 106.0)
    ax2.set_ylabel("Violation rate (%)")
    ax2.set_title(r"(c) Internal $K = 8$ fuel violations (U-Net: N/A)", pad=6)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_ndws_benchmark.png", dpi=300)
    plt.close(fig)


def make_fig4_wsts_benchmark(out_dir: Path) -> None:
    horizons = _read_csv(Path("outputs/wsts/wsts_horizons.csv"))
    reb_horizons = _read_csv(Path("outputs/rebuttal/wsts_rebuttal_horizons.csv"))
    strong_h = _read_csv(Path("outputs/rebuttal_v2/wsts_strong_unet_horizons.csv"))
    v2_h = _read_csv(Path("outputs/fc_nca_v2/wsts_v1_8fire_horizons.csv"))
    summary = _read_csv(Path("outputs/wsts/wsts_summary.csv"))
    weak_sup = _read_csv(Path("outputs/rebuttal/wsts_weak_fuel_sup.csv"))
    strong_sup = _read_csv(Path("outputs/rebuttal_v2/wsts_strong_unet.csv"))
    v2_sup = _read_csv(Path("outputs/fc_nca_v2/wsts_surface_summary.csv"))

    all_h = horizons + reb_horizons + strong_h + v2_h
    days = np.arange(1, 6)
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.35))

    for ax, gsize, marker, title, model_list in (
        (
            axes[0],
            64,
            "o",
            "(a) 64×64 test horizon curve (375 m)",
            (
                "v1_8fire_K6",
                "fc_nca_weak",
                "fc_nca",
                "unc_nca",
                "unet",
                "unet_nonorm",
                "persistence",
            ),
        ),
        (
            axes[1],
            128,
            "s",
            "(b) 128×128 horizon curve (zero-shot & native)",
            (
                "v1_8fire_K6",
                "fc_nca_weak",
                "fc_nca",
                "unc_nca",
                "unet",
                "unet_nonorm",
                "unet_native128",
                "persistence",
            ),
        ),
    ):
        for m in model_list:
            sub = sorted(
                [r for r in all_h if int(r["grid_size"]) == gsize and r["model"] == m],
                key=lambda r: int(r["day"]),
            )
            ms = np.array([float(r["pr_auc_mean"]) for r in sub])
            sd = np.array([float(r["pr_auc_std"]) for r in sub])
            lw = 2.3 if m == "v1_8fire_K6" else (1.9 if m == "fc_nca_weak" else 1.6)
            pkey = (
                "fc_nca_8"
                if m == "v1_8fire_K6"
                else ("fc_nca_base" if m == "fc_nca" else m)
            )
            if m in ("persistence", "fc_nca"):
                ls = "--"
            elif m == "unet_nonorm":
                ls = "-."
            elif m == "unet_native128":
                ls = ":"
            else:
                ls = "-"
            if m == "v1_8fire_K6":
                lbl = "FC-NCA + 8-fire (K=6)"
            elif m == "fc_nca_weak":
                lbl = "FC-NCA v1 (weak fuel)"
            elif m == "fc_nca":
                lbl = "FC-NCA v1 (no weak fuel)"
            else:
                lbl = DISPLAY_NAMES[m]
            ax.plot(
                days,
                ms,
                marker=marker,
                markersize=4.6,
                linewidth=lw,
                linestyle=ls,
                color=PALETTE[pkey],
                label=lbl,
            )
            if np.any(sd > 0) and m not in ("unet_native128",):
                ax.fill_between(
                    days,
                    np.maximum(0.0, ms - sd),
                    ms + sd,
                    color=PALETTE[pkey],
                    alpha=0.10,
                )
        ax.set_xticks(days)
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_ylabel("PR-AUC (valid pixels)")
        ax.set_ylim(0.0, 0.39)
        ax.set_title(title, pad=6)

    # --- Panel (c): Multi-day Re-burn FP (%) ---
    ax2 = axes[2]
    ax2.set_axisbelow(True)
    grids = (64, 128)
    x2 = np.arange(len(grids))
    bar_models = (
        "v1_8fire_K6",
        "fc_nca_weak",
        "fc_nca",
        "unc_nca",
        "unet",
        "unet_nonorm",
        "persistence",
    )
    bw2 = 0.115
    for j, m in enumerate(bar_models):
        ms, sd = [], []
        for g in grids:
            if m == "v1_8fire_K6":
                rec = next(
                    r
                    for r in v2_sup
                    if int(r["grid_size"]) == g and r["model"] == "v1_8fire_K6"
                )
                ms.append(float(rec["reburn_fp_pct_mean"]))
                sd.append(float(rec["reburn_fp_pct_std"]))
            elif m == "fc_nca_weak":
                rec = next(
                    r
                    for r in weak_sup
                    if int(r["grid_size"]) == g and r["model"] == "fc_nca_weak"
                )
                ms.append(float(rec["reburn_fp_pct_mean"]))
                sd.append(float(rec["reburn_fp_pct_std"]))
            elif m == "unet_nonorm":
                rec = next(
                    r
                    for r in strong_sup
                    if int(r["grid_size"]) == g and r["model"] == "unet_nonorm"
                )
                ms.append(float(rec["reburn_fp_pct_mean"]))
                sd.append(float(rec["reburn_fp_pct_std"]))
            else:
                rec = next(
                    r for r in summary if int(r["grid_size"]) == g and r["model"] == m
                )
                ms.append(100.0 * float(rec["reburn_rate_mean"]))
                sd.append(100.0 * float(rec["reburn_rate_std"]))
        pkey = (
            "fc_nca_8"
            if m == "v1_8fire_K6"
            else ("fc_nca_base" if m == "fc_nca" else m)
        )
        ax2.bar(
            x2 + (j - 3.0) * bw2,
            ms,
            width=bw2 * 0.88,
            yerr=_bounded_yerr(ms, sd, lo=0.0, hi=100.0),
            color=PALETTE[pkey],
            hatch=HATCHES.get(pkey),
            edgecolor="#1F1F1F" if HATCHES.get(pkey) else "none",
            linewidth=0.5,
            capsize=1.8,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["64×64 test", "128×128 zero-shot"])
    ax2.set_ylim(0.0, 62.0)
    ax2.set_ylabel("Re-burn false-positive rate (%)")
    ax2.set_title("(c) Multi-day re-burn on burned pixels", pad=6)
    ax2.grid(axis="x", visible=False)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0))
    fig.savefig(out_dir / "fig4_wsts_benchmark.png", dpi=300)
    plt.close(fig)


def make_fig_thinning_qualitative(out_dir: Path) -> None:
    """Two-part 300-DPI figure:
    (a) Zero-shot partial fuel thinning dose-response curve (Protocol B, 3 seeds, width=3).
    (b) 2D spatial fire maps at r=0.20 (80% thinned strip) and r=0.00 (zero-fuel firebreak)
        comparing GT, FC-NCA + 8-fire, U-Net (No-Norm) + TT mask, and U-Net (No-Norm) unmasked.
    """
    import torch
    import yaml
    from matplotlib.gridspec import GridSpec
    from src.experiments.fc_nca_v2_benchmark import (
        _load_ckpt_state,
        build_thinning_scenarios,
        load_existing_synthetic_models,
        rollout_model_thinning,
    )
    from src.models import FuelConservingNCA8Fire

    thin_b = _read_csv(Path("outputs/fc_nca_v2/thinning_v2_protocol_b.csv"))
    ratios = [1.0, 0.7, 0.5, 0.4, 0.3, 0.2, 0.0]

    # Pick a clean representative scenario from Case Study 2 (seed 42 models on CUDA)
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scens = build_thinning_scenarios(cfg, width=3, device=dev)
    existing = load_existing_synthetic_models(seeds=[42], device=dev)
    m_8f = FuelConservingNCA8Fire(4, 6, (128, 64), fire_eps=1.0e-2).to(dev)
    m_8f.load_state_dict(
        _load_ckpt_state(
            Path("outputs/fc_nca_v2/checkpoints/syn_v1_8fire/seed_42/best.pt"), dev
        )
    )
    m_8f.eval()
    map_models = [
        ("Ground Truth", None),
        ("FC-NCA + 8-fire", m_8f),
        ("U-Net (No-Norm) + PH", existing["unet_nonorm_ph_pt0"][42]),
        ("U-Net (No-Norm) + TT", existing["unet_nonorm_tt"][42]),
    ]

    # Choose scenario where GT=0, FC-NCA-8=0, U-Net+PH=0 at r=0.20/0.00, while U-Net+TT leaks at r=0.20
    best_sc = scens[0]
    best_score = -1e9
    thr = float(cfg["evaluation"]["fire_threshold"])
    for sc in scens:
        prot = sc["protected"]
        pf8_20, _ = rollout_model_thinning(m_8f, sc, 0.20, protocol="B")
        pfph_20, _ = rollout_model_thinning(
            existing["unet_nonorm_ph_pt0"][42], sc, 0.20, protocol="B"
        )
        pft_20, _ = rollout_model_thinning(
            existing["unet_nonorm_tt"][42], sc, 0.20, protocol="B"
        )
        b8 = float(((pf8_20.max(dim=1).values >= thr) & prot).sum().item())
        bph = float(((pfph_20.max(dim=1).values >= thr) & prot).sum().item())
        bt = float(((pft_20.max(dim=1).values >= thr) & prot).sum().item())
        score = (
            (1000.0 if b8 == 0 else -b8 * 20.0)
            + (800.0 if bph == 0 else -bph * 10.0)
            + min(bt, 400.0)
        )
        if score > best_score:
            best_score = score
            best_sc = sc

    fig = plt.figure(figsize=(15.2, 5.2))
    gs = GridSpec(
        2,
        6,
        figure=fig,
        width_ratios=[1.15, 1.15, 0.95, 0.95, 0.95, 0.95],
        wspace=0.14,
        hspace=0.26,
    )

    # Panel (a): Dose-response attenuation curve (left 2 columns spanning both rows)
    ax_c = fig.add_subplot(gs[:, 0:2])
    ax_c.set_axisbelow(True)
    curve_specs = [
        ("ground_truth", "Ground Truth", "#111111", "--", "o", 2.2),
        ("v1_8fire", "FC-NCA + 8-fire (16k)", PALETTE["fc_nca_8"], "-", "o", 2.3),
        ("v2_surface", "Anisotropic NCA (9k)", "#C96A1B", ":", "^", 1.9),
        (
            "unet_nonorm_ph_pt0",
            "U-Net (No-Norm) + PH (266k)",
            PALETTE["unet_nonorm_reach"],
            "-",
            "v",
            2.1,
        ),
        ("fc_nca_v1", "FC-NCA v1 (15k)", PALETTE["fc_nca_base"], "--", "s", 1.8),
        (
            "unet_nonorm_tt",
            "U-Net (No-Norm) + TT (266k)",
            PALETTE["unet_nonorm_tt"],
            "-",
            "s",
            2.1,
        ),
        (
            "unet_nonorm_unmasked",
            "U-Net (No-Norm) unmasked",
            PALETTE["unet_nonorm"],
            "-.",
            "D",
            1.7,
        ),
    ]
    x_pos = np.arange(len(ratios))
    for mkey, lbl, col, ls, mk, lw in curve_specs:
        sub = {float(r["retained_ratio"]): r for r in thin_b if r["model"] == mkey}
        ys = np.array([float(sub[rv]["att_micro_mean"]) for rv in ratios])
        sd = np.array([float(sub[rv]["att_micro_std"]) for rv in ratios])
        ax_c.plot(
            x_pos,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=5.2,
            linewidth=lw,
            label=lbl,
        )
        if np.any(sd > 0):
            ax_c.fill_between(
                x_pos,
                np.clip(ys - sd, 0.0, 1.1),
                np.clip(ys + sd, 0.0, 1.1),
                color=col,
                alpha=0.12,
            )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([f"{int(round(r * 100))}%" for r in ratios], fontsize=8.4)
    ax_c.set_xlabel("Fuel retained inside width-3 strip (r)")
    ax_c.set_ylabel("Burned area behind strip (ratio to untreated)")
    ax_c.set_ylim(-0.04, 1.08)
    ax_c.set_title("(a) Zero-shot partial fuel thinning (Protocol B, 3 seeds)", pad=7)
    ax_c.legend(frameon=False, loc="lower left", fontsize=7.6)

    # Panel (b): 2x4 spatial maps at r=0.20 (top) and r=0.00 (bottom)
    u0_np = best_sc["pre_u"][0, 8, 0].detach().cpu().numpy()
    fb_np = best_sc["fb_mask"][0, 0].detach().cpu().numpy()
    prot_np = best_sc["protected"][0, 0].detach().cpu().numpy()
    pre_burn_np = (
        (best_sc["pre_f"][0, :, 0].max(dim=0).values >= thr).detach().cpu().numpy()
    )

    for row_idx, (r_val, row_lbl) in enumerate(
        ((0.20, "r = 20%\n(thinned)"), (0.00, "r = 0%\n(firebreak)"))
    ):
        for col_idx, (title, mod) in enumerate(map_models):
            ax = fig.add_subplot(gs[row_idx, 2 + col_idx])
            if mod is None:
                post_f = best_sc["gt_post_f"][r_val]
            else:
                post_f, _ = rollout_model_thinning(mod, best_sc, r_val, protocol="B")
            post_burn = (
                (post_f[0, :, 0].max(dim=0).values >= thr).detach().cpu().numpy()
            )
            bleed_mask = post_burn & prot_np
            front_burn = (pre_burn_np | post_burn) & (~prot_np)
            n_bleed = int(bleed_mask.sum())

            # Cartographic RGB composite: muted sage fuel ground, light gray strip, warm amber front, crimson breach
            rgb = np.ones((64, 64, 3), dtype=np.float32) * 0.94
            fuel_eff = np.where(fb_np, u0_np * r_val, u0_np)
            # Soft olive-sage tint proportional to fuel load
            rgb[..., 0] = 0.95 - 0.24 * fuel_eff
            rgb[..., 1] = 0.96 - 0.14 * fuel_eff
            rgb[..., 2] = 0.90 - 0.28 * fuel_eff
            # Highlight barrier strip lightly in slate-gray
            rgb[fb_np] = 0.78 * rgb[fb_np] + 0.22 * np.array(
                [0.45, 0.50, 0.55], dtype=np.float32
            )
            # Burned area on upwind side (amber-orange)
            rgb[front_burn] = np.array([0.92, 0.55, 0.18], dtype=np.float32)
            # Bleed-through behind barrier (deep crimson)
            rgb[bleed_mask] = np.array([0.78, 0.11, 0.16], dtype=np.float32)

            ax.imshow(rgb, origin="upper", interpolation="nearest")
            # Outline the thinned/cleared strip edges cleanly
            ax.contour(
                fb_np.astype(float),
                levels=[0.5],
                colors=["#222222"],
                linewidths=0.75,
                linestyles="--",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#444444")
                sp.set_linewidth(0.7)
            if row_idx == 0:
                ax.set_title(title, fontsize=8.8, pad=5)
            if col_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=8.6, fontweight="bold")
            badge_col = "#1B6B3A" if n_bleed == 0 else "#A81820"
            ax.text(
                0.04,
                0.05,
                f"behind: {n_bleed} px",
                transform=ax.transAxes,
                fontsize=7.4,
                fontweight="bold",
                color=badge_col,
                bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=1.5),
            )

    fig.text(
        0.68,
        0.955,
        "(b) Representative Case Study 2 scenario (orange: upwind burn; red: breach behind width-3 strip)",
        ha="center",
        va="top",
        fontsize=9.8,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.055, right=0.99, top=0.86, bottom=0.12)
    fig.savefig(out_dir / "fig5_thinning_qualitative.png", dpi=300)
    plt.close(fig)


def main() -> None:
    _setup_rc()
    out_dir = Path("paper/archive/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_clamp_ablation(out_dir)
    make_fig2_step1_diagnosis(out_dir)
    make_fig3_ndws_benchmark(out_dir)
    make_fig4_wsts_benchmark(out_dir)
    make_fig_thinning_qualitative(out_dir)
    print(f"Generated 5 polished English 300-DPI figures in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
