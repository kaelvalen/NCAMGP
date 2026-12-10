"""Generate publication-grade 300-DPI English figures for paper/figures/ with a single
locked color palette and all audit visual fixes applied:
  1. paper/figures/fig1_clamp_ablation.png
  2. paper/figures/fig2_step1_diagnosis.png
  3. paper/figures/fig3_ndws_benchmark.png
  4. paper/figures/fig4_wsts_benchmark.png
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

# Single locked palette across all manuscript figures
PALETTE = {
    "fc_nca": "#D94826",              # vermilion
    "fc_nca_t0": "#F28B66",           # lighter vermilion for p_t0=0.25 overlay
    "unc_nca": "#2B2B2B",             # charcoal
    "unc_nca+clamp": "#6E6E6E",       # charcoal tint 1
    "unc_nca+mono_clamp": "#AEAEAE",  # charcoal tint 2
    "unet": "#2E6F95",                # steel blue
    "unet+clamp": "#6CA4C4",          # steel blue tint 1
    "unet+mono_clamp": "#ADCDE0",     # steel blue tint 2
    "persistence": "#8C8C8C",         # neutral gray
    "rule_ca": "#8C8C8C",             # neutral gray
}

HATCHES = {
    "fc_nca": None,
    "unc_nca": None,
    "unc_nca+clamp": "//",
    "unc_nca+mono_clamp": "..",
    "unet": None,
    "unet+clamp": "//",
    "unet+mono_clamp": "..",
}

DISPLAY_NAMES = {
    "fc_nca": "FC-NCA (Proposed)",
    "fc_nca_t0": r"FC-NCA ($p_{t_0} = 0.25$)",
    "unc_nca": "Unconstrained NCA",
    "unc_nca+clamp": "Unconstrained NCA + clamp",
    "unc_nca+mono_clamp": "Unconstrained NCA + mono. clamp",
    "unet": "2D U-Net",
    "unet+clamp": "2D U-Net + clamp",
    "unet+mono_clamp": "2D U-Net + mono. clamp",
    "persistence": "Persistence",
    "rule_ca": "Rule-Based CA",
}

SHORT_NAMES = {
    "fc_nca": "FC-NCA",
    "unc_nca": "Unc. NCA",
    "unc_nca+clamp": "Unc. NCA\n+ clamp",
    "unc_nca+mono_clamp": "Unc. NCA\n+ mono",
    "unet": "U-Net",
    "unet+clamp": "U-Net\n+ clamp",
    "unet+mono_clamp": "U-Net\n+ mono",
}


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.8,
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
    rows = _read_csv(Path("outputs/ablations/clamp_ablation.csv"))
    variants = (
        "fc_nca",
        "unc_nca",
        "unc_nca+clamp",
        "unc_nca+mono_clamp",
        "unet",
        "unet+clamp",
        "unet+mono_clamp",
    )
    widths = (1, 2, 3)

    def get_row(regime: str, var: str) -> dict:
        return next(r for r in rows if r["regime"] == regime and r["variant"] == var)

    panels = [
        ("test64", "iou", "IoU (64×64 test)", "IoU", (0.0, 0.96), 1.0),
        ("test64", "fuel_inc_pct", "Fuel increase (%, 64×64 test)", "Cell-steps (%)", (0.0, 38.0), 100.0),
        ("zeroshot256", "fuel_inc_pct", "Fuel increase (%, 256×256 zero-shot)", "Cell-steps (%)", (0.0, 48.0), 100.0),
        ("firebreak", "containment_pct", "Firebreak containment (%)", "Contained (%)", (0.0, 108.0), 100.0),
        ("firebreak", "break_regrowth_pct", "Fuel regrowth inside firebreak (%)", "Cell-steps (%)", (0.0, 96.0), 100.0),
        ("test64", "neg_fuel_pct", "Negative fuel (%, 64×64 test)", "Cells (%)", (0.0, 11.5), 100.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    n_var = len(variants)

    for ax, (regime, key, title, ylabel, ylim, hi_cap) in zip(axes.ravel(), panels):
        ax.set_axisbelow(True)
        if regime == "firebreak":
            x = np.arange(len(widths))
            bw = 0.80 / n_var
            for j, v in enumerate(variants):
                rs = [get_row(f"firebreak_w{w}", v) for w in widths]
                ms = [float(r[f"{key}_mean"]) for r in rs]
                sd = [float(r[f"{key}_std"]) for r in rs]
                yerr = _bounded_yerr(ms, sd, lo=0.0, hi=hi_cap)
                ax.bar(
                    x + (j - (n_var - 1) / 2.0) * bw,
                    ms,
                    width=bw * 0.92,
                    yerr=yerr,
                    color=PALETTE[v],
                    hatch=HATCHES[v],
                    edgecolor="#1F1F1F" if HATCHES[v] else "none",
                    linewidth=0.5,
                    capsize=2.0,
                    error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
                    label=DISPLAY_NAMES[v],
                )
            ax.set_xticks(x)
            ax.set_xticklabels([f"Width {w}" for w in widths])
            ax.grid(axis="x", visible=False)
        else:
            x = np.arange(n_var)
            rs = [get_row(regime, v) for v in variants]
            ms = [float(r[f"{key}_mean"]) for r in rs]
            sd = [float(r[f"{key}_std"]) for r in rs]
            yerr = _bounded_yerr(ms, sd, lo=0.0, hi=hi_cap)
            for j, v in enumerate(variants):
                ax.bar(
                    x[j],
                    ms[j],
                    width=0.72,
                    yerr=[[yerr[0, j]], [yerr[1, j]]],
                    color=PALETTE[v],
                    hatch=HATCHES[v],
                    edgecolor="#1F1F1F" if HATCHES[v] else "none",
                    linewidth=0.5,
                    capsize=2.8,
                    error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
                )
            ax.set_xticks(x)
            ax.set_xticklabels([SHORT_NAMES[v] for v in variants], fontsize=7.8)
            ax.grid(axis="x", visible=False)

        ax.set_title(title, pad=6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)

    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.suptitle(
        r"Post-hoc clamp(0, 1) and monotonic clamp(0, $u_t$) ablation (3 seeds, mean ± std)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        columnspacing=1.4,
    )
    fig.tight_layout(rect=(0.0, 0.075, 1.0, 0.955))
    fig.savefig(out_dir / "fig1_clamp_ablation.png", dpi=300)
    plt.close(fig)


def make_fig2_step1_diagnosis(out_dir: Path) -> None:
    base_steps = _read_csv(Path("outputs/ablations/step1_diagnosis.csv"))
    base_fs = _read_csv(Path("outputs/ablations/step1_first_step.csv"))
    t0_steps_path = Path("outputs/ablations/t0_fix_step1_curves.csv")
    t0_fs_path = Path("outputs/ablations/t0_fix_first_step.csv")

    t0_steps = _read_csv(t0_steps_path) if t0_steps_path.exists() else []
    t0_fs = _read_csv(t0_fs_path) if t0_fs_path.exists() else []

    all_steps = base_steps + t0_steps
    all_fs = base_fs + t0_fs

    models = ["fc_nca", "fc_nca_t0", "unc_nca", "unet"] if t0_steps else ["fc_nca", "unc_nca", "unet"]
    step_ticks = [1, 2, 3, 4, 5, 8, 16, 32]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    for m in models:
        sub = sorted([r for r in all_steps if r["model"] == m], key=lambda r: int(r["step"]))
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
            label=DISPLAY_NAMES[m],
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

        fsub = sorted([r for r in all_fs if r["model"] == m], key=lambda r: int(r["start_t0"]))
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
    axes[0].set_title("Per-step IoU over 32-step rollout", pad=6)

    axes[1].set_ylabel("Recall (thick) / Precision (dotted, ×)")
    axes[1].set_ylim(0.68, 1.015)
    axes[1].set_title("Per-step recall and precision", pad=6)

    axes[2].set_xticks([0, 1, 2, 4, 8, 16])
    axes[2].set_xlabel(r"Start time $t_0$ (hidden state $c_0 = 0$)")
    axes[2].set_ylabel("One-step IoU")
    axes[2].set_ylim(0.68, 1.01)
    axes[2].set_title(r"One-step IoU by starting time $t_0$", pad=6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        r"Synthetic step-1 ($t = 1$) diagnosis and $p_{t_0} = 0.25$ verification (3 seeds, mean ± std)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=len(models), frameon=False)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    fig.savefig(out_dir / "fig2_step1_diagnosis.png", dpi=300)
    plt.close(fig)


def make_fig3_ndws_benchmark(out_dir: Path) -> None:
    summary = {r["model"]: r for r in _read_csv(Path("outputs/ndws/ndws_summary.csv"))}
    subsets = _read_csv(Path("outputs/ndws/ndws_subsets.csv"))

    order = ("fc_nca", "unc_nca", "unet", "persistence")
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    ax0 = axes[0]
    ax0.set_axisbelow(True)
    metrics = [("pr_auc", "PR-AUC"), ("f1", "F1"), ("iou", "IoU")]
    x0 = np.arange(len(metrics))
    bw0 = 0.19
    for j, m in enumerate(order):
        ms = [float(summary[m][f"{mk}_mean"]) for mk, _ in metrics]
        sd = [float(summary[m][f"{mk}_std"]) for mk, _ in metrics]
        ax0.bar(
            x0 + (j - 1.5) * bw0,
            ms,
            width=bw0 * 0.92,
            yerr=_bounded_yerr(ms, sd, lo=0.0, hi=1.0),
            color=PALETTE[m],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            label=DISPLAY_NAMES[m],
        )
    ax0.set_xticks(x0)
    ax0.set_xticklabels([lbl for _, lbl in metrics])
    ax0.set_ylim(0.0, 0.44)
    ax0.set_ylabel("Score (valid pixels)")
    ax0.set_title(r"Overall NDWS test performance ($N = 1{,}689$)", pad=6)
    ax0.grid(axis="x", visible=False)

    ax1 = axes[1]
    ax1.set_axisbelow(True)
    sub_specs = [
        ("local_within_K", "Local spread\n(≤ 8 km, 43.0%)"),
        ("nonlocal_beyond_K", "Non-local jump\n(> 8 km, 45.0%)"),
        ("heavy_prev_cloud", "Cloudy day $t$\n(> 5% cloud, 5.9%)"),
    ]
    x1 = np.arange(len(sub_specs))
    bw1 = 0.19
    for j, m in enumerate(order):
        ms, sd = [], []
        for sk, _ in sub_specs:
            rec = next(r for r in subsets if r["subset"] == sk and r["model"] == m)
            ms.append(float(rec["pr_auc_mean"]))
            sd.append(float(rec["pr_auc_std"]))
        ax1.bar(
            x1 + (j - 1.5) * bw1,
            ms,
            width=bw1 * 0.92,
            yerr=_bounded_yerr(ms, sd, lo=0.0, hi=1.0),
            color=PALETTE[m],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in sub_specs], fontsize=8.0)
    ax1.set_ylim(0.0, 0.44)
    ax1.set_ylabel("PR-AUC (valid pixels)")
    ax1.set_title(r"PR-AUC by subset ($K = 8$ internal substeps)", pad=6)
    ax1.grid(axis="x", visible=False)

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
        )
        for bar, val, up in zip(bars, ms, yerr[1]):
            label_y = min(val + up + 2.0, 99.0) if val > 0.1 else 2.0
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
    ax2.set_title(r"Internal $K = 8$ fuel violations (U-Net: N/A)", pad=6)
    ax2.grid(axis="x", visible=False)

    handles, labels = ax0.get_legend_handles_labels()
    fig.suptitle(
        "NDWS (1 km, single-day) satellite benchmark (3 seeds, mean ± std)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=False)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    fig.savefig(out_dir / "fig3_ndws_benchmark.png", dpi=300)
    plt.close(fig)


def make_fig4_wsts_benchmark(out_dir: Path) -> None:
    horizons = _read_csv(Path("outputs/wsts/wsts_horizons.csv"))
    summary = _read_csv(Path("outputs/wsts/wsts_summary.csv"))

    order = ("fc_nca", "unc_nca", "unet", "persistence")
    days = np.arange(1, 6)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    for ax, gsize, marker, title in (
        (axes[0], 64, "o", "64×64 test horizon curve (375 m)"),
        (axes[1], 128, "s", "Zero-shot 128×128 horizon curve"),
    ):
        for m in order:
            sub = sorted(
                [r for r in horizons if int(r["grid_size"]) == gsize and r["model"] == m],
                key=lambda r: int(r["day"]),
            )
            ms = np.array([float(r["pr_auc_mean"]) for r in sub])
            sd = np.array([float(r["pr_auc_std"]) for r in sub])
            lw = 2.2 if m == "fc_nca" else 1.8
            ls = "--" if m == "persistence" else "-"
            ax.plot(
                days,
                ms,
                marker=marker,
                markersize=5.2,
                linewidth=lw,
                linestyle=ls,
                color=PALETTE[m],
                label=DISPLAY_NAMES[m],
            )
            if np.any(sd > 0):
                ax.fill_between(days, np.maximum(0.0, ms - sd), ms + sd, color=PALETTE[m], alpha=0.14)
        ax.set_xticks(days)
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_ylabel("PR-AUC (valid pixels)")
        ax.set_ylim(0.0, 0.38)
        ax.set_title(title, pad=6)

    ax2 = axes[2]
    ax2.set_axisbelow(True)
    grids = (64, 128)
    x2 = np.arange(len(grids))
    bw2 = 0.19
    for j, m in enumerate(order):
        ms, sd = [], []
        for g in grids:
            rec = next(r for r in summary if int(r["grid_size"]) == g and r["model"] == m)
            ms.append(100.0 * float(rec["reburn_rate_mean"]))
            sd.append(100.0 * float(rec["reburn_rate_std"]))
        ax2.bar(
            x2 + (j - 1.5) * bw2,
            ms,
            width=bw2 * 0.92,
            yerr=_bounded_yerr(ms, sd, lo=0.0, hi=100.0),
            color=PALETTE[m],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["64×64 test", "128×128 zero-shot"])
    ax2.set_ylim(0.0, 62.0)
    ax2.set_ylabel("Re-burn false-positive rate (%)")
    ax2.set_title("Multi-day re-burn on burned pixels", pad=6)
    ax2.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "WildfireSpreadTS (375 m VIIRS, 5 days) benchmark (5 seeds, mean ± std)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=False)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    fig.savefig(out_dir / "fig4_wsts_benchmark.png", dpi=300)
    plt.close(fig)


def main() -> None:
    _setup_rc()
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_clamp_ablation(out_dir)
    make_fig2_step1_diagnosis(out_dir)
    make_fig3_ndws_benchmark(out_dir)
    make_fig4_wsts_benchmark(out_dir)
    print(f"Generated 4 English 300-DPI figures in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
