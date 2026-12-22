"""Multi-seed quantitative evaluation and publication-clean figure generation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import SyntheticWildfireDataset
from src.metrics import benchmark_inference_latency, evaluate_rollout_horizons
from src.models import PersistenceBaseline, RuleBasedCA
from src.sim.wildfire import SimulatorConfig
from src.train import build_model

MODEL_DISPLAY: Dict[str, str] = {
    "persistence": "Persistence",
    "rule_ca": "Rule-Based CA",
    "unet": "2D U-Net",
    "unc_nca": "Unconstrained NCA",
    "fc_nca": "FC-NCA (Ours)",
}

MODEL_COLORS: Dict[str, str] = {
    "persistence": "#7f7f7f",
    "rule_ca": "#d95f02",
    "unet": "#1f77b4",
    "unc_nca": "#9467bd",
    "fc_nca": "#2ca02c",
}

NEURAL_MODELS = ("fc_nca", "unc_nca", "unet")
ALL_MODEL_ORDER = ("fc_nca", "unc_nca", "unet", "rule_ca", "persistence")


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        return float(arr[0]) if arr.size == 1 else 0.0, 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def load_rule_based_ca(ckpt_root: Path, device: torch.device) -> RuleBasedCA:
    """Load validation-calibrated RuleBasedCA parameters if available."""
    cal_path = ckpt_root / "rule_based_ca.json"
    if cal_path.exists():
        with open(cal_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        model = RuleBasedCA.from_param_dict(payload.get("params", {}))
    else:
        model = RuleBasedCA()
    return model.to(device).eval()


def discover_seeds(cfg: dict, ckpt_root: Path) -> List[int]:
    """Return all configured seeds that have trained checkpoints available."""
    configured = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 42)])]
    found = [s for s in configured if (ckpt_root / f"seed_{s}").is_dir()]
    if found:
        return found
    return [int(cfg.get("seed", 42))]


def load_models_for_seed(
    cfg: dict,
    ckpt_root: Path,
    seed: int,
    device: torch.device,
) -> Dict[str, torch.nn.Module]:
    """Load non-learned baselines and trained neural checkpoints for a specific seed."""
    models: Dict[str, torch.nn.Module] = {
        "persistence": PersistenceBaseline().to(device).eval(),
        "rule_ca": load_rule_based_ca(ckpt_root, device),
    }
    seed_dir = ckpt_root / f"seed_{seed}"
    for name in ("unet", "unc_nca", "fc_nca"):
        model = build_model(name, cfg).to(device)
        ckpt_path = seed_dir / name / "best.pt"
        if not ckpt_path.exists():
            ckpt_path = ckpt_root / name / "best.pt"
        if ckpt_path.exists():
            payload = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(payload["state_dict"])
        model.eval()
        models[name] = model
    return models


def load_all_models(
    cfg: dict,
    ckpt_root: Path,
    device: torch.device,
    seed: int | None = None,
) -> Dict[str, torch.nn.Module]:
    """Convenience loader for a single default seed (used by the interactive demo)."""
    default_seed = int(seed if seed is not None else cfg.get("seed", 42))
    return load_models_for_seed(cfg, ckpt_root, default_seed, device)


@torch.no_grad()
def run_model_on_dataset(
    model: torch.nn.Module,
    dataset: SyntheticWildfireDataset,
    steps: int,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Run autoregressive rollouts over an entire dataset, returning CPU tensors."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    f_preds, u_preds = [], []
    f_trues, u_trues = [], []
    f0s, u0s = [], []

    for batch in loader:
        static = batch["static"].to(device)
        fire = batch["fire"].to(device)
        fuel = batch["fuel"].to(device)
        f0 = fire[:, 0]
        u0 = fuel[:, 0]
        fp, up = model.rollout(static, f0, u0, steps=steps)
        f_preds.append(fp.float().cpu())
        u_preds.append(up.float().cpu())
        f_trues.append(fire[:, 1 : steps + 1].float().cpu())
        u_trues.append(fuel[:, 1 : steps + 1].float().cpu())
        f0s.append(f0.float().cpu())
        u0s.append(u0.float().cpu())

    return (
        torch.cat(f_preds, dim=0),
        torch.cat(u_preds, dim=0),
        torch.cat(f_trues, dim=0),
        torch.cat(u_trues, dim=0),
        torch.cat(f0s, dim=0),
        torch.cat(u0s, dim=0),
    )


def aggregate_model_runs(per_seed_runs: List[dict], horizons: Sequence[int]) -> dict:
    """Aggregate evaluation dictionaries across seeds into mean and std."""

    def agg_section(section_key: str) -> Dict[str, Dict[str, float]]:
        keys = list(per_seed_runs[0][section_key].keys())
        out = {}
        for k in keys:
            m, s = _mean_std([r[section_key][k] for r in per_seed_runs])
            out[k] = {"mean": m, "std": s}
        return out

    overall = agg_section("overall")
    physical = agg_section("physical")

    lat_m, lat_s = _mean_std([r["latency_ms_per_step"] for r in per_seed_runs])

    T = len(per_seed_runs[0]["per_step"])
    per_step_agg = []
    for t in range(T):
        step_rec: Dict[str, float] = {"step": t + 1}
        for k in ("iou", "f1", "pr_auc", "fire_mae", "fuel_mae"):
            m, s = _mean_std([r["per_step"][t][k] for r in per_seed_runs])
            step_rec[f"{k}_mean"] = m
            step_rec[f"{k}_std"] = s
        per_step_agg.append(step_rec)

    horizons_agg = {}
    for h in horizons:
        if 1 <= h <= T:
            horizons_agg[f"t={h}"] = per_step_agg[h - 1]

    return {
        "n_seeds": len(per_seed_runs),
        "param_count": int(per_seed_runs[0]["param_count"]),
        "latency_ms_per_step": {"mean": round(lat_m, 4), "std": round(lat_s, 4)},
        "overall": overall,
        "physical": physical,
        "horizons": horizons_agg,
        "per_step": per_step_agg,
        "per_seed": per_seed_runs,
    }


def plot_horizon_curves(results: Dict[str, dict], out_path: Path, n_seeds: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharex=True)
    metric_specs = [
        ("iou", "IoU (Jaccard)"),
        ("f1", "F1 Score"),
        ("pr_auc", "PR-AUC"),
    ]
    for ax, (key, ylabel) in zip(axes, metric_specs):
        for name in ALL_MODEL_ORDER:
            if name not in results:
                continue
            per_step = results[name]["per_step"]
            xs = np.array([s["step"] for s in per_step])
            ys = np.array([s[f"{key}_mean"] for s in per_step])
            sd = np.array([s[f"{key}_std"] for s in per_step])
            lw = 2.4 if name == "fc_nca" else 1.7
            ls = "-" if name in NEURAL_MODELS else "--"
            ax.plot(
                xs,
                ys,
                label=MODEL_DISPLAY[name],
                color=MODEL_COLORS[name],
                linewidth=lw,
                linestyle=ls,
            )
            if np.any(sd > 0):
                ax.fill_between(
                    xs,
                    np.clip(ys - sd, 0.0, 1.0),
                    np.clip(ys + sd, 0.0, 1.0),
                    color=MODEL_COLORS[name],
                    alpha=0.16,
                )
        ax.set_xlabel("Rollout Step")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        f"Wildfire Spread Prediction Across Rollout Horizon (64x64 Test Set, mean ± std over {n_seeds} seeds)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_physical_consistency(
    results: Dict[str, dict], out_path: Path, n_seeds: int
) -> None:
    names = [n for n in ALL_MODEL_ORDER if n in results]
    labels = [MODEL_DISPLAY[n] for n in names]
    colors = [MODEL_COLORS[n] for n in names]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))
    specs = [
        (
            "fuel_increase_rate",
            "fuel_inc_mag_violating",
            "Fuel Increase Violation (>1e-3)",
            100.0,
            "%",
        ),
        (
            "neg_fuel_rate",
            "neg_fuel_mag_violating",
            "Negative Fuel Violation (<-1e-3)",
            100.0,
            "%",
        ),
        ("fuel_conservation_drift", None, "Final Total Fuel Drift", 100.0, "%"),
    ]
    for ax, (key, mag_key, title, scale, unit) in zip(axes, specs):
        means = [results[n]["physical"][key]["mean"] * scale for n in names]
        stds = [results[n]["physical"][key]["std"] * scale for n in names]
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=3.5,
            color=colors,
            width=0.60,
            error_kw={"elinewidth": 1.1},
        )
        ax.set_title(title, fontsize=9.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel(f"Lower is better ({unit})")
        ax.grid(True, axis="y", alpha=0.25)
        top = max((m + s for m, s in zip(means, stds)), default=1.0)
        ax.set_ylim(0.0, max(top * 1.28, 1.0))
        for bar, n, m, s in zip(bars, names, means, stds):
            txt = f"{m:.2f}%"
            if mag_key is not None and m > 0.005:
                mag = results[n]["physical"][mag_key]["mean"]
                txt += f"\n(μ={mag:.3f})"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + s + max(top * 0.03, 0.04),
                txt,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.suptitle(
        f"Physical Consistency Violations on 64x64 Test Rollouts (32 Steps, eps=1e-3, {n_seeds} seeds)",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_rollout(
    sample_preds: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    f_true: torch.Tensor,
    u_true: torch.Tensor,
    f0: torch.Tensor,
    u0: torch.Tensor,
    out_path: Path,
    snap_steps: Tuple[int, ...] = (0, 8, 16, 24, 32),
) -> None:
    rows = [("Ground Truth", f_true, u_true)]
    for name in ("fc_nca", "unc_nca", "unet", "rule_ca"):
        if name in sample_preds:
            rows.append(
                (MODEL_DISPLAY[name], sample_preds[name][0], sample_preds[name][1])
            )

    fig, axes = plt.subplots(
        len(rows), len(snap_steps), figsize=(2.4 * len(snap_steps), 2.2 * len(rows))
    )
    for r_idx, (title, f_seq, u_seq) in enumerate(rows):
        for c_idx, step in enumerate(snap_steps):
            ax = axes[r_idx, c_idx]
            if step == 0:
                f_img = f0[0].numpy()
                u_img = u0[0].numpy()
            else:
                f_img = f_seq[step - 1, 0].numpy()
                u_img = u_seq[step - 1, 0].numpy()

            rgb = np.zeros((*u_img.shape, 3), dtype=np.float32)
            u_clamped = np.clip(u_img, 0.0, 1.0)
            rgb[..., 0] = 0.14 + 0.16 * u_clamped
            rgb[..., 1] = 0.14 + 0.44 * u_clamped
            rgb[..., 2] = 0.12 + 0.08 * u_clamped

            neg_mask = u_img < -0.02
            rgb[neg_mask] = np.array([0.0, 0.85, 1.0], dtype=np.float32)

            f_c = np.clip(f_img, 0.0, 1.0)
            fire_alpha = np.clip(f_c * 1.4, 0.0, 1.0)[..., None]
            fire_rgb = np.stack(
                [
                    np.clip(0.95 + 0.05 * f_c, 0.0, 1.0),
                    np.clip(0.20 + 0.78 * f_c, 0.0, 1.0),
                    np.clip(0.05 + 0.25 * (f_c**2), 0.0, 1.0),
                ],
                axis=-1,
            )
            rgb = (1.0 - fire_alpha) * rgb + fire_alpha * fire_rgb
            ax.imshow(np.clip(rgb, 0.0, 1.0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"t = {step}", fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=9)

    fig.suptitle(
        "Qualitative Rollout Comparison (Fuel = Green, Fire = Orange/Yellow, Negative Fuel = Cyan)",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained wildfire models across seeds and baselines."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(args.output_dir or cfg["output_dir"])
    ckpt_root = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds = args.seeds if args.seeds is not None else discover_seeds(cfg, ckpt_root)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    ecfg = cfg["evaluation"]
    grid_size = int(cfg["simulator"]["train_grid_size"])
    horizons = [int(h) for h in ecfg["horizons"]]
    max_steps = max(horizons)
    fire_threshold = float(ecfg["fire_threshold"])
    depleted_thresh = float(ecfg["depleted_fuel_threshold"])
    violation_eps = float(ecfg.get("violation_eps", 1.0e-3))

    test_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=grid_size,
        episode_steps=max_steps,
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )

    per_model_seed_runs: Dict[str, List[dict]] = {m: [] for m in ALL_MODEL_ORDER}
    sample_preds: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    sample_gt = None

    # Deterministic baselines evaluated once.
    base_models = {
        "persistence": PersistenceBaseline().to(device).eval(),
        "rule_ca": load_rule_based_ca(ckpt_root, device),
    }
    for name, model in base_models.items():
        fp, up, ft, ut, f0, u0 = run_model_on_dataset(
            model, test_ds, steps=max_steps, device=device
        )
        if sample_gt is None:
            sample_gt = (ft[0], ut[0], f0[0], u0[0])
        sample_preds[name] = (fp[0], up[0])
        ev = evaluate_rollout_horizons(
            fp,
            up,
            ft,
            ut,
            f0,
            u0,
            horizons=horizons,
            fire_threshold=fire_threshold,
            depleted_fuel_threshold=depleted_thresh,
            violation_eps=violation_eps,
        )
        ev["seed"] = 0
        ev["param_count"] = int(model.count_parameters())
        ev["latency_ms_per_step"] = round(
            benchmark_inference_latency(model, grid_size=grid_size, device=device), 4
        )
        per_model_seed_runs[name].append(ev)

    # Neural models evaluated across all seeds.
    for seed in seeds:
        models_s = load_models_for_seed(cfg, ckpt_root, seed, device)
        for name in NEURAL_MODELS:
            model = models_s[name]
            fp, up, ft, ut, f0, u0 = run_model_on_dataset(
                model, test_ds, steps=max_steps, device=device
            )
            if seed == seeds[0]:
                sample_preds[name] = (fp[0], up[0])
            ev = evaluate_rollout_horizons(
                fp,
                up,
                ft,
                ut,
                f0,
                u0,
                horizons=horizons,
                fire_threshold=fire_threshold,
                depleted_fuel_threshold=depleted_thresh,
                violation_eps=violation_eps,
            )
            ev["seed"] = seed
            ev["param_count"] = int(model.count_parameters())
            ev["latency_ms_per_step"] = round(
                benchmark_inference_latency(model, grid_size=grid_size, device=device),
                4,
            )
            per_model_seed_runs[name].append(ev)

    results: Dict[str, dict] = {}
    print(
        f"\n=== Multi-Seed Evaluation ({len(seeds)} seeds: {seeds}, violation_eps={violation_eps:.0e}) ==="
    )
    for name in ("persistence", "rule_ca", "unet", "unc_nca", "fc_nca"):
        agg = aggregate_model_runs(per_model_seed_runs[name], horizons)
        results[name] = agg
        ov = agg["overall"]
        ph = agg["physical"]
        t32 = agg["horizons"][f"t={max_steps}"]
        print(
            f"{MODEL_DISPLAY[name]:18s} | params={agg['param_count']:7d} | "
            f"IoU={ov['iou']['mean']:.4f}±{ov['iou']['std']:.4f} "
            f"F1={ov['f1']['mean']:.4f}±{ov['f1']['std']:.4f} "
            f"PR-AUC={ov['pr_auc']['mean']:.4f}±{ov['pr_auc']['std']:.4f} | "
            f"IoU(t={max_steps})={t32['iou_mean']:.4f}±{t32['iou_std']:.4f} | "
            f"neg_u={ph['neg_fuel_rate']['mean'] * 100:5.2f}% (mag={ph['neg_fuel_mag_violating']['mean']:.4f}) "
            f"u_inc={ph['fuel_increase_rate']['mean'] * 100:5.2f}% (mag={ph['fuel_inc_mag_violating']['mean']:.4f}) "
            f"drift={ph['fuel_conservation_drift']['mean'] * 100:5.2f}%"
        )

    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {"seeds": seeds, "violation_eps": violation_eps, "models": results},
            f,
            indent=2,
        )

    # Save flat aggregated CSV summary.
    summary_rows = []
    for name in ("persistence", "rule_ca", "unet", "unc_nca", "fc_nca"):
        m = results[name]
        row = {
            "model": name,
            "display_name": MODEL_DISPLAY[name],
            "n_seeds": m["n_seeds"],
            "param_count": m["param_count"],
            "latency_ms_mean": m["latency_ms_per_step"]["mean"],
            "latency_ms_std": m["latency_ms_per_step"]["std"],
        }
        for k in ("iou", "f1", "pr_auc", "fire_mae"):
            row[f"overall_{k}_mean"] = m["overall"][k]["mean"]
            row[f"overall_{k}_std"] = m["overall"][k]["std"]
        for k in (
            "reburn_rate",
            "gt_scar_fp_rate",
            "neg_fuel_rate",
            "neg_fuel_mag_all",
            "neg_fuel_mag_violating",
            "fuel_increase_rate",
            "fuel_inc_mag_all",
            "fuel_inc_mag_violating",
            "fuel_conservation_drift",
            "spontaneous_ignition_rate",
            "fuel_mae",
        ):
            row[f"{k}_mean"] = m["physical"][k]["mean"]
            row[f"{k}_std"] = m["physical"][k]["std"]
        for h in horizons:
            hm = m["horizons"].get(f"t={h}")
            if hm:
                row[f"iou_t{h}_mean"] = hm["iou_mean"]
                row[f"iou_t{h}_std"] = hm["iou_std"]
                row[f"f1_t{h}_mean"] = hm["f1_mean"]
                row[f"f1_t{h}_std"] = hm["f1_std"]
                row[f"pr_auc_t{h}_mean"] = hm["pr_auc_mean"]
                row[f"pr_auc_t{h}_std"] = hm["pr_auc_std"]
        summary_rows.append(row)

    with open(out_dir / "eval_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    horizon_rows: List[dict] = []
    for name in ("persistence", "rule_ca", "unet", "unc_nca", "fc_nca"):
        for s in results[name]["per_step"]:
            horizon_rows.append({"model": name, **s})
    with open(out_dir / "eval_horizons.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(horizon_rows[0].keys()))
        writer.writeheader()
        writer.writerows(horizon_rows)

    plot_horizon_curves(results, fig_dir / "horizon_curves.png", n_seeds=len(seeds))
    plot_physical_consistency(
        results, fig_dir / "physical_consistency.png", n_seeds=len(seeds)
    )
    assert sample_gt is not None
    plot_qualitative_rollout(
        sample_preds=sample_preds,
        f_true=sample_gt[0],
        u_true=sample_gt[1],
        f0=sample_gt[2],
        u0=sample_gt[3],
        out_path=fig_dir / "qualitative_rollout.png",
    )
    print(f"Saved multi-seed evaluation summaries and figures to {out_dir}")


if __name__ == "__main__":
    main()
