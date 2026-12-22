"""Post-hoc clamp(0, 1) ablation: does clamping the baselines at every step buy physics?

Wraps the existing 3-seed Unconstrained NCA and 2D U-Net checkpoints so that fire and fuel are
clamped to [0, 1] after every autoregressive step, and compares them with their unclamped
selves and FC-NCA on three synthetic regimes: the 64x64 test split, 256x256 zero-shot scaling,
and the width 1-3 firebreak sweep. Clamping zeroes negative fuel by construction; the question
is whether it stops fuel from being created (u_{t+1} > u_t + eps) and fire leaking through breaks.

Writes outputs/ablations/clamp_ablation.csv and outputs/ablations/clamp_ablation.png.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.eval import discover_seeds, load_models_for_seed, run_model_on_dataset
from src.experiments.case_studies import _place_downwind_firebreak
from src.metrics import compute_fire_mask_metrics, evaluate_rollout_horizons
from src.sim.wildfire import SimulatorConfig, WildfireSimulator

VARIANTS = (
    "fc_nca",
    "unc_nca",
    "unc_nca+clamp",
    "unc_nca+mono_clamp",
    "unet",
    "unet+clamp",
    "unet+mono_clamp",
)
DISPLAY = {
    "fc_nca": "FC-NCA",
    "unc_nca": "Unconstrained NCA",
    "unc_nca+clamp": "Unconstrained NCA + clamp",
    "unc_nca+mono_clamp": "Unconstrained NCA + mono. clamp",
    "unet": "2D U-Net",
    "unet+clamp": "2D U-Net + clamp",
    "unet+mono_clamp": "2D U-Net + mono. clamp",
}
SHORT = {
    "fc_nca": "FC-NCA",
    "unc_nca": "Unc. NCA",
    "unc_nca+clamp": "Unc. NCA\n+ clamp",
    "unc_nca+mono_clamp": "Unc. NCA\n+ mono",
    "unet": "U-Net",
    "unet+clamp": "U-Net\n+ clamp",
    "unet+mono_clamp": "U-Net\n+ mono",
}
COLORS = {
    "fc_nca": "#D94826",
    "unc_nca": "#2B2B2B",
    "unc_nca+clamp": "#6E6E6E",
    "unc_nca+mono_clamp": "#A8A8A8",
    "unet": "#2E6F95",
    "unet+clamp": "#6BA3C2",
    "unet+mono_clamp": "#A8CCE0",
}


class PostHocClamp(nn.Module):
    """Clamp fire and fuel to [0, 1] after every step of a wrapped rollout model."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @torch.no_grad()
    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        has_hidden = hasattr(self.inner, "init_hidden")
        f, u = f0, u0
        c = self.inner.init_hidden(f0) if has_hidden else None
        fires, fuels = [], []
        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                mask = firebreak_at[1].to(device=u.device)
                u = torch.where(mask, torch.zeros_like(u), u)
                f = torch.where(mask, torch.zeros_like(f), f)
            if has_hidden:
                f, u, c = self.inner.step(static, f, u, c)
            else:
                f, u = self.inner.step(static, f, u)
            f, u = f.clamp(0.0, 1.0), u.clamp(0.0, 1.0)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)


class PostHocMonotonicClamp(nn.Module):
    """Clamp fire to [0, 1] and fuel monotonically to [0, u_prev] after every step."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @torch.no_grad()
    def rollout(
        self,
        static: torch.Tensor,
        f0: torch.Tensor,
        u0: torch.Tensor,
        steps: int,
        firebreak_at: Optional[Tuple[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        has_hidden = hasattr(self.inner, "init_hidden")
        f, u = f0, u0.clamp(0.0, 1.0)
        c = self.inner.init_hidden(f0) if has_hidden else None
        fires, fuels = [], []
        for t in range(steps):
            if firebreak_at is not None and t == firebreak_at[0]:
                mask = firebreak_at[1].to(device=u.device)
                u = torch.where(mask, torch.zeros_like(u), u)
                f = torch.where(mask, torch.zeros_like(f), f)
            u_prev = u
            if has_hidden:
                f, u, c = self.inner.step(static, f, u, c)
            else:
                f, u = self.inner.step(static, f, u)
            f = f.clamp(0.0, 1.0)
            u = torch.minimum(u, u_prev).clamp_min(0.0)
            fires.append(f)
            fuels.append(u)
        return torch.stack(fires, dim=1), torch.stack(fuels, dim=1)


def variant_model(models: Dict[str, nn.Module], variant: str) -> nn.Module:
    if variant.endswith("+mono_clamp"):
        base = variant[: -len("+mono_clamp")]
        return PostHocMonotonicClamp(models[base]).eval()
    if variant.endswith("+clamp"):
        base = variant[: -len("+clamp")]
        return PostHocClamp(models[base]).eval()
    return models[variant]


def mean_std(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else 0.0)


@torch.no_grad()
def eval_split(model, ds, steps, cfg, device, batch_size) -> Dict[str, float]:
    ecfg = cfg["evaluation"]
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
        fire_threshold=float(ecfg["fire_threshold"]),
        depleted_fuel_threshold=float(ecfg["depleted_fuel_threshold"]),
        violation_eps=float(ecfg.get("violation_eps", 1.0e-3)),
    )
    ph = ev["physical"]
    return {
        "iou": ev["overall"]["iou"],
        "pr_auc": ev["overall"]["pr_auc"],
        "neg_fuel_pct": 100.0 * ph["neg_fuel_rate"],
        "fuel_inc_pct": 100.0 * ph["fuel_increase_rate"],
        "fuel_inc_mag": ph["fuel_inc_mag_violating"],
        "spont_ign_pct": 100.0 * ph["spontaneous_ignition_rate"],
        "fuel_drift_pct": 100.0 * ph["fuel_conservation_drift"],
    }


@torch.no_grad()
def firebreak_scenarios(cfg: dict, width: int, device: torch.device) -> list:
    """Same scenarios as Case Study 2 (episode seeds 30000+i, break inserted at firebreak_step)."""
    cc = cfg["evaluation"]["case_studies"]
    sim = WildfireSimulator(SimulatorConfig.from_dict(cfg["simulator"]))
    size, steps, fb_step = (
        int(cc["firebreak_grid_size"]),
        int(cc["firebreak_steps"]),
        int(cc["firebreak_step"]),
    )
    out = []
    for i in range(int(cc["firebreak_episodes"])):
        seed = 30000 + i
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


@torch.no_grad()
def eval_firebreak(model, scenarios, cfg, eps: float) -> Dict[str, float]:
    cc = cfg["evaluation"]["case_studies"]
    steps, fb_step = int(cc["firebreak_steps"]), int(cc["firebreak_step"])
    thr = float(cfg["evaluation"]["fire_threshold"])
    contained, bleed, regrow, inc, ious = [], [], [], [], []
    for init, gt_f, fb_mask, protected in scenarios:
        fp, up = model.rollout(
            init.static,
            init.fire,
            init.fuel,
            steps=steps,
            firebreak_at=(fb_step, fb_mask),
        )
        post_f, post_u = fp[:, fb_step:], up[:, fb_step:]
        n_bleed = int(((post_f.max(dim=1).values >= thr) & protected).sum())
        contained.append(float(n_bleed == 0))
        bleed.append(n_bleed)
        # Leakage path: fuel reappearing inside the zero-fuel break after it is cut.
        in_break = fb_mask.expand_as(post_u)
        regrow.append(float((post_u[in_break] > eps).float().mean()))
        u_full = torch.cat([init.fuel.unsqueeze(1), up], dim=1)
        inc.append(float(((u_full[:, 1:] - u_full[:, :-1]) > eps).float().mean()))
        ious.append(
            compute_fire_mask_metrics(
                post_f, gt_f[:, 1:][:, fb_step:], fire_threshold=thr
            )["iou"]
        )
    return {
        "containment_pct": 100.0 * float(np.mean(contained)),
        "bleed_cells": float(np.mean(bleed)),
        "break_regrowth_pct": 100.0 * float(np.mean(regrow)),
        "fuel_inc_pct": 100.0 * float(np.mean(inc)),
        "post_break_iou": float(np.mean(ious)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="outputs/ablations")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_root = Path(cfg["output_dir"]) / "checkpoints"
    seeds = args.seeds or discover_seeds(cfg, ckpt_root)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    eps = float(cfg["evaluation"].get("violation_eps", 1.0e-3))
    cc = cfg["evaluation"]["case_studies"]

    test64 = SyntheticWildfireDataset(
        num_episodes=int(cfg["data"]["n_test"]),
        grid_size=64,
        episode_steps=32,
        seed_offset=int(cfg["data"]["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    big = max(int(s) for s in cc["zero_shot_sizes"])
    test_big = SyntheticWildfireDataset(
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

    per: Dict[Tuple[str, str], List[Dict[str, float]]] = {}
    for seed in seeds:
        models = load_models_for_seed(cfg, ckpt_root, seed, device)
        for v in VARIANTS:
            m = variant_model(models, v)
            per.setdefault(("test64", v), []).append(
                eval_split(m, test64, 32, cfg, device, 16)
            )
            per.setdefault((f"zeroshot{big}", v), []).append(
                eval_split(m, test_big, int(cc["zero_shot_steps"]), cfg, device, 4)
            )
            for w in widths:
                per.setdefault((f"firebreak_w{w}", v), []).append(
                    eval_firebreak(m, scen[w], cfg, eps)
                )
        print(f"seed {seed} done", flush=True)

    rows = []
    for (regime, v), runs in per.items():
        row = {
            "regime": regime,
            "variant": v,
            "display_name": DISPLAY[v],
            "n_seeds": len(runs),
        }
        for k in runs[0]:
            row[f"{k}_mean"], row[f"{k}_std"] = mean_std([r[k] for r in runs])
        rows.append(row)
    keys = sorted(
        {k for r in rows for k in r},
        key=lambda k: (k not in ("regime", "variant", "display_name", "n_seeds"), k),
    )
    with open(out / "clamp_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    panels = [
        ("test64", "iou", "IoU, 64×64 test"),
        ("test64", "fuel_inc_pct", "Fuel increase (% cell-steps), 64×64"),
        (f"zeroshot{big}", "fuel_inc_pct", f"Fuel increase (%), {big}×{big} zero-shot"),
        ("firebreak", "containment_pct", "Firebreak containment (%)"),
        ("firebreak", "break_regrowth_pct", "Fuel regrown inside the break (%)"),
        ("test64", "neg_fuel_pct", "Negative fuel (% cells), 64×64"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    n_var = len(VARIANTS)
    for ax, (regime, key, title) in zip(axes.ravel(), panels):
        if regime == "firebreak":
            x = np.arange(len(widths))
            bw = 0.80 / n_var
            for j, v in enumerate(VARIANTS):
                r = [
                    next(
                        rr
                        for rr in rows
                        if rr["regime"] == f"firebreak_w{w}" and rr["variant"] == v
                    )
                    for w in widths
                ]
                ms = np.array([q[f"{key}_mean"] for q in r], dtype=np.float64)
                sd = np.array([q[f"{key}_std"] for q in r], dtype=np.float64)
                yerr = np.vstack([np.minimum(ms, sd), sd])
                ax.bar(
                    x + (j - (n_var - 1) / 2.0) * bw,
                    ms,
                    bw,
                    yerr=yerr,
                    color=COLORS[v],
                    label=DISPLAY[v],
                    capsize=2,
                )
            ax.set_xticks(x)
            ax.set_xticklabels([f"width {w}" for w in widths])
        else:
            r = [
                next(rr for rr in rows if rr["regime"] == regime and rr["variant"] == v)
                for v in VARIANTS
            ]
            ms = np.array([q[f"{key}_mean"] for q in r], dtype=np.float64)
            sd = np.array([q[f"{key}_std"] for q in r], dtype=np.float64)
            yerr = np.vstack([np.minimum(ms, sd), sd])
            ax.bar(
                range(n_var),
                ms,
                yerr=yerr,
                color=[COLORS[v] for v in VARIANTS],
                capsize=3,
            )
            ax.set_xticks(range(n_var))
            ax.set_xticklabels([SHORT[v] for v in VARIANTS], fontsize=8)
        ax.set_ylim(bottom=0.0)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.suptitle(
        f"Post-hoc clamp(0, 1) and monotonic clamp ablation, mean ± std over {len(seeds)} seeds",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.savefig(out / "clamp_ablation.png", dpi=170)

    for r in rows:
        print(
            r["regime"],
            r["variant"],
            {k[:-5]: round(r[k], 3) for k in r if k.endswith("_mean")},
        )


if __name__ == "__main__":
    main()
