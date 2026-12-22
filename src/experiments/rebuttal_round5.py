"""Round 5 Final 2x2 Design & Diagnostic Verification:
  1. Complete 2x2 Design: 2D U-Net (No-Norm) + Train-Time Reachability Mask (tau=1e-2)
     across Synthetic (3 seeds, p_t0=0.25), NDWS (3 seeds, K=8), and WSTS (5 seeds, 64/128 + FB).
  2. Fair p_t0 = 0.25 Control for unmasked 2D U-Net (No-Norm) on Synthetic (3 seeds).
  3. AgnosticScarGatedHybridNCA gradient-flow & theta_u initialization sensitivity sweep
     (u_thresh_init in {0.30, 0.50, 0.70}, 3 seeds each on Misspecification Regimes A & B).
  4. Zero-retraining diagnostics:
     4A. FLOPs / MACs & wall-clock latency audit (b=1 and b=16, bf16 on RTX 5060)
     4B. Table 8 Row-11 exact Wilcoxon W and p-value audit
     4C. Substep-level vs. day-level WSTS reachability firebreak diagnostic

All new checkpoints and outputs go strictly under outputs/rebuttal_v4/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.data.ndws import NDWSDataset
from src.data.wsts import WildfireSpreadTSDataset
from src.eval import _mean_std
from src.experiments.audit_paper_numbers import _compute_masked_pr
from src.experiments.clamp_ablation import (
    eval_firebreak,
    eval_split,
    firebreak_scenarios,
)
from src.experiments.ndws_benchmark import (
    MaskedNDWSLoss,
    build_ndws_model,
    compute_masked_binary_metrics,
    tune_threshold_on_val,
)
from src.experiments.rebuttal_round3 import (
    _build_wsts_downwind_firebreak,
    _eval_step1_dataset,
    _haze_stats,
    _measure_unburned_spontaneous_ignition,
    _per_chip_ndws_metrics,
)
from src.experiments.rebuttal_round4 import (
    _BurnHistoryWrapper,
    _load_syn_ckpt,
    _predict_wsts_reach,
    _train_synthetic_generic,
    _write_csv,
)
from src.experiments.significance import (
    group_metrics,
    paired_bootstrap_ci,
    significance_rows,
)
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
    TiledUNetWrapper,
    TrainTimeReachabilityWrapper,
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

OUT_DIR = Path("outputs/rebuttal_v4")
CKPT_DIR = OUT_DIR / "checkpoints"


def _merge_traintime_csv() -> None:
    """Combine per-benchmark train-time reachability CSVs into unet_nonorm_traintime_mask.csv."""
    parts = [
        OUT_DIR / "_tt_syn.csv",
        OUT_DIR / "_tt_ndws.csv",
        OUT_DIR / "_tt_wsts.csv",
    ]
    rows: List[dict] = []
    for p in parts:
        if p.exists():
            with open(p, encoding="utf-8") as f:
                rows.extend(list(csv.DictReader(f)))
    if rows:
        _write_csv(OUT_DIR / "unet_nonorm_traintime_mask.csv", rows)


# =============================================================================
# 4A: FLOPs / MACs & Wall-Clock Latency Audit (b=1 and b=16, bf16 on RTX 5060)
# =============================================================================


@torch.no_grad()
def _measure_flops_and_latency(
    fn,
    device: torch.device,
    warmup: int = 8,
    repeats: int = 25,
) -> Tuple[float, float, float]:
    """Return (total_gflops_b1, latency_ms_mean, latency_ms_std)."""
    # Exact FLOPs via PyTorch FlopCounterMode on 1 call (total FLOPs across all ops in call)
    with FlopCounterMode(display=False) as fc:
        fn()
    total_flops = float(fc.get_total_flops())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    m, sd = _mean_std(times)
    return total_flops / 1e9, m, sd


def run_compute_latency_audit(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/default.yaml", encoding="utf-8") as f:
        scfg = yaml.safe_load(f)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        ncfg = yaml.safe_load(f)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        wcfg = yaml.safe_load(f)

    amp_dtype = torch.bfloat16
    use_amp = device.type == "cuda"
    rows: List[dict] = []

    print(
        "\n=== [4A] FLOPs / MACs & Inference Latency Audit (b=1 & b=16, bf16) ===",
        flush=True,
    )

    # --- Synthetic 64x64 and 256x256 (32 steps) ---
    nc_s = scfg["models"]["fc_nca"]
    uc_s = scfg["models"]["unet"]
    syn_models = [
        (
            "fc_nca_final",
            "FC-NCA (Final)",
            FuelConservingNCA(
                hidden_channels=int(nc_s["hidden_channels"]),
                hidden_dims=nc_s["hidden_dims"],
                use_physics_constraint=True,
                fire_eps=1e-2,
            )
            .to(device)
            .eval(),
            False,
        ),
        (
            "unc_nca",
            "Unconstrained NCA",
            FuelConservingNCA(
                hidden_channels=int(nc_s["hidden_channels"]),
                hidden_dims=nc_s["hidden_dims"],
                use_physics_constraint=False,
                fire_eps=1e-4,
            )
            .to(device)
            .eval(),
            False,
        ),
        (
            "unc_nca_reach",
            "Unc. NCA + Reach. Mask",
            PostHocReachabilityWrapper(
                FuelConservingNCA(
                    hidden_channels=int(nc_s["hidden_channels"]),
                    hidden_dims=nc_s["hidden_dims"],
                    use_physics_constraint=False,
                )
                .to(device)
                .eval(),
                tau=1e-2,
            ),
            False,
        ),
        (
            "unet_gn",
            "2D U-Net (GN)",
            WildfireUNet(
                base_channels=int(uc_s["base_channels"]),
                num_groups=int(uc_s["num_groups"]),
                norm_type="group",
            )
            .to(device)
            .eval(),
            False,
        ),
        (
            "unet_nonorm",
            "2D U-Net (No-Norm)",
            WildfireUNet(
                base_channels=int(uc_s["base_channels"]),
                num_groups=int(uc_s["num_groups"]),
                norm_type="none",
            )
            .to(device)
            .eval(),
            False,
        ),
        (
            "unet_nonorm_reach",
            "2D U-Net (No-Norm) + Reach. Mask",
            PostHocReachabilityWrapper(
                WildfireUNet(
                    base_channels=int(uc_s["base_channels"]),
                    num_groups=int(uc_s["num_groups"]),
                    norm_type="none",
                )
                .to(device)
                .eval(),
                tau=1e-2,
            ),
            False,
        ),
        (
            "unet_tiled",
            "2D U-Net (Tiled Cosine)",
            TiledUNetWrapper(
                WildfireUNet(
                    base_channels=int(uc_s["base_channels"]),
                    num_groups=int(uc_s["num_groups"]),
                    norm_type="group",
                )
                .to(device)
                .eval(),
                tile_size=64,
                stride=32,
                blend="cosine",
            ),
            True,
        ),
    ]
    for grid in (64, 256):
        steps = 32
        for mkey, disp, mod, only_large in syn_models:
            if only_large and grid == 64:
                continue
            n_params = mod.count_parameters()
            # Measure b=1 FLOPs (per 1 step and full 32-step episode) + latency
            st1 = torch.randn(1, 4, grid, grid, device=device)
            f1 = torch.zeros(1, 1, grid, grid, device=device)
            f1[:, :, grid // 2 - 2 : grid // 2 + 2, grid // 2 - 2 : grid // 2 + 2] = 0.6
            u1 = torch.full((1, 1, grid, grid), 0.7, device=device)

            def _call1(m=mod, s=st1, f=f1, u=u1, k=steps):
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    return m.rollout(s, f, u, steps=k)

            gf_ep, lat1_m, lat1_sd = _measure_flops_and_latency(
                _call1, device, warmup=5, repeats=15 if grid == 256 else 25
            )
            # b=16 (or b=4 for tiled 256 to stay well under 8 GB VRAM, scaled to per-sample + noted)
            b_batch = 16 if not (only_large and grid == 256) else 4
            stb = st1.expand(b_batch, -1, -1, -1).contiguous()
            fb = f1.expand(b_batch, -1, -1, -1).contiguous()
            ub = u1.expand(b_batch, -1, -1, -1).contiguous()

            def _callb(m=mod, s=stb, f=fb, u=ub, k=steps):
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    return m.rollout(s, f, u, steps=k)

            _, latb_m, latb_sd = _measure_flops_and_latency(
                _callb, device, warmup=4, repeats=10 if grid == 256 else 20
            )
            row = {
                "benchmark": f"Synthetic_{grid}",
                "grid": f"{grid}x{grid}",
                "horizon_steps": steps,
                "model": mkey,
                "display_name": disp,
                "params": n_params,
                "gflops_per_step_b1": gf_ep / steps,
                "gflops_total_b1": gf_ep,
                "gmacs_total_b1": gf_ep / 2.0,
                "lat_b1_ms_mean": lat1_m,
                "lat_b1_ms_std": lat1_sd,
                "batch_size": b_batch,
                "lat_batch_ms_mean": latb_m,
                "lat_batch_ms_std": latb_sd,
                "lat_per_sample_batch_ms": latb_m / b_batch,
            }
            rows.append(row)
            print(
                f"  Syn {grid:3d} | {disp:34s} | {n_params:7d}p | {gf_ep:7.3f} GF/ep ({gf_ep / steps:.4f}/st) | "
                f"b=1: {lat1_m:6.2f} ms | b={b_batch:2d}: {latb_m:6.2f} ms ({latb_m / b_batch:5.2f}/ex)",
                flush=True,
            )

    # --- NDWS 64x64 (single-day, K=8 and K=32) ---
    u_ndws_gn = build_ndws_model("unet", ncfg).to(device).eval()
    u_ndws_nn = (
        WildfireUNet(
            in_channels=int(ncfg["models"]["unet"]["in_channels"]),
            base_channels=int(ncfg["models"]["unet"]["base_channels"]),
            num_groups=int(ncfg["models"]["unet"]["num_groups"]),
            out_channels=1,
            norm_type="none",
        )
        .to(device)
        .eval()
    )
    u_ndws_nn_mask = (
        TrainTimeReachabilityWrapper(u_ndws_nn, tau=1e-2, ndws_steps=8)
        .to(device)
        .eval()
    )
    fc_ndws = build_ndws_model("fc_nca", ncfg).to(device).eval()
    unc_ndws = build_ndws_model("unc_nca", ncfg).to(device).eval()

    st_n1 = torch.randn(1, 11, 64, 64, device=device)
    f_n1 = torch.zeros(1, 1, 64, 64, device=device)
    f_n1[:, :, 30:34, 30:34] = 1.0
    u_n1 = torch.full((1, 1, 64, 64), 0.5, device=device)
    st_n16 = st_n1.expand(16, -1, -1, -1).contiguous()
    f_n16 = f_n1.expand(16, -1, -1, -1).contiguous()
    u_n16 = u_n1.expand(16, -1, -1, -1).contiguous()

    ndws_bench = [
        ("fc_nca_k8", "FC-NCA (Final, K=8)", 8, fc_ndws, "nca"),
        ("fc_nca_k32", "FC-NCA (K=32)", 32, fc_ndws, "nca"),
        ("unc_nca_k8", "Unconstrained NCA (K=8)", 8, unc_ndws, "nca"),
        ("unc_nca_k32", "Unconstrained NCA (K=32)", 32, unc_ndws, "nca"),
        ("unet_gn", "2D U-Net (GN)", 1, u_ndws_gn, "unet"),
        ("unet_nonorm", "2D U-Net (No-Norm)", 1, u_ndws_nn, "unet"),
        (
            "unet_nonorm_mask_k8",
            "2D U-Net (No-Norm) + Reach. (K=8)",
            1,
            u_ndws_nn_mask,
            "unet",
        ),
    ]
    for mkey, disp, K, mod, kind in ndws_bench:
        n_params = mod.count_parameters()

        def _c1(m=mod, k=K, kd=kind):
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                return (
                    m.predict_fire_prob(st_n1, f_n1, u_n1)
                    if kd == "unet"
                    else m.rollout(st_n1, f_n1, u_n1, steps=k)
                )

        def _c16(m=mod, k=K, kd=kind):
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                return (
                    m.predict_fire_prob(st_n16, f_n16, u_n16)
                    if kd == "unet"
                    else m.rollout(st_n16, f_n16, u_n16, steps=k)
                )

        gf, l1m, l1s = _measure_flops_and_latency(_c1, device, warmup=8, repeats=30)
        _, l16m, l16s = _measure_flops_and_latency(_c16, device, warmup=8, repeats=30)
        rows.append(
            {
                "benchmark": "NDWS_64",
                "grid": "64x64",
                "horizon_steps": K,
                "model": mkey,
                "display_name": disp,
                "params": n_params,
                "gflops_per_step_b1": gf / K,
                "gflops_total_b1": gf,
                "gmacs_total_b1": gf / 2.0,
                "lat_b1_ms_mean": l1m,
                "lat_b1_ms_std": l1s,
                "batch_size": 16,
                "lat_batch_ms_mean": l16m,
                "lat_batch_ms_std": l16s,
                "lat_per_sample_batch_ms": l16m / 16.0,
            }
        )
        print(
            f"  NDWS 64 | {disp:34s} | {n_params:7d}p | {gf:7.3f} GF/day | "
            f"b=1: {l1m:6.2f} ms | b=16: {l16m:6.2f} ms ({l16m / 16:5.2f}/ex)",
            flush=True,
        )

    # --- WSTS 64x64 and 128x128 (T=5 days, NCA K=6/day = 30 steps, U-Net 5 AR steps) ---
    w_uc = wcfg["models"]["unet"]
    fc_w = build_wsts_model("fc_nca", wcfg).to(device).eval()
    unc_w = build_wsts_model("unc_nca", wcfg).to(device).eval()
    u_w_gn = build_wsts_model("unet", wcfg).to(device).eval()
    u_w_nn = (
        WildfireUNet(
            in_channels=int(w_uc["in_channels"]),
            base_channels=int(w_uc["base_channels"]),
            num_groups=int(w_uc["num_groups"]),
            out_channels=1,
            norm_type="none",
        )
        .to(device)
        .eval()
    )
    u_w_nn_mask = PostHocReachabilityWrapper(u_w_nn, tau=1e-2, steps_per_day=6).eval()
    u_w_tiled = TiledUNetWrapper(u_w_gn, tile_size=64, stride=32, blend="cosine")

    wsts_bench = [
        ("fc_nca_final", "FC-NCA (Final, K=6/day)", 30, fc_w, "nca", False),
        ("unc_nca", "Unconstrained NCA (K=6/day)", 30, unc_w, "nca", False),
        ("unet_gn", "2D U-Net (GN, AR)", 5, u_w_gn, "unet", False),
        ("unet_nonorm", "2D U-Net (No-Norm, AR)", 5, u_w_nn, "unet", False),
        (
            "unet_nonorm_reach",
            "2D U-Net (No-Norm) + Reach. Mask",
            5,
            u_w_nn_mask,
            "unet",
            False,
        ),
        ("unet_tiled", "2D U-Net (Tiled Cosine, AR)", 5, u_w_tiled, "unet", True),
    ]
    for grid in (64, 128):
        st1 = torch.randn(1, 5, 16, grid, grid, device=device)
        f1 = torch.zeros(1, 1, grid, grid, device=device)
        f1[:, :, grid // 2 - 2 : grid // 2 + 2, grid // 2 - 2 : grid // 2 + 2] = 1.0
        u1 = torch.full((1, 1, grid, grid), 0.5, device=device)
        st16 = st1.expand(16, -1, -1, -1, -1).contiguous()
        f16 = f1.expand(16, -1, -1, -1).contiguous()
        u16 = u1.expand(16, -1, -1, -1).contiguous()
        for mkey, disp, tot_st, mod, kind, only_large in wsts_bench:
            if only_large and grid == 64:
                continue
            n_params = mod.count_parameters()

            def _w1(m=mod, kd=kind, s=st1, f=f1, u=u1):
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    return (
                        m.rollout_fire_probs(s, f, u, steps=5)
                        if kd == "unet"
                        else m.rollout(s, f, u, steps=30, steps_per_forcing=6)
                    )

            def _w16(m=mod, kd=kind, s=st16, f=f16, u=u16):
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    return (
                        m.rollout_fire_probs(s, f, u, steps=5)
                        if kd == "unet"
                        else m.rollout(s, f, u, steps=30, steps_per_forcing=6)
                    )

            gf, l1m, l1s = _measure_flops_and_latency(_w1, device, warmup=6, repeats=20)
            _, l16m, l16s = _measure_flops_and_latency(
                _w16, device, warmup=6, repeats=20
            )
            rows.append(
                {
                    "benchmark": f"WSTS_{grid}",
                    "grid": f"{grid}x{grid}",
                    "horizon_steps": tot_st,
                    "model": mkey,
                    "display_name": disp,
                    "params": n_params,
                    "gflops_per_step_b1": gf / tot_st,
                    "gflops_total_b1": gf,
                    "gmacs_total_b1": gf / 2.0,
                    "lat_b1_ms_mean": l1m,
                    "lat_b1_ms_std": l1s,
                    "batch_size": 16,
                    "lat_batch_ms_mean": l16m,
                    "lat_batch_ms_std": l16s,
                    "lat_per_sample_batch_ms": l16m / 16.0,
                }
            )
            print(
                f"  WSTS{grid:3d} | {disp:34s} | {n_params:7d}p | {gf:7.3f} GF/5d  | "
                f"b=1: {l1m:6.2f} ms | b=16: {l16m:6.2f} ms ({l16m / 16:5.2f}/ex)",
                flush=True,
            )

    _write_csv(OUT_DIR / "compute_latency_audit.csv", rows)


# =============================================================================
# 4B: Table 8 Row-11 Exact Wilcoxon W & p-value Audit
# =============================================================================


def run_table8_row11_audit(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    horizon = int(cfg["wsts"]["horizon"])
    spd = int(cfg["wsts"]["internal_steps_per_day"])
    eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    uc = cfg["models"]["unet"]
    wsts_out = Path(cfg["output_dir"])

    val64 = WildfireSpreadTSDataset(
        "val", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    val128 = WildfireSpreadTSDataset(
        "val", data_dir=cfg["data_dir"], crop_size=128, random_crop=False
    )
    test128 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=128, random_crop=False
    )

    fire_scores: Dict[str, List[Dict[int, Dict[str, float]]]] = {
        "fc_nca_weak": [],
        "fc_nca_base": [],
        "unet_nat128_nonorm": [],
    }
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
        u_nat_nn = _load_syn_ckpt(
            WildfireUNet(
                in_channels=int(uc["in_channels"]),
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                out_channels=1,
                norm_type="none",
            ),
            Path("outputs/rebuttal_v3/checkpoints/unet_native128_nonorm")
            / f"seed_{s}"
            / "best.pt",
            device,
        )
        vp_b, _, vt64, vv64, _ = predict_wsts_split(
            "fc_nca",
            fc_base,
            val64,
            horizon,
            spd,
            eps,
            device,
            amp_dtype=torch.bfloat16,
        )
        vp_w, _, _, _, _ = predict_wsts_split(
            "fc_nca",
            fc_weak,
            val64,
            horizon,
            spd,
            eps,
            device,
            amp_dtype=torch.bfloat16,
        )
        vp_n, _, vt128, vv128, _ = predict_wsts_split(
            "unet",
            u_nat_nn,
            val128,
            horizon,
            spd,
            eps,
            device,
            batch_size=16,
            amp_dtype=torch.bfloat16,
        )
        th_b, _ = tune_threshold_on_val(vp_b, vt64, vv64, thresh_grid)
        th_w, _ = tune_threshold_on_val(vp_w, vt64, vv64, thresh_grid)
        th_n, _ = tune_threshold_on_val(vp_n, vt128, vv128, thresh_grid)

        for mk, pk, mod, th in (
            ("fc_nca_base", "fc_nca", fc_base, th_b),
            ("fc_nca_weak", "fc_nca", fc_weak, th_w),
            ("unet_nat128_nonorm", "unet", u_nat_nn, th_n),
        ):
            tp, _, tt, tv, _ = predict_wsts_split(
                pk,
                mod,
                test128,
                horizon,
                spd,
                eps,
                device,
                batch_size=16,
                amp_dtype=torch.bfloat16,
            )
            fire_scores[mk].append(
                group_metrics(tp, tt, tv, test128.fire_idx, threshold=th)
            )

    print(
        "\n=== [4B] Table 8 Row-11 Exact Wilcoxon W & p-value Audit (WSTS 128x128, N=25) ===",
        flush=True,
    )
    report = {}
    for comp_name, m_a, m_b in (
        ("fc_nca_weak_vs_unet_nat128_nonorm", "fc_nca_weak", "unet_nat128_nonorm"),
        ("fc_nca_weak_vs_fc_nca_base", "fc_nca_weak", "fc_nca_base"),
    ):
        report[comp_name] = {}
        fids = sorted(fire_scores[m_a][0].keys())
        for met in ("pr_auc", "f1", "iou"):
            va = np.array(
                [np.mean([sc[fid][met] for sc in fire_scores[m_a]]) for fid in fids],
                dtype=np.float64,
            )
            vb = np.array(
                [np.mean([sc[fid][met] for sc in fire_scores[m_b]]) for fid in fids],
                dtype=np.float64,
            )
            diff = va - vb
            nz = diff[diff != 0.0]
            res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            mean_d, ci_lo, ci_hi = paired_bootstrap_ci(
                va, vb, n_resamples=10_000, seed=0
            )
            entry = {
                "n_fires": len(fids),
                "n_nonzero": int(nz.size),
                "wilcoxon_W": float(res.statistic),
                "wilcoxon_p": float(res.pvalue),
                "mean_diff": float(mean_d),
                "ci95_lo": float(ci_lo),
                "ci95_hi": float(ci_hi),
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                "ties": int((diff == 0).sum()),
            }
            report[comp_name][met] = entry
            print(
                f"  {comp_name:34s} | {met:6s} | W={entry['wilcoxon_W']:5.1f} (nz={entry['n_nonzero']}) | "
                f"p={entry['wilcoxon_p']:.6f} | diff={entry['mean_diff']:+.4f} [{entry['ci95_lo']:+.4f}, {entry['ci95_hi']:+.4f}] | "
                f"wins={entry['wins']}/{entry['n_fires']}",
                flush=True,
            )

    with open(OUT_DIR / "table8_row11_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


# =============================================================================
# 4C: Substep-Level vs. Day-Level WSTS Reachability Firebreak Check
# =============================================================================


@torch.no_grad()
def run_wsts_substep_mask_check(device: torch.device) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    horizon = int(cfg["wsts"]["horizon"])
    spd = int(cfg["wsts"]["internal_steps_per_day"])
    eps = float(cfg["evaluation"]["violation_eps"])
    thresh_grid = [float(t) for t in cfg["evaluation"]["threshold_grid"]]
    uc = cfg["models"]["unet"]
    wsts_out = Path(cfg["output_dir"])

    val64 = WildfireSpreadTSDataset(
        "val", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    test128 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=128, random_crop=False
    )

    # Precompute exact firebreak geometries AND inspect whether day-0 fire already exists in `prot`
    geom_w: Dict[int, list] = {2: [], 3: []}
    pre_existing_in_prot = {2: 0, 3: 0}
    for idx in range(len(test128)):
        item = test128[idx]
        f0_1 = item["f0"].unsqueeze(0).to(device)
        forcing_1 = item["forcing"].unsqueeze(0).to(device)
        for w in (2, 3):
            g = _build_wsts_downwind_firebreak(
                f0_1, forcing_1, width=float(w), margin_cells=3.5
            )
            if g is not None:
                fb_m, prot_m = g
                has_d0_in_prot = bool(((f0_1 > 0.5) & prot_m).any().item())
                if has_d0_in_prot:
                    pre_existing_in_prot[w] += 1
                geom_w[w].append((idx, fb_m.cpu(), prot_m.cpu(), has_d0_in_prot))

    print(
        f"\n=== [4C] Substep-Level vs. Day-Level WSTS Reachability Firebreak Check (5 seeds) ==="
        f"\n  Windows with pre-existing day-0 active spot already inside `prot`: W2={pre_existing_in_prot[2]}/{len(geom_w[2])}, W3={pre_existing_in_prot[3]}/{len(geom_w[3])}",
        flush=True,
    )

    rows = []
    for mode_tag, disp, model_loader, pkey, mode_kind in (
        (
            "unet_nonorm_day_R6",
            "2D U-Net (No-Norm) + Day-Level R6 (static u0)",
            lambda s: _load_syn_ckpt(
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
            ),
            "unet",
            "day_R6",
        ),
        (
            "unet_nonorm_substep_R1",
            "2D U-Net (No-Norm) + Substep 6x R1 (depleting u)",
            lambda s: _load_syn_ckpt(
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
            ),
            "unet",
            "substep_R1",
        ),
        (
            "unc_nca_substep_R1",
            "Unc. NCA + Substep 6x R1 (monotonic u)",
            lambda s: _load_syn_ckpt(
                build_wsts_model("unc_nca", cfg),
                wsts_out / "checkpoints" / f"seed_{s}" / "unc_nca" / "best.pt",
                device,
            ),
            "unc_nca",
            "nca_R1",
        ),
        (
            "fc_nca_final",
            "FC-NCA (Final, tau=1e-2)",
            lambda s: _load_syn_ckpt(
                FuelConservingNCA(
                    static_channels=int(cfg["models"]["fc_nca"]["static_channels"]),
                    hidden_channels=int(cfg["models"]["fc_nca"]["hidden_channels"]),
                    hidden_dims=cfg["models"]["fc_nca"]["hidden_dims"],
                    use_physics_constraint=True,
                    fire_eps=1e-2,
                    hidden_alpha=float(
                        cfg["models"]["fc_nca"].get("hidden_alpha", 0.30)
                    ),
                ),
                Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
                / f"seed_{s}"
                / "best.pt",
                device,
            ),
            "fc_nca",
            "fc_nca",
        ),
    ):
        for w in (2, 3):
            br_all_seeds, br_clean_seeds, bleed_all_seeds, breach_from_d0_prot_seeds = (
                [],
                [],
                [],
                [],
            )
            for s in seeds:
                base = model_loader(s)
                wrapped = (
                    PostHocReachabilityWrapper(
                        base, tau=1e-2, steps_per_day=spd, monotonic_fuel=True
                    ).eval()
                    if mode_kind != "fc_nca"
                    else base
                )
                if mode_kind == "fc_nca":
                    vp, _, vt, vv, _ = predict_wsts_split(
                        "fc_nca",
                        base,
                        val64,
                        horizon,
                        spd,
                        eps,
                        device,
                        amp_dtype=torch.bfloat16,
                    )
                else:
                    vp, _, vt, vv = _predict_wsts_reach(
                        pkey, wrapped, val64, horizon, spd, device, batch_size=32
                    )
                th_val, _ = tune_threshold_on_val(vp, vt, vv, thresh_grid)

                br_all, br_clean, bleeds, br_d0 = [], [], [], []
                for idx, fb_cpu, prot_cpu, has_d0 in geom_w[w]:
                    item = test128[idx]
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
                        if mode_kind == "day_R6":
                            f_blk = wrapped.rollout_fire_probs(
                                forcing_fb, f0_fb, u0_fb, steps=horizon
                            ).float()
                        elif mode_kind == "substep_R1":
                            f_blk = wrapped.rollout_fire_probs_substep(
                                forcing_fb,
                                f0_fb,
                                u0_fb,
                                steps=horizon,
                                deplete_rate=0.25,
                            ).float()
                        elif mode_kind == "nca_R1":
                            f_seq, _ = wrapped.rollout(
                                forcing_fb,
                                f0_fb,
                                u0_fb,
                                steps=horizon * spd,
                                steps_per_forcing=spd,
                            )
                            f_blk = f_seq[:, spd - 1 :: spd].float()
                        else:
                            f_seq, _ = base.rollout(
                                forcing_fb,
                                f0_fb,
                                u0_fb,
                                steps=horizon * spd,
                                steps_per_forcing=spd,
                            )
                            f_blk = f_seq[:, spd - 1 :: spd].float()
                    b_cells = int(
                        ((f_blk.max(dim=1).values >= th_val) & prot).sum().item()
                    )
                    breached = float(b_cells > 0)
                    br_all.append(breached)
                    bleeds.append(float(b_cells))
                    if has_d0:
                        br_d0.append(breached)
                    else:
                        br_clean.append(breached)
                br_all_seeds.append(100.0 * float(np.mean(br_all)))
                br_clean_seeds.append(
                    100.0 * float(np.mean(br_clean)) if br_clean else 0.0
                )
                bleed_all_seeds.append(float(np.mean(bleeds)))
                breach_from_d0_prot_seeds.append(
                    100.0 * float(np.mean(br_d0)) if br_d0 else 0.0
                )

            ba_m, ba_s = _mean_std(br_all_seeds)
            bc_m, bc_s = _mean_std(br_clean_seeds)
            bl_m, bl_s = _mean_std(bleed_all_seeds)
            bd_m, bd_s = _mean_std(breach_from_d0_prot_seeds)
            row = {
                "width": w,
                "mode": mode_tag,
                "display_name": disp,
                "n_seeds": len(seeds),
                "n_windows": len(geom_w[w]),
                "n_preexisting_d0_in_prot": pre_existing_in_prot[w],
                "breach_all_pct_mean": ba_m,
                "breach_all_pct_std": ba_s,
                "breach_no_d0_spot_pct_mean": bc_m,
                "breach_no_d0_spot_pct_std": bc_s,
                "breach_preexisting_d0_pct_mean": bd_m,
                "breach_preexisting_d0_pct_std": bd_s,
                "bleed_cells_all_mean": bl_m,
                "bleed_cells_all_std": bl_s,
            }
            rows.append(row)
            print(
                f"  W={w} | {disp:48s} | All={ba_m:4.2f}±{ba_s:4.2f}% | "
                f"Clean(no pre-existing d0 spot)={bc_m:4.2f}% | Pre-d0-spot={bd_m:5.1f}% | Bleed={bl_m:.3f}",
                flush=True,
            )
    _write_csv(OUT_DIR / "wsts_substep_mask_check.csv", rows)


# =============================================================================
# 2: Fair p_t0 = 0.25 Control for Unmasked 2D U-Net (No-Norm) on Synthetic (3 seeds)
# =============================================================================


def run_synthetic_nonorm_pt0(device: torch.device, skip_existing: bool = True) -> None:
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
    uc = cfg["models"]["unet"]
    nc = cfg["models"]["fc_nca"]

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

    print(
        "\n=== [2] Fair p_t0=0.25 Synthetic 2D U-Net (No-Norm, 3 seeds) ===", flush=True
    )
    for s in seeds:
        _train_synthetic_generic(
            lambda: WildfireUNet(
                base_channels=int(uc["base_channels"]),
                num_groups=int(uc["num_groups"]),
                norm_type="none",
            ),
            "syn_unet_nonorm_pt0",
            cfg,
            train_t0,
            val_ds,
            save_dir=CKPT_DIR / "syn_unet_nonorm_pt0" / f"seed_{s}",
            device=device,
            seed=s,
            skip_existing=skip_existing,
        )

    rows = []
    for tag, disp, loader_fn in (
        (
            "unet_nonorm_pt0",
            "2D U-Net (No-Norm, p_t0=0.25)",
            lambda s: _load_syn_ckpt(
                WildfireUNet(
                    base_channels=int(uc["base_channels"]),
                    num_groups=int(uc["num_groups"]),
                    norm_type="none",
                ),
                CKPT_DIR / "syn_unet_nonorm_pt0" / f"seed_{s}" / "best.pt",
                device,
            ),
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
                Path("outputs/rebuttal_v3/checkpoints/fc_nca_final_syn")
                / f"seed_{s}"
                / "best.pt",
                device,
            ),
        ),
    ):
        runs = []
        for s in seeds:
            mod = loader_fn(s)
            t1 = _eval_step1_dataset(mod, test64, thr, device)
            e64 = eval_split(mod, test64, 32, cfg, device, batch_size=16)
            e256 = eval_split(
                mod, test256, int(cc["zero_shot_steps"]), cfg, device, batch_size=4
            )
            fb = {w: eval_firebreak(mod, scen[w], cfg, eps) for w in widths}
            runs.append(
                {
                    "param_count": mod.count_parameters(),
                    "t1_iou": t1,
                    "iou_64": e64["iou"],
                    "pr_auc_64": e64["pr_auc"],
                    "neg_64": e64["neg_fuel_pct"],
                    "inc_64": e64["fuel_inc_pct"],
                    "iou_256": e256["iou"],
                    "pr_auc_256": e256["pr_auc"],
                    "neg_256": e256["neg_fuel_pct"],
                    "inc_256": e256["fuel_inc_pct"],
                    **{f"contain_w{w}": fb[w]["containment_pct"] for w in widths},
                    **{f"regrow_w{w}": fb[w]["break_regrowth_pct"] for w in widths},
                    **{f"bleed_w{w}": fb[w]["bleed_cells"] for w in widths},
                }
            )
        row = {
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
        rows.append(row)
        print(
            f"  {disp:36s} | t1={row['t1_iou_mean']:.3f}±{row['t1_iou_std']:.3f} | "
            f"64 IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} PR={row['pr_auc_64_mean']:.3f} | "
            f"256 IoU={row['iou_256_mean']:.3f}±{row['iou_256_std']:.3f} PR={row['pr_auc_256_mean']:.3f} | "
            f"Neg/Inc64={row['neg_64_mean']:.2f}/{row['inc_64_mean']:.2f}% | "
            f"FB W1/2/3={row['contain_w1_mean']:.1f}/{row['contain_w2_mean']:.1f}/{row['contain_w3_mean']:.1f}%",
            flush=True,
        )
    _write_csv(OUT_DIR / "synthetic_nonorm_pt0.csv", rows)


# =============================================================================
# 1A: Synthetic 2D U-Net (No-Norm) + Train-Time Reachability Mask (3 seeds, p_t0=0.25)
# =============================================================================


def run_syn_traintime_mask(device: torch.device, skip_existing: bool = True) -> None:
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
    uc = cfg["models"]["unet"]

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

    print(
        "\n=== [1A] Synthetic 2D U-Net (No-Norm) + Train-Time Reachability Mask (3 seeds, p_t0=0.25) ===",
        flush=True,
    )

    def _make_mod():
        inner = WildfireUNet(
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            norm_type="none",
        )
        return TrainTimeReachabilityWrapper(inner, tau=1e-2, monotonic_fuel=True)

    for s in seeds:
        _train_synthetic_generic(
            _make_mod,
            "unet_nn_tt_syn",
            cfg,
            train_t0,
            val_ds,
            save_dir=CKPT_DIR / "unet_nonorm_tt_syn" / f"seed_{s}",
            device=device,
            seed=s,
            skip_existing=skip_existing,
        )

    runs = []
    for s in seeds:
        mod = _load_syn_ckpt(
            _make_mod(),
            CKPT_DIR / "unet_nonorm_tt_syn" / f"seed_{s}" / "best.pt",
            device,
        )
        t1 = _eval_step1_dataset(mod, test64, thr, device)
        e64 = eval_split(mod, test64, 32, cfg, device, batch_size=16)
        e256 = eval_split(
            mod, test256, int(cc["zero_shot_steps"]), cfg, device, batch_size=4
        )
        fb = {w: eval_firebreak(mod, scen[w], cfg, eps) for w in widths}
        runs.append(
            {
                "param_count": mod.count_parameters(),
                "t1_iou": t1,
                "iou_64": e64["iou"],
                "pr_auc_64": e64["pr_auc"],
                "neg_64": e64["neg_fuel_pct"],
                "inc_64": e64["fuel_inc_pct"],
                "iou_256": e256["iou"],
                "pr_auc_256": e256["pr_auc"],
                "neg_256": e256["neg_fuel_pct"],
                "inc_256": e256["fuel_inc_pct"],
                **{f"contain_w{w}": fb[w]["containment_pct"] for w in widths},
                **{f"regrow_w{w}": fb[w]["break_regrowth_pct"] for w in widths},
            }
        )
    row = {
        "benchmark": "Synthetic_64_256",
        "model": "unet_nonorm_traintime_mask",
        "display_name": "2D U-Net (No-Norm) + Train-Time Reach. Mask (p_t0=0.25)",
        "param_count": runs[0]["param_count"],
        "n_seeds": len(runs),
    }
    for k in runs[0]:
        if k == "param_count":
            continue
        m, sd = _mean_std([r[k] for r in runs])
        row[f"{k}_mean"] = m
        row[f"{k}_std"] = sd
    _write_csv(OUT_DIR / "_tt_syn.csv", [row])
    _merge_traintime_csv()
    print(
        f"  Syn TT-Mask | t1={row['t1_iou_mean']:.3f}±{row['t1_iou_std']:.3f} | "
        f"64 IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} PR={row['pr_auc_64_mean']:.3f} | "
        f"256 IoU={row['iou_256_mean']:.3f}±{row['iou_256_std']:.3f} PR={row['pr_auc_256_mean']:.3f} | "
        f"Neg/Inc={row['neg_64_mean']:.2f}/{row['inc_64_mean']:.2f}% | "
        f"FB W1/2/3={row['contain_w1_mean']:.1f}/{row['contain_w2_mean']:.1f}/{row['contain_w3_mean']:.1f}%",
        flush=True,
    )


# =============================================================================
# 3: AgnosticScarGatedHybridNCA theta_u Initialization Sensitivity Sweep
# =============================================================================


def _train_agnostic_with_grad_log(
    init_u_thresh: float,
    model_tag: str,
    cfg: dict,
    train_ds,
    val_ds,
    save_dir: Path,
    device: torch.device,
    seed: int,
    skip_existing: bool = True,
) -> Tuple[Path, float]:
    """Train AgnosticScarGatedHybridNCA and record mean |theta_u.grad| across training steps."""
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    init_theta_u = math.log(init_u_thresh / (1.0 - init_u_thresh))
    if skip_existing and best_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        print(f"[{model_tag} seed={seed}] skipping existing {best_path}", flush=True)
        return best_path, float(ck.get("mean_abs_theta_u_grad", float("nan")))

    set_seed(seed)
    nc = cfg["models"]["fc_nca"]
    model = AgnosticScarGatedHybridNCA(
        static_channels=4,
        hidden_channels=int(nc["hidden_channels"]),
        hidden_dims=nc["hidden_dims"],
        fire_eps=float(nc["fire_eps"]),
        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
        init_theta_u=init_theta_u,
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
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs), eta_min=1e-4
    )
    schedule = tcfg["rollout_schedule"]
    val_steps = min(32, int(cfg["simulator"]["episode_steps"]))
    fire_threshold = float(cfg["evaluation"]["fire_threshold"])

    best_val_iou = -1.0
    grad_mags = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        k_steps = rollout_steps_for_epoch(ep, schedule)
        train_ds.set_window_steps(k_steps)
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )
        model.train()
        for batch in loader:
            static = batch["static"].to(device)
            fire = batch["fire"].to(device)
            fuel = batch["fuel"].to(device)
            b0 = batch["b0"].to(device)
            f0, u0 = fire[:, 0], fuel[:, 0]
            f_tgt, u_tgt = fire[:, 1 : k_steps + 1], fuel[:, 1 : k_steps + 1]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                f_pred, u_pred = model.rollout(static, f0, u0, steps=k_steps, b0=b0)
                loss, _ = criterion(f_pred, u_pred, f_tgt, u_tgt)
            loss.backward()
            if model.theta_u.grad is not None:
                grad_mags.append(float(model.theta_u.grad.abs().item()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        sched.step()
        if ((ep + 1) % 5 == 0) or (ep == epochs - 1) or (ep == 0):
            val_ds.set_window_steps(None)
            vm = evaluate_val_rollout(
                model,
                val_ds,
                steps=val_steps,
                fire_threshold=fire_threshold,
                device=device,
                amp_dtype=amp_dtype,
            )
            if vm["iou"] > best_val_iou:
                best_val_iou = vm["iou"]
                torch.save(
                    {
                        "model_name": model_tag,
                        "seed": seed,
                        "init_u_thresh": init_u_thresh,
                        "learned_u_thresh": model.learned_u_thresh,
                        "mean_abs_theta_u_grad": float(np.mean(grad_mags))
                        if grad_mags
                        else 0.0,
                        "state_dict": model.state_dict(),
                        "val_metrics": vm,
                        "param_count": n_params,
                    },
                    best_path,
                )
    mean_g = float(np.mean(grad_mags)) if grad_mags else 0.0
    dt = time.perf_counter() - t0
    print(
        f"  -> {model_tag} seed={seed} done in {dt:.1f}s | best_val_iou={best_val_iou:.4f} | "
        f"u_th: {init_u_thresh:.2f} -> {model.learned_u_thresh:.4f} | mean |dL/dtheta_u|={mean_g:.2e}",
        flush=True,
    )
    return best_path, mean_g


def run_hybrid_theta_sensitivity(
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

    train_a = _BurnHistoryWrapper(
        MisspecifiedWildfireDataset(
            num_episodes=int(dcfg["n_train"]),
            grid_size=64,
            episode_steps=int(cfg["simulator"]["episode_steps"]),
            seed_offset=int(dcfg["train_seed_offset"]),
            sim_config=sim_cfg,
            misspec_config=MisspecifiedConfig(),
            device=device,
        )
    )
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

    print(
        "\n=== [3] AgnosticScarGatedHybridNCA theta_u Init Sensitivity Sweep (u_init in {0.30, 0.50, 0.70}, 3 seeds) ===",
        flush=True,
    )
    rows = []
    for rname, tr_ds, va_ds, te_ds in (
        ("regime_a", train_a, val_a, test_a),
        ("regime_b", train_b, val_b, test_b),
    ):
        for u_init in (0.30, 0.50, 0.70):
            runs = []
            for s in seeds:
                if abs(u_init - 0.50) < 1e-9:
                    # Reuse Round 4 0.50 checkpoints read-only + compute one-batch grad magnitude check
                    pth = (
                        Path("outputs/rebuttal_v3/checkpoints/misspec_a_agnostic")
                        / f"seed_{s}"
                        / "best.pt"
                        if rname == "regime_a"
                        else Path("outputs/rebuttal_v3/checkpoints/misspec_b")
                        / f"seed_{s}"
                        / "fc_nca_agnostic_hybrid"
                        / "best.pt"
                    )
                    mean_g = float("nan")
                else:
                    tag = f"{rname}_hyb_u{int(round(u_init * 100))}"
                    pth, mean_g = _train_agnostic_with_grad_log(
                        u_init,
                        tag,
                        cfg,
                        tr_ds,
                        va_ds,
                        save_dir=CKPT_DIR
                        / "hybrid_theta_sweep"
                        / rname
                        / f"u{int(round(u_init * 100))}"
                        / f"seed_{s}",
                        device=device,
                        seed=s,
                        skip_existing=skip_existing,
                    )
                mod = _load_syn_ckpt(
                    AgnosticScarGatedHybridNCA(
                        static_channels=4,
                        hidden_channels=int(nc["hidden_channels"]),
                        hidden_dims=nc["hidden_dims"],
                        fire_eps=float(nc["fire_eps"]),
                        hidden_alpha=float(nc.get("hidden_alpha", 0.30)),
                    ),
                    pth,
                    device,
                )
                ev = eval_split(mod, te_ds, 32, cfg, device, batch_size=16)
                spont = _measure_unburned_spontaneous_ignition(
                    mod, clean_test64, 32, thr, device
                )
                fb2 = eval_firebreak(mod, scen_w2, cfg, eps)
                runs.append(
                    {
                        "iou_64": ev["iou"],
                        "pr_auc_64": ev["pr_auc"],
                        "neg_fuel_pct": ev["neg_fuel_pct"],
                        "fuel_inc_pct": ev["fuel_inc_pct"],
                        "unburned_spont_ign_pct": spont,
                        "fb_w2_regrowth_pct": fb2["break_regrowth_pct"],
                        "learned_u_thresh": mod.learned_u_thresh,
                        "mean_abs_theta_u_grad": mean_g,
                    }
                )
            row = {"regime": rname, "u_thresh_init": u_init, "n_seeds": len(runs)}
            for k in (
                "iou_64",
                "pr_auc_64",
                "neg_fuel_pct",
                "fuel_inc_pct",
                "unburned_spont_ign_pct",
                "fb_w2_regrowth_pct",
                "learned_u_thresh",
            ):
                m, sd = _mean_std([r[k] for r in runs])
                row[f"{k}_mean"] = m
                row[f"{k}_std"] = sd
            gs = [
                r["mean_abs_theta_u_grad"]
                for r in runs
                if np.isfinite(r["mean_abs_theta_u_grad"])
            ]
            row["mean_abs_theta_u_grad"] = float(np.mean(gs)) if gs else None
            rows.append(row)
            print(
                f"  {rname} | init={u_init:.2f} -> final={row['learned_u_thresh_mean']:.4f}±{row['learned_u_thresh_std']:.4f} | "
                f"IoU={row['iou_64_mean']:.3f}±{row['iou_64_std']:.3f} PR-AUC={row['pr_auc_64_mean']:.3f}±{row['pr_auc_64_std']:.3f} | "
                f"IncF={row['fuel_inc_pct_mean']:.2f}% NegF={row['neg_fuel_pct_mean']:.2f}% Spont={row['unburned_spont_ign_pct_mean']:.2f}%",
                flush=True,
            )
    _write_csv(OUT_DIR / "hybrid_theta_sensitivity.csv", rows)


# =============================================================================
# 1B: NDWS 2D U-Net (No-Norm) + Train-Time Reachability Mask (3 seeds, K=8)
# =============================================================================


def run_ndws_traintime_mask(device: torch.device, skip_existing: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/ndws.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    clip_bounds = cfg["ndws"]["clip_bounds"]
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    uc = cfg["models"]["unet"]
    thresh_grid = [float(t) for t in ecfg["threshold_grid"]]
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    grad_clip = float(tcfg["grad_clip"])
    amp_dtype = torch.bfloat16
    lw = tcfg["loss_weights"]
    criterion = MaskedNDWSLoss(
        focal_bce_weight=float(lw["focal_bce"]),
        dice_weight=float(lw["dice"]),
        focal_gamma=float(lw["focal_gamma"]),
        pos_weight=float(lw["pos_weight"]),
    )

    train_ds = NDWSDataset("train", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    val_ds = NDWSDataset("eval", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)
    test_ds = NDWSDataset("test", data_dir=cfg["data_dir"], clip_bounds=clip_bounds)

    def _make_mod():
        inner = WildfireUNet(
            in_channels=int(uc["in_channels"]),
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            out_channels=1,
            norm_type="none",
        )
        return TrainTimeReachabilityWrapper(inner, tau=1e-2, ndws_steps=8)

    @torch.no_grad()
    def _pred_ndws(mod: nn.Module, ds: NDWSDataset) -> torch.Tensor:
        mod.eval()
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        ps = []
        for batch in loader:
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(device.type == "cuda"),
            ):
                p = mod.predict_fire_prob(
                    batch["static"].to(device),
                    batch["f0"].to(device),
                    batch["u0"].to(device),
                )
            ps.append(p.float().cpu())
        return torch.cat(ps, dim=0)

    print(
        "\n=== [1B] NDWS 2D U-Net (No-Norm) + Train-Time Reachability Mask (3 seeds, K=8) ===",
        flush=True,
    )
    for s in seeds:
        ckpt_dir = CKPT_DIR / "unet_nonorm_tt_ndws" / f"seed_{s}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best.pt"
        if skip_existing and best_path.exists():
            print(
                f"[NDWS unet_nn_tt seed={s}] skipping existing {best_path}", flush=True
            )
            continue
        set_seed(s)
        mod = _make_mod().to(device)
        opt = torch.optim.AdamW(
            mod.parameters(),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, epochs), eta_min=1e-4
        )
        loader = DataLoader(
            train_ds,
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
            mod.train()
            ep_loss = 0.0
            nb = 0
            for batch in loader:
                st = batch["static"].to(device, non_blocking=True)
                f0 = batch["f0"].to(device, non_blocking=True)
                u0 = batch["u0"].to(device, non_blocking=True)
                tgt = batch["target_fire"].to(device, non_blocking=True)
                vm = batch["target_valid"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=(device.type == "cuda"),
                ):
                    p = mod.predict_fire_prob(st, f0, u0)
                    loss, parts = criterion(p, tgt, vm)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss in NDWS unet_nn_tt seed={s} ep={ep + 1}"
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), grad_clip)
                opt.step()
                ep_loss += parts["total"]
                nb += 1
            sched.step()
            if ((ep + 1) % 3 == 0) or (ep == epochs - 1) or (ep == 0):
                vp = _pred_ndws(mod, val_ds)
                tau, vm = tune_threshold_on_val(
                    vp, val_ds.target_fire.float(), val_ds.target_valid, thresh_grid
                )
                if vm["pr_auc"] > best_val:
                    best_val = vm["pr_auc"]
                    torch.save(
                        {
                            "state_dict": mod.state_dict(),
                            "val_threshold": tau,
                            "val_metrics": vm,
                            "param_count": mod.count_parameters(),
                        },
                        best_path,
                    )
                if (ep + 1) in (1, 9, epochs):
                    print(
                        f"[NDWS unet_nn_tt seed={s}] ep {ep + 1:02d}/{epochs} | loss={ep_loss / max(1, nb):.4f} | val_prauc={vm['pr_auc']:.4f}",
                        flush=True,
                    )
        dt = time.perf_counter() - t0
        vram = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"  -> NDWS unet_nn_tt seed={s} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val PR-AUC={best_val:.4f}",
            flush=True,
        )

    f0_n = test_ds.f0.float()
    v_tgt = test_ds.target_valid.bool()
    t_tgt = test_ds.target_fire.float()
    cone_out = (F.max_pool2d(f0_n, kernel_size=17, stride=1, padding=8) <= 0.5) & v_tgt

    runs = []
    for s in seeds:
        mod = _load_syn_ckpt(
            _make_mod(),
            CKPT_DIR / "unet_nonorm_tt_ndws" / f"seed_{s}" / "best.pt",
            device,
        )
        vp = _pred_ndws(mod, val_ds)
        th_val, _ = tune_threshold_on_val(
            vp, val_ds.target_fire.float(), val_ds.target_valid, thresh_grid
        )
        tp = _pred_ndws(mod, test_ds)
        ov = compute_masked_binary_metrics(tp, t_tgt, v_tgt, threshold=th_val)
        cm = _per_chip_ndws_metrics(tp, t_tgt, v_tgt, th_val)
        hz = _haze_stats(tp, cone_out, th_val)
        runs.append(
            {
                "param_count": mod.count_parameters(),
                "pr_auc": ov["pr_auc"],
                "macro_pr_auc": float(np.nanmean(cm["pr_auc"])),
                "f1": ov["f1"],
                "iou": ov["iou"],
                "outside_cone_mean_p": hz["mean_prob"],
            }
        )
    row = {
        "benchmark": "NDWS_K8",
        "model": "unet_nonorm_traintime_mask",
        "display_name": "2D U-Net (No-Norm) + Train-Time Reach. Mask (K=8)",
        "param_count": runs[0]["param_count"],
        "n_seeds": len(runs),
    }
    for k in ("pr_auc", "macro_pr_auc", "f1", "iou", "outside_cone_mean_p"):
        m, sd = _mean_std([r[k] for r in runs])
        row[f"{k}_mean"] = m
        row[f"{k}_std"] = sd
    _write_csv(OUT_DIR / "_tt_ndws.csv", [row])
    _merge_traintime_csv()
    print(
        f"  NDWS TT-Mask (K=8) | Pooled PR-AUC={row['pr_auc_mean']:.4f}±{row['pr_auc_std']:.4f} | "
        f"Macro PR-AUC={row['macro_pr_auc_mean']:.4f} | F1={row['f1_mean']:.4f}±{row['f1_std']:.4f} | "
        f"IoU={row['iou_mean']:.4f} | Haze={row['outside_cone_mean_p_mean']:.5f}",
        flush=True,
    )


# =============================================================================
# 1C: WSTS 2D U-Net (No-Norm) + Train-Time Reachability Mask (5 seeds, 64/128 + FB + Sig)
# =============================================================================


def run_wsts_traintime_mask(device: torch.device, skip_existing: bool = True) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open("configs/wsts.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seeds = [int(s) for s in cfg["seeds"]]
    horizon = int(cfg["wsts"]["horizon"])
    spd = int(cfg["wsts"]["internal_steps_per_day"])
    eps = float(cfg["evaluation"]["violation_eps"])
    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    uc = cfg["models"]["unet"]
    thresh_grid = [float(t) for t in ecfg["threshold_grid"]]
    epochs = int(tcfg["epochs"])
    batch_size = int(tcfg["batch_size"])
    amp_dtype = torch.bfloat16
    lw = tcfg["loss_weights"]
    criterion = MultiDayMaskedLoss(
        focal_bce_weight=float(lw["focal_bce"]),
        dice_weight=float(lw["dice"]),
        focal_gamma=float(lw["focal_gamma"]),
        pos_weight=float(lw["pos_weight"]),
    )

    train_ds64 = WildfireSpreadTSDataset(
        "train", data_dir=cfg["data_dir"], crop_size=64, random_crop=True
    )
    val_ds64 = WildfireSpreadTSDataset(
        "val", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    test_ds64 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=64, random_crop=False
    )
    test_ds128 = WildfireSpreadTSDataset(
        "test", data_dir=cfg["data_dir"], crop_size=128, random_crop=False
    )

    def _make_mod():
        inner = WildfireUNet(
            in_channels=int(uc["in_channels"]),
            base_channels=int(uc["base_channels"]),
            num_groups=int(uc["num_groups"]),
            out_channels=1,
            norm_type="none",
        )
        return TrainTimeReachabilityWrapper(inner, tau=1e-2, steps_per_day=spd)

    print(
        "\n=== [1C] WSTS 2D U-Net (No-Norm) + Train-Time Reachability Mask (5 seeds, 64/128) ===",
        flush=True,
    )
    for s in seeds:
        ckpt_dir = CKPT_DIR / "unet_nonorm_tt_wsts" / f"seed_{s}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best.pt"
        if skip_existing and best_path.exists():
            print(
                f"[WSTS unet_nn_tt seed={s}] skipping existing {best_path}", flush=True
            )
            continue
        set_seed(s)
        mod = _make_mod().to(device)
        opt = torch.optim.AdamW(
            mod.parameters(),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, epochs), eta_min=1e-4
        )
        loader = DataLoader(
            train_ds64,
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
            mod.train()
            ep_loss = 0.0
            nb = 0
            for batch in loader:
                forcing = batch["forcing"].to(device, non_blocking=True)
                f0 = batch["f0"].to(device, non_blocking=True)
                u0 = batch["u0"].to(device, non_blocking=True)
                tgt = batch["target_fire"].to(device, non_blocking=True)
                vm = batch["target_valid"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=(device.type == "cuda"),
                ):
                    f_days = mod.rollout_fire_probs(forcing, f0, u0, steps=horizon)
                    loss, parts = criterion(f_days, tgt, vm)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss in WSTS unet_nn_tt seed={s} ep={ep + 1}"
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    mod.parameters(), float(tcfg["grad_clip"])
                )
                opt.step()
                ep_loss += parts["total"]
                nb += 1
            sched.step()
            if ((ep + 1) % 3 == 0) or (ep == epochs - 1) or (ep == 0):
                vp, _, vt, vv = _predict_wsts_reach(
                    "unet", mod, val_ds64, horizon, spd, device, batch_size=32
                )
                tau, vm = tune_threshold_on_val(vp, vt, vv, thresh_grid)
                if vm["pr_auc"] > best_val:
                    best_val = vm["pr_auc"]
                    torch.save(
                        {
                            "state_dict": mod.state_dict(),
                            "val_threshold": tau,
                            "val_metrics": vm,
                            "param_count": mod.count_parameters(),
                        },
                        best_path,
                    )
                if (ep + 1) in (1, 15, epochs):
                    print(
                        f"[WSTS unet_nn_tt seed={s}] ep {ep + 1:02d}/{epochs} | loss={ep_loss / max(1, nb):.4f} | val_prauc={vm['pr_auc']:.4f} val_f1={vm['f1']:.4f}",
                        flush=True,
                    )
        dt = time.perf_counter() - t0
        vram = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"  -> WSTS unet_nn_tt seed={s} done in {dt:.1f}s | peak VRAM={vram:.2f} GiB | best val PR-AUC={best_val:.4f}",
            flush=True,
        )

    # Precompute 128x128 firebreak geometries
    geom_w: Dict[int, list] = {2: [], 3: []}
    for idx in range(len(test_ds128)):
        item = test_ds128[idx]
        f0_1 = item["f0"].unsqueeze(0).to(device)
        forcing_1 = item["forcing"].unsqueeze(0).to(device)
        for w in (2, 3):
            g = _build_wsts_downwind_firebreak(
                f0_1, forcing_1, width=float(w), margin_cells=3.5
            )
            if g is not None:
                geom_w[w].append((idx, g[0].cpu(), g[1].cpu()))

    # Evaluate TT-masked No-Norm U-Net + fire-level comparison vs Post-Hoc masked No-Norm U-Net & FC-NCA (Final)
    runs_by_g: Dict[int, List[dict]] = {64: [], 128: []}
    fire_scores: Dict[Tuple[int, str], List[Dict[int, Dict[str, float]]]] = {}

    for s in seeds:
        mod_tt = _load_syn_ckpt(
            _make_mod(),
            CKPT_DIR / "unet_nonorm_tt_wsts" / f"seed_{s}" / "best.pt",
            device,
        )
        u_nn_base = _load_syn_ckpt(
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
        mod_ph = PostHocReachabilityWrapper(
            u_nn_base, tau=1e-2, steps_per_day=spd
        ).eval()
        fc_fin = _load_syn_ckpt(
            FuelConservingNCA(
                static_channels=int(cfg["models"]["fc_nca"]["static_channels"]),
                hidden_channels=int(cfg["models"]["fc_nca"]["hidden_channels"]),
                hidden_dims=cfg["models"]["fc_nca"]["hidden_dims"],
                use_physics_constraint=True,
                fire_eps=1e-2,
                hidden_alpha=float(cfg["models"]["fc_nca"].get("hidden_alpha", 0.30)),
            ),
            Path("outputs/rebuttal/checkpoints/wsts_weak_lam_1")
            / f"seed_{s}"
            / "best.pt",
            device,
        )

        vp_tt, _, vt64, vv64 = _predict_wsts_reach(
            "unet", mod_tt, val_ds64, horizon, spd, device, batch_size=32
        )
        vp_ph, _, _, _ = _predict_wsts_reach(
            "unet", mod_ph, val_ds64, horizon, spd, device, batch_size=32
        )
        vp_fc, _, _, _, _ = predict_wsts_split(
            "fc_nca", fc_fin, val_ds64, horizon, spd, eps, device, amp_dtype=amp_dtype
        )
        th_tt, _ = tune_threshold_on_val(vp_tt, vt64, vv64, thresh_grid)
        th_ph, _ = tune_threshold_on_val(vp_ph, vt64, vv64, thresh_grid)
        th_fc, _ = tune_threshold_on_val(vp_fc, vt64, vv64, thresh_grid)

        for gsize, tds in ((64, test_ds64), (128, test_ds128)):
            bs = 32 if gsize == 64 else 16
            tp_tt, f0s, tt, tv = _predict_wsts_reach(
                "unet", mod_tt, tds, horizon, spd, device, batch_size=bs
            )
            tp_ph, _, _, _ = _predict_wsts_reach(
                "unet", mod_ph, tds, horizon, spd, device, batch_size=bs
            )
            tp_fc, _, _, _, _ = predict_wsts_split(
                "fc_nca",
                fc_fin,
                tds,
                horizon,
                spd,
                eps,
                device,
                batch_size=bs,
                amp_dtype=amp_dtype,
            )

            ov = compute_masked_binary_metrics(tp_tt, tt, tv, threshold=th_tt)
            pr = _compute_masked_pr(tp_tt, tt, tv, threshold=th_tt)
            rb = compute_multiday_reburn_metrics(tp_tt, f0s, tt, tv, threshold=th_tt)
            rec = {
                "param_count": mod_tt.count_parameters(),
                "pr_auc": ov["pr_auc"],
                "f1": ov["f1"],
                "iou": ov["iou"],
                "precision": pr["precision"],
                "recall": pr["recall"],
                "reburn_fp_pct": 100.0 * rb["reburn_rate"],
            }
            if gsize == 128:
                for w in (2, 3):
                    br_all = []
                    for idx, fb_cpu, prot_cpu in geom_w[w]:
                        item = test_ds128[idx]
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
                        with (
                            torch.no_grad(),
                            torch.amp.autocast(
                                device_type=device.type,
                                dtype=amp_dtype,
                                enabled=(device.type == "cuda"),
                            ),
                        ):
                            f_blk = mod_tt.rollout_fire_probs(
                                forcing_fb, f0_fb, u0_fb, steps=horizon
                            ).float()
                        br_all.append(
                            float(
                                int(
                                    ((f_blk.max(dim=1).values >= th_tt) & prot)
                                    .sum()
                                    .item()
                                )
                                > 0
                            )
                        )
                    rec[f"fb_w{w}_breach_pct"] = 100.0 * float(np.mean(br_all))
            runs_by_g[gsize].append(rec)

            fire_scores.setdefault((gsize, "unet_nn_tt"), []).append(
                group_metrics(tp_tt, tt, tv, tds.fire_idx, threshold=th_tt)
            )
            fire_scores.setdefault((gsize, "unet_nn_ph"), []).append(
                group_metrics(tp_ph, tt, tv, tds.fire_idx, threshold=th_ph)
            )
            fire_scores.setdefault((gsize, "fc_nca_final"), []).append(
                group_metrics(tp_fc, tt, tv, tds.fire_idx, threshold=th_fc)
            )

    wsts_rows = []
    for gsize in (64, 128):
        runs = runs_by_g[gsize]
        row = {
            "benchmark": f"WSTS_{gsize}",
            "model": "unet_nonorm_traintime_mask",
            "display_name": "2D U-Net (No-Norm) + Train-Time Reach. Mask",
            "param_count": runs[0]["param_count"],
            "n_seeds": len(runs),
        }
        for k in runs[0]:
            if k == "param_count":
                continue
            m, sd = _mean_std([r[k] for r in runs])
            row[f"{k}_mean"] = m
            row[f"{k}_std"] = sd
        wsts_rows.append(row)
        fb_s = (
            f" | FB W2/W3={row['fb_w2_breach_pct_mean']:.2f}/{row['fb_w3_breach_pct_mean']:.2f}%"
            if gsize == 128
            else ""
        )
        print(
            f"  WSTS {gsize:3d} TT-Mask | PR-AUC={row['pr_auc_mean']:.3f}±{row['pr_auc_std']:.3f} "
            f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f} IoU={row['iou_mean']:.3f}±{row['iou_std']:.3f} | "
            f"Prec={row['precision_mean']:.3f} Rec={row['recall_mean']:.3f} | Reburn={row['reburn_fp_pct_mean']:.1f}±{row['reburn_fp_pct_std']:.1f}%{fb_s}",
            flush=True,
        )
    _write_csv(OUT_DIR / "_tt_wsts.csv", wsts_rows)
    _merge_traintime_csv()

    sig_all = []
    for gsize in (64, 128):
        g_sc = {
            m: fire_scores[(gsize, m)]
            for m in ("unet_nn_tt", "unet_nn_ph", "fc_nca_final")
        }
        srows = significance_rows(
            g_sc,
            comparisons=(("unet_nn_tt", "unet_nn_ph"), ("fc_nca_final", "unet_nn_tt")),
            metrics=("pr_auc", "f1", "iou"),
            n_resamples=10_000,
            seed=0,
        )
        for r in srows:
            r["grid_size"] = gsize
            r["n_seeds"] = len(seeds)
        sig_all.extend(srows)
    _write_csv(OUT_DIR / "unet_nonorm_traintime_mask_wsts_sig.csv", sig_all)
    print(
        "\n--- WSTS Fire-Level Paired Significance (N=25, Train-Time Masked No-Norm U-Net) ---",
        flush=True,
    )
    for r in sig_all:
        print(
            f"  {r['grid_size']:3d}x{r['grid_size']:3d} | {r['model']:14s} vs {r['baseline']:14s} | {r['metric']:6s} | "
            f"diff={r['mean_diff']:+.4f} [{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}] p={r['wilcoxon_p']:.4f} wins={r['wins']}/{r['n']}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--task",
        choices=(
            "fast_audits",
            "syn_nonorm_pt0",
            "syn_traintime_mask",
            "hybrid_theta_sweep",
            "ndws_traintime_mask",
            "wsts_traintime_mask",
            "all",
        ),
        required=True,
    )
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip_existing = not args.no_skip_existing
    print(f"Running rebuttal_round5 --task {args.task} on {device}", flush=True)

    if args.task in ("fast_audits", "all"):
        run_compute_latency_audit(device)
        run_table8_row11_audit(device)
        run_wsts_substep_mask_check(device)
    if args.task in ("syn_nonorm_pt0", "all"):
        run_synthetic_nonorm_pt0(device, skip_existing=skip_existing)
    if args.task in ("syn_traintime_mask", "all"):
        run_syn_traintime_mask(device, skip_existing=skip_existing)
    if args.task in ("hybrid_theta_sweep", "all"):
        run_hybrid_theta_sensitivity(device, skip_existing=skip_existing)
    if args.task in ("ndws_traintime_mask", "all"):
        run_ndws_traintime_mask(device, skip_existing=skip_existing)
    if args.task in ("wsts_traintime_mask", "all"):
        run_wsts_traintime_mask(device, skip_existing=skip_existing)


if __name__ == "__main__":
    main()
