"""FC-NCA v2 Benchmark Suite: Stage 0 compute audit, zero-shot Partial Fuel Thinning,
3-seed synthetic root-cause control, surface-only NDWS/WSTS, and optional spotting add-on.

All outputs and checkpoints write strictly under `outputs/fc_nca_v2/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.eval import _mean_std
from src.experiments.case_studies import _place_downwind_firebreak
from src.experiments.clamp_ablation import eval_firebreak, eval_split, firebreak_scenarios
from src.experiments.rebuttal_round3 import _eval_step1_dataset
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.experiments.rebuttal_round5 import _measure_flops_and_latency
from src.models import (
    AnisotropicFCNCA,
    FuelConservingNCA,
    FuelConservingNCA8Fire,
    PostHocReachabilityWrapper,
    SpottingWrappedFCNCA,
    TrainTimeReachabilityWrapper,
    WildfireUNet,
    geodesic_reachability_mask,
)
from src.sim.wildfire import SimulatorConfig, WildfireSimulator

OUT_DIR = Path("outputs/fc_nca_v2")
CKPT_DIR = OUT_DIR / "checkpoints"

THINNING_RATIOS: Tuple[float, ...] = (1.00, 0.70, 0.50, 0.40, 0.30, 0.20, 0.00)
CRITERION_ERR_RATIOS: Tuple[float, ...] = (0.20, 0.30, 0.40, 0.50, 1.00)
CRITERION_IOU_RATIOS: Tuple[float, ...] = (0.20, 0.30, 0.40, 0.50)


def _write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _load_ckpt_state(path: Path, device: torch.device) -> dict:
    ck = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ck, dict) and "state_dict" in ck:
        return ck["state_dict"]
    if isinstance(ck, dict) and "model_state" in ck:
        return ck["model_state"]
    return ck


# =============================================================================
# Stage 0: FLOPs / Eager Latency / torch.compile Latency Audit
# =============================================================================


@torch.no_grad()
def _measure_compiled_latency(
    fn_eager,
    model: nn.Module,
    make_call,
    device: torch.device,
    warmup: int = 8,
    repeats: int = 25,
) -> Tuple[Optional[float], Optional[float], str]:
    """Attempt torch.compile benchmarking; return (mean_ms, std_ms, status)."""
    if device.type != "cuda":
        return None, None, "cpu_skip"
    try:
        compiled = torch.compile(model, mode="default")
        call_c = make_call(compiled)
        # Compilation + warmup
        for _ in range(max(3, warmup)):
            call_c()
        torch.cuda.synchronize(device)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            call_c()
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(times)), float(np.std(times)), "ok"
    except Exception as exc:  # noqa: BLE001
        return None, None, f"fallback:{type(exc).__name__}"


@torch.no_grad()
def run_stage0_audit(device: torch.device, run_compile: bool = True) -> List[dict]:
    """Measure exact Params, FlopCounterMode GFLOPs, eager ms, and compiled ms across K."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rows: List[dict] = []

    def _bench(
        benchmark: str,
        name: str,
        model: nn.Module,
        make_inputs,
        make_call,
        batch_sizes: Sequence[int],
        k_steps: int,
        extra: Optional[dict] = None,
    ) -> None:
        model = model.to(device).eval()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Measure exact per-example GFLOPs on batch=1 in float32/amp
        in_b1 = make_inputs(1)

        def _call_b1():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                return make_call(model, in_b1)

        gflops_b1, ms_b1, std_b1 = _measure_flops_and_latency(_call_b1, device, warmup=6, repeats=20)
        row = {
            "benchmark": benchmark,
            "model": name,
            "k_steps": k_steps,
            "params": params,
            "gflops_per_ex": round(gflops_b1, 3),
            "eager_b1_ms": round(ms_b1, 3),
            "eager_b1_std": round(std_b1, 3),
        }

        if 16 in batch_sizes:
            in_b16 = make_inputs(16)

            def _call_b16():
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    return make_call(model, in_b16)

            _, ms_b16, std_b16 = _measure_flops_and_latency(_call_b16, device, warmup=6, repeats=20)
            row["eager_b16_ms_per_ex"] = round(ms_b16 / 16.0, 3)
            row["eager_b16_std_per_ex"] = round(std_b16 / 16.0, 3)

            if run_compile:
                def _make_compiled_call(m):
                    def _fn():
                        with torch.amp.autocast(
                            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
                        ):
                            return make_call(m, in_b16)

                    return _fn

                c_ms, c_std, status = _measure_compiled_latency(
                    _call_b16, model, _make_compiled_call, device, warmup=5, repeats=15
                )
                row["compile_b16_ms_per_ex"] = round(c_ms / 16.0, 3) if c_ms is not None else ""
                row["compile_status"] = status
            else:
                row["compile_b16_ms_per_ex"] = ""
                row["compile_status"] = "skipped"
        else:
            row["eager_b16_ms_per_ex"] = ""
            row["eager_b16_std_per_ex"] = ""
            row["compile_b16_ms_per_ex"] = ""
            row["compile_status"] = "b1_only"

        if extra:
            row.update(extra)
        rows.append(row)
        print(
            f"  [{benchmark:10s}] {name:28s} params={params:7d} "
            f"GFLOPs={row['gflops_per_ex']:7.3f} b1={row['eager_b1_ms']:6.2f}ms "
            f"b16/ex={str(row['eager_b16_ms_per_ex']):>6s}ms comp={str(row['compile_b16_ms_per_ex']):>6s}ms",
            flush=True,
        )

    # 1) Synthetic 256x256, 32 steps (b=1)
    def _syn_in(b: int):
        st = torch.rand((b, 4, 256, 256), device=device)
        f0 = torch.zeros((b, 1, 256, 256), device=device)
        f0[:, :, 126:130, 126:130] = 0.8
        u0 = torch.full((b, 1, 256, 256), 0.75, device=device)
        return st, f0, u0

    syn_specs = [
        ("v1_fc_nca", FuelConservingNCA(4, 6, (128, 64), True, 1e-2), lambda m, x: m.rollout(*x, steps=32)),
        ("v1_8fire", FuelConservingNCA8Fire(4, 6, (128, 64), 1e-2), lambda m, x: m.rollout(*x, steps=32)),
        ("v2_surface", AnisotropicFCNCA(4, use_spotting=False), lambda m, x: m.rollout(*x, steps=32)),
        (
            "v2_spot_L3",
            AnisotropicFCNCA(4, use_spotting=True, spotting_levels=3),
            lambda m, x: m.rollout(*x, steps=32, spotting_active=True, spotting_every=1),
        ),
        (
            "unet_nonorm_tt",
            TrainTimeReachabilityWrapper(WildfireUNet(base_channels=24, norm_type="none"), tau=1e-2),
            lambda m, x: m.rollout(*x, steps=32),
        ),
    ]
    for name, mod, call in syn_specs:
        _bench("syn_256", name, mod, _syn_in, call, batch_sizes=(1,), k_steps=32)

    # 2) NDWS 64x64, 1 day (b=1, b=16)
    def _ndws_in(b: int):
        st = torch.rand((b, 11, 64, 64), device=device)
        f0 = torch.zeros((b, 1, 64, 64), device=device)
        f0[:, :, 30:34, 30:34] = 1.0
        u0 = torch.full((b, 1, 64, 64), 0.65, device=device)
        return st, f0, u0

    ndws_specs = [
        ("v1_fc_nca_K8", 8, FuelConservingNCA(11, 6, (128, 64), True, 1e-2), lambda m, x: m.rollout(*x, steps=8)),
        ("v2_surface_K8", 8, AnisotropicFCNCA(11, use_spotting=False), lambda m, x: m.rollout(*x, steps=8)),
        ("v2_surface_K4", 4, AnisotropicFCNCA(11, use_spotting=False), lambda m, x: m.rollout(*x, steps=4)),
        (
            "v2_spot_K4_L4",
            4,
            AnisotropicFCNCA(11, use_spotting=True, spotting_levels=4),
            lambda m, x: m.rollout(*x, steps=4, spotting_active=True, spotting_every=4),
        ),
        (
            "v1_spot_K4_L4",
            4,
            SpottingWrappedFCNCA(FuelConservingNCA(11, 6, (128, 64), True, 1e-2), spotting_levels=4),
            lambda m, x: m.rollout(*x, steps=4, spotting_active=True, spotting_every=4),
        ),
        (
            "unet_gn",
            1,
            WildfireUNet(in_channels=13, base_channels=24, num_groups=8, out_channels=1, norm_type="group"),
            lambda m, x: m.forward_logits(*x),
        ),
    ]
    for name, k, mod, call in ndws_specs:
        _bench("ndws_64", name, mod, _ndws_in, call, batch_sizes=(1, 16), k_steps=k)

    # 3) WSTS 128x128, 5 days (b=1, b=16)
    def _wsts_in(b: int):
        st = torch.rand((b, 5, 16, 128, 128), device=device)
        f0 = torch.zeros((b, 1, 128, 128), device=device)
        f0[:, :, 60:68, 60:68] = 1.0
        u0 = torch.full((b, 1, 128, 128), 0.70, device=device)
        return st, f0, u0

    wsts_specs = [
        (
            "v1_fc_nca_K6",
            6,
            FuelConservingNCA(16, 6, (128, 64), True, 1e-2),
            lambda m, x: m.rollout(*x, steps=30, steps_per_forcing=6),
        ),
        (
            "v2_surface_K6",
            6,
            AnisotropicFCNCA(16, use_spotting=False),
            lambda m, x: m.rollout(*x, steps=30, steps_per_forcing=6),
        ),
        (
            "v2_surface_K4",
            4,
            AnisotropicFCNCA(16, use_spotting=False),
            lambda m, x: m.rollout(*x, steps=20, steps_per_forcing=4),
        ),
        (
            "v2_surface_K3",
            3,
            AnisotropicFCNCA(16, use_spotting=False),
            lambda m, x: m.rollout(*x, steps=15, steps_per_forcing=3),
        ),
        (
            "v2_spot_K4_L3",
            4,
            AnisotropicFCNCA(16, use_spotting=True, spotting_levels=3),
            lambda m, x: m.rollout(*x, steps=20, steps_per_forcing=4, spotting_active=True, spotting_every=4),
        ),
        (
            "unet_nonorm_tt",
            1,
            TrainTimeReachabilityWrapper(
                WildfireUNet(in_channels=18, base_channels=24, out_channels=1, norm_type="none"),
                tau=1e-2,
                steps_per_day=6,
            ),
            lambda m, x: m.rollout_fire_probs(*x, steps=5),
        ),
    ]
    for name, k, mod, call in wsts_specs:
        _bench("wsts_128", name, mod, _wsts_in, call, batch_sizes=(1, 16), k_steps=k)

    _write_csv(OUT_DIR / "stage0_compute_audit.csv", rows)
    return rows


# =============================================================================
# Stage 1A Part 1: Zero-Shot Partial Fuel Thinning Counterfactual (Protocols B & A)
# =============================================================================


@torch.no_grad()
def build_thinning_scenarios(
    cfg: dict,
    width: int = 3,
    device: torch.device | str = "cuda",
    ratios: Sequence[float] = THINNING_RATIOS,
) -> List[dict]:
    """Generate the exact 16 Case Study 2 scenarios (seeds 30000..30015) with GT thinning rollouts."""
    dev = torch.device(device)
    cc = cfg["evaluation"]["case_studies"]
    sim = WildfireSimulator(SimulatorConfig.from_dict(cfg["simulator"]))
    size = int(cc["firebreak_grid_size"])
    steps = int(cc["firebreak_steps"])
    fb_step = int(cc["firebreak_step"])
    thr = float(cfg["evaluation"]["fire_threshold"])

    scenarios: List[dict] = []
    for i in range(int(cc["firebreak_episodes"])):
        seed = 30000 + i
        init = sim.generate_initial_state(
            height=size,
            width=size,
            batch_size=1,
            seed=seed,
            device=dev,
            n_ignitions=1,
            ignition_margin=size // 3,
        )
        # Pre-intervention GT rollout t = 0..fb_step
        pre_f, pre_u, _ = sim.rollout(init, steps=fb_step, seed=seed)
        spec, protected = _place_downwind_firebreak(
            pre_f[:, -1], init.static, width=float(width), margin_cells=3.5
        )
        if protected.float().mean().item() < 0.05:
            continue
        fb_mask = WildfireSimulator.build_firebreak_mask(size, size, spec, device=dev)

        gt_post_f: Dict[float, torch.Tensor] = {}
        gt_post_u: Dict[float, torch.Tensor] = {}
        gt_burned: Dict[float, float] = {}
        gt_strip_du: Dict[float, torch.Tensor] = {}

        for r in ratios:
            state = init.clone()
            state.fire = pre_f[:, -1].clone()
            state.fuel = pre_u[:, -1].clone()
            # Apply multiplicative thinning at t = fb_step (matching exact strip geometry)
            u_thinned = torch.where(fb_mask, state.fuel * float(r), state.fuel)
            f_thinned = torch.where(fb_mask, torch.zeros_like(state.fire), state.fire)
            state.fuel = u_thinned
            state.fire = f_thinned

            post_fires, post_fuels = [], []
            for t in range(fb_step, steps):
                state = sim.step(state, enable_spotting=False, step_seed=seed * 1009 + t)
                post_fires.append(state.fire)
                post_fuels.append(state.fuel)
            pf = torch.stack(post_fires, dim=1)  # (1, steps - fb_step, 1, H, W)
            pu = torch.stack(post_fuels, dim=1)
            gt_post_f[float(r)] = pf
            gt_post_u[float(r)] = pu
            gt_burned[float(r)] = float(((pf.max(dim=1).values >= thr) & protected).sum().item())
            gt_strip_du[float(r)] = (u_thinned - pu[:, -1])[fb_mask].detach()

        scenarios.append(
            {
                "seed": seed,
                "init": init,
                "pre_f": pre_f,
                "pre_u": pre_u,
                "fb_mask": fb_mask,
                "protected": protected,
                "fb_step": fb_step,
                "steps": steps,
                "gt_post_f": gt_post_f,
                "gt_post_u": gt_post_u,
                "gt_burned": gt_burned,
                "gt_strip_du": gt_strip_du,
            }
        )
    return scenarios


@torch.no_grad()
def rollout_model_thinning(
    model: nn.Module,
    scenario: dict,
    retained_ratio: float,
    protocol: str = "B",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Roll out a model across steps (fb_step+1 .. steps) under Protocol B (GT-anchored) or A (free)."""
    static = scenario["init"].static
    fb_mask = scenario["fb_mask"]
    fb_step = int(scenario["fb_step"])
    steps = int(scenario["steps"])
    r = float(retained_ratio)

    is_reach = isinstance(model, (TrainTimeReachabilityWrapper, PostHocReachabilityWrapper))
    inner = model.inner if is_reach else model
    has_hidden = hasattr(inner, "init_hidden")

    def _step_one(f_cur: torch.Tensor, u_cur: torch.Tensor, c_cur: Optional[torch.Tensor]):
        if is_reach:
            reach = geodesic_reachability_mask(
                f_cur, u_cur, steps=1, tau=model.tau, fuel_eps=model.fuel_eps
            )
            if has_hidden:
                f_n, u_n, c_n = inner.step(static, f_cur, u_cur, c_cur)
            else:
                f_n, u_n = inner.step(static, f_cur, u_cur)
                c_n = None
            f_n = f_n.clamp(0.0, 1.0) * reach.to(f_n.dtype)
            u_n = torch.minimum(u_n, u_cur).clamp_min(0.0) if model.monotonic_fuel else u_n.clamp(0.0, 1.0)
            return f_n, u_n, c_n
        if has_hidden:
            return inner.step(static, f_cur, u_cur, c_cur)
        f_n, u_n = inner.step(static, f_cur, u_cur)
        return f_n, u_n, None

    if protocol.upper() == "B":
        # Protocol B (primary): teacher-force NCA hidden state on GT t=0..fb_step-1, anchor (f_8, u_8) to GT
        c = inner.init_hidden(scenario["init"].fire) if has_hidden else None
        if has_hidden:
            for t in range(fb_step):
                _, _, c = inner.step(static, scenario["pre_f"][:, t], scenario["pre_u"][:, t], c)
        f = scenario["pre_f"][:, fb_step].clone()
        u = scenario["pre_u"][:, fb_step].clone()
    elif protocol.upper() == "A":
        # Protocol A (secondary): free rollout from t=0..fb_step-1
        f = scenario["init"].fire.clone()
        u = scenario["init"].fuel.clone()
        c = inner.init_hidden(f) if has_hidden else None
        for _ in range(fb_step):
            f, u, c = _step_one(f, u, c)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    # Apply multiplicative partial fuel thinning at t = fb_step
    u = torch.where(fb_mask, u * r, u)
    f = torch.where(fb_mask, torch.zeros_like(f), f)
    if is_reach:
        u = u.clamp(0.0, 1.0)

    post_fires, post_fuels = [], []
    for _ in range(fb_step, steps):
        f, u, c = _step_one(f, u, c)
        post_fires.append(f)
        post_fuels.append(u)

    return torch.stack(post_fires, dim=1), torch.stack(post_fuels, dim=1)


def _post_barrier_iou(
    pred_post_f: torch.Tensor,
    gt_post_f: torch.Tensor,
    protected: torch.Tensor,
    thr: float,
) -> float:
    """Compute IoU strictly behind the barrier across steps 9..36; empty-empty == 1.0."""
    p_mask = protected.unsqueeze(1).expand_as(pred_post_f)
    pb = pred_post_f[p_mask] >= thr
    gb = gt_post_f[p_mask] >= thr
    inter = int((pb & gb).sum().item())
    union = int((pb | gb).sum().item())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def evaluate_thinning_criterion(
    err_fc_per_scen: Sequence[float],
    err_unet_per_scen: Sequence[float],
    mean_iou_fc: float,
    mean_iou_unet: float,
) -> dict:
    """Apply the pre-registered statistical criterion:
      (1) One-sided paired Wilcoxon on (err_fc - err_unet), alternative='less', p < 0.05 (N=16)
      (2) mean_iou_fc > mean_iou_unet over r in {0.20, 0.30, 0.40, 0.50}
    """
    diff = np.asarray(err_fc_per_scen, dtype=np.float64) - np.asarray(err_unet_per_scen, dtype=np.float64)
    if np.allclose(diff, 0.0):
        stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(diff, alternative="less", zero_method="wilcox")
        stat, p_val = float(res.statistic), float(res.pvalue)
    err_fc_mean = float(np.mean(err_fc_per_scen))
    err_unet_mean = float(np.mean(err_unet_per_scen))
    cond_wilcoxon = bool(p_val < 0.05)
    cond_iou = bool(mean_iou_fc > mean_iou_unet)
    return {
        "n_scenarios": int(len(diff)),
        "err_fc_mean": err_fc_mean,
        "err_unet_mean": err_unet_mean,
        "mean_diff_fc_minus_unet": float(np.mean(diff)),
        "wilcoxon_stat": stat,
        "wilcoxon_p": p_val,
        "mean_iou_fc": float(mean_iou_fc),
        "mean_iou_unet": float(mean_iou_unet),
        "cond_wilcoxon_p_lt_005": cond_wilcoxon,
        "cond_iou_higher": cond_iou,
        "supported": bool(cond_wilcoxon and cond_iou),
    }


def load_existing_synthetic_models(
    seeds: Sequence[int],
    device: torch.device,
) -> Dict[str, Dict[int, nn.Module]]:
    """Load exact fair p_t0=0.25 synthetic checkpoints (Lock 2)."""
    models: Dict[str, Dict[int, nn.Module]] = {
        "fc_nca_v1": {},
        "unet_nonorm_tt": {},
        "unet_nonorm_unmasked": {},
        "unc_nca_fair": {},
    }
    for s in seeds:
        # FC-NCA v1 Final (tau=1e-2, p_t0=0.25)
        m_fc = FuelConservingNCA(4, 6, (128, 64), use_physics_constraint=True, fire_eps=1.0e-2).to(device)
        m_fc.load_state_dict(
            _load_ckpt_state(Path(f"outputs/rebuttal_v3/checkpoints/fc_nca_final_syn/seed_{s}/best.pt"), device)
        )
        models["fc_nca_v1"][s] = m_fc.eval()

        # Opponent: U-Net (No-Norm) + Train-Time Reachability Mask (tau=1e-2, p_t0=0.25)
        m_tt = TrainTimeReachabilityWrapper(
            WildfireUNet(base_channels=24, norm_type="none"), tau=1.0e-2, monotonic_fuel=True
        ).to(device)
        m_tt.load_state_dict(
            _load_ckpt_state(Path(f"outputs/rebuttal_v4/checkpoints/unet_nonorm_tt_syn/seed_{s}/best.pt"), device)
        )
        models["unet_nonorm_tt"][s] = m_tt.eval()

        # Unmasked No-Norm U-Net control (p_t0=0.25)
        m_un = WildfireUNet(base_channels=24, norm_type="none").to(device)
        m_un.load_state_dict(
            _load_ckpt_state(Path(f"outputs/rebuttal_v4/checkpoints/syn_unet_nonorm_pt0/seed_{s}/best.pt"), device)
        )
        models["unet_nonorm_unmasked"][s] = m_un.eval()

        # Fair Unconstrained NCA control (p_t0=0.25)
        m_unc = FuelConservingNCA(4, 6, (128, 64), use_physics_constraint=False, fire_eps=1.0e-4).to(device)
        m_unc.load_state_dict(
            _load_ckpt_state(
                Path(f"outputs/rebuttal/checkpoints/fair_pt0/seed_{s}/unc_nca_t0/best.pt"), device
            )
        )
        models["unc_nca_fair"][s] = m_unc.eval()
    return models


@torch.no_grad()
def evaluate_models_on_thinning(
    model_bank: Dict[str, Dict[int, nn.Module]],
    scenarios: List[dict],
    cfg: dict,
    protocol: str = "B",
    ratios: Sequence[float] = THINNING_RATIOS,
) -> Tuple[List[dict], Dict[str, dict]]:
    """Evaluate a bank of {model_name: {seed: model}} on thinning scenarios under Protocol B or A."""
    thr = float(cfg["evaluation"]["fire_threshold"])
    n_scen = len(scenarios)
    gt_base_total = sum(sc["gt_burned"][1.00] for sc in scenarios)
    gt_micro = {r: sum(sc["gt_burned"][r] for sc in scenarios) / gt_base_total for r in ratios}
    gt_contained = {r: sum(1 for sc in scenarios if sc["gt_burned"][r] == 0.0) for r in ratios}

    rows: List[dict] = []
    # Add GT reference rows
    for r in ratios:
        rows.append(
            {
                "protocol": protocol,
                "model": "ground_truth",
                "retained_ratio": r,
                "att_micro_mean": round(gt_micro[r], 4),
                "att_micro_std": 0.0,
                "att_micro_mae": 0.0,
                "norm_err_mean": 0.0,
                "norm_err_std": 0.0,
                "post_barrier_iou_mean": 1.0,
                "post_barrier_iou_std": 0.0,
                "contained_mean": float(gt_contained[r]),
                "contained_std": 0.0,
                "in_strip_du_mae_mean": 0.0,
                "in_strip_du_mae_std": 0.0,
            }
        )

    per_model_stats: Dict[str, dict] = {}
    for m_name, seed_map in model_bank.items():
        seeds = sorted(seed_map.keys())
        # per_scen_err[r][seed_idx][scen_idx]
        per_scen_err: Dict[float, List[List[float]]] = {r: [] for r in ratios}
        per_seed_att: Dict[float, List[float]] = {r: [] for r in ratios}
        per_seed_iou: Dict[float, List[float]] = {r: [] for r in ratios}
        per_seed_cnt: Dict[float, List[float]] = {r: [] for r in ratios}
        per_seed_strip_mae: Dict[float, List[float]] = {r: [] for r in ratios}

        for s in seeds:
            model = seed_map[s]
            # First compute burned_behind for all r to get micro denominator at r=1.00
            burned_by_r: Dict[float, List[float]] = {r: [] for r in ratios}
            ious_by_r: Dict[float, List[float]] = {r: [] for r in ratios}
            strip_mae_by_r: Dict[float, List[float]] = {r: [] for r in ratios}
            errs_by_r: Dict[float, List[float]] = {r: [] for r in ratios}

            for sc in scenarios:
                fb_mask = sc["fb_mask"]
                protected = sc["protected"]
                u_gt_base = sc["pre_u"][:, sc["fb_step"]]
                for r in ratios:
                    pf, pu = rollout_model_thinning(model, sc, retained_ratio=r, protocol=protocol)
                    b_pred = float(((pf.max(dim=1).values >= thr) & protected).sum().item())
                    burned_by_r[r].append(b_pred)
                    errs_by_r[r].append(abs(b_pred - sc["gt_burned"][r]) / max(sc["gt_burned"][1.00], 1.0))
                    ious_by_r[r].append(_post_barrier_iou(pf, sc["gt_post_f"][r], protected, thr))

                    # Cumulative fuel consumed in thinned strip (for Protocol B start is exact u_gt_base * r)
                    u_start = (u_gt_base * r)[fb_mask]
                    du_pred = u_start - pu[:, -1][fb_mask]
                    du_gt = sc["gt_strip_du"][r]
                    strip_mae_by_r[r].append(float((du_pred - du_gt).abs().mean().item()))

            base_pred_total = sum(burned_by_r[1.00])
            for r in ratios:
                att_m = sum(burned_by_r[r]) / max(base_pred_total, 1.0)
                per_seed_att[r].append(att_m)
                per_seed_iou[r].append(float(np.mean(ious_by_r[r])))
                per_seed_cnt[r].append(float(sum(1 for b in burned_by_r[r] if b == 0.0)))
                per_seed_strip_mae[r].append(float(np.mean(strip_mae_by_r[r])))
                per_scen_err[r].append(errs_by_r[r])

        # Aggregate per-scenario errors across seeds, then across CRITERION_ERR_RATIOS
        scen_err_criterion = []
        for i in range(n_scen):
            vals = []
            for r in CRITERION_ERR_RATIOS:
                seed_vals = [per_scen_err[r][si][i] for si in range(len(seeds))]
                vals.append(float(np.mean(seed_vals)))
            scen_err_criterion.append(float(np.mean(vals)))

        mean_iou_criterion = float(np.mean([float(np.mean(per_seed_iou[r])) for r in CRITERION_IOU_RATIOS]))
        micro_mae_criterion = float(
            np.mean([abs(float(np.mean(per_seed_att[r])) - gt_micro[r]) for r in CRITERION_ERR_RATIOS])
        )
        micro_mae_partial4 = float(
            np.mean([abs(float(np.mean(per_seed_att[r])) - gt_micro[r]) for r in CRITERION_IOU_RATIOS])
        )

        per_model_stats[m_name] = {
            "scen_err_criterion": scen_err_criterion,
            "mean_iou_criterion": mean_iou_criterion,
            "micro_mae_5r": micro_mae_criterion,
            "micro_mae_partial4": micro_mae_partial4,
        }

        for r in ratios:
            att_mean = float(np.mean(per_seed_att[r]))
            att_std = float(np.std(per_seed_att[r], ddof=1)) if len(seeds) > 1 else 0.0
            nerr_per_seed = [float(np.mean(per_scen_err[r][si])) for si in range(len(seeds))]
            rows.append(
                {
                    "protocol": protocol,
                    "model": m_name,
                    "retained_ratio": r,
                    "att_micro_mean": round(att_mean, 4),
                    "att_micro_std": round(att_std, 4),
                    "att_micro_mae": round(abs(att_mean - gt_micro[r]), 4),
                    "norm_err_mean": round(float(np.mean(nerr_per_seed)), 4),
                    "norm_err_std": round(float(np.std(nerr_per_seed, ddof=1)) if len(seeds) > 1 else 0.0, 4),
                    "post_barrier_iou_mean": round(float(np.mean(per_seed_iou[r])), 4),
                    "post_barrier_iou_std": round(
                        float(np.std(per_seed_iou[r], ddof=1)) if len(seeds) > 1 else 0.0, 4
                    ),
                    "contained_mean": round(float(np.mean(per_seed_cnt[r])), 2),
                    "contained_std": round(
                        float(np.std(per_seed_cnt[r], ddof=1)) if len(seeds) > 1 else 0.0, 2
                    ),
                    "in_strip_du_mae_mean": round(float(np.mean(per_seed_strip_mae[r])), 4),
                    "in_strip_du_mae_std": round(
                        float(np.std(per_seed_strip_mae[r], ddof=1)) if len(seeds) > 1 else 0.0, 4
                    ),
                }
            )
    return rows, per_model_stats


def run_thinning_existing(cfg: dict, seeds: Sequence[int], device: torch.device) -> dict:
    """Run Stage 1A Part 1: existing-checkpoint zero-shot thinning under Protocols B (primary) & A."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = build_thinning_scenarios(cfg, width=3, device=device)

    # Verify Lock 1 CUDA anchors before scoring any model
    base_total = sum(sc["gt_burned"][1.00] for sc in scenarios)
    print("=== CUDA GT Thinning Anchors (width=3, t=8, seeds 30000..30015) ===", flush=True)
    for r in THINNING_RATIOS:
        micro_att = sum(sc["gt_burned"][r] for sc in scenarios) / base_total
        cnt = sum(1 for sc in scenarios if sc["gt_burned"][r] == 0.0)
        print(f"  r={r:4.2f}  att_micro={micro_att:.3f}  contained={cnt:2d}/16", flush=True)

    model_bank = load_existing_synthetic_models(seeds=seeds, device=device)
    summary: dict = {"seeds": list(seeds), "device": str(device), "protocols": {}}

    for proto in ("B", "A"):
        rows, stats = evaluate_models_on_thinning(model_bank, scenarios, cfg, protocol=proto)
        _write_csv(OUT_DIR / f"thinning_protocol_{proto.lower()}.csv", rows)

        verdict_v1 = evaluate_thinning_criterion(
            err_fc_per_scen=stats["fc_nca_v1"]["scen_err_criterion"],
            err_unet_per_scen=stats["unet_nonorm_tt"]["scen_err_criterion"],
            mean_iou_fc=stats["fc_nca_v1"]["mean_iou_criterion"],
            mean_iou_unet=stats["unet_nonorm_tt"]["mean_iou_criterion"],
        )
        summary["protocols"][proto] = {
            "fc_nca_v1_vs_unet_nonorm_tt": verdict_v1,
            "model_summaries": {
                k: {
                    "mean_norm_err_5r": round(float(np.mean(v["scen_err_criterion"])), 4),
                    "mean_iou_partial4": round(v["mean_iou_criterion"], 4),
                    "micro_mae_5r": round(v["micro_mae_5r"], 4),
                    "micro_mae_partial4": round(v["micro_mae_partial4"], 4),
                }
                for k, v in stats.items()
            },
        }

        print(f"\n=== Thinning Protocol {proto} Results (3 seeds) ===", flush=True)
        for m in ("ground_truth", "fc_nca_v1", "unet_nonorm_tt", "unet_nonorm_unmasked", "unc_nca_fair"):
            m_rows = [row for row in rows if row["model"] == m]
            parts = " | ".join(
                f"r={row['retained_ratio']:.2f}: att={row['att_micro_mean']:.3f} "
                f"IoU={row['post_barrier_iou_mean']:.3f} cnt={row['contained_mean']:.1f}"
                for row in m_rows
                if row["retained_ratio"] in (1.0, 0.5, 0.4, 0.3, 0.2, 0.0)
            )
            print(f"  {m:20s} -> {parts}", flush=True)

        print(
            f"  Pre-registered criterion (fc_nca_v1 vs unet_nonorm_tt, Proto {proto}): "
            f"err_fc={verdict_v1['err_fc_mean']:.4f} vs err_unet={verdict_v1['err_unet_mean']:.4f} "
            f"(Wilcoxon p={verdict_v1['wilcoxon_p']:.4f}), "
            f"IoU_fc={verdict_v1['mean_iou_fc']:.4f} vs IoU_unet={verdict_v1['mean_iou_unet']:.4f} "
            f"=> SUPPORTED={verdict_v1['supported']}",
            flush=True,
        )

    with open(OUT_DIR / "thinning_significance.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


# =============================================================================
# Stage 1A Part 2: 3-Seed Synthetic Root-Cause Control (v1 + 8-fire vs. v2)
# =============================================================================


def run_syn_root_cause(
    cfg: dict,
    seeds: Sequence[int],
    device: torch.device,
    skip_existing: bool = True,
) -> dict:
    """Train and evaluate `v1_8fire` (~16.1k) vs `v2_surface` (~9.0k) on synthetic + thinning."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    dcfg = cfg["data"]
    ecfg = cfg["evaluation"]
    cc = ecfg["case_studies"]
    eps = float(ecfg.get("violation_eps", 1.0e-3))
    thr = float(ecfg["fire_threshold"])

    # Datasets (exact parity with fc_nca_final_syn & unet_nonorm_tt_syn: p_t0 = 0.25)
    train_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_train"]),
        grid_size=int(cfg["simulator"]["train_grid_size"]),
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["train_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
        p_t0=0.25,
    )
    val_ds = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_val"]),
        grid_size=int(cfg["simulator"]["train_grid_size"]),
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["val_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    test64 = SyntheticWildfireDataset(
        num_episodes=int(dcfg["n_test"]),
        grid_size=int(cfg["simulator"]["train_grid_size"]),
        episode_steps=int(cfg["simulator"]["episode_steps"]),
        seed_offset=int(dcfg["test_seed_offset"]),
        sim_config=sim_cfg,
        precompute=True,
        device=device,
    )
    test128 = SyntheticWildfireDataset(
        num_episodes=int(cc["zero_shot_episodes"]),
        grid_size=128,
        episode_steps=int(cc["zero_shot_steps"]),
        seed_offset=20000 + 128 * 10,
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
    fb_widths = [int(w) for w in cc["firebreak_widths"]]
    fb_scens = {w: firebreak_scenarios(cfg, w, device) for w in fb_widths}
    thin_scens = build_thinning_scenarios(cfg, width=3, device=device)

    specs = [
        (
            "v1_8fire",
            lambda: FuelConservingNCA8Fire(4, 6, (128, 64), fire_eps=1.0e-2),
            CKPT_DIR / "syn_v1_8fire",
        ),
        (
            "v2_surface",
            lambda: AnisotropicFCNCA(4, use_spotting=False, fire_eps=1.0e-2),
            CKPT_DIR / "syn_v2_surface",
        ),
        (
            "v2_wide",
            lambda: AnisotropicFCNCA(
                4, hidden_channels=6, hidden_dims=(128, 64), use_spotting=False, fire_eps=1.0e-2
            ),
            CKPT_DIR / "syn_v2_wide",
        ),
    ]

    trained_models: Dict[str, Dict[int, nn.Module]] = {name: {} for name, _, _ in specs}
    eval_rows: List[dict] = []

    for name, fn, ckpt_root in specs:
        per_seed: List[dict] = []
        n_params = fn().count_parameters()
        for s in seeds:
            best_pt = _train_synthetic_generic(
                model_fn=fn,
                model_tag=name,
                cfg=cfg,
                train_ds=train_ds,
                val_ds=val_ds,
                save_dir=ckpt_root / f"seed_{s}",
                device=device,
                seed=s,
                skip_existing=skip_existing,
            )
            m = fn().to(device)
            m.load_state_dict(_load_ckpt_state(best_pt, device))
            m.eval()
            trained_models[name][s] = m

            m64 = eval_split(m, test64, 32, cfg, device, batch_size=16)
            m128 = eval_split(m, test128, int(cc["zero_shot_steps"]), cfg, device, batch_size=4)
            m256 = eval_split(m, test256, int(cc["zero_shot_steps"]), cfg, device, batch_size=4)
            step1_iou = float(_eval_step1_dataset(m, test64, thr, device))
            fb_res = {w: eval_firebreak(m, fb_scens[w], cfg, eps) for w in fb_widths}

            rec = {
                "seed": s,
                "iou_64": m64["iou"],
                "pr_auc_64": m64["pr_auc"],
                "neg_fuel_64": m64["neg_fuel_pct"],
                "fuel_inc_64": m64["fuel_inc_pct"],
                "fuel_drift_64": m64["fuel_drift_pct"],
                "step1_iou": step1_iou,
                "iou_128": m128["iou"],
                "iou_256": m256["iou"],
                "pr_auc_256": m256["pr_auc"],
                "fuel_drift_256": m256["fuel_drift_pct"],
                "fb_w1_cnt": fb_res[1]["containment_pct"],
                "fb_w2_cnt": fb_res[2]["containment_pct"],
                "fb_w3_cnt": fb_res[3]["containment_pct"],
            }
            per_seed.append(rec)
            print(
                f"  [{name:10s} s={s}] 64={rec['iou_64']:.4f} 128={rec['iou_128']:.4f} "
                f"256={rec['iou_256']:.4f} PR256={rec['pr_auc_256']:.4f} t1={rec['step1_iou']:.4f} "
                f"viol={rec['neg_fuel_64']:.2f}/{rec['fuel_inc_64']:.2f} "
                f"FB={rec['fb_w1_cnt']:.0f}/{rec['fb_w2_cnt']:.0f}/{rec['fb_w3_cnt']:.0f}",
                flush=True,
            )

        agg = {"model": name, "params": n_params, "n_seeds": len(seeds)}
        for k in per_seed[0]:
            if k == "seed":
                continue
            mu, sd = _mean_std([r[k] for r in per_seed])
            agg[f"{k}_mean"] = round(mu, 4)
            agg[f"{k}_std"] = round(sd, 4)
        eval_rows.append(agg)

    _write_csv(OUT_DIR / "syn_root_cause_summary.csv", eval_rows)

    # Evaluate thinning (Protocols B and A) comparing v1_8fire, v2_surface, & v2_wide against existing fair baselines
    model_bank = load_existing_synthetic_models(seeds=seeds, device=device)
    model_bank["v1_8fire"] = trained_models["v1_8fire"]
    model_bank["v2_surface"] = trained_models["v2_surface"]
    model_bank["v2_wide"] = trained_models["v2_wide"]

    thin_summary: dict = {"seeds": list(seeds), "device": str(device), "protocols": {}}
    for proto in ("B", "A"):
        t_rows, t_stats = evaluate_models_on_thinning(model_bank, thin_scens, cfg, protocol=proto)
        _write_csv(OUT_DIR / f"thinning_v2_protocol_{proto.lower()}.csv", t_rows)

        verdicts = {}
        for cand in ("fc_nca_v1", "v1_8fire", "v2_surface", "v2_wide"):
            verdicts[f"{cand}_vs_unet_nonorm_tt"] = evaluate_thinning_criterion(
                err_fc_per_scen=t_stats[cand]["scen_err_criterion"],
                err_unet_per_scen=t_stats["unet_nonorm_tt"]["scen_err_criterion"],
                mean_iou_fc=t_stats[cand]["mean_iou_criterion"],
                mean_iou_unet=t_stats["unet_nonorm_tt"]["mean_iou_criterion"],
            )
        thin_summary["protocols"][proto] = {
            "verdicts": verdicts,
            "model_summaries": {
                k: {
                    "mean_norm_err_5r": round(float(np.mean(v["scen_err_criterion"])), 4),
                    "mean_iou_partial4": round(v["mean_iou_criterion"], 4),
                    "micro_mae_5r": round(v["micro_mae_5r"], 4),
                    "micro_mae_partial4": round(v["micro_mae_partial4"], 4),
                }
                for k, v in t_stats.items()
            },
        }
        print(f"\n=== Synthetic Root-Cause Thinning Protocol {proto} (seeds={list(seeds)}) ===", flush=True)
        for m in (
            "ground_truth",
            "v2_wide",
            "v2_surface",
            "v1_8fire",
            "fc_nca_v1",
            "unet_nonorm_tt",
            "unet_nonorm_unmasked",
        ):
            m_rows = [row for row in t_rows if row["model"] == m]
            parts = " | ".join(
                f"r={row['retained_ratio']:.2f}: att={row['att_micro_mean']:.3f} "
                f"IoU={row['post_barrier_iou_mean']:.3f} cnt={row['contained_mean']:.1f}"
                for row in m_rows
                if row["retained_ratio"] in (1.0, 0.5, 0.4, 0.3, 0.2, 0.0)
            )
            print(f"  {m:20s} -> {parts}", flush=True)
        for k_v, v_d in verdicts.items():
            print(
                f"  Criterion [{k_v}] Proto {proto}: err={v_d['err_fc_mean']:.4f} vs {v_d['err_unet_mean']:.4f} "
                f"(p={v_d['wilcoxon_p']:.4f}), IoU={v_d['mean_iou_fc']:.4f} vs {v_d['mean_iou_unet']:.4f} "
                f"=> SUPPORTED={v_d['supported']}",
                flush=True,
            )

    with open(OUT_DIR / "thinning_v2_significance.json", "w", encoding="utf-8") as f:
        json.dump(thin_summary, f, indent=2)

    print("\n=== Synthetic Root-Cause Summary (mean ± std) ===", flush=True)
    for r in eval_rows:
        print(
            f"  {r['model']:12s} params={r['params']:6d} | "
            f"64={r['iou_64_mean']:.4f}±{r['iou_64_std']:.4f} | "
            f"128={r['iou_128_mean']:.4f}±{r['iou_128_std']:.4f} | "
            f"256={r['iou_256_mean']:.4f}±{r['iou_256_std']:.4f} | "
            f"PR256={r['pr_auc_256_mean']:.4f} | t1={r['step1_iou_mean']:.4f} | "
            f"FB={r['fb_w1_cnt_mean']:.0f}/{r['fb_w2_cnt_mean']:.0f}/{r['fb_w3_cnt_mean']:.0f}",
            flush=True,
        )
    return {"eval_rows": eval_rows, "thinning": thin_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="FC-NCA v2 Benchmark Suite")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=("stage0_audit", "thinning_existing", "syn_root_cause"),
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.task == "stage0_audit":
        run_stage0_audit(device=device, run_compile=not args.no_compile)
    elif args.task == "thinning_existing":
        run_thinning_existing(cfg=cfg, seeds=args.seeds, device=device)
    elif args.task == "syn_root_cause":
        run_syn_root_cause(cfg=cfg, seeds=args.seeds, device=device, skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
