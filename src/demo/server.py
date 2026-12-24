"""FastAPI + WebSocket backend stepping Synthetic, NDWS, and WildfireSpreadTS models live.

- `/ws`: Synthetic Simulator Mode (Ground Truth, FC-NCA, Unconstrained NCA, 2D U-Net).
- `/ws/ndws`: NDWS Satellite Mode (lazily loads test.zarr.zip and seed_42 NDWS checkpoints).
- `/ws/wsts`: WildfireSpreadTS 375 m Mode (lazily loads data_cache/wsts/test.zarr and
  seed_42 WSTS checkpoints on first request, supporting 64x64 and zero-shot 128x128).
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Dict, Optional

import torch
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from src.data.ndws import NDWSDataset
from src.data.wsts import WildfireSpreadTSDataset
from src.eval import load_all_models
from src.experiments.case_studies import _place_downwind_firebreak
from src.experiments.ndws_benchmark import (
    build_ndws_model,
    compute_masked_binary_metrics,
)
from src.experiments.wsts_benchmark import build_wsts_model
from src.metrics import compute_fire_mask_metrics
from src.models.baselines import WildfireUNet
from src.models.fc_nca_mono import MonotoneFCNCA
from src.models.fc_nca_v2 import FuelConservingNCA8Fire
from src.models.reachability import TrainTimeReachabilityWrapper
from src.sim.wildfire import SimulatorConfig, WildfireSimulator, WildfireState

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"

NDWS_PRESETS = [
    {"id": "local", "label": "Local #915", "chip_idx": 915},
    {"id": "jump", "label": "Jump #346", "chip_idx": 346},
    {"id": "extinction", "label": "Extinction #1387", "chip_idx": 1387},
    {"id": "cloud", "label": "Cloud #1434", "chip_idx": 1434},
]

WSTS_PRESETS = [
    {"id": "scaling", "label": "128x128 Scaling #71", "window_idx": 71},
    {"id": "spread", "label": "Multi-Day Spread #85", "window_idx": 85},
    {"id": "extinction", "label": "Decay / Extinction #19", "window_idx": 19},
]


def _b64(x: torch.Tensor, scale: float = 255.0) -> str:
    """Pack a [0, 1] field (scale=255) or a boolean mask (scale=1) as base64 uint8 bytes."""
    a = (
        (x.detach().float().clamp(0.0, 1.0) * scale)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return base64.b64encode(a.tobytes()).decode("ascii")


def _unit(x: torch.Tensor) -> torch.Tensor:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo).clamp_min(1.0e-6)


class LiveSession:
    """Synchronized synthetic simulation session (GT + loaded NCA/U-Net models)."""

    MODEL_KEYS = ("gt", "fc_nca_8fire", "fc_nca", "unc_nca", "unet_tt", "unet")

    def __init__(
        self, cfg: dict, models: Dict[str, torch.nn.Module], device: torch.device
    ) -> None:
        self.cfg = cfg
        self.models = models
        self.model_keys = tuple(k for k in self.MODEL_KEYS if k == "gt" or k in models)
        self.device = device
        self.sim = WildfireSimulator(SimulatorConfig.from_dict(cfg["simulator"]))
        self.fire_threshold = float(cfg["evaluation"]["fire_threshold"])
        self.violation_eps = float(cfg["evaluation"].get("violation_eps", 1.0e-3))

        self.grid_size = 64
        self.seed = 42
        self.step_idx = 0
        self.spotting = False
        self.wind_angle_deg = 0.0
        self.wind_speed = 0.65

        self.static: Optional[torch.Tensor] = None
        self.init_fuel: Optional[torch.Tensor] = None
        self.base_gust_x: Optional[torch.Tensor] = None
        self.base_gust_y: Optional[torch.Tensor] = None
        self.states: Dict[str, Dict[str, Optional[torch.Tensor]]] = {}
        self.firebreak_mask: Optional[torch.Tensor] = None
        self.thin_mask: Optional[torch.Tensor] = None
        # One entry per step so the client can scrub back and paint from there.
        self.history: list = []
        self.history_cap = 256
        self.reset(seed=self.seed, grid_size=self.grid_size)

    def reset(
        self,
        seed: int = 42,
        grid_size: int = 64,
        wind_angle_deg: Optional[float] = None,
        wind_speed: Optional[float] = None,
        spotting: Optional[bool] = None,
    ) -> None:
        self.seed = int(seed)
        self.grid_size = int(grid_size)
        self.step_idx = 0
        self.history = []
        if spotting is not None:
            self.spotting = bool(spotting)

        init = self.sim.generate_initial_state(
            height=self.grid_size,
            width=self.grid_size,
            batch_size=1,
            seed=self.seed,
            device=self.device,
            n_ignitions=1,
        )
        self.static = init.static.clone()
        self.init_fuel = init.fuel.clone()
        mean_wx = float(self.static[0, 1].mean().item())
        mean_wy = float(self.static[0, 2].mean().item())
        self.base_gust_x = self.static[:, 1:2] - mean_wx
        self.base_gust_y = self.static[:, 2:3] - mean_wy

        if wind_angle_deg is None or wind_speed is None:
            self.wind_angle_deg = math.degrees(math.atan2(mean_wy, mean_wx))
            self.wind_speed = min(1.0, math.hypot(mean_wx, mean_wy))
        else:
            self.set_wind(wind_angle_deg, wind_speed)

        self.firebreak_mask = torch.zeros(
            (1, 1, self.grid_size, self.grid_size), dtype=torch.bool, device=self.device
        )
        self.thin_mask = torch.zeros(
            (1, 1, self.grid_size, self.grid_size), dtype=torch.bool, device=self.device
        )

        self.states = {}
        for k in self.model_keys:
            c_init = None
            if k != "gt" and hasattr(self.models[k], "init_hidden"):
                c_init = self.models[k].init_hidden(init.fire)
            self.states[k] = {
                "fire": init.fire.clone(),
                "fuel": init.fuel.clone(),
                "hidden": c_init,
            }
        self._save()

    def _save(self) -> None:
        """Record the current step; repeated saves at one step (paint, wind) replace it."""
        assert (
            self.static is not None
            and self.firebreak_mask is not None
            and self.thin_mask is not None
        )
        entry = {
            "step": self.step_idx,
            "static": self.static.clone(),
            "firebreak": self.firebreak_mask.clone(),
            "thin": self.thin_mask.clone(),
            "wind": (self.wind_angle_deg, self.wind_speed),
            # Kept on the CPU so long runs on big grids don't fill the GPU.
            "states": {
                k: {
                    n: (t.to("cpu", copy=True) if t is not None else None)
                    for n, t in st.items()
                }
                for k, st in self.states.items()
            },
        }
        if self.history and self.history[-1]["step"] == self.step_idx:
            self.history[-1] = entry
        else:
            self.history.append(entry)
            del self.history[: -self.history_cap]

    def rewind(self, to: int) -> None:
        """Restore step `to` (clamped to the oldest kept step) and forget every later step."""
        target = max(int(to), self.history[0]["step"])
        self.history = [e for e in self.history if e["step"] <= target]
        e = self.history[-1]
        self.step_idx = e["step"]
        self.static = e["static"].clone()
        self.firebreak_mask = e["firebreak"].clone()
        self.thin_mask = e["thin"].clone()
        self.wind_angle_deg, self.wind_speed = e["wind"]
        self.states = {
            k: {
                n: (t.to(self.device, copy=True) if t is not None else None)
                for n, t in st.items()
            }
            for k, st in e["states"].items()
        }

    def set_wind(self, angle_deg: float, speed: float) -> None:
        self.wind_angle_deg = float(angle_deg)
        self.wind_speed = float(max(0.0, min(1.0, speed)))
        if self.static is None or self.base_gust_x is None or self.base_gust_y is None:
            return
        rad = math.radians(self.wind_angle_deg)
        wx = (self.wind_speed * math.cos(rad) + self.base_gust_x).clamp(-1.0, 1.0)
        wy = (self.wind_speed * math.sin(rad) + self.base_gust_y).clamp(-1.0, 1.0)
        self.static = torch.cat(
            [self.static[:, 0:1], wx, wy, self.static[:, 3:4]], dim=1
        )
        if self.history:
            self._save()

    def paint(
        self, mode: str, x: int, y: int, radius: int = 2, retain: float = 0.20
    ) -> None:
        """Apply live ignition, partial fuel thinning, or zero-fuel firebreak brush."""
        assert (
            self.firebreak_mask is not None
            and self.thin_mask is not None
            and self.init_fuel is not None
        )
        H = W = self.grid_size
        yy = torch.arange(H, device=self.device, dtype=torch.float32).view(1, 1, H, 1)
        xx = torch.arange(W, device=self.device, dtype=torch.float32).view(1, 1, 1, W)
        dist2 = (yy - float(y)) ** 2 + (xx - float(x)) ** 2
        r = max(1.0, float(radius))
        brush = dist2 <= (r * r)

        if mode == "firebreak":
            self.firebreak_mask = self.firebreak_mask | brush
            self.thin_mask = self.thin_mask & (~brush)
            for k in self.model_keys:
                self.states[k]["fuel"] = torch.where(
                    brush,
                    torch.zeros_like(self.states[k]["fuel"]),
                    self.states[k]["fuel"],
                )
                self.states[k]["fire"] = torch.where(
                    brush,
                    torch.zeros_like(self.states[k]["fire"]),
                    self.states[k]["fire"],
                )
        elif mode == "thin":
            frac = max(0.0, min(1.0, float(retain)))
            self.thin_mask = self.thin_mask | brush
            self.firebreak_mask = self.firebreak_mask & (~brush)
            target_u = (self.init_fuel * frac).clamp(0.0, 1.0)
            for k in self.model_keys:
                cur_u = self.states[k]["fuel"]
                thinned_u = torch.minimum(cur_u, target_u)
                self.states[k]["fuel"] = torch.where(brush, thinned_u, cur_u)
                self.states[k]["fire"] = torch.where(
                    brush,
                    torch.zeros_like(self.states[k]["fire"]),
                    self.states[k]["fire"],
                )
        elif mode == "ignite":
            spot = (0.85 * torch.exp(-dist2 / max(1.5, r * r * 0.5))).clamp(0.0, 1.0)
            for k in self.model_keys:
                self.states[k]["fuel"] = torch.where(
                    brush,
                    self.states[k]["fuel"].clamp_min(0.75),
                    self.states[k]["fuel"],
                )
                self.states[k]["fire"] = torch.where(
                    brush,
                    torch.maximum(self.states[k]["fire"], spot),
                    self.states[k]["fire"],
                )
            self.firebreak_mask = self.firebreak_mask & (~brush)
            self.thin_mask = self.thin_mask & (~brush)
        self._save()

    @torch.no_grad()
    def load_thinning_preset(
        self,
        seed: int = 30014,
        retain: float = 0.20,
        width: float = 3.0,
        step_insert: int = 8,
    ) -> None:
        """Load a Case Study 2 width-3 partial thinning scenario (r=20%) anchored at t=8."""
        self.reset(seed=seed, grid_size=64, spotting=False)
        self.step(step_insert)
        assert (
            self.static is not None
            and self.thin_mask is not None
            and self.firebreak_mask is not None
        )
        spec, _ = _place_downwind_firebreak(
            self.states["gt"]["fire"], self.static, width=width, margin_cells=3.5
        )
        strip = self.sim.build_firebreak_mask(
            self.grid_size, self.grid_size, spec, device=self.device
        )
        frac = max(0.0, min(1.0, float(retain)))
        self.thin_mask = strip.clone()
        self.firebreak_mask = torch.zeros_like(strip)
        gt_u = self.states["gt"]["fuel"]
        gt_f = self.states["gt"]["fire"]
        thinned_u = torch.where(strip, gt_u * frac, gt_u)
        thinned_f = torch.where(strip, torch.zeros_like(gt_f), gt_f)
        for k in self.model_keys:
            self.states[k]["fire"] = thinned_f.clone()
            self.states[k]["fuel"] = thinned_u.clone()
        self._save()

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        assert self.static is not None
        for _ in range(max(1, int(n))):
            gt_s = WildfireState(
                static=self.static,
                fire=self.states["gt"]["fire"],
                fuel=self.states["gt"]["fuel"],
            )
            gt_next = self.sim.step(
                gt_s,
                enable_spotting=self.spotting,
                step_seed=self.seed * 1009 + self.step_idx,
            )
            self.states["gt"]["fire"] = gt_next.fire
            self.states["gt"]["fuel"] = gt_next.fuel

            for k in self.model_keys:
                if k == "gt":
                    continue
                model = self.models[k]
                f_cur = self.states[k]["fire"]
                u_cur = self.states[k]["fuel"]
                if hasattr(model, "init_hidden"):
                    f_n, u_n, c_n = model.step(
                        self.static, f_cur, u_cur, self.states[k]["hidden"]
                    )
                    self.states[k]["hidden"] = c_n
                else:
                    f_n, u_n = model.step(self.static, f_cur, u_cur)
                self.states[k]["fire"] = f_n
                self.states[k]["fuel"] = u_n

            self.step_idx += 1
            self._save()

    def snapshot(self) -> dict:
        assert (
            self.static is not None
            and self.firebreak_mask is not None
            and self.thin_mask is not None
        )
        gt_f = self.states["gt"]["fire"]
        models = {}
        metrics = {}
        for k in self.model_keys:
            u_cur = self.states[k]["fuel"]
            f_cur = self.states[k]["fire"]
            neg_cells = int((u_cur < -self.violation_eps).sum().item())
            active_cells = int((f_cur >= self.fire_threshold).sum().item())
            if k == "gt":
                iou = 1.0
            else:
                m = compute_fire_mask_metrics(
                    f_cur, gt_f, fire_threshold=self.fire_threshold
                )
                iou = round(m["iou"], 4)
            metrics[k] = {
                "iou": iou,
                "active_cells": active_cells,
                "neg_fuel_cells": neg_cells,
                "mean_fuel": round(float(u_cur.mean().item()), 4),
                "threshold": self.fire_threshold,
            }
            models[k] = {
                "fire": _b64(f_cur[0, 0]),
                "neg": _b64(u_cur[0, 0] < -self.violation_eps, 1.0),
            }

        return {
            "step": self.step_idx,
            "grid_size": self.grid_size,
            "seed": self.seed,
            "wind_angle": round(self.wind_angle_deg, 1),
            "wind_speed": round(self.wind_speed, 2),
            "spotting": self.spotting,
            "fields": {
                "elev": _b64(_unit(self.static[0, 0])),
                "valid": _b64(torch.ones_like(gt_f[0, 0]), 1.0),
                "firebreak": _b64(self.firebreak_mask[0, 0], 1.0),
                "thinned": _b64(self.thin_mask[0, 0], 1.0),
                "ground": _b64(self.states["gt"]["fuel"][0, 0]),
                "models": models,
            },
            "metrics": metrics,
        }


class NDWSRuntime:
    """Lazy holder for NDWS test split and seed_42 checkpoints (never loaded at startup)."""

    def __init__(
        self,
        ndws_config_path: Path,
        device: torch.device,
        ndws_zarr_path: Optional[Path] = None,
        ndws_output_dir: Optional[Path] = None,
    ) -> None:
        self.ndws_config_path = ndws_config_path
        self.device = device
        self.ndws_zarr_path = ndws_zarr_path
        self.ndws_output_dir = ndws_output_dir

        self.loaded = False
        self.cfg: Optional[dict] = None
        self.test_ds: Optional[NDWSDataset] = None
        self.models: Dict[str, torch.nn.Module] = {}
        self.thresholds: Dict[str, float] = {
            "fc_nca": 0.30,
            "unc_nca": 0.45,
            "unet": 0.15,
        }
        self.checkpoints_loaded: Dict[str, bool] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with open(self.ndws_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.cfg = cfg

        out_root = self.ndws_output_dir or (ROOT_DIR / cfg["output_dir"])
        data_dir = ROOT_DIR / cfg["data_dir"]
        zarr_path = self.ndws_zarr_path or (data_dir / "data" / "test.zarr.zip")
        self.test_ds = NDWSDataset(
            split="test",
            data_dir=data_dir,
            clip_bounds=cfg["ndws"]["clip_bounds"],
            zarr_path=zarr_path,
        )

        default_seed = int(cfg.get("seed", 42))
        ckpt_root = out_root / "checkpoints" / f"seed_{default_seed}"
        for name in ("fc_nca", "unc_nca", "unet"):
            model = build_ndws_model(name, cfg).to(self.device)
            ckpt_path = ckpt_root / name / "best.pt"
            if ckpt_path.exists():
                payload = torch.load(
                    ckpt_path, map_location=self.device, weights_only=False
                )
                model.load_state_dict(payload["state_dict"])
                if "val_threshold" in payload:
                    self.thresholds[name] = float(payload["val_threshold"])
                self.checkpoints_loaded[name] = True
            else:
                self.checkpoints_loaded[name] = False
            model.eval()
            self.models[name] = model

        self.loaded = True


class NDWSSession:
    """Interactive NDWS test-chip session stepping FC-NCA and Unconstrained NCA K=1..8 vs U-Net."""

    def __init__(self, runtime: NDWSRuntime) -> None:
        runtime.ensure_loaded()
        assert runtime.cfg is not None and runtime.test_ds is not None
        self.runtime = runtime
        self.cfg = runtime.cfg
        self.ds = runtime.test_ds
        self.device = runtime.device
        self.internal_steps = int(self.cfg["ndws"]["internal_steps"])
        self.violation_eps = float(self.cfg["evaluation"].get("violation_eps", 1.0e-3))

        self.chip_idx = 0
        self.k_step = 0
        self.perturbed = False

        self.static: Optional[torch.Tensor] = None
        self.f0_base: Optional[torch.Tensor] = None
        self.u0_base: Optional[torch.Tensor] = None
        self.f0_eff: Optional[torch.Tensor] = None
        self.u0_eff: Optional[torch.Tensor] = None
        self.target_fire: Optional[torch.Tensor] = None
        self.prev_valid: Optional[torch.Tensor] = None
        self.target_valid: Optional[torch.Tensor] = None
        self.firebreak_mask: Optional[torch.Tensor] = None

        self.nca_states: Dict[str, Dict[str, torch.Tensor]] = {}
        self.unet_prob: Optional[torch.Tensor] = None

        default_chip = 915 if len(self.ds) > 915 else 0
        self.load_chip(default_chip, run_to_k=self.internal_steps)

    @torch.no_grad()
    def load_chip(self, chip_idx: int, run_to_k: int = 0) -> None:
        n = len(self.ds)
        self.chip_idx = max(0, min(n - 1, int(chip_idx)))
        item = self.ds[self.chip_idx]

        self.static = item["static"].unsqueeze(0).to(self.device)
        self.f0_base = item["f0"].unsqueeze(0).to(self.device)
        self.u0_base = item["u0"].unsqueeze(0).to(self.device)
        self.target_fire = item["target_fire"].unsqueeze(0).to(self.device)
        self.prev_valid = item["prev_valid"].unsqueeze(0).to(self.device)
        self.target_valid = item["target_valid"].unsqueeze(0).to(self.device)

        self.firebreak_mask = torch.zeros_like(self.prev_valid, dtype=torch.bool)
        self.f0_eff = self.f0_base.clone()
        self.u0_eff = self.u0_base.clone()
        self.perturbed = False

        self._reset_rollouts()
        if run_to_k > 0:
            self.step(min(run_to_k, self.internal_steps))

    @torch.no_grad()
    def _reset_rollouts(self) -> None:
        assert (
            self.static is not None
            and self.f0_eff is not None
            and self.u0_eff is not None
        )
        self.k_step = 0
        self.nca_states = {}
        for name in ("fc_nca", "unc_nca"):
            m = self.runtime.models[name]
            self.nca_states[name] = {
                "fire": self.f0_eff.clone(),
                "fuel": self.u0_eff.clone(),
                "hidden": m.init_hidden(self.f0_eff),
            }
        # Single-pass 2D U-Net prediction depends only on (static, f0_eff, u0_eff).
        self.unet_prob = self.runtime.models["unet"].predict_fire_prob(
            self.static, self.f0_eff, self.u0_eff
        )

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        assert self.static is not None
        for _ in range(max(1, int(n))):
            if self.k_step >= self.internal_steps:
                break
            for name in ("fc_nca", "unc_nca"):
                st = self.nca_states[name]
                f_n, u_n, c_n = self.runtime.models[name].step(
                    self.static, st["fire"], st["fuel"], st["hidden"]
                )
                st["fire"] = f_n
                st["fuel"] = u_n
                st["hidden"] = c_n
            self.k_step += 1

    @torch.no_grad()
    def rewind(self, to: int) -> None:
        """Restart the rollout from the (possibly painted) initial state and run to sub-step `to`."""
        self._reset_rollouts()
        if int(to) > 0:
            self.step(min(int(to), self.internal_steps))

    @torch.no_grad()
    def paint(self, mode: str, x: int, y: int, radius: int = 2) -> None:
        """Apply counterfactual zero-fuel firebreak or ignition brush on the NDWS chip."""
        assert (
            self.f0_eff is not None
            and self.u0_eff is not None
            and self.firebreak_mask is not None
        )
        H, W = self.f0_eff.shape[-2:]
        yy = torch.arange(H, device=self.device, dtype=torch.float32).view(1, 1, H, 1)
        xx = torch.arange(W, device=self.device, dtype=torch.float32).view(1, 1, 1, W)
        dist2 = (yy - float(y)) ** 2 + (xx - float(x)) ** 2
        r = max(1.0, float(radius))
        brush = dist2 <= (r * r)

        if mode == "firebreak":
            self.firebreak_mask = self.firebreak_mask | brush
            self.u0_eff = torch.where(brush, torch.zeros_like(self.u0_eff), self.u0_eff)
            self.f0_eff = torch.where(brush, torch.zeros_like(self.f0_eff), self.f0_eff)
        elif mode == "ignite":
            self.u0_eff = torch.where(brush, self.u0_eff.clamp_min(0.60), self.u0_eff)
            self.f0_eff = torch.where(brush, torch.ones_like(self.f0_eff), self.f0_eff)
            self.firebreak_mask = self.firebreak_mask & (~brush)

        self.perturbed = True
        target_k = self.k_step
        self._reset_rollouts()
        if target_k > 0:
            self.step(target_k)

    def snapshot(self) -> dict:
        assert (
            self.f0_eff is not None
            and self.u0_eff is not None
            and self.u0_base is not None
            and self.target_fire is not None
            and self.prev_valid is not None
            and self.target_valid is not None
            and self.unet_prob is not None
            and self.static is not None
            and self.firebreak_mask is not None
        )

        vm = self.target_valid
        models: Dict[str, dict] = {
            "gt": {"fire": _b64(self.target_fire[0, 0])},
            "unet": {"fire": _b64(self.unet_prob[0, 0])},
        }
        gt_active = int(((self.target_fire >= 0.5) & vm).sum().item())
        prev_active = int(((self.f0_eff >= 0.5) & self.prev_valid).sum().item())
        cloud_pct = round(float((~vm).float().mean().item() * 100.0), 1)
        prev_cloud_pct = round(
            float((~self.prev_valid).float().mean().item() * 100.0), 1
        )

        metrics: Dict[str, dict] = {
            "prev": {
                "active_cells": prev_active,
                "cloud_pct": prev_cloud_pct,
            },
            "gt": {
                "active_cells": gt_active,
                "cloud_pct": cloud_pct,
            },
        }

        for name in ("fc_nca", "unc_nca"):
            f_cur = self.nca_states[name]["fire"]
            u_cur = self.nca_states[name]["fuel"]
            tau = self.runtime.thresholds[name]
            m = compute_masked_binary_metrics(
                f_cur, self.target_fire, vm, threshold=tau
            )
            neg_cells = int(((u_cur < -self.violation_eps) & vm).sum().item())
            active_cells = int(((f_cur >= tau) & vm).sum().item())
            metrics[name] = {
                "iou": round(m["iou"], 4),
                "f1": round(m["f1"], 4),
                "active_cells": active_cells,
                "neg_fuel_cells": neg_cells,
                "mean_fuel": round(
                    float(u_cur[vm].mean().item()) if vm.any() else 0.0, 4
                ),
                "threshold": round(tau, 2),
            }
            models[name] = {
                "fire": _b64(f_cur[0, 0]),
                "neg": _b64(((u_cur < -self.violation_eps) & vm)[0, 0], 1.0),
            }

        tau_u = self.runtime.thresholds["unet"]
        m_u = compute_masked_binary_metrics(
            self.unet_prob, self.target_fire, vm, threshold=tau_u
        )
        metrics["unet"] = {
            "iou": round(m_u["iou"], 4),
            "f1": round(m_u["f1"], 4),
            "active_cells": int(((self.unet_prob >= tau_u) & vm).sum().item()),
            "neg_fuel_cells": None,
            "mean_fuel": None,
            "threshold": round(tau_u, 2),
        }

        return {
            "mode": "ndws",
            "chip_idx": self.chip_idx,
            "total_chips": len(self.ds),
            "k_step": self.k_step,
            "k_max": self.internal_steps,
            "grid_size": 64,
            "perturbed": self.perturbed,
            "fields": {
                "elev": _b64(_unit(self.static[0, 0])),
                "valid": _b64(vm[0, 0], 1.0),
                "firebreak": _b64(self.firebreak_mask[0, 0], 1.0),
                "ground": _b64(self.u0_eff[0, 0]),
                "prev_fire": _b64(((self.f0_eff >= 0.5) & self.prev_valid)[0, 0], 1.0),
                "models": models,
            },
            "metrics": metrics,
        }


class WSTSRuntime:
    """Lazy holder for WildfireSpreadTS test cache (64 & 128) and seed_42 checkpoints."""

    def __init__(
        self,
        wsts_config_path: Path,
        device: torch.device,
        wsts_zarr_path: Optional[Path] = None,
        wsts_output_dir: Optional[Path] = None,
    ) -> None:
        self.wsts_config_path = wsts_config_path
        self.device = device
        self.wsts_zarr_path = wsts_zarr_path
        self.wsts_output_dir = wsts_output_dir

        self.loaded = False
        self.cfg: Optional[dict] = None
        self.test_ds_by_size: Dict[int, WildfireSpreadTSDataset] = {}
        self.models: Dict[str, torch.nn.Module] = {}
        self.thresholds: Dict[str, float] = {
            "fc_nca": 0.50,
            "unc_nca": 0.50,
            "unet": 0.50,
        }
        self.checkpoints_loaded: Dict[str, bool] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with open(self.wsts_config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.cfg = cfg

        out_root = self.wsts_output_dir or (ROOT_DIR / cfg["output_dir"])
        data_dir = ROOT_DIR / cfg["data_dir"]
        zarr_path = self.wsts_zarr_path or (data_dir / "test.zarr")

        for size in (64, 128):
            self.test_ds_by_size[size] = WildfireSpreadTSDataset(
                split="test",
                data_dir=data_dir,
                zarr_path=zarr_path,
                crop_size=size,
                random_crop=False,
            )

        default_seed = int(cfg.get("seed", 42))
        ckpt_root = out_root / "checkpoints" / f"seed_{default_seed}"
        for name in ("fc_nca", "unc_nca", "unet"):
            model = build_wsts_model(name, cfg).to(self.device)
            ckpt_path = ckpt_root / name / "best.pt"
            if ckpt_path.exists():
                payload = torch.load(
                    ckpt_path, map_location=self.device, weights_only=False
                )
                model.load_state_dict(payload["state_dict"])
                if "val_threshold" in payload:
                    self.thresholds[name] = float(payload["val_threshold"])
                self.checkpoints_loaded[name] = True
            else:
                self.checkpoints_loaded[name] = False
            model.eval()
            self.models[name] = model

        self.loaded = True


class WSTSSession:
    """Interactive WildfireSpreadTS (375 m, T=5 day) session with live 64x64 / 128x128 toggle."""

    def __init__(self, runtime: WSTSRuntime) -> None:
        runtime.ensure_loaded()
        assert runtime.cfg is not None
        self.runtime = runtime
        self.cfg = runtime.cfg
        self.device = runtime.device
        self.horizon = int(self.cfg["wsts"]["horizon"])
        self.steps_per_day = int(self.cfg["wsts"]["internal_steps_per_day"])
        self.violation_eps = float(self.cfg["evaluation"].get("violation_eps", 1.0e-3))

        self.grid_size = 128
        self.window_idx = 0
        self.day_idx = 0
        self.perturbed = False

        self.forcing: Optional[torch.Tensor] = None  # (1, T, 16, H, W)
        self.f0_base: Optional[torch.Tensor] = None  # (1, 1, H, W)
        self.u0_base: Optional[torch.Tensor] = None  # (1, 1, H, W)
        self.f0_eff: Optional[torch.Tensor] = None
        self.u0_eff: Optional[torch.Tensor] = None
        self.target_fire: Optional[torch.Tensor] = None  # (1, T, 1, H, W)
        self.prev_valid: Optional[torch.Tensor] = None  # (1, 1, H, W)
        self.target_valid: Optional[torch.Tensor] = None  # (1, T, 1, H, W)
        self.firebreak_mask: Optional[torch.Tensor] = None

        self.nca_states: Dict[str, Dict[str, torch.Tensor]] = {}
        self.unet_fire: Optional[torch.Tensor] = None

        ds = self.runtime.test_ds_by_size[self.grid_size]
        default_idx = 71 if len(ds) > 71 else 0
        self.load_window(default_idx, grid_size=128, run_to_day=1)

    @property
    def ds(self) -> WildfireSpreadTSDataset:
        return self.runtime.test_ds_by_size[self.grid_size]

    @torch.no_grad()
    def load_window(
        self, window_idx: int, grid_size: Optional[int] = None, run_to_day: int = 0
    ) -> None:
        if grid_size is not None:
            self.grid_size = 128 if int(grid_size) >= 128 else 64
        n = len(self.ds)
        self.window_idx = max(0, min(n - 1, int(window_idx)))
        item = self.ds[self.window_idx]

        self.forcing = item["forcing"].unsqueeze(0).to(self.device)
        self.f0_base = item["f0"].unsqueeze(0).to(self.device)
        self.u0_base = item["u0"].unsqueeze(0).to(self.device)
        self.target_fire = item["target_fire"].unsqueeze(0).to(self.device)
        self.prev_valid = item["prev_valid"].unsqueeze(0).to(self.device)
        self.target_valid = item["target_valid"].unsqueeze(0).to(self.device)

        self.firebreak_mask = torch.zeros_like(self.prev_valid, dtype=torch.bool)
        self.f0_eff = self.f0_base.clone()
        self.u0_eff = self.u0_base.clone()
        self.perturbed = False

        self._reset_rollouts()
        if run_to_day > 0:
            self.step(min(run_to_day, self.horizon))

    @torch.no_grad()
    def _reset_rollouts(self) -> None:
        assert self.f0_eff is not None and self.u0_eff is not None
        self.day_idx = 0
        self.nca_states = {}
        for name in ("fc_nca", "unc_nca"):
            m = self.runtime.models[name]
            self.nca_states[name] = {
                "fire": self.f0_eff.clone(),
                "fuel": self.u0_eff.clone(),
                "hidden": m.init_hidden(self.f0_eff),
            }
        self.unet_fire = self.f0_eff.clone()

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        assert (
            self.forcing is not None
            and self.u0_eff is not None
            and self.unet_fire is not None
        )
        for _ in range(max(1, int(n))):
            if self.day_idx >= self.horizon:
                break
            st_d = self.forcing[:, self.day_idx]
            for name in ("fc_nca", "unc_nca"):
                st = self.nca_states[name]
                model = self.runtime.models[name]
                f_cur, u_cur, c_cur = st["fire"], st["fuel"], st["hidden"]
                for _ in range(self.steps_per_day):
                    f_cur, u_cur, c_cur = model.step(st_d, f_cur, u_cur, c_cur)
                st["fire"] = f_cur
                st["fuel"] = u_cur
                st["hidden"] = c_cur
            self.unet_fire = self.runtime.models["unet"].predict_fire_prob(
                st_d, self.unet_fire, self.u0_eff
            )
            self.day_idx += 1

    @torch.no_grad()
    def rewind(self, to: int) -> None:
        """Restart the rollout from the (possibly painted) day-0 state and run to day `to`."""
        self._reset_rollouts()
        if int(to) > 0:
            self.step(min(int(to), self.horizon))

    @torch.no_grad()
    def paint(self, mode: str, x: int, y: int, radius: int = 2) -> None:
        """Apply counterfactual zero-fuel firebreak or ignition brush on day-0 WSTS state."""
        assert (
            self.f0_eff is not None
            and self.u0_eff is not None
            and self.firebreak_mask is not None
        )
        H, W = self.f0_eff.shape[-2:]
        yy = torch.arange(H, device=self.device, dtype=torch.float32).view(1, 1, H, 1)
        xx = torch.arange(W, device=self.device, dtype=torch.float32).view(1, 1, 1, W)
        dist2 = (yy - float(y)) ** 2 + (xx - float(x)) ** 2
        r = max(1.0, float(radius))
        brush = dist2 <= (r * r)

        if mode == "firebreak":
            self.firebreak_mask = self.firebreak_mask | brush
            self.u0_eff = torch.where(brush, torch.zeros_like(self.u0_eff), self.u0_eff)
            self.f0_eff = torch.where(brush, torch.zeros_like(self.f0_eff), self.f0_eff)
        elif mode == "ignite":
            self.u0_eff = torch.where(brush, self.u0_eff.clamp_min(0.60), self.u0_eff)
            self.f0_eff = torch.where(brush, torch.ones_like(self.f0_eff), self.f0_eff)
            self.firebreak_mask = self.firebreak_mask & (~brush)

        self.perturbed = True
        target_day = self.day_idx
        self._reset_rollouts()
        if target_day > 0:
            self.step(target_day)

    def snapshot(self) -> dict:
        assert (
            self.f0_base is not None
            and self.u0_base is not None
            and self.u0_eff is not None
            and self.target_fire is not None
            and self.prev_valid is not None
            and self.target_valid is not None
            and self.unet_fire is not None
            and self.forcing is not None
            and self.firebreak_mask is not None
        )

        if self.day_idx == 0:
            gt_fire = self.f0_base
            vm = self.prev_valid
        else:
            gt_fire = self.target_fire[:, self.day_idx - 1]
            vm = self.target_valid[:, self.day_idx - 1]

        models: Dict[str, dict] = {
            "gt": {"fire": _b64(gt_fire[0, 0])},
            "unet": {"fire": _b64(self.unet_fire[0, 0])},
        }
        gt_active = int(((gt_fire >= 0.5) & vm).sum().item())
        missing_pct = round(float((~vm).float().mean().item() * 100.0), 1)

        metrics: Dict[str, dict] = {
            "gt": {
                "active_cells": gt_active,
                "missing_pct": missing_pct,
            }
        }

        for name in ("fc_nca", "unc_nca"):
            f_cur = self.nca_states[name]["fire"]
            u_cur = self.nca_states[name]["fuel"]
            tau = 0.5 if self.day_idx == 0 else self.runtime.thresholds[name]
            m = compute_masked_binary_metrics(f_cur, gt_fire, vm, threshold=tau)
            neg_cells = int(((u_cur < -self.violation_eps) & vm).sum().item())
            active_cells = int(((f_cur >= tau) & vm).sum().item())
            metrics[name] = {
                "iou": round(m["iou"], 4),
                "f1": round(m["f1"], 4),
                "active_cells": active_cells,
                "neg_fuel_cells": neg_cells,
                "mean_fuel": round(
                    float(u_cur[vm].mean().item()) if vm.any() else 0.0, 4
                ),
                "threshold": round(tau, 2),
            }
            models[name] = {
                "fire": _b64(f_cur[0, 0]),
                "neg": _b64(((u_cur < -self.violation_eps) & vm)[0, 0], 1.0),
            }

        tau_u = 0.5 if self.day_idx == 0 else self.runtime.thresholds["unet"]
        m_u = compute_masked_binary_metrics(
            self.unet_fire, gt_fire, vm, threshold=tau_u
        )
        metrics["unet"] = {
            "iou": round(m_u["iou"], 4),
            "f1": round(m_u["f1"], 4),
            "active_cells": int(((self.unet_fire >= tau_u) & vm).sum().item()),
            "neg_fuel_cells": None,
            "mean_fuel": None,
            "threshold": round(tau_u, 2),
        }

        return {
            "mode": "wsts",
            "window_idx": self.window_idx,
            "total_windows": len(self.ds),
            "day": self.day_idx,
            "horizon": self.horizon,
            "steps_per_day": self.steps_per_day,
            "grid_size": self.grid_size,
            "perturbed": self.perturbed,
            "fields": {
                # Topography leads the 16 forcing channels; channel 0 is elevation.
                "elev": _b64(_unit(self.forcing[0, 0, 0])),
                "valid": _b64(vm[0, 0], 1.0),
                "firebreak": _b64(self.firebreak_mask[0, 0], 1.0),
                "ground": _b64(self.u0_eff[0, 0]),
                "models": models,
            },
            "metrics": metrics,
        }


def create_app(
    config_path: Path = ROOT_DIR / "configs" / "default.yaml",
    output_dir: Optional[Path] = None,
    ndws_config_path: Path = ROOT_DIR / "configs" / "ndws.yaml",
    ndws_zarr_path: Optional[Path] = None,
    ndws_output_dir: Optional[Path] = None,
    wsts_config_path: Path = ROOT_DIR / "configs" / "wsts.yaml",
    wsts_zarr_path: Optional[Path] = None,
    wsts_output_dir: Optional[Path] = None,
) -> FastAPI:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_root = output_dir or (ROOT_DIR / cfg["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_all_models(cfg, out_root / "checkpoints", device)

    extra_loaded: Dict[str, bool] = {}
    if output_dir is None:
        ckpt_8f = (
            ROOT_DIR
            / "outputs"
            / "fc_nca_v2"
            / "checkpoints"
            / "syn_v1_8fire"
            / "seed_42"
            / "best.pt"
        )
        if ckpt_8f.exists():
            m_8f = FuelConservingNCA8Fire(4, 6, (128, 64), fire_eps=1.0e-2).to(device)
            pl = torch.load(ckpt_8f, map_location=device, weights_only=False)
            m_8f.load_state_dict(pl.get("state_dict", pl))
            m_8f.eval()
            models["fc_nca_8fire"] = m_8f
            extra_loaded["fc_nca_8fire"] = True

        ckpt_tt = (
            ROOT_DIR
            / "outputs"
            / "rebuttal_v4"
            / "checkpoints"
            / "unet_nonorm_tt_syn"
            / "seed_42"
            / "best.pt"
        )
        if ckpt_tt.exists():
            m_tt = TrainTimeReachabilityWrapper(
                WildfireUNet(
                    in_channels=6,
                    base_channels=24,
                    num_groups=8,
                    out_channels=2,
                    norm_type="none",
                ),
                tau=1.0e-2,
                monotonic_fuel=True,
            ).to(device)
            pl = torch.load(ckpt_tt, map_location=device, weights_only=False)
            m_tt.load_state_dict(pl.get("state_dict", pl))
            m_tt.eval()
            models["unet_tt"] = m_tt
            extra_loaded["unet_tt"] = True

    # NDWS and WSTS runtimes stay completely lazy until their tabs are requested.
    ndws_runtime = NDWSRuntime(
        ndws_config_path=ndws_config_path,
        device=device,
        ndws_zarr_path=ndws_zarr_path,
        ndws_output_dir=ndws_output_dir,
    )
    wsts_runtime = WSTSRuntime(
        wsts_config_path=wsts_config_path,
        device=device,
        wsts_zarr_path=wsts_zarr_path,
        wsts_output_dir=wsts_output_dir,
    )

    app = FastAPI(title="FC-NCA Wildfire Spread Demo")

    @app.get("/api/health")
    def health() -> dict:
        ckpt_root = out_root / "checkpoints"
        default_seed = int(cfg.get("seed", 42))
        loaded = {
            k: (
                (ckpt_root / f"seed_{default_seed}" / k / "best.pt").exists()
                or (ckpt_root / k / "best.pt").exists()
            )
            for k in ("fc_nca", "unc_nca", "unet")
        }
        loaded["rule_ca_calibrated"] = (ckpt_root / "rule_based_ca.json").exists()
        loaded.update(extra_loaded)
        return {
            "status": "ok",
            "device": str(device),
            "default_seed": default_seed,
            "checkpoints_loaded": loaded,
            "ndws_loaded": ndws_runtime.loaded,
            "wsts_loaded": wsts_runtime.loaded,
            "params": {
                k: models[k].count_parameters()
                for k in ("fc_nca_8fire", "fc_nca", "unc_nca", "unet_tt", "unet")
                if k in models
            },
        }

    @app.get("/api/ndws/info")
    def ndws_info() -> dict:
        ndws_runtime.ensure_loaded()
        assert ndws_runtime.test_ds is not None and ndws_runtime.cfg is not None
        return {
            "status": "ok",
            "total_chips": len(ndws_runtime.test_ds),
            "internal_steps": int(ndws_runtime.cfg["ndws"]["internal_steps"]),
            "presets": NDWS_PRESETS,
            "checkpoints_loaded": ndws_runtime.checkpoints_loaded,
            "params": {
                k: ndws_runtime.models[k].count_parameters()
                for k in ("fc_nca", "unc_nca", "unet")
            },
        }

    @app.get("/api/wsts/info")
    def wsts_info() -> dict:
        wsts_runtime.ensure_loaded()
        assert wsts_runtime.cfg is not None
        return {
            "status": "ok",
            "total_windows": len(wsts_runtime.test_ds_by_size[128]),
            "horizon": int(wsts_runtime.cfg["wsts"]["horizon"]),
            "steps_per_day": int(wsts_runtime.cfg["wsts"]["internal_steps_per_day"]),
            "presets": WSTS_PRESETS,
            "checkpoints_loaded": wsts_runtime.checkpoints_loaded,
            "params": {
                k: wsts_runtime.models[k].count_parameters()
                for k in ("fc_nca", "unc_nca", "unet")
            },
        }

    @app.get("/model")
    def model_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "model.html")

    @app.get("/api/model")
    def model_weights() -> dict:
        """Every trained number of the monotone FC-NCA, for the architecture page."""
        path = ROOT_DIR / "outputs/planning/base/mono/seed_42/best.pt"
        if not path.exists():
            raise HTTPException(
                404, f"No trained monotone model at {path.relative_to(ROOT_DIR)}"
            )
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        return {
            "beta": MonotoneFCNCA.BETA,
            "weights": {k: v.squeeze().tolist() for k, v in state.items()},
        }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = LiveSession(cfg, models, device)
        await ws.send_json(session.snapshot())
        try:
            while True:
                msg = await ws.receive_json()
                cmd = msg.get("type")
                if cmd == "step":
                    session.step(int(msg.get("n", 1)))
                elif cmd == "reset":
                    session.reset(
                        seed=int(msg.get("seed", session.seed)),
                        grid_size=int(msg.get("grid_size", session.grid_size)),
                        wind_angle_deg=msg.get("wind_angle"),
                        wind_speed=msg.get("wind_speed"),
                        spotting=msg.get("spotting"),
                    )
                elif cmd == "paint":
                    session.paint(
                        mode=str(msg.get("mode", "ignite")),
                        x=int(msg.get("x", 0)),
                        y=int(msg.get("y", 0)),
                        radius=int(msg.get("radius", 2)),
                        retain=float(msg.get("retain", 0.20)),
                    )
                elif cmd == "preset_thinning":
                    session.load_thinning_preset(
                        seed=int(msg.get("seed", 30014)),
                        retain=float(msg.get("retain", 0.20)),
                    )
                elif cmd == "wind":
                    session.set_wind(
                        angle_deg=float(msg.get("angle", session.wind_angle_deg)),
                        speed=float(msg.get("speed", session.wind_speed)),
                    )
                elif cmd == "spotting":
                    session.spotting = bool(msg.get("enabled", False))
                elif cmd == "rewind":
                    session.rewind(int(msg.get("to", 0)))
                await ws.send_json(session.snapshot())
        except WebSocketDisconnect:
            return

    @app.websocket("/ws/ndws")
    async def ws_ndws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = NDWSSession(ndws_runtime)
        await ws.send_json(session.snapshot())
        try:
            while True:
                msg = await ws.receive_json()
                cmd = msg.get("type")
                if cmd == "load":
                    session.load_chip(
                        chip_idx=int(msg.get("chip_idx", session.chip_idx)),
                        run_to_k=int(msg.get("run_to_k", session.internal_steps)),
                    )
                elif cmd == "reset":
                    session.load_chip(
                        chip_idx=session.chip_idx,
                        run_to_k=int(msg.get("run_to_k", 0)),
                    )
                elif cmd == "step":
                    session.step(int(msg.get("n", 1)))
                elif cmd == "run_to_k":
                    rem = session.internal_steps - session.k_step
                    if rem > 0:
                        session.step(rem)
                    else:
                        session._reset_rollouts()
                        session.step(session.internal_steps)
                elif cmd == "paint":
                    session.paint(
                        mode=str(msg.get("mode", "firebreak")),
                        x=int(msg.get("x", 0)),
                        y=int(msg.get("y", 0)),
                        radius=int(msg.get("radius", 2)),
                    )
                elif cmd == "rewind":
                    session.rewind(int(msg.get("to", 0)))
                await ws.send_json(session.snapshot())
        except WebSocketDisconnect:
            return

    @app.websocket("/ws/wsts")
    async def ws_wsts_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        session = WSTSSession(wsts_runtime)
        await ws.send_json(session.snapshot())
        try:
            while True:
                msg = await ws.receive_json()
                cmd = msg.get("type")
                if cmd == "load":
                    session.load_window(
                        window_idx=int(msg.get("window_idx", session.window_idx)),
                        grid_size=msg.get("grid_size"),
                        run_to_day=int(msg.get("run_to_day", 0)),
                    )
                elif cmd == "grid_size":
                    session.load_window(
                        window_idx=session.window_idx,
                        grid_size=int(msg.get("grid_size", session.grid_size)),
                        run_to_day=int(msg.get("run_to_day", 0)),
                    )
                elif cmd == "reset":
                    session.load_window(
                        window_idx=session.window_idx,
                        grid_size=session.grid_size,
                        run_to_day=int(msg.get("run_to_day", 0)),
                    )
                elif cmd == "step":
                    session.step(int(msg.get("n", 1)))
                elif cmd == "paint":
                    session.paint(
                        mode=str(msg.get("mode", "firebreak")),
                        x=int(msg.get("x", 0)),
                        y=int(msg.get("y", 0)),
                        radius=int(msg.get("radius", 2)),
                    )
                elif cmd == "rewind":
                    session.rewind(int(msg.get("to", 0)))
                await ws.send_json(session.snapshot())
        except WebSocketDisconnect:
            return

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.demo.server:app", host="127.0.0.1", port=8000, reload=False)
