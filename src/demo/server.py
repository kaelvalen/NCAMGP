"""FastAPI + WebSocket backend stepping Synthetic and NDWS Satellite wildfire models live.

- `/ws`: Synthetic Simulator Mode (Ground Truth, FC-NCA, Unconstrained NCA, 2D U-Net).
- `/ws/ndws`: NDWS Satellite Mode (lazily loads test.zarr.zip and seed_42 NDWS checkpoints
  on first request so server startup stays instant and Synthetic Mode is untouched).
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from src.data.ndws import NDWSDataset
from src.eval import load_all_models
from src.experiments.ndws_benchmark import build_ndws_model, compute_masked_binary_metrics
from src.metrics import compute_fire_mask_metrics
from src.sim.wildfire import SimulatorConfig, WildfireSimulator, WildfireState

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"

NDWS_PRESETS = [
    {"id": "local", "label": "Local Spread (<=8 km)", "chip_idx": 915},
    {"id": "jump", "label": "Non-Local Jump (>8 km)", "chip_idx": 346},
    {"id": "extinction", "label": "Overnight Extinction", "chip_idx": 1387},
    {"id": "cloud", "label": "Heavy Cloud Mask", "chip_idx": 1434},
]


class LiveSession:
    """Synchronized four-way synthetic simulation session (GT, FC-NCA, Unconstrained NCA, U-Net)."""

    MODEL_KEYS = ("gt", "fc_nca", "unc_nca", "unet")

    def __init__(self, cfg: dict, models: Dict[str, torch.nn.Module], device: torch.device) -> None:
        self.cfg = cfg
        self.models = models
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
        self.base_gust_x: Optional[torch.Tensor] = None
        self.base_gust_y: Optional[torch.Tensor] = None
        self.states: Dict[str, Dict[str, Optional[torch.Tensor]]] = {}
        self.firebreak_mask: Optional[torch.Tensor] = None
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

        self.states = {}
        for k in self.MODEL_KEYS:
            c_init = None
            if k in ("fc_nca", "unc_nca"):
                c_init = self.models[k].init_hidden(init.fire)
            self.states[k] = {
                "fire": init.fire.clone(),
                "fuel": init.fuel.clone(),
                "hidden": c_init,
            }

    def set_wind(self, angle_deg: float, speed: float) -> None:
        self.wind_angle_deg = float(angle_deg)
        self.wind_speed = float(max(0.0, min(1.0, speed)))
        if self.static is None or self.base_gust_x is None or self.base_gust_y is None:
            return
        rad = math.radians(self.wind_angle_deg)
        wx = (self.wind_speed * math.cos(rad) + self.base_gust_x).clamp(-1.0, 1.0)
        wy = (self.wind_speed * math.sin(rad) + self.base_gust_y).clamp(-1.0, 1.0)
        self.static = torch.cat([self.static[:, 0:1], wx, wy, self.static[:, 3:4]], dim=1)

    def paint(self, mode: str, x: int, y: int, radius: int = 2) -> None:
        """Apply live ignition or zero-fuel firebreak brush identically to all 4 models."""
        assert self.firebreak_mask is not None
        H = W = self.grid_size
        yy = torch.arange(H, device=self.device, dtype=torch.float32).view(1, 1, H, 1)
        xx = torch.arange(W, device=self.device, dtype=torch.float32).view(1, 1, 1, W)
        dist2 = (yy - float(y)) ** 2 + (xx - float(x)) ** 2
        r = max(1.0, float(radius))
        brush = dist2 <= (r * r)

        if mode == "firebreak":
            self.firebreak_mask = self.firebreak_mask | brush
            for k in self.MODEL_KEYS:
                self.states[k]["fuel"] = torch.where(
                    brush, torch.zeros_like(self.states[k]["fuel"]), self.states[k]["fuel"]
                )
                self.states[k]["fire"] = torch.where(
                    brush, torch.zeros_like(self.states[k]["fire"]), self.states[k]["fire"]
                )
        elif mode == "ignite":
            spot = (0.85 * torch.exp(-dist2 / max(1.5, r * r * 0.5))).clamp(0.0, 1.0)
            for k in self.MODEL_KEYS:
                self.states[k]["fuel"] = torch.where(
                    brush, self.states[k]["fuel"].clamp_min(0.75), self.states[k]["fuel"]
                )
                self.states[k]["fire"] = torch.where(
                    brush, torch.maximum(self.states[k]["fire"], spot), self.states[k]["fire"]
                )
            self.firebreak_mask = self.firebreak_mask & (~brush)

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

            for k in ("fc_nca", "unc_nca", "unet"):
                model = self.models[k]
                f_cur = self.states[k]["fire"]
                u_cur = self.states[k]["fuel"]
                if k in ("fc_nca", "unc_nca"):
                    f_n, u_n, c_n = model.step(self.static, f_cur, u_cur, self.states[k]["hidden"])
                    self.states[k]["hidden"] = c_n
                else:
                    f_n, u_n = model.step(self.static, f_cur, u_cur)
                self.states[k]["fire"] = f_n
                self.states[k]["fuel"] = u_n

            self.step_idx += 1

    def _encode_panel(self, key: str) -> str:
        assert self.static is not None and self.firebreak_mask is not None
        f = self.states[key]["fire"][0, 0].detach().float().cpu().numpy()
        u = self.states[key]["fuel"][0, 0].detach().float().cpu().numpy()
        z = self.static[0, 0].detach().float().cpu().numpy()
        fb = self.firebreak_mask[0, 0].detach().cpu().numpy()

        H, W = f.shape
        rgba = np.empty((H, W, 4), dtype=np.uint8)
        u_c = np.clip(u, 0.0, 1.0)
        r = 0.11 + 0.14 * u_c + 0.08 * z
        g = 0.12 + 0.43 * u_c + 0.05 * z
        b = 0.10 + 0.07 * u_c + 0.06 * z

        r[fb] = 0.72
        g[fb] = 0.74
        b[fb] = 0.78

        # Negative fuel violation highlighted in cyan (synced with metrics.py violation_eps)
        neg = u < -self.violation_eps
        r[neg] = 0.0
        g[neg] = 0.86
        b[neg] = 1.0

        fc = np.clip(f, 0.0, 1.0)
        alpha = np.clip(fc * 1.45, 0.0, 1.0)
        fr = np.clip(0.97 + 0.03 * fc, 0.0, 1.0)
        fg = np.clip(0.22 + 0.76 * fc, 0.0, 1.0)
        fb_c = np.clip(0.04 + 0.30 * (fc * fc), 0.0, 1.0)

        r = (1.0 - alpha) * r + alpha * fr
        g = (1.0 - alpha) * g + alpha * fg
        b = (1.0 - alpha) * b + alpha * fb_c

        rgba[..., 0] = np.clip(r * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(g * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(b * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 3] = 255
        return base64.b64encode(rgba.tobytes()).decode("ascii")

    def snapshot(self) -> dict:
        gt_f = self.states["gt"]["fire"]
        panels = {}
        metrics = {}
        for k in self.MODEL_KEYS:
            panels[k] = self._encode_panel(k)
            u_cur = self.states[k]["fuel"]
            f_cur = self.states[k]["fire"]
            neg_cells = int((u_cur < -self.violation_eps).sum().item())
            active_cells = int((f_cur >= self.fire_threshold).sum().item())
            if k == "gt":
                iou = 1.0
            else:
                m = compute_fire_mask_metrics(f_cur, gt_f, fire_threshold=self.fire_threshold)
                iou = round(m["iou"], 4)
            metrics[k] = {
                "iou": iou,
                "active_cells": active_cells,
                "neg_fuel_cells": neg_cells,
                "mean_fuel": round(float(u_cur.mean().item()), 4),
            }

        return {
            "step": self.step_idx,
            "grid_size": self.grid_size,
            "seed": self.seed,
            "wind_angle": round(self.wind_angle_deg, 1),
            "wind_speed": round(self.wind_speed, 2),
            "spotting": self.spotting,
            "panels": panels,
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
        self.thresholds: Dict[str, float] = {"fc_nca": 0.30, "unc_nca": 0.45, "unet": 0.15}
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
                payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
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
        assert self.static is not None and self.f0_eff is not None and self.u0_eff is not None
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
        self.unet_prob = self.runtime.models["unet"].predict_fire_prob(self.static, self.f0_eff, self.u0_eff)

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
    def paint(self, mode: str, x: int, y: int, radius: int = 2) -> None:
        """Apply counterfactual zero-fuel firebreak or ignition brush on the NDWS chip."""
        assert self.f0_eff is not None and self.u0_eff is not None and self.firebreak_mask is not None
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

    def _encode_ndws_panel(
        self,
        fire: torch.Tensor,
        fuel: torch.Tensor,
        valid_mask: torch.Tensor,
        show_neg_fuel: bool,
        show_firebreak: bool,
        is_binary_gt: bool = False,
    ) -> str:
        assert self.firebreak_mask is not None
        f = fire[0, 0].detach().float().cpu().numpy()
        u = fuel[0, 0].detach().float().cpu().numpy()
        vm = valid_mask[0, 0].detach().cpu().numpy().astype(bool)
        fb = self.firebreak_mask[0, 0].detach().cpu().numpy().astype(bool)

        H, W = f.shape
        rgba = np.empty((H, W, 4), dtype=np.uint8)
        u_c = np.clip(u, 0.0, 1.0)
        r = 0.13 + 0.14 * u_c
        g = 0.14 + 0.43 * u_c
        b = 0.12 + 0.08 * u_c

        if show_firebreak:
            r[fb] = 0.78
            g[fb] = 0.80
            b[fb] = 0.84

        # Cloud / nodata (-1) pixels rendered in distinct muted slate gray (not green fuel).
        cloud = ~vm
        r[cloud] = 0.44
        g[cloud] = 0.49
        b[cloud] = 0.57

        # Cyan negative-fuel overlay synced with metrics.py (u < -1e-3) on valid pixels.
        if show_neg_fuel:
            neg = (u < -self.violation_eps) & vm
            r[neg] = 0.0
            g[neg] = 0.86
            b[neg] = 1.0

        fc = np.clip(f, 0.0, 1.0)
        if is_binary_gt:
            alpha = (fc >= 0.5).astype(np.float32) * 0.94 * vm.astype(np.float32)
        else:
            alpha = np.clip(fc * 1.5, 0.0, 1.0) * vm.astype(np.float32)
        fr = np.clip(0.97 + 0.03 * fc, 0.0, 1.0)
        fg = np.clip(0.24 + 0.74 * fc, 0.0, 1.0)
        fb_c = np.clip(0.05 + 0.25 * (fc * fc), 0.0, 1.0)

        r = (1.0 - alpha) * r + alpha * fr
        g = (1.0 - alpha) * g + alpha * fg
        b = (1.0 - alpha) * b + alpha * fb_c

        rgba[..., 0] = np.clip(r * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(g * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(b * 255.0, 0, 255).astype(np.uint8)
        rgba[..., 3] = 255
        return base64.b64encode(rgba.tobytes()).decode("ascii")

    def snapshot(self) -> dict:
        assert (
            self.f0_eff is not None
            and self.u0_eff is not None
            and self.u0_base is not None
            and self.target_fire is not None
            and self.prev_valid is not None
            and self.target_valid is not None
            and self.unet_prob is not None
        )

        panels = {
            "prev": self._encode_ndws_panel(
                self.f0_eff, self.u0_eff, self.prev_valid,
                show_neg_fuel=False, show_firebreak=True, is_binary_gt=True,
            ),
            "gt": self._encode_ndws_panel(
                self.target_fire, self.u0_base, self.target_valid,
                show_neg_fuel=False, show_firebreak=False, is_binary_gt=True,
            ),
            "fc_nca": self._encode_ndws_panel(
                self.nca_states["fc_nca"]["fire"], self.nca_states["fc_nca"]["fuel"], self.target_valid,
                show_neg_fuel=True, show_firebreak=True, is_binary_gt=False,
            ),
            "unc_nca": self._encode_ndws_panel(
                self.nca_states["unc_nca"]["fire"], self.nca_states["unc_nca"]["fuel"], self.target_valid,
                show_neg_fuel=True, show_firebreak=True, is_binary_gt=False,
            ),
            "unet": self._encode_ndws_panel(
                self.unet_prob, self.u0_eff, self.target_valid,
                show_neg_fuel=False, show_firebreak=True, is_binary_gt=False,
            ),
        }

        vm = self.target_valid
        gt_active = int(((self.target_fire >= 0.5) & vm).sum().item())
        prev_active = int(((self.f0_eff >= 0.5) & self.prev_valid).sum().item())
        cloud_pct = round(float((~vm).float().mean().item() * 100.0), 1)
        prev_cloud_pct = round(float((~self.prev_valid).float().mean().item() * 100.0), 1)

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
            m = compute_masked_binary_metrics(f_cur, self.target_fire, vm, threshold=tau)
            neg_cells = int(((u_cur < -self.violation_eps) & vm).sum().item())
            active_cells = int(((f_cur >= tau) & vm).sum().item())
            metrics[name] = {
                "iou": round(m["iou"], 4),
                "f1": round(m["f1"], 4),
                "active_cells": active_cells,
                "neg_fuel_cells": neg_cells,
                "mean_fuel": round(float(u_cur[vm].mean().item()) if vm.any() else 0.0, 4),
                "threshold": round(tau, 2),
            }

        tau_u = self.runtime.thresholds["unet"]
        m_u = compute_masked_binary_metrics(self.unet_prob, self.target_fire, vm, threshold=tau_u)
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
            "panels": panels,
            "metrics": metrics,
        }


def create_app(
    config_path: Path = ROOT_DIR / "configs" / "default.yaml",
    output_dir: Optional[Path] = None,
    ndws_config_path: Path = ROOT_DIR / "configs" / "ndws.yaml",
    ndws_zarr_path: Optional[Path] = None,
    ndws_output_dir: Optional[Path] = None,
) -> FastAPI:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_root = output_dir or (ROOT_DIR / cfg["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_all_models(cfg, out_root / "checkpoints", device)

    # NDWS runtime stays completely lazy until /api/ndws/* or /ws/ndws is requested.
    ndws_runtime = NDWSRuntime(
        ndws_config_path=ndws_config_path,
        device=device,
        ndws_zarr_path=ndws_zarr_path,
        ndws_output_dir=ndws_output_dir,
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
        return {
            "status": "ok",
            "device": str(device),
            "default_seed": default_seed,
            "checkpoints_loaded": loaded,
            "ndws_loaded": ndws_runtime.loaded,
            "params": {
                k: models[k].count_parameters() for k in ("fc_nca", "unc_nca", "unet")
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
                    )
                elif cmd == "wind":
                    session.set_wind(
                        angle_deg=float(msg.get("angle", session.wind_angle_deg)),
                        speed=float(msg.get("speed", session.wind_speed)),
                    )
                elif cmd == "spotting":
                    session.spotting = bool(msg.get("enabled", False))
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
                await ws.send_json(session.snapshot())
        except WebSocketDisconnect:
            return

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.demo.server:app", host="127.0.0.1", port=8000, reload=False)
