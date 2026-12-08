"""FastAPI + WebSocket backend stepping Ground Truth, FC-NCA, Unconstrained NCA, and 2D U-Net live."""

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

from src.eval import load_all_models
from src.metrics import compute_fire_mask_metrics
from src.sim.wildfire import SimulatorConfig, WildfireSimulator, WildfireState

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"


class LiveSession:
    """Synchronized four-way simulation session (GT, FC-NCA, Unconstrained NCA, U-Net)."""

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
                self.states[k]["fuel"] = torch.where(brush, torch.zeros_like(self.states[k]["fuel"]), self.states[k]["fuel"])
                self.states[k]["fire"] = torch.where(brush, torch.zeros_like(self.states[k]["fire"]), self.states[k]["fire"])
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
            # Ground truth step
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

            # Neural models step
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
        """Encode (fire, fuel, neg_fuel_flag) into compact RGB uint8 base64 for Canvas rendering."""
        assert self.static is not None and self.firebreak_mask is not None
        f = self.states[key]["fire"][0, 0].detach().float().cpu().numpy()
        u = self.states[key]["fuel"][0, 0].detach().float().cpu().numpy()
        z = self.static[0, 0].detach().float().cpu().numpy()
        fb = self.firebreak_mask[0, 0].detach().cpu().numpy()

        H, W = f.shape
        rgba = np.empty((H, W, 4), dtype=np.uint8)
        u_c = np.clip(u, 0.0, 1.0)
        # Terrain elevation tint + green vegetation fuel
        r = 0.11 + 0.14 * u_c + 0.08 * z
        g = 0.12 + 0.43 * u_c + 0.05 * z
        b = 0.10 + 0.07 * u_c + 0.06 * z

        # Firebreak strip in light slate gray
        r[fb] = 0.72
        g[fb] = 0.74
        b[fb] = 0.78

        # Negative fuel violation highlighted in cyan (synced with metrics.py violation_eps)
        neg = u < -self.violation_eps
        r[neg] = 0.0
        g[neg] = 0.86
        b[neg] = 1.0

        # Active fire overlay (orange -> yellow-white)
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


def create_app(
    config_path: Path = ROOT_DIR / "configs" / "default.yaml",
    output_dir: Optional[Path] = None,
) -> FastAPI:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_root = output_dir or (ROOT_DIR / cfg["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_all_models(cfg, out_root / "checkpoints", device)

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
            "params": {
                k: models[k].count_parameters() for k in ("fc_nca", "unc_nca", "unet")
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

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.demo.server:app", host="127.0.0.1", port=8000, reload=False)
