"""Smoke tests for the FastAPI + WebSocket wildfire demo backend."""

import base64

import numpy as np
import torch
import yaml
from fastapi.testclient import TestClient

from src.demo.server import LiveSession, create_app
from src.eval import load_all_models


def test_demo_health_and_websocket_flow(tmp_path):
    app = create_app(output_dir=tmp_path)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["params"]["fc_nca"] == 15048

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Fuel-Conserving NCA Wildfire Spread" in r_index.text
    assert "u &lt; -1e-3" in r_index.text

    with client.websocket_connect("/ws") as ws:
        init_frame = ws.receive_json()
        assert init_frame["step"] == 0
        assert set(init_frame["panels"].keys()) == {"gt", "fc_nca", "unc_nca", "unet"}

        ws.send_json({"type": "paint", "mode": "firebreak", "x": 32, "y": 32, "radius": 2})
        fb_frame = ws.receive_json()
        assert fb_frame["step"] == 0

        ws.send_json({"type": "wind", "angle": 45.0, "speed": 0.8})
        w_frame = ws.receive_json()
        assert abs(w_frame["wind_angle"] - 45.0) < 0.5

        ws.send_json({"type": "step", "n": 2})
        step_frame = ws.receive_json()
        assert step_frame["step"] == 2
        assert step_frame["metrics"]["fc_nca"]["neg_fuel_cells"] == 0


def test_demo_negative_fuel_threshold_matches_metrics(tmp_path):
    """Sub-1e-3 negative jitter (-1e-4) must not be counted or highlighted as cyan."""
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cpu")
    models = load_all_models(cfg, tmp_path / "checkpoints", device)
    session = LiveSession(cfg, models, device)

    # Clear fire so pixel color reflects fuel only, then inject -1e-4 jitter at (5, 5).
    session.states["unet"]["fire"].zero_()
    session.states["unet"]["fuel"].fill_(0.5)
    session.states["unet"]["fuel"][0, 0, 5, 5] = -1.0e-4
    snap_jitter = session.snapshot()
    assert snap_jitter["metrics"]["unet"]["neg_fuel_cells"] == 0

    rgba_jitter = np.frombuffer(base64.b64decode(snap_jitter["panels"]["unet"]), dtype=np.uint8).reshape(64, 64, 4)
    # Must NOT be highlighted cyan (0, 219, 255).
    assert not (rgba_jitter[5, 5, 0] == 0 and rgba_jitter[5, 5, 2] == 255)

    # Now inject a real violation (-2e-3 < -1e-3) at (6, 6).
    session.states["unet"]["fuel"][0, 0, 6, 6] = -2.0e-3
    snap_viol = session.snapshot()
    assert snap_viol["metrics"]["unet"]["neg_fuel_cells"] == 1

    rgba_viol = np.frombuffer(base64.b64decode(snap_viol["panels"]["unet"]), dtype=np.uint8).reshape(64, 64, 4)
    assert rgba_viol[6, 6, 0] == 0 and rgba_viol[6, 6, 2] == 255
