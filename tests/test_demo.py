"""Smoke and invariant tests for Synthetic and NDWS Satellite demo endpoints."""

import base64

import numpy as np
import torch
import yaml
import zarr
from fastapi.testclient import TestClient

from src.demo.server import LiveSession, create_app
from src.eval import load_all_models


def _u8(b64: str, size: int) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(size, size)


def _create_mock_ndws_zarr(zarr_dir, n: int = 4):
    rng = np.random.default_rng(7)
    root = zarr.open_group(store=str(zarr_dir), mode="w")
    for k, lo, hi in [
        ("elevation", 0.0, 2000.0),
        ("vs", 0.0, 8.0),
        ("th", 0.0, 360.0),
        ("sph", 0.0, 0.015),
        ("erc", 0.0, 90.0),
        ("pdsi", -4.0, 4.0),
        ("tmmn", 270.0, 290.0),
        ("tmmx", 285.0, 310.0),
        ("pr", 0.0, 10.0),
        ("population", 0.0, 100.0),
        ("NDVI", 2000.0, 7500.0),
    ]:
        root.create_array(
            k, data=rng.uniform(lo, hi, size=(n, 64, 64)).astype(np.float32)
        )

    pfm = np.zeros((n, 64, 64), dtype=np.float32)
    fm = np.zeros((n, 64, 64), dtype=np.float32)
    pfm[:, 30:34, 30:34] = 1.0
    fm[:, 29:35, 29:35] = 1.0
    # Inject -1 cloud masks in known corners
    pfm[:, 0:4, 0:4] = -1.0
    fm[:, 60:64, 60:64] = -1.0
    root.create_array("PrevFireMask", data=pfm)
    root.create_array("FireMask", data=fm)


def test_demo_health_and_websocket_flow(tmp_path):
    app = create_app(output_dir=tmp_path)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["params"]["fc_nca"] == 15048
    # NDWS and WSTS must stay lazily unloaded at startup
    assert body["ndws_loaded"] is False
    assert body["wsts_loaded"] is False

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Fire spread workbench" in r_index.text
    assert "Fuel below zero" in r_index.text
    assert "No satellite data" in r_index.text
    assert "fonts.googleapis.com/css2?family=Overpass" in r_index.text
    for preset_id in ("915", "346", "1387", "1434"):
        assert f'data-chip="{preset_id}"' in r_index.text
    for wsts_id in ("71", "85", "19"):
        assert f'data-window="{wsts_id}"' in r_index.text

    with client.websocket_connect("/ws") as ws:
        init_frame = ws.receive_json()
        assert init_frame["step"] == 0
        fields = init_frame["fields"]
        assert set(fields["models"].keys()) == {"gt", "fc_nca", "unc_nca", "unet"}
        for key in ("elev", "valid", "firebreak", "ground"):
            assert _u8(fields[key], 64).shape == (64, 64)
        assert _u8(fields["models"]["fc_nca"]["fire"], 64).max() > 0
        assert init_frame["metrics"]["fc_nca"]["threshold"] > 0

        ws.send_json(
            {"type": "paint", "mode": "firebreak", "x": 32, "y": 32, "radius": 2}
        )
        fb_frame = ws.receive_json()
        assert fb_frame["step"] == 0
        assert _u8(fb_frame["fields"]["firebreak"], 64)[32, 32] == 1

        ws.send_json({"type": "wind", "angle": 45.0, "speed": 0.8})
        w_frame = ws.receive_json()
        assert abs(w_frame["wind_angle"] - 45.0) < 0.5

        ws.send_json({"type": "step", "n": 2})
        step_frame = ws.receive_json()
        assert step_frame["step"] == 2
        assert step_frame["metrics"]["fc_nca"]["neg_fuel_cells"] == 0

        ws.send_json({"type": "rewind", "to": 1})
        back = ws.receive_json()
        assert back["step"] == 1


def test_synthetic_rewind_restores_step(tmp_path):
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cpu")
    session = LiveSession(
        cfg, load_all_models(cfg, tmp_path / "checkpoints", device), device
    )
    session.step(1)
    at_one = session.snapshot()
    session.step(3)
    session.rewind(1)
    again = session.snapshot()
    assert again["step"] == 1
    assert again["fields"] == at_one["fields"]
    # Stepping after a rewind recomputes the future instead of reusing it.
    session.step(1)
    assert session.snapshot()["step"] == 2


def test_synthetic_rewind_past_history_cap_clamps_to_oldest(tmp_path):
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cpu")
    session = LiveSession(
        cfg, load_all_models(cfg, tmp_path / "checkpoints", device), device
    )
    session.history_cap = 3
    session.step(5)
    session.rewind(0)
    assert session.snapshot()["step"] == 3


def test_demo_negative_fuel_threshold_matches_metrics(tmp_path):
    """Sub-1e-3 negative jitter (-1e-4) must not be counted or highlighted as cyan."""
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cpu")
    models = load_all_models(cfg, tmp_path / "checkpoints", device)
    session = LiveSession(cfg, models, device)

    session.states["unet"]["fire"].zero_()
    session.states["unet"]["fuel"].fill_(0.5)
    session.states["unet"]["fuel"][0, 0, 5, 5] = -1.0e-4
    snap_jitter = session.snapshot()
    assert snap_jitter["metrics"]["unet"]["neg_fuel_cells"] == 0

    assert _u8(snap_jitter["fields"]["models"]["unet"]["neg"], 64)[5, 5] == 0

    session.states["unet"]["fuel"][0, 0, 6, 6] = -2.0e-3
    snap_viol = session.snapshot()
    assert snap_viol["metrics"]["unet"]["neg_fuel_cells"] == 1

    assert _u8(snap_viol["fields"]["models"]["unet"]["neg"], 64)[6, 6] == 1


def test_demo_ndws_lazy_load_and_websocket_flow(tmp_path):
    zdir = tmp_path / "test.zarr"
    _create_mock_ndws_zarr(zdir, n=4)

    app = create_app(
        output_dir=tmp_path / "syn_out",
        ndws_zarr_path=zdir,
        ndws_output_dir=tmp_path / "ndws_out",
    )
    client = TestClient(app)

    # Confirm NDWS is NOT loaded before any NDWS endpoint is called
    assert client.get("/api/health").json()["ndws_loaded"] is False

    r_info = client.get("/api/ndws/info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["total_chips"] == 4
    assert info["internal_steps"] == 8
    assert info["params"]["fc_nca"] == 18632
    assert len(info["presets"]) == 4
    assert client.get("/api/health").json()["ndws_loaded"] is True

    with client.websocket_connect("/ws/ndws") as ws:
        frame = ws.receive_json()
        assert frame["mode"] == "ndws"
        assert frame["k_step"] == 8
        assert frame["perturbed"] is False
        assert set(frame["fields"]["models"].keys()) == {
            "gt",
            "fc_nca",
            "unc_nca",
            "unet",
        }
        assert "neg" not in frame["fields"]["models"]["unet"]
        assert _u8(frame["fields"]["prev_fire"], 64)[31, 31] == 1
        # Single-pass U-Net reports None (displayed as N/A) for internal fuel metrics
        assert frame["metrics"]["unet"]["neg_fuel_cells"] is None
        assert frame["metrics"]["unet"]["mean_fuel"] is None
        assert frame["metrics"]["fc_nca"]["neg_fuel_cells"] == 0

        # Cloud (-1) pixel at (62, 62) in FireMask is marked as not observed
        valid = _u8(frame["fields"]["valid"], 64)
        assert valid[62, 62] == 0 and valid[32, 32] == 1

        # Reset to K=0 and step interactively
        ws.send_json({"type": "reset", "run_to_k": 0})
        f0 = ws.receive_json()
        assert f0["k_step"] == 0
        assert f0["perturbed"] is False

        ws.send_json({"type": "step", "n": 2})
        f2 = ws.receive_json()
        assert f2["k_step"] == 2

        # Paint zero-fuel firebreak -> perturbed flag flips True for unperturbed GT badge
        ws.send_json(
            {"type": "paint", "mode": "firebreak", "x": 35, "y": 32, "radius": 2}
        )
        fp = ws.receive_json()
        assert fp["perturbed"] is True
        assert fp["k_step"] == 2
        assert fp["metrics"]["fc_nca"]["neg_fuel_cells"] == 0

        # Run to K=8 preserves perturbed state; loading another chip resets perturbed=False
        ws.send_json({"type": "run_to_k"})
        fk = ws.receive_json()
        assert fk["k_step"] == 8
        assert fk["perturbed"] is True

        # Rewind keeps the painted firebreak and restarts the rollout
        ws.send_json({"type": "rewind", "to": 0})
        fr = ws.receive_json()
        assert fr["k_step"] == 0
        assert fr["perturbed"] is True
        assert _u8(fr["fields"]["firebreak"], 64)[32, 35] == 1

        ws.send_json({"type": "load", "chip_idx": 1, "run_to_k": 8})
        fl = ws.receive_json()
        assert fl["chip_idx"] == 1
        assert fl["perturbed"] is False


def _create_mock_wsts_zarr(zarr_dir, n: int = 3, horizon: int = 5):
    rng = np.random.default_rng(11)
    grp = zarr.open_group(store=str(zarr_dir), mode="w")
    grp.create_array(
        "static_topo",
        data=rng.uniform(0.0, 1.0, size=(n, 7, 128, 128)).astype(np.float16),
    )
    grp.create_array(
        "daily_forcing",
        data=rng.uniform(0.0, 1.0, size=(n, horizon, 9, 128, 128)).astype(np.float16),
    )
    fire = np.zeros((n, horizon + 1, 1, 128, 128), dtype=np.uint8)
    for d in range(horizon + 1):
        r = 3 + d
        fire[:, d, 0, 64 - r : 64 + r, 64 - r : 64 + r] = 1
    grp.create_array("fire", data=fire)
    grp.create_array(
        "u0", data=rng.uniform(0.2, 0.9, size=(n, 1, 128, 128)).astype(np.float16)
    )
    valid = np.ones((n, horizon + 1, 1, 128, 128), dtype=bool)
    valid[:, :, :, :4, :4] = False
    grp.create_array("valid_mask", data=valid)
    grp.create_array("start_day", data=np.zeros((n,), dtype=np.int32))
    grp.create_array("fire_idx", data=np.arange(n, dtype=np.int32))


def test_demo_wsts_lazy_load_grid_toggle_and_rewind(tmp_path):
    wsts_zarr = tmp_path / "test.zarr"
    _create_mock_wsts_zarr(wsts_zarr, n=3, horizon=5)

    app = create_app(
        output_dir=tmp_path / "syn_out",
        wsts_zarr_path=wsts_zarr,
        wsts_output_dir=tmp_path / "wsts_out",
    )
    client = TestClient(app)

    # WSTS must stay unloaded until requested
    h0 = client.get("/api/health").json()
    assert h0["wsts_loaded"] is False
    assert h0["ndws_loaded"] is False

    r_info = client.get("/api/wsts/info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["total_windows"] == 3
    assert info["horizon"] == 5
    assert info["steps_per_day"] == 6
    assert info["params"]["fc_nca"] == 21192
    assert len(info["presets"]) == 3
    assert client.get("/api/health").json()["wsts_loaded"] is True

    with client.websocket_connect("/ws/wsts") as ws:
        f1 = ws.receive_json()
        assert f1["mode"] == "wsts"
        assert f1["grid_size"] == 128
        assert f1["day"] == 1
        assert f1["horizon"] == 5
        assert f1["perturbed"] is False
        assert set(f1["fields"]["models"].keys()) == {"gt", "fc_nca", "unc_nca", "unet"}
        assert f1["metrics"]["fc_nca"]["neg_fuel_cells"] == 0
        assert f1["metrics"]["unet"]["neg_fuel_cells"] is None
        assert f1["metrics"]["unet"]["mean_fuel"] is None

        assert _u8(f1["fields"]["models"]["gt"]["fire"], 128).shape == (128, 128)
        assert _u8(f1["fields"]["valid"], 128)[0, 0] == 0

        # Step forward to Day 3
        ws.send_json({"type": "step", "n": 2})
        f3 = ws.receive_json()
        assert f3["day"] == 3
        assert f3["metrics"]["fc_nca"]["neg_fuel_cells"] == 0

        # Toggle grid size live to 64x64
        ws.send_json({"type": "grid_size", "grid_size": 64, "run_to_day": 2})
        f64 = ws.receive_json()
        assert f64["grid_size"] == 64
        assert f64["day"] == 2
        assert _u8(f64["fields"]["models"]["gt"]["fire"], 64).shape == (64, 64)

        # Paint counterfactual firebreak -> perturbed=True, day preserved, FC-NCA neg_fuel stays 0
        ws.send_json(
            {"type": "paint", "mode": "firebreak", "x": 32, "y": 32, "radius": 2}
        )
        fp = ws.receive_json()
        assert fp["perturbed"] is True
        assert fp["day"] == 2
        assert fp["metrics"]["fc_nca"]["neg_fuel_cells"] == 0

        ws.send_json({"type": "rewind", "to": 1})
        fr = ws.receive_json()
        assert fr["day"] == 1
        assert fr["perturbed"] is True

        # Load another window resets perturbed=False
        ws.send_json(
            {"type": "load", "window_idx": 1, "grid_size": 128, "run_to_day": 0}
        )
        fl = ws.receive_json()
        assert fl["window_idx"] == 1
        assert fl["grid_size"] == 128
        assert fl["day"] == 0
        assert fl["perturbed"] is False


def test_demo_thinning_brush_and_preset(tmp_path):
    app = create_app(output_dir=tmp_path)
    client = TestClient(app)

    r_index = client.get("/")
    assert "Thin 20%" in r_index.text
    assert "Load thinning test" in r_index.text

    with client.websocket_connect("/ws") as ws:
        init_frame = ws.receive_json()
        u0_val = float(_u8(init_frame["fields"]["ground"], 64)[10, 10]) / 255.0

        # Painting thin twice at the same spot must retain ~20% (not 4%).
        ws.send_json({"type": "paint", "mode": "thin", "x": 10, "y": 10, "radius": 2})
        t1 = ws.receive_json()
        assert _u8(t1["fields"]["thinned"], 64)[10, 10] == 1
        assert _u8(t1["fields"]["firebreak"], 64)[10, 10] == 0
        u1_val = float(_u8(t1["fields"]["ground"], 64)[10, 10]) / 255.0
        assert abs(u1_val - u0_val * 0.20) < 0.02

        ws.send_json({"type": "paint", "mode": "thin", "x": 10, "y": 10, "radius": 2})
        t2 = ws.receive_json()
        u2_val = float(_u8(t2["fields"]["ground"], 64)[10, 10]) / 255.0
        assert abs(u2_val - u1_val) < 0.01

        # Thinning preset jumps cleanly to step 8 with a thinned width-3 strip.
        ws.send_json({"type": "preset_thinning", "seed": 30014, "retain": 0.20})
        pf = ws.receive_json()
        assert pf["step"] == 8
        assert _u8(pf["fields"]["thinned"], 64).sum() > 50
        ws.send_json({"type": "step", "n": 4})
        pf2 = ws.receive_json()
        assert pf2["step"] == 12
        assert pf2["metrics"]["fc_nca"]["neg_fuel_cells"] == 0


def test_model_page_serves_every_weight_or_explains_what_is_missing():
    client = TestClient(create_app())
    assert "Inside the model" in client.get("/model").text
    res = client.get("/api/model")
    if res.status_code == 404:  # checkpoints are not in git
        assert "No trained monotone model" in res.json()["detail"]
        return

    def count(node):
        return sum(map(count, node)) if isinstance(node, list) else 1

    assert sum(count(w) for w in res.json()["weights"].values()) == 5647
