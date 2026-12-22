"""Offline unit tests for WildfireSpreadTS adapter, 5D forcing, NaN masking, and 64->128 parity."""

import numpy as np
import torch
import zarr

from src.data.dataset import WildfireEpisode, WildfireEpisodeSource
from src.data.wsts import (
    TOTAL_FORCING_CHANNELS,
    WildfireSpreadTSDataset,
    extract_windows_from_event,
    preprocess_wsts_event,
)
from src.experiments.ndws_benchmark import MaskedNDWSLoss
from src.models import FuelConservingNCA, PersistenceBaseline, WildfireUNet


def _make_mock_wsts_event(L: int = 10, H: int = 160, W: int = 160):
    rng = np.random.default_rng(7)
    elev = rng.uniform(200.0, 2800.0, size=(H, W)).astype(np.float32)
    slope = rng.uniform(0.0, 35.0, size=(H, W)).astype(np.float32)
    aspect = rng.uniform(0.0, 360.0, size=(H, W)).astype(np.float32)
    landcover = np.full((L, H, W), 1, dtype=np.uint8)  # evergreen needleleaf forest
    landcover[:, :10, :10] = 17  # water (non-burnable)

    ndvi = rng.uniform(2500.0, 8000.0, size=(L, H, W)).astype(np.float32)
    ndvi[:, 0:4, 0:4] = np.nan

    ws = rng.uniform(1.0, 12.0, size=(L, H, W)).astype(np.float32)
    wd = rng.uniform(0.0, 360.0, size=(L, H, W)).astype(np.float32)
    tmmn = rng.uniform(270.0, 290.0, size=(L, H, W)).astype(np.float32)
    tmmx = rng.uniform(285.0, 312.0, size=(L, H, W)).astype(np.float32)
    sph = rng.uniform(0.002, 0.012, size=(L, H, W)).astype(np.float32)
    pr = rng.uniform(0.0, 5.0, size=(L, H, W)).astype(np.float32)
    erc = rng.uniform(30.0, 95.0, size=(L, H, W)).astype(np.float32)
    pdsi = rng.uniform(-5.0, 2.0, size=(L, H, W)).astype(np.float32)

    # Inject NaNs in meteorology on a corner block to test strict NaN masking.
    ws[:, 140:150, 140:150] = np.nan

    fire = np.zeros((L, H, W), dtype=np.uint16)
    for t in range(L):
        # Expanding active fire ring near the center
        r = 3 + t
        fire[t, 80 - r : 80 + r, 80 - r : 80 + r] = 1345
        if t >= 2:
            fire[t, 80 - (r - 2) : 80 + (r - 2), 80 - (r - 2) : 80 + (r - 2)] = 0

    return {
        "fire": fire,
        "elevation": elev,
        "slope": slope,
        "aspect": aspect,
        "landcover": landcover,
        "ndvi": ndvi,
        "wind_speed": ws,
        "wind_direction": wd,
        "tmmn": tmmn,
        "tmmx": tmmx,
        "sph": sph,
        "pr": pr,
        "erc": erc,
        "pdsi": pdsi,
    }


def _write_mock_wsts_zarr(zarr_dir, horizon: int = 5):
    raw = _make_mock_wsts_event(L=10, H=160, W=160)
    proc = preprocess_wsts_event(raw)
    win = extract_windows_from_event(
        proc, horizon=horizon, chip_size=128, stride=1, max_windows_per_fire=4
    )
    assert win, "Expected valid windows from mock WSTS event"
    grp = zarr.open_group(store=str(zarr_dir), mode="w")
    for k, arr in win.items():
        grp.create_array(k, data=arr)
    grp.create_array("fire_idx", data=np.zeros((win["fire"].shape[0],), dtype=np.int32))


def test_wildfire_episode_backward_compatibility():
    # Legacy 4-argument construction must still work unchanged.
    ep = WildfireEpisode(
        static=torch.zeros(4, 16, 16),
        fire=torch.zeros(6, 1, 16, 16),
        fuel=torch.ones(6, 1, 16, 16),
        seed=0,
    )
    assert ep.dynamic_forcing is None
    assert ep.valid_mask is None


def test_wsts_preprocess_nan_masking_and_nonburn_fuel():
    raw = _make_mock_wsts_event(L=8, H=160, W=160)
    # Also test floating-point fire with NaNs.
    raw["fire"] = raw["fire"].astype(np.float32)
    raw["fire"][2, 75:80, 75:80] = np.nan

    proc = preprocess_wsts_event(raw)
    assert proc["static_topo"].shape == (7, 160, 160)
    assert proc["daily_forcing"].shape == (8, 9, 160, 160)
    assert proc["fire"].shape == (8, 1, 160, 160)
    assert proc["valid_mask"].dtype == bool

    # All normalized arrays must be finite.
    assert np.isfinite(proc["static_topo"]).all()
    assert np.isfinite(proc["daily_forcing"]).all()
    assert np.isfinite(proc["ndvi_fuel"]).all()

    # Non-burnable water corner must have zero initial fuel.
    assert proc["ndvi_fuel"][:, 0, :10, :10].max() == 0.0

    # Meteorology NaN block and fire NaN block must both be flagged invalid & zeroed in fire.
    assert not proc["valid_mask"][:, 0, 145, 145].any()
    assert not proc["valid_mask"][2, 0, 77, 77]
    assert proc["fire"][2, 0, 77, 77] == 0.0


def test_wsts_dataset_contract_and_64_vs_128_crops(tmp_path):
    zdir = tmp_path / "mock_wsts.zarr"
    _write_mock_wsts_zarr(zdir, horizon=5)

    ds64 = WildfireSpreadTSDataset(
        split="test", zarr_path=zdir, crop_size=64, random_crop=False
    )
    ds128 = WildfireSpreadTSDataset(
        split="test", zarr_path=zdir, crop_size=128, random_crop=False
    )

    assert isinstance(ds64, WildfireEpisodeSource)
    assert len(ds64) == len(ds128) >= 2

    item64 = ds64[0]
    item128 = ds128[0]
    assert item64["forcing"].shape == (5, TOTAL_FORCING_CHANNELS, 64, 64)
    assert item64["f0"].shape == (1, 64, 64)
    assert item64["u0"].shape == (1, 64, 64)
    assert item64["target_fire"].shape == (5, 1, 64, 64)
    assert item64["target_valid"].shape == (5, 1, 64, 64)
    assert item64["target_valid"].dtype == torch.bool

    assert item128["forcing"].shape == (5, TOTAL_FORCING_CHANNELS, 128, 128)
    assert item128["target_fire"].shape == (5, 1, 128, 128)

    # Center 64x64 crop of 128x128 must match ds64 exactly.
    assert torch.allclose(item64["f0"], item128["f0"][:, 32:96, 32:96])
    assert torch.allclose(item64["forcing"], item128["forcing"][:, :, 32:96, 32:96])

    # WildfireEpisodeSource contract
    ep = ds128.get_episode(0)
    assert ep.static.shape == (7, 128, 128)
    assert ep.dynamic_forcing is not None and ep.dynamic_forcing.shape == (
        5,
        9,
        128,
        128,
    )
    assert ep.valid_mask is not None and ep.valid_mask.shape == (6, 1, 128, 128)
    assert ep.fire.shape == (6, 1, 128, 128)
    assert ep.fuel.shape == (6, 1, 128, 128)


def test_5d_time_varying_forcing_fc_nca_invariants_and_64_to_128_parity():
    torch.manual_seed(0)
    fc = FuelConservingNCA(
        static_channels=TOTAL_FORCING_CHANNELS,
        hidden_channels=6,
        hidden_dims=(128, 64),
        use_physics_constraint=True,
    )
    unc = FuelConservingNCA(
        static_channels=TOTAL_FORCING_CHANNELS,
        hidden_channels=6,
        hidden_dims=(128, 64),
        use_physics_constraint=False,
    )
    unet = WildfireUNet(
        in_channels=TOTAL_FORCING_CHANNELS + 2,
        base_channels=24,
        num_groups=8,
        out_channels=1,
    )
    pers = PersistenceBaseline()

    assert fc.count_parameters() == unc.count_parameters()

    T, K = 5, 6
    for size in (64, 128):
        forcing = torch.rand(2, T, TOTAL_FORCING_CHANNELS, size, size)
        f0 = torch.zeros(2, 1, size, size)
        c = size // 2
        f0[:, :, c - 2 : c + 2, c - 2 : c + 2] = 1.0
        u0 = torch.rand(2, 1, size, size)

        # 5D forcing with K internal sub-steps per day
        f_seq, u_seq = fc.rollout(forcing, f0, u0, steps=T * K, steps_per_forcing=K)
        assert f_seq.shape == (2, T * K, 1, size, size)
        assert u_seq.shape == (2, T * K, 1, size, size)
        # Daily slice
        f_days = f_seq[:, K - 1 :: K]
        assert f_days.shape == (2, T, 1, size, size)

        # Exact FC-NCA physics invariants across all T*K steps
        assert u_seq.min().item() >= 0.0
        u_full = torch.cat([u0.unsqueeze(1), u_seq], dim=1)
        assert (u_full[:, 1:] - u_full[:, :-1]).max().item() <= 1e-7

        # Autoregressive U-Net multi-day shape & probability bounds
        p_unet = unet.rollout_fire_probs(forcing, f0, u0, steps=T)
        assert p_unet.shape == (2, T, 1, size, size)
        assert p_unet.min().item() > 0.0 and p_unet.max().item() < 1.0

        # Persistence baseline with 5D forcing
        p_pers, _ = pers.rollout(forcing, f0, u0, steps=T)
        assert p_pers.shape == (2, T, 1, size, size)

    # Confirm 5D forcing actually responds to time-varying day inputs (not ignoring t>0).
    forcing_a = torch.zeros(1, 2, TOTAL_FORCING_CHANNELS, 32, 32)
    forcing_b = forcing_a.clone()
    forcing_b[:, 1] = 1.0
    f0_s = torch.zeros(1, 1, 32, 32)
    f0_s[:, :, 14:18, 14:18] = 1.0
    u0_s = torch.ones(1, 1, 32, 32) * 0.8
    fa, _ = fc.rollout(forcing_a, f0_s, u0_s, steps=4, steps_per_forcing=2)
    fb, _ = fc.rollout(forcing_b, f0_s, u0_s, steps=4, steps_per_forcing=2)
    assert torch.allclose(fa[:, :2], fb[:, :2])
    assert not torch.allclose(fa[:, 2:], fb[:, 2:])


def test_multiday_masked_loss_zero_grad_on_invalid_days():
    criterion = MaskedNDWSLoss()
    probs = torch.full((2, 5, 1, 16, 16), 0.2, requires_grad=True)
    targets = torch.zeros((2, 5, 1, 16, 16))
    targets[:, :, :, 6:10, 6:10] = 1.0
    valid = torch.ones((2, 5, 1, 16, 16), dtype=torch.bool)
    valid[:, 2, :, :, :] = False  # entire day 3 invalid
    valid[:, :, :, 12:, 12:] = False  # corner NaN block across all days

    loss, _ = criterion(probs, targets, valid)
    loss.backward()
    assert probs.grad is not None
    assert probs.grad[:, 2].abs().max().item() == 0.0
    assert probs.grad[:, :, :, 12:, 12:].abs().max().item() == 0.0
    assert probs.grad[:, 0, :, :12, :12].abs().max().item() > 0.0
