"""Offline unit tests for the NDWS adapter, -1 cloud masking, and K-step FC-NCA invariants."""

import numpy as np
import torch
import zarr

from src.data.dataset import WildfireEpisodeSource
from src.data.ndws import NDWSDataset, preprocess_ndws_arrays
from src.experiments.ndws_benchmark import MaskedNDWSLoss, compute_masked_binary_metrics
from src.models import FuelConservingNCA, WildfireUNet


def _make_mock_ndws_zarr(zarr_dir, n: int = 6, h: int = 64, w: int = 64):
    rng = np.random.default_rng(123)
    root = zarr.open_group(store=str(zarr_dir), mode="w")

    # Include extreme outliers and -1 cloud/nodata masks to test robustness.
    elev = rng.uniform(0.0, 3000.0, size=(n, h, w)).astype(np.float32)
    vs = rng.uniform(0.0, 9.0, size=(n, h, w)).astype(np.float32)
    vs[0, 0, 0] = -50.0  # outlier
    th = rng.uniform(0.0, 360.0, size=(n, h, w)).astype(np.float32)
    th[0, 0, 1] = -99999.0  # outlier
    sph = rng.uniform(0.0, 0.018, size=(n, h, w)).astype(np.float32)
    erc = rng.uniform(0.0, 100.0, size=(n, h, w)).astype(np.float32)
    pdsi = rng.uniform(-5.0, 5.0, size=(n, h, w)).astype(np.float32)
    tmmn = rng.uniform(265.0, 295.0, size=(n, h, w)).astype(np.float32)
    tmmx = rng.uniform(280.0, 312.0, size=(n, h, w)).astype(np.float32)
    pr = rng.uniform(0.0, 15.0, size=(n, h, w)).astype(np.float32)
    pop = rng.uniform(0.0, 500.0, size=(n, h, w)).astype(np.float32)
    ndvi = rng.uniform(1500.0, 8000.0, size=(n, h, w)).astype(np.float32)
    ndvi[:, :4, :4] = -500.0  # water/barren -> 0 fuel

    pfm = np.zeros((n, h, w), dtype=np.float32)
    fm = np.zeros((n, h, w), dtype=np.float32)
    pfm[:, 30:33, 30:33] = 1.0
    fm[:, 29:34, 29:35] = 1.0
    # Inject -1 cloud/nodata masks
    pfm[:, 0:5, 0:5] = -1.0
    fm[:, 55:64, 55:64] = -1.0

    arrays = {
        "elevation": elev,
        "vs": vs,
        "th": th,
        "sph": sph,
        "erc": erc,
        "pdsi": pdsi,
        "tmmn": tmmn,
        "tmmx": tmmx,
        "pr": pr,
        "population": pop,
        "NDVI": ndvi,
        "PrevFireMask": pfm,
        "FireMask": fm,
    }
    for k, arr in arrays.items():
        root.create_array(k, data=arr)


def test_ndws_dataset_contract_and_normalization(tmp_path):
    zdir = tmp_path / "mock.zarr"
    _make_mock_ndws_zarr(zdir, n=4)

    ds = NDWSDataset(split="train", zarr_path=zdir, store_fp16=False)
    assert isinstance(ds, WildfireEpisodeSource)
    assert len(ds) == 4

    item = ds[0]
    assert item["static"].shape == (11, 64, 64)
    assert item["f0"].shape == (1, 64, 64)
    assert item["u0"].shape == (1, 64, 64)
    assert item["target_fire"].shape == (1, 64, 64)
    assert item["prev_valid"].dtype == torch.bool
    assert item["target_valid"].dtype == torch.bool

    # Outlier clipping & bounded normalization
    assert torch.isfinite(item["static"]).all()
    assert (
        item["static"][0].min().item() >= 0.0 and item["static"][0].max().item() <= 1.0
    )
    assert (
        item["static"][1].min().item() >= -1.0 and item["static"][1].max().item() <= 1.0
    )
    assert (
        item["static"][2].min().item() >= -1.0 and item["static"][2].max().item() <= 1.0
    )
    assert item["u0"].min().item() >= 0.0 and item["u0"].max().item() <= 1.0
    # Water/barren NDVI < 0 must map to 0 fuel
    assert item["u0"][0, :4, :4].max().item() == 0.0

    # Cloud-masked (-1) pixels properly flagged and zeroed in fire masks
    assert not item["prev_valid"][0, 0, 0].item()
    assert item["f0"][0, 0, 0].item() == 0.0
    assert not item["target_valid"][0, 60, 60].item()
    assert item["target_fire"][0, 60, 60].item() == 0.0

    # WildfireEpisodeSource contract
    ep = ds.get_episode(0)
    assert ep.static.shape == (11, 64, 64)
    assert ep.fire.shape == (2, 1, 64, 64)
    assert ep.fuel.shape == (2, 1, 64, 64)


def test_wind_convention_direction():
    # th = 0 deg (wind blowing FROM North -> travels South -> wy = +1, wx = 0)
    # th = 90 deg (wind blowing FROM East -> travels West -> wx = -1, wy = 0)
    base = {
        k: np.zeros((2, 4, 4), dtype=np.float32)
        for k in [
            "elevation",
            "vs",
            "th",
            "sph",
            "erc",
            "pdsi",
            "tmmn",
            "tmmx",
            "pr",
            "population",
            "NDVI",
            "PrevFireMask",
            "FireMask",
        ]
    }
    base["vs"][:] = 10.024  # max normalized speed = 1.0
    base["th"][0] = 0.0
    base["th"][1] = 90.0
    proc = preprocess_ndws_arrays(base)
    wx, wy = proc["static"][:, 1], proc["static"][:, 2]
    assert np.allclose(wx[0], 0.0, atol=1e-5)
    assert np.allclose(wy[0], 1.0, atol=1e-5)
    assert np.allclose(wx[1], -1.0, atol=1e-5)
    assert np.allclose(wy[1], 0.0, atol=1e-5)


def test_ndws_11ch_fc_nca_invariants_and_unet_shapes(tmp_path):
    zdir = tmp_path / "mock.zarr"
    _make_mock_ndws_zarr(zdir, n=2)
    ds = NDWSDataset(split="train", zarr_path=zdir, store_fp16=False)

    static = torch.stack([ds[0]["static"], ds[1]["static"]], dim=0)
    f0 = torch.stack([ds[0]["f0"], ds[1]["f0"]], dim=0)
    u0 = torch.stack([ds[0]["u0"], ds[1]["u0"]], dim=0)

    fc = FuelConservingNCA(
        static_channels=11,
        hidden_channels=6,
        hidden_dims=(128, 64),
        use_physics_constraint=True,
    )
    unc = FuelConservingNCA(
        static_channels=11,
        hidden_channels=6,
        hidden_dims=(128, 64),
        use_physics_constraint=False,
    )
    unet = WildfireUNet(in_channels=13, base_channels=24, num_groups=8, out_channels=1)

    assert fc.count_parameters() == unc.count_parameters() == 18632
    assert unet.count_parameters() > 250_000

    # K=8 internal rollout physics invariants for FC-NCA
    f_seq, u_seq = fc.rollout(static, f0, u0, steps=8)
    assert f_seq.shape == (2, 8, 1, 64, 64)
    assert u_seq.min().item() >= 0.0
    u_full = torch.cat([u0.unsqueeze(1), u_seq], dim=1)
    assert (u_full[:, 1:] - u_full[:, :-1]).max().item() <= 1e-7
    # Far corner beyond 8 steps from [30:33, 30:33] must remain strictly 0.0
    assert f_seq[:, -1, 0, :15, :15].max().item() == 0.0

    # U-Net single-step fire probability output in (0, 1)
    p_unet = unet.predict_fire_prob(static, f0, u0)
    assert p_unet.shape == (2, 1, 64, 64)
    assert p_unet.min().item() > 0.0 and p_unet.max().item() < 1.0


def test_ndws_masked_loss_and_metrics_ignore_cloud_pixels():
    criterion = MaskedNDWSLoss()
    probs = torch.full((2, 1, 8, 8), 0.1, requires_grad=True)
    target = torch.zeros((2, 1, 8, 8))
    target[:, :, 2:4, 2:4] = 1.0
    valid = torch.ones((2, 1, 8, 8), dtype=torch.bool)
    # Mark bottom-right quadrant as cloud-masked (-1 in NDWS)
    valid[:, :, 4:, 4:] = False
    target[:, :, 4:, 4:] = 1.0  # arbitrary garbage inside masked region must be ignored

    loss, _ = criterion(probs, target, valid)
    loss.backward()
    assert probs.grad is not None
    # Exact zero gradient on every cloud-masked pixel!
    assert probs.grad[:, :, 4:, 4:].abs().max().item() == 0.0
    assert probs.grad[:, :, :4, :4].abs().max().item() > 0.0

    # Perfect prediction on valid pixels + wrong prediction on cloud pixels -> IoU/F1/PR-AUC == 1.0
    p_perfect = target.clone()
    p_perfect[:, :, 4:, 4:] = 0.0
    m = compute_masked_binary_metrics(p_perfect, target, valid, threshold=0.5)
    assert m["iou"] == 1.0 and m["f1"] == 1.0 and m["pr_auc"] == 1.0
