"""Unit tests for metrics (no pixel accuracy), composite loss, and smoke training/eval."""

import torch
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.metrics import (
    compute_fire_mask_metrics,
    compute_physical_metrics,
    evaluate_rollout_horizons,
)
from src.models import FuelConservingNCA
from src.sim.wildfire import SimulatorConfig
from src.train import WildfireLoss, train_single_model


def test_metrics_no_pixel_accuracy_and_physical_checks():
    B, T, H, W = 2, 5, 16, 16
    f0 = torch.zeros(B, 1, H, W)
    f0[:, :, 7:9, 7:9] = 0.8
    u0 = torch.ones(B, 1, H, W)

    # Ground truth burns center and depletes fuel there
    f_true = torch.zeros(B, T, 1, H, W)
    u_true = torch.ones(B, T, 1, H, W)
    u_true[:, :, :, 7:9, 7:9] = 0.01  # depleted scar
    f_true[:, :, :, 5:7, 7:9] = 0.6  # active front

    # Imperfect prediction: violates negative fuel, increases fuel, and falsely re-burns depleted scar
    f_pred = f_true.clone()
    f_pred[:, 0, :, 7:9, 7:9] = 0.05  # cooled down at t=1
    f_pred[:, 1:, :, 7:9, 7:9] = 0.5  # falsely reignites on depleted fuel at t=2
    u_pred = u_true.clone()
    u_pred[:, 2:, :, 7:9, 7:9] = -0.1  # negative fuel
    u_pred[:, 4, :, 0, 0] = 1.2  # fuel increase

    mask_m = compute_fire_mask_metrics(f_pred, f_true, fire_threshold=0.15)
    assert "accuracy" not in mask_m
    assert 0.0 <= mask_m["iou"] <= 1.0
    assert 0.0 <= mask_m["f1"] <= 1.0
    assert 0.0 <= mask_m["pr_auc"] <= 1.0

    phys_m = compute_physical_metrics(f_pred, u_pred, f_true, u_true, f0, u0)
    assert phys_m["reburn_rate"] > 0.0
    assert phys_m["gt_scar_fp_rate"] > 0.7
    assert phys_m["neg_fuel_rate"] > 0.0
    assert phys_m["neg_fuel_mag_all"] > 0.0
    assert phys_m["neg_fuel_mag_violating"] >= 0.09
    assert phys_m["fuel_increase_rate"] > 0.0
    assert phys_m["fuel_inc_mag_all"] > 0.0
    assert phys_m["fuel_inc_mag_violating"] >= 0.19
    assert phys_m["fuel_conservation_drift"] > 0.0

    # Sub-tolerance jitter (< 1e-3) must NOT be counted as negative or increasing fuel violations.
    u_jitter = u0.unsqueeze(1).expand(B, T, 1, H, W).clone()
    u_jitter[:, :, :, 0, 0] = -4.0e-4  # below 1e-3 negative tolerance
    u_jitter[:, 1:, :, 1, 1] = (
        u_jitter[:, :-1, :, 1, 1] + 5.0e-4
    )  # below 1e-3 increase tolerance
    phys_j = compute_physical_metrics(
        f_true, u_jitter, f_true, u_true, f0, u0, violation_eps=1.0e-3
    )
    assert phys_j["neg_fuel_rate"] == 0.0
    assert phys_j["neg_fuel_mag_violating"] == 0.0
    assert phys_j["fuel_increase_rate"] == 0.0
    assert phys_j["fuel_inc_mag_violating"] == 0.0

    res = evaluate_rollout_horizons(
        f_pred, u_pred, f_true, u_true, f0, u0, horizons=(1, 3, 5)
    )
    assert "t=1" in res["horizons"] and "t=5" in res["horizons"]


def test_fc_nca_has_zero_physical_violations_in_metrics():
    model = FuelConservingNCA(use_physics_constraint=True)
    static = torch.rand(2, 4, 32, 32)
    f0 = torch.zeros(2, 1, 32, 32)
    f0[:, :, 14:18, 14:18] = 0.8
    u0 = torch.full((2, 1, 32, 32), 0.9)
    fp, up = model.rollout(static, f0, u0, steps=8)
    phys = compute_physical_metrics(fp, up, fp, up, f0, u0)
    assert phys["neg_fuel_rate"] == 0.0
    assert phys["fuel_increase_rate"] == 0.0
    assert phys["spontaneous_ignition_rate"] == 0.0


def test_wildfire_loss_minimum_at_exact_target():
    criterion = WildfireLoss()
    f_true = torch.rand(2, 4, 1, 16, 16) * 0.8
    u_true = torch.rand(2, 4, 1, 16, 16)
    loss_exact, _ = criterion(f_true, u_true, f_true, u_true)
    loss_perturbed, _ = criterion(
        (f_true + 0.15).clamp(0.0, 1.0), u_true - 0.1, f_true, u_true
    )
    assert loss_exact.item() < loss_perturbed.item()


def test_smoke_train_step(tmp_path):
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sim_cfg = SimulatorConfig.from_dict(cfg["simulator"])
    train_ds = SyntheticWildfireDataset(
        num_episodes=4,
        grid_size=32,
        episode_steps=8,
        seed_offset=1,
        sim_config=sim_cfg,
        precompute=True,
    )
    val_ds = SyntheticWildfireDataset(
        num_episodes=2,
        grid_size=32,
        episode_steps=8,
        seed_offset=50,
        sim_config=sim_cfg,
        precompute=True,
    )
    cfg["simulator"]["episode_steps"] = 8
    cfg["training"]["batch_size"] = 2
    cfg["training"]["rollout_schedule"] = [[0, 4]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = train_single_model(
        "fc_nca", cfg, train_ds, val_ds, tmp_path, device, seed=42, epochs_override=2
    )
    assert (tmp_path / "checkpoints" / "seed_42" / "fc_nca" / "best.pt").exists()
    assert summary["param_count"] == 15048
