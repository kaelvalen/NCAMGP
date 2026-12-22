"""Train MonotoneFCNCA on the base simulator with the exact FC-NCA + 8-fire protocol.

Usage: uv run python -m src.experiments.mono_synthetic [--seeds 42 43 44]
Reports validation metrics only; the test split is evaluated separately, once.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.models.fc_nca_mono import MonotoneFCNCA
from src.sim.wildfire import SimulatorConfig

CKPT_DIR = Path("outputs/mono/checkpoints/syn_mono")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    common = dict(
        grid_size=cfg["simulator"]["train_grid_size"],
        episode_steps=cfg["simulator"]["episode_steps"],
        sim_config=SimulatorConfig.from_dict(cfg["simulator"]),
        precompute=True,
        device=device,
    )
    data = cfg["data"]
    train = SyntheticWildfireDataset(
        data["n_train"], seed_offset=data["train_seed_offset"], p_t0=0.25, **common
    )
    val = SyntheticWildfireDataset(
        data["n_val"], seed_offset=data["val_seed_offset"], **common
    )
    for seed in args.seeds:
        start = time.perf_counter()
        best = _train_synthetic_generic(
            MonotoneFCNCA, "mono", cfg, train, val, CKPT_DIR / f"seed_{seed}", device, seed
        )
        ckpt = torch.load(best, map_location="cpu", weights_only=False)
        print(
            f"seed {seed}: {time.perf_counter() - start:.0f}s, "
            f"{ckpt['param_count']} params, best epoch {ckpt['epoch']}, val {ckpt['val_metrics']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
