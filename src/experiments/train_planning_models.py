"""Train every planning-study model with one protocol (same data, epochs, p_t0 = 0.25).

Usage: uv run python -m src.experiments.train_planning_models --sim base [--models mono fc8 ...]
Writes outputs/planning/<sim>/<model>/seed_<s>/best.pt and results/planning/<sim>_val.csv.
Only validation metrics are reported here.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
import yaml

from src.data.dataset import SyntheticWildfireDataset
from src.experiments.rebuttal_round4 import _train_synthetic_generic
from src.models import FuelConservingNCA, FuelConservingNCA8Fire, WildfireUNet
from src.models.fc_nca_mono import MonotoneFCNCA
from src.models.reachability import TrainTimeReachabilityWrapper
from src.sim.wildfire import SimulatorConfig

OUT = Path("outputs/planning")
SEEDS = (42, 43, 44, 45, 46)

MODELS = {
    "mono": MonotoneFCNCA,
    "fc8": lambda: FuelConservingNCA8Fire(4, 6, (128, 64), fire_eps=1.0e-2),
    "unc": lambda: FuelConservingNCA(4, 6, (128, 64), use_physics_constraint=False),
    "unet": lambda: WildfireUNet(base_channels=24, norm_type="none"),
    "unet_tt": lambda: TrainTimeReachabilityWrapper(
        WildfireUNet(base_channels=24, norm_type="none"),
        tau=1.0e-2,
        monotonic_fuel=True,
    ),
}


def load_config() -> dict:
    return yaml.safe_load(Path("configs/default.yaml").read_text())


def make_split(
    cfg: dict, sim: str, split: str, device: torch.device, p_t0: float = 0.0
):
    kwargs = dict(
        num_episodes=cfg["data"][f"n_{split}"],
        grid_size=cfg["simulator"]["train_grid_size"],
        episode_steps=cfg["simulator"]["episode_steps"],
        seed_offset=cfg["data"][f"{split}_seed_offset"],
        device=device,
        p_t0=p_t0,
    )
    if sim == "base":
        return SyntheticWildfireDataset(
            sim_config=SimulatorConfig.from_dict(cfg["simulator"]),
            precompute=True,
            **kwargs,
        )
    from src.sim.heat import HeatDataset

    return HeatDataset(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = make_split(cfg, args.sim, "train", device, p_t0=0.25)
    val = make_split(cfg, args.sim, "val", device)
    for name in args.models:
        for seed in args.seeds:
            start = time.perf_counter()
            _train_synthetic_generic(
                MODELS[name],
                name,
                cfg,
                train,
                val,
                OUT / args.sim / name / f"seed_{seed}",
                device,
                seed,
            )
            print(
                f"{args.sim} {name} {seed}: {time.perf_counter() - start:.0f}s",
                flush=True,
            )

    rows = []
    for name in MODELS:
        for path in sorted((OUT / args.sim / name).glob("seed_*/best.pt")):
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            rows.append(
                {
                    "model": name,
                    "seed": ckpt["seed"],
                    "params": ckpt["param_count"],
                    "best_epoch": ckpt["epoch"],
                    **ckpt["val_metrics"],
                }
            )
    out = Path(f"results/planning/{args.sim}_val.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
