"""Parameters, FLOPs and latency of every planning model, measured the same way.

Usage: uv run python -m src.experiments.planning_compute   (needs an otherwise idle GPU for latency)
       uv run python -m src.experiments.planning_compute --flops-only   (CPU, prints only)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from src.experiments.rebuttal_round5 import _measure_flops_and_latency
from src.experiments.train_planning_models import MODELS

STEPS, GRID = 32, 64
# Daily weather in the WSTS layout. U-Nets predict one day per pass there, NCAs take six steps per day.
DAYS, STEPS_PER_DAY, DAILY_GRID = 5, 6, 128
# PyTorch's FLOP counter sees only convolutions and matrix products. One operation per output element here.
POINTWISE = {
    "add",
    "add_",
    "sub",
    "rsub",
    "mul",
    "mul_",
    "div",
    "neg",
    "pow",
    "exp",
    "expm1",
    "sigmoid",
    "tanh",
    "silu",
    "silu_",
    "relu",
    "relu_",
    "softplus",
    "clamp",
    "clamp_min",
    "clamp_max",
    "minimum",
    "maximum",
}


class ElementwiseCounter(TorchDispatchMode):
    total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[1]
        first = out[0] if isinstance(out, tuple) else out
        if name in POINTWISE:
            self.total += first.numel()
        elif name in ("sum", "mean"):
            self.total += args[0].numel()
        elif "pool2d" in name:
            self.total += first.numel() * math.prod(args[1])
        return out


@torch.no_grad()
def measure(
    name: str, device: torch.device, latency: bool, daily: bool = False
) -> dict:
    model = MODELS[name]().to(device).eval()

    def call(batch: int):
        grid = DAILY_GRID if daily else GRID
        shape = (batch, DAYS, 4, grid, grid) if daily else (batch, 4, grid, grid)
        static = torch.rand(shape, device=device)
        fuel = torch.full((batch, 1, grid, grid), 0.7, device=device)
        steps = dict(steps=STEPS)
        if daily:
            steps = dict(steps=DAYS)
            if hasattr(model, "init_hidden"):
                steps = dict(
                    steps=DAYS * STEPS_PER_DAY, steps_per_forcing=STEPS_PER_DAY
                )
        fire = torch.zeros_like(fuel)
        fire[..., 30:34, 30:34] = 1.0

        def run():
            with torch.autocast(device.type, torch.bfloat16):
                return model.rollout(static, fire, fuel, **steps)

        return run

    repeats = (8, 30) if latency else (0, 1)
    gflops, ms1, sd1 = _measure_flops_and_latency(call(1), device, *repeats)
    with ElementwiseCounter() as counter:
        call(1)()
    row = {
        "weather": "daily" if daily else "constant",
        "model": name,
        "params": sum(p.numel() for p in model.parameters()),
        "gflops_conv": gflops,
        "gflops_elementwise": counter.total / 1e9,
        "gflops_total": gflops + counter.total / 1e9,
    }
    if latency:
        _, ms16, sd16 = _measure_flops_and_latency(call(16), device, *repeats)
        row |= {
            "ms_b1": ms1,
            "ms_b1_sd": sd1,
            "ms_b16_per_run": ms16 / 16,
            "ms_b16_per_run_sd": sd16 / 16,
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flops-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu" if args.flops_only else "cuda")
    rows = [measure(name, device, not args.flops_only) for name in MODELS]
    # The masked U-Net is left out: its daily WSTS mask has its own rollout.
    rows += [
        measure(name, device, not args.flops_only, daily=True)
        for name in MODELS
        if name != "unet_tt"
    ]
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    if not args.flops_only:
        table.to_csv(Path("results/planning/compute.csv"), index=False)


if __name__ == "__main__":
    main()
