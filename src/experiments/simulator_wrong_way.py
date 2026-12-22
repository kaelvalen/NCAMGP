"""How often does the simulator itself burn more after a treatment, on the plans of the main run?

Descriptive (amendment 5). Run after exploitation.py.
Usage: uv run python -m src.experiments.simulator_wrong_way --sim heat
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.experiments import exploitation as ex
from src.experiments.leaky_mono import response


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=["base", "heat"], required=True)
    parser.add_argument("--smoke", action="store_true", help="read the pipeline-check plans")
    args = parser.parse_args()
    tag, first, count = ("_smoke", ex.SMOKE_SEED, 1) if args.smoke else ("", ex.TEST_SEED, 32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = ex.simulator(args.sim)
    scen = ex.build_scenarios(sim, first, count, device)
    rollout = ex.simulator_rollout(sim, scen)
    every = torch.arange(len(scen), device=device)
    base = rollout(every, scen.eligible & False, 1.0)

    # Same generator as ex.optimize, so these are the 64 random plans of the main run.
    random = torch.stack([torch.rand(ex.N_RANDOM, 12, generator=torch.Generator().manual_seed(s))[:64]
                          for s in scen.seeds])
    saved = torch.load(ex.OUT / args.sim / f"plans{tag}.pt", weights_only=True)
    rows = []
    for treatment, ratio in ex.RATIOS.items():
        sources: dict[str, list] = {"random": [random]}
        for key, plans in saved.items():  # "oracle/<treatment>" or "<model>/<seed>/<treatment>"
            if key.endswith("/" + treatment):
                sources.setdefault(key.split("/")[0], []).append(plans[:, None])
        for source, parts in sources.items():
            plans = torch.cat(parts, dim=1).to(device)
            idx = every.repeat_interleave(plans.shape[1])
            mask = ex.rasterize(plans.flatten(0, 1), scen.eligible[idx])
            after = torch.cat([rollout(i, m, ratio) for i, m in
                               zip(idx.split(ex.MAX_CELLS), mask.split(ex.MAX_CELLS))])
            rows.append(dict(sim=args.sim, treatment=treatment, source=source)
                        | response(base[idx], after, mask))
            print(rows[-1], flush=True)
    ex._write(Path(f"results/planning/{args.sim}_simulator_wrong_way{tag}.csv"), rows)


if __name__ == "__main__":
    main()
