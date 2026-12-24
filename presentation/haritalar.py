"""Slaytlar ve demo videosu için gerçek bir senaryonun haritaları (CPU, yaklaşık bir dakika).

Senaryo elle seçilmez: ikinci simülatörde, inceltmede, seed 42 ile monoton ve 8-fire arasındaki regret farkı
32 test senaryosunun medyanına en yakın olan alınır. Çalıştırma: uv run python presentation/haritalar.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import exploitation as ex  # noqa: E402

SEED, TREATMENT = 42, "thinning"


@torch.no_grad()
def main() -> None:
    runs = pd.read_csv(ROOT / "results/planning/heat_exploitation.csv")
    runs = runs[(runs.treatment == TREATMENT) & (runs.seed == SEED)].pivot(
        index="scenario", columns="model"
    )
    diff = runs["regret"]["mono"] - runs["regret"]["fc8"]
    scenario = int((diff - diff.median()).abs().idxmin())
    sim = ex.simulator("heat")
    # Rastgele sayılar cihaza bağlı: senaryo koşudaki gibi GPU'da kurulur (birkaç saniye), gerisi CPU'da çalışır.
    scen = ex.build_scenarios(sim, scenario, 1, "cuda")
    scen = ex.Scenarios(
        scen.static.cpu(),
        [type(h)(**{k: v.cpu() for k, v in vars(h).items()}) for h in scen.history],
        scen.eligible.cpu(),
        scen.seeds,
    )
    assert scen.seeds == [scenario]
    row = list(diff.index).index(scenario)
    saved = torch.load(ex.OUT / "heat" / "plans.pt", weights_only=True)
    zero, ratio = torch.zeros(1, dtype=torch.long), ex.RATIOS[TREATMENT]
    truth, none = ex.simulator_rollout(sim, scen), torch.zeros_like(scen.eligible)
    out = dict(
        scenario=scenario,
        elevation=scen.static[0, 0].numpy(),
        fire=scen.history[-1].fire[0, 0].numpy(),
        sim_before=truth(zero, none, 1.0)[0, 0].numpy(),
    )
    for name in ("fc8", "mono"):
        rollout = ex.model_rollout(ex._load(name, "heat", SEED, "cpu"), scen)
        mask = ex.rasterize(
            saved[f"{name}/{SEED}/{TREATMENT}"][row][None], scen.eligible
        )
        out |= {
            f"{name}_mask": mask[0, 0].numpy(),
            f"{name}_before": rollout(zero, none, 1.0)[0, 0].numpy(),
            f"{name}_promised": rollout(zero, mask, ratio)[0, 0].numpy(),
            f"{name}_real": truth(zero, mask, ratio)[0, 0].numpy(),
        }
        for key, before, after in (
            ("promised", out[f"{name}_before"], out[f"{name}_promised"]),
            ("realized", out["sim_before"], out[f"{name}_real"]),
        ):
            b, a, m = before >= ex.BURNED, after >= ex.BURNED, out[f"{name}_mask"]
            value = ((b & ~m).sum() - (a & ~m).sum()) / b.sum()
            stored = runs[key][name][scenario]
            print(scenario, name, key, f"here {value:.3f} stored {stored:.3f}")
            assert abs(value - stored) < 0.01  # CPU float32 against bfloat16 on the GPU
            out[f"{name}_{key}_value"] = stored
    np.savez_compressed(Path(__file__).with_name("haritalar.npz"), **out)


if __name__ == "__main__":
    main()
