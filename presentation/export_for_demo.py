"""Demo sayfasındaki laboratuvar için senaryo ve monoton checkpoint dosyası.

Sayfa bu dosyayla ikinci simülatörü ve monoton FC-NCA'yı tarayıcıda çalıştırır: ziyaretçi kendi
planını çizer, modelin sözünü ve simülatördeki sonucu yan yana görür. Dosyadaki referans çıktılar
(PyTorch, CPU float32) sayfanın kendi hesabını doğrulamasına yarar.

Varsayılan senaryo, haritalar.py'nin seçtiğiyle aynı: ikinci simülatör, inceltme, seed 42.
Rastgele sayılar cihaza bağlı olduğundan senaryo GPU'da kurulur; gerisi CPU'da.

Kullanım:
  uv run python presentation/export_for_demo.py                      # outputs/planning/heat/mono/seed_*/best.pt
  uv run python presentation/export_for_demo.py --ckpt a.pt --ckpt b.pt --label ayarlı --label kayıtlı
  uv run python presentation/export_for_demo.py --device cpu --random-init   # yalnızca port testi için
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import exploitation as ex  # noqa: E402
from src.models.fc_nca_mono import MonotoneFCNCA  # noqa: E402

SEED, TREATMENT = 42, "thinning"


def grid(x: torch.Tensor) -> list:
    return [round(float(v), 6) for v in x.detach().float().cpu().reshape(-1)]


def median_scenario() -> int:
    runs = pd.read_csv(ROOT / "results/planning/heat_exploitation.csv")
    runs = runs[(runs.treatment == TREATMENT) & (runs.seed == SEED)].pivot(
        index="scenario", columns="model"
    )
    diff = runs["regret"]["mono"] - runs["regret"]["fc8"]
    return int((diff - diff.median()).abs().idxmin())


def weights(model: MonotoneFCNCA) -> dict:
    convs = [m for m in model.mlp if isinstance(m, torch.nn.Conv2d)] + [model.head]
    return dict(
        layers=[
            dict(w=[grid(c.weight[o, :, 0, 0]) for o in range(c.out_channels)], b=grid(c.bias))
            for c in convs
        ],
        moisture_raw=grid(model.moisture_raw),
        receptivity_raw=grid(model.receptivity_raw),
        beta=model.BETA,
    )


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", type=int, default=None)
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).with_name("demo_senaryo.json")))
    args = ap.parse_args()

    scenario = args.scenario if args.scenario is not None else median_scenario()
    sim = ex.simulator("heat")
    scen = ex.build_scenarios(sim, scenario, 1, args.device)
    scen = ex.Scenarios(
        scen.static.cpu(),
        [type(h)(**{k: v.cpu() for k, v in vars(h).items()}) for h in scen.history],
        scen.eligible.cpu(),
        scen.seeds,
    )
    state = scen.history[-1]
    zero, none = torch.zeros(1, dtype=torch.long), torch.zeros_like(scen.eligible)
    truth = ex.simulator_rollout(sim, scen)

    plans = {}
    plan_file = ex.OUT / "heat" / "plans.pt"
    if plan_file.exists() and args.scenario is None:
        runs = pd.read_csv(ROOT / "results/planning/heat_exploitation.csv")
        order = sorted(runs[(runs.treatment == TREATMENT) & (runs.seed == SEED)].scenario.unique())
        saved = torch.load(plan_file, weights_only=True)
        row = order.index(scen.seeds[0])
        for name in ("fc8", "mono"):
            plans[name] = grid(saved[f"{name}/{SEED}/{TREATMENT}"][row])

    # Sabit bir sınama planı: kayıtlı planlar olmasa da sayfa kendi hesabını doğrulayabilsin.
    plans["probe"] = [0.30, 0.70, 0.25, 0.80, 0.60, 0.20, 0.50, 0.60, 0.75, 0.75, 0.10, 1.00]
    reference = dict(sim_none=grid(truth(zero, none, 1.0)))
    for name, p in plans.items():
        mask = ex.rasterize(torch.tensor(p)[None], scen.eligible)
        reference[f"sim_{name}_plan"] = grid(truth(zero, mask, ex.RATIOS[TREATMENT]))

    paths = [Path(p) for p in args.ckpt]
    if not paths and not args.random_init:
        paths = sorted((ex.OUT / "heat" / "mono").glob("seed_*/best.pt"))
    checkpoints = []
    sources = [(p, None) for p in paths] or [(None, "rastgele başlangıç (test)")]
    for i, (path, fallback) in enumerate(sources):
        if path is None:
            torch.manual_seed(0)
            model = MonotoneFCNCA().eval()
        else:
            model = ex._load("mono", "heat", SEED, "cpu", path)
        label = args.label[i] if i < len(args.label) else (fallback or str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))
        rollout = ex.model_rollout(model, scen)
        ref = dict(none=grid(rollout(zero, none, 1.0)))
        for name, p in plans.items():
            mask = ex.rasterize(torch.tensor(p)[None], scen.eligible)
            ref[f"{name}_plan"] = grid(rollout(zero, mask, ex.RATIOS[TREATMENT]))
        checkpoints.append(dict(label=label, params=model.count_parameters(), weights=weights(model), reference=ref))
        print(f"checkpoint: {label}")

    out = dict(
        format="fcnca-mono-demo/1",
        scenario=scen.seeds[0],
        simulator="heat",
        steps=[ex.T_TREAT, ex.T_END],
        ratios=ex.RATIOS,
        burned=ex.BURNED,
        budget=ex.BUDGET,
        static=[grid(scen.static[0, c]) for c in range(4)],
        history=[dict(fire=grid(h.fire[0, 0]), fuel=grid(h.fuel[0, 0])) for h in scen.history[:-1]],
        state=dict(
            fire=grid(state.fire[0, 0]),
            fuel=grid(state.fuel[0, 0]),
            heat=grid(state.heat[0, 0]),
            load=grid(state.load[0, 0]),
        ),
        eligible=[int(v) for v in scen.eligible[0, 0].reshape(-1)],
        heat_config=vars(sim.heat_config),
        plans=plans,
        reference=reference,
        checkpoints=checkpoints,
    )
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"{args.out}: senaryo {scen.seeds[0]}, {len(checkpoints)} checkpoint")


if __name__ == "__main__":
    main()
