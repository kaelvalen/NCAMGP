"""Y7 kural çıktıları: evrimleşmiş genom kuralın kararlarını nasıl değiştiriyor?

Durum sabit tutulur, yalnız genom değişir: ortak bahçe koşullarında (128², 6 kurucu, mutasyon ve kesme yok)
bir ata dünyası (g = 0) koşulur; 5k, 10k ve 15k adımdaki durumlarda her canlı hücreye aynı genom verilip kuralın
çıktıları hesaplanır. Genomlar ortak bahçedekilerin aynısı: ata, 8 evrim (life2l s0-3, life2 s0-3) ve
eşleşik normlu rastgele genomlar (garden_genomes, rng 0 ve 1). Ölçüler canlı hücre ortalaması: yerinde kalma
olasılığı (flow[0]), büyüme kapısı γ ve saldırı a.

Kullanım: uv run python experiments/y7_rule_outputs.py
Çıktı: experiments/results/y7_rule_outputs.csv (satır = genom)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nca.life import M_CH, foreign_mass  # noqa: E402
from nca.life_world import LifeParams, LifeWorld  # noqa: E402
from nca.model import ALIVE_THRESHOLD  # noqa: E402
from nca.train_life import load_life  # noqa: E402
from nca.utils import ROOT, load_config  # noqa: E402
from y5_garden import garden_genomes  # noqa: E402


@torch.no_grad()
def main():
    cfg = load_config(ROOT / "configs/life_world.yaml", [])
    model, phys = load_life(ROOT / "runs" / cfg["run"])
    model.film_scale = cfg["film_scale"]
    p = LifeParams(**{**cfg["world"], "mu": 0.0, "mu_base": 0.0, "cut_rate": 0.0})
    w = LifeWorld(model, phys, size=128, n_seeds=6, params=p, seed=0)
    torch.manual_seed(0)
    states = []
    while w.t < 15000:
        w.step()
        if w.t % 5000 == 0:
            alive = w.x[:, M_CH : M_CH + 1] > ALIVE_THRESHOLD
            states.append((w.x.clone(), w.R.clone(), foreign_mass(w.x, w.tag, phys.torus), alive))
    gcols = [f"g{i}" for i in range(32)]
    genomes = []
    for ref, rs in (("life2l", 0), ("life2", 1)):
        ev = np.array([pd.read_csv(ROOT / f"runs/{ref}_mu1_s{s}/history.csv")[gcols].values[-1] for s in range(4)])
        gg = garden_genomes(ev, 2, np.random.default_rng(rs))
        genomes += [(grp, f"{ref}:{src}" if src >= 0 else "-", g) for grp, src, g in gg if grp != "ata" or ref == "life2l"]
    rows = []
    for grp, src, gv in genomes:
        acc = []
        for x, R, F, alive in states:
            g = torch.tensor(gv, dtype=torch.float32, device=x.device)[None, :, None, None] * alive
            out = model(x, R, F, g, circular=phys.torus)
            a = alive[0, 0]
            acc.append([float(out["flow"][0, 0][a].mean()), float(out["grow"][0, 0][a].mean()),
                        float(out["attack"][0, 0][a].mean())])
        stay, grow, att = np.mean(acc, 0)
        rows.append({"group": grp, "src": src, "norm": float(np.linalg.norm(gv)), "stay": stay, "grow": grow,
                     "attack": att, "cells": float(np.mean([float(s[3].sum()) for s in states]))})
    out = ROOT / "experiments/results/y7_rule_outputs.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows)
    print(d.groupby("group")[["stay", "grow", "attack"]].agg(["mean", "min", "max"]).round(4).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
