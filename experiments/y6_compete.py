"""Y6 doğrudan rekabet: evrimleşmiş genom ataya karşı aynı dünyada kazanıyor mu?

Ortak bahçe (y5) kalıtsallığı gösterir ama tek genotipli dünyada; burada evrim genomu ile ata (g = 0) aynı
128² dünyada yarışır. Karışımlar (evrim, ata kurucu sayısı): 3+3, azınlık evrim 1+5, azınlık ata 5+1.
Mutasyon ve kesme yok, bedenler birleşmez: canlı hücrenin genomu ya evrim genomu ya sıfır kalır.
Hücre sınıfı: izdüşüm g·e/|e|² > 0,5 -> evrim. 0,1–0,9 arası hücre oranı (mixed) saflık denetimidir.
Ölçü: son --window adımda 100 adımda bir alınan evrim hücre payının ortalaması; nötr beklenti n_evo / 6.
Pay beden boyunu da yansıttığı için asıl dışlama ölçüsü son adımda ata ve evrim hücre sayısıdır (*_cells_end).

Kullanım: uv run python experiments/y6_compete.py [--refs life2l life2 --reps 3 --jobs 6]
Çıktı: experiments/results/y6_compete.csv (satır = kaynak × karışım × tekrar)
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nca.life import M_CH  # noqa: E402
from nca.life_world import LifeParams, LifeWorld  # noqa: E402
from nca.model import ALIVE_THRESHOLD  # noqa: E402
from nca.train_life import load_life  # noqa: E402
from nca.utils import ROOT, load_config  # noqa: E402

MIXES = [(3, 3), (1, 5), (5, 1)]


def evo_share(w, e):
    """(evrim hücre payı, karışık hücre oranı, canlı hücre) — yalnız canlı hücreler."""
    alive = w.x[0, M_CH] > ALIVE_THRESHOLD
    n = int(alive.sum())
    if n == 0:
        return 0.0, 0.0, 0
    proj = torch.einsum("chw,c->hw", w.g[0], e) / (e @ e)
    p = proj[alive]
    return float((p > 0.5).float().mean()), float(((p > 0.1) & (p < 0.9)).float().mean()), n


@torch.no_grad()
def run_one(job, cfg, steps, size, window, attack_scale):
    ref, src, genome, n_evo, rep = job
    model, phys = load_life(ROOT / "runs" / cfg["run"])
    model.film_scale = cfg["film_scale"]
    model.attack_scale = attack_scale
    p = LifeParams(**{**cfg["world"], "mu": 0.0, "mu_base": 0.0, "cut_rate": 0.0})
    e = torch.tensor(genome, dtype=torch.float32)
    order = np.random.default_rng(1000 + rep).permutation(6) < n_evo  # hangi kurucu konumu evrim alır
    g = torch.stack([e if k else torch.zeros_like(e) for k in order])
    w = LifeWorld(model, phys, size=size, n_seeds=6, params=p, seed=rep, genomes=g)
    torch.manual_seed(rep)
    e = e.to(w.g.device)
    t0, samples = time.time(), []
    while w.t < steps and not w.extinct:
        w.step()
        if w.t > steps - window and w.t % 100 == 0:
            samples.append(evo_share(w, e))
    s = np.array(samples) if samples else np.zeros((1, 3))
    return {"ref": ref, "src": src, "n_evo": n_evo, "n_anc": 6 - n_evo, "rep": rep, "t": w.t,
            "extinct": bool(w.extinct), "evo_share": s[:, 0].mean(), "neutral": n_evo / 6,
            "mixed_max": s[:, 1].max(), "cells": s[:, 2].mean(),
            # hücre payı beden boyunu da yansıtır; dışlama sorusu son örnekte tarafların mutlak hücre sayısı
            "evo_cells_end": round(s[-1, 0] * s[-1, 2]), "anc_cells_end": round((1 - s[-1, 0]) * s[-1, 2]),
            "sec": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/life_world.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--refs", nargs="+", default=["life2l", "life2"])
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--window", type=int, default=5000)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--attack_scale", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default="experiments/results/y6_compete.csv")
    args = ap.parse_args()
    cfg = load_config(ROOT / args.config, args.set)
    gcols = [f"g{i}" for i in range(32)]
    jobs = []
    for ref in args.refs:
        for k, r in enumerate(sorted((ROOT / "runs").glob(f"{ref}_mu1_s*"))):
            e = pd.read_csv(r / "history.csv")[gcols].values[-1]
            jobs += [(ref, k, e, n, rep) for n, _ in MIXES for rep in range(args.reps)]
    print(f"{len(jobs)} dünya, {args.jobs} süreç", flush=True)
    rows, out = [], ROOT / args.out
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(run_one, j, cfg, args.steps, args.size, args.window, args.attack_scale) for j in jobs]
        for f in as_completed(futs):
            rows.append(f.result())
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
            with open(out, "w", newline="") as fh:  # her sonuçta yeniden yaz: yarıda kesilse de veri kalır
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
    print("->", out)


if __name__ == "__main__":
    main()
