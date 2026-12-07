"""Dondurulmuş ata seçim ölçütü (docs/yasayan-ekosistem/selection_criterion.md).

Bir ince ayar koşusunun (`runs/<run>/snapshots/model_*.pt`, `model_00000.pt` hariç) 6 ara kaydını
192² sarmal dünyada (12 kurucu, g = 0, mutasyonsuz ve kesmesiz, 30.000 adım, dünya tohumu 0)
değerlendirir. Son 5.000 adım (t > 25000) ortalamasıyla:
  eleme: extinct == False VE n_org >= 50 VE R < 0.5
  seçim: eleyenler arasından en düşük coverage

Kullanım: uv run python experiments/select_ancestor.py --run life2ft_s1 [--jobs 6 --dry_run]
"""

import argparse
import csv
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nca.life import LifeCA, LifePhysics  # noqa: E402
from nca.life_world import LifeParams, LifeWorld  # noqa: E402
from nca.utils import ROOT, device  # noqa: E402


def load_ckpt(ckpt_path):
    dev = device()
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = LifeCA(**ck["model_config"])
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    assert set(missing) <= {"P_a"} and not unexpected
    return model.to(dev).eval(), LifePhysics(**ck["physics"])


@torch.no_grad()
def eval_one(ckpt_path, steps, window, size):
    model, phys = load_ckpt(ckpt_path)
    model.film_scale = 0.0
    model.attack_scale = 0.0
    p = LifeParams(mu=0.0, mu_base=0.0, cut_rate=0.0)
    w = LifeWorld(model, phys, size=size, n_seeds=12, params=p, seed=0)
    torch.manual_seed(0)
    t0 = time.time()
    while w.t < steps and not w.extinct:
        w.step()
    h = [r for r in w.history if r["t"] > steps - window]
    if not h or w.extinct:
        return {"ckpt": ckpt_path.name, "t": w.t, "extinct": True, "n_org": 0.0,
                "mean_area": 0.0, "coverage": 0.0, "R": 1.0, "qualified": False,
                "sec": round(time.time() - t0)}
    n_org = float(np.mean([r["n_org"] for r in h]))
    mean_area = float(np.mean([r["mean_area"] for r in h]))
    cov = float(np.mean([r["cells"] for r in h])) / (size * size)
    R = float(np.mean([r["resource"] for r in h]))
    qual = (not w.extinct) and (n_org >= 50) and (R < 0.5)
    return {"ckpt": ckpt_path.name, "t": w.t, "extinct": False, "n_org": round(n_org, 2),
            "mean_area": round(mean_area, 2), "coverage": round(cov, 4), "R": round(R, 4),
            "qualified": qual, "sec": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--window", type=int, default=5000)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    run_dir = ROOT / "runs" / args.run
    snap_dir = run_dir / "snapshots"
    if (run_dir / "model.pt").exists() and not (snap_dir / "model_final.pt").exists():
        # İlk model.pt üzerine yazılmadan önce yedeğini al (05999 yoksa güvence)
        if not list(snap_dir.glob("model_0599*.pt")):
            shutil.copy2(run_dir / "model.pt", snap_dir / "model_final.pt")
    ckpts = sorted(p for p in snap_dir.glob("model_*.pt") if p.name != "model_00000.pt")
    if not ckpts:
        raise SystemExit(f"Aday ara kayıt yok: {snap_dir}")

    print(f"[{args.run}] {len(ckpts)} aday değerlendiriliyor ({args.jobs} süreç)", flush=True)
    rows = []
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(eval_one, c, args.steps, args.window, args.size) for c in ckpts]
        for f in as_completed(futs):
            rows.append(f.result())
            print(rows[-1], flush=True)
    rows.sort(key=lambda r: r["ckpt"])

    csv_path = run_dir / "selection.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {csv_path}")

    qual = [r for r in rows if r["qualified"]]
    if not qual:
        print(f"[{args.run}] UYGUN ADAY YOK (n_org >= 50 ve R < 0.5 sağlanmadı)")
        return
    winner = min(qual, key=lambda r: r["coverage"])
    summary = ", ".join(
        f"{r['ckpt']}: {'OK' if r['qualified'] else 'EL'} cov={r['coverage']:.3f} n={r['n_org']:.0f} R={r['R']:.3f}"
        for r in rows
    )
    msg = (f"model.pt = snapshots/{winner['ckpt']}. Dondurulmuş seçim ölçütü (192², 12 tohum, kesmesiz, "
           f"{args.steps} adım, t>{args.steps - args.window}): {summary}. "
           f"Uygunlar arasından en düşük kapsamalı seçildi (cov={winner['coverage']:.4f}).")
    print("SEÇİLEN:", msg)
    if not args.dry_run:
        shutil.copy2(snap_dir / winner["ckpt"], run_dir / "model.pt")
        (run_dir / "SELECTED.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
