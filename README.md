# Fuel-Constrained Neural Cellular Automata (FC-NCA) for Wildfire Spread Prediction

This repository compares a local, fuel-constrained Neural Cellular Automaton (FC-NCA) against a parameter-matched unconstrained NCA ablation, a GroupNorm 2D U-Net (plus sliding-window tiled and per-pixel LayerNorm variants), a validation-calibrated Rule-Based CA, and a persistence baseline across synthetic and real-world satellite wildfire benchmarks.

## Core Question

Can a compact (`15,048` params), locally operating, fuel-constrained NCA predict spatiotemporal wildfire spread with fewer parameters, hard fuel-consistency guarantees, and stronger zero-shot spatial generalization than a GroupNorm 2D U-Net (`266,690` params) and an unconstrained NCA (`15,048` params)?

## Repository Layout

```text
configs/default.yaml             # Simulator, model, multi-seed training, and case-study config
configs/ndws.yaml                # Next Day Wildfire Spread (NDWS) satellite case-study config
configs/wsts.yaml                # WildfireSpreadTS (375 m VIIRS, T=5 day) multi-day benchmark config
configs/wsts_manifest.json       # Deterministic 125-fire temporal year-based WSTS subset manifest
src/
  sim/wildfire.py                # Deterministic Rothermel-inspired 2D simulator, firebreak & spotting hooks
  sim/misspecified.py            # Misspecification Regime A: dry post-burn litter recovery & smoldering flare-ups
  sim/misspecified_b.py          # Misspecification Regime B: moist canopy needle-drop & upslope/wind thermal rebound
  data/dataset.py                # Modular episode dataset interface (synthetic + plug-in real dataset hook)
  data/ndws.py                   # NDWS Zarr adapter (11 static channels + NDVI fuel + cloud/-1 masking)
  data/wsts.py                   # WildfireSpreadTS HTTP-range fetcher, float16 Zarr cache, 64/128 dataset
  models/fc_nca.py               # FC-NCA (v1) and parameter-matched Unconstrained NCA ablation (4D & 5D forcing)
  models/fc_nca_v2.py            # FC-NCA + 8-fire (+1.1k directional fire kernels), Anisotropic NCA, optional SpottingPyramid
  models/hybrid_nca.py           # Scar-Gated & Simulator-Agnostic Hybrid FC-NCA (+131 params) for misspecification
  models/reachability.py         # Post-hoc & train-time K-step geodesic fuel-reachability masking wrappers
  models/baselines.py            # Persistence, Rule-Based CA, and 2D U-Net (GroupNorm, Per-Pixel LN, No-Norm)
  models/tiling.py               # Sliding-window overlapping 64x64 tiled inference wrapper for 2D U-Net
  metrics.py                     # IoU, F1, PR-AUC, re-burn, thresholded (1e-3) violations + magnitudes, drift, latency
  train.py                       # Multi-step BPTT training (bf16 AMP) + validation calibration for Rule-Based CA
  eval.py                        # Multi-seed (mean ± std) evaluation, CSV/JSON summaries, and figures
  experiments/case_studies.py    # Zero-shot scaling (64->128->256), firebreak width sweep (1-3), spotting failure
  experiments/ndws_benchmark.py  # 3-seed NDWS satellite benchmark, subset breakdown, and visual failure analysis
  experiments/wsts_benchmark.py  # 5-seed WSTS multi-day (T=5) & zero-shot 64->128 benchmark with paired significance
  experiments/significance.py    # Per-fire pooling, paired Wilcoxon signed-rank, paired bootstrap CIs
  experiments/clamp_ablation.py  # Post-hoc clamp(0, 1) & monotonic clamp(0, u_t) ablation of baselines
  experiments/synthetic_ablations.py # Soft-Penalty, per-pixel LayerNorm U-Net, and p_t0=0.25 verification
  experiments/rebuttal_round1.py # Tiled U-Net (256x256 & WSTS 128x128), WSTS Per-Pixel LN U-Net, NDWS K=8/16/32
  experiments/rebuttal_round2.py # Fair p_t0=0.25, ignition gate tau sweep/retrain, misspecification, WSTS weak fuel
  experiments/rebuttal_round3.py # Val firebreak tau, matched-recall re-burn, No-Norm/Nat128 U-Net, Hybrid NCA, WSTS FB, NDWS Unc K=32 & haze
  experiments/rebuttal_round4.py # Synthetic/Native-128 No-Norm U-Net, geodesic reachability mask, Agnostic Hybrid (Regimes A/B), unified FC-NCA Final
  experiments/rebuttal_round5.py # Complete 2x2 train-time masked No-Norm U-Net, fair p_t0 No-Norm, theta_u sweep, FLOPs/latency & substep audits
  experiments/fc_nca_v2_benchmark.py # Stage 0 compute audit, zero-shot Partial Fuel Thinning (Protocol B/A), 3-seed synthetic control, NDWS/WSTS v1_8fire
  experiments/diagnose_step1.py  # Synthetic step-1 IoU diagnosis (per-step confusion, learned rates)
  experiments/audit_paper_numbers.py # Paper-numbers audit (NDWS partition, WSTS P/R, reproducibility spec)
  experiments/make_paper_figures.py  # 300-DPI unified-palette English figures for paper/figures/
  demo/
    server.py                    # FastAPI + WebSocket backend for Synthetic, lazy NDWS 1km, and lazy WSTS 375m
    static/index.html            # Map workbench: error map, fuel-below-zero ledger as timeline, all-models view
paper/
  FC-NCA_paper_final.pdf         # Final 6-page IEEE two-column manuscript (PDF)
  FC-NCA_paper_final.docx        # Final manuscript (DOCX)
  fc_nca_paper_latex.zip         # Camera-ready LaTeX source bundle (IEEEtran + figures)
  figures/                       # 300-DPI unified-palette figures and demo screenshot
  tests/                           # 76 unit tests for physics invariants, thinning anchors, scaling, VRAM budget, NDWS, WSTS, reachability, demo
```

## Architecture Summary

- **State tensor (12 channels):** 4 read-only static environment channels `(elevation z, wind wx, wind wy, moisture h)`, 2 dynamic channels `(fire intensity f_t, remaining fuel u_t)`, and 6 hidden channels `c_t`.
- **Perception:** Fixed 3x3 depthwise filters per channel (Identity, Sobel_x, Sobel_y, Laplacian; 48 features total) with replicate padding on static/fuel fields and zero padding on fire/hidden channels.
- **Update rule:** `48 -> 128 -> 64 -> 8` 1x1 convolutions with SiLU (`15,048` trainable parameters, identical across FC-NCA and Unconstrained NCA). Hidden state uses a contractive bounded update `c_{t+1} = 0.7 c_t + 0.3 tanh(dc)` to prevent horizon drift.
- **Physics constraint layer (`use_physics_constraint=True`):**
  1. Neighborhood mask `m_t = (max_pool_3x3(f_t) > 1e-4)` prevents spontaneous ignition away from active fire.
  2. Fuel consumption `du_t = m_t * sigmoid(y_burn) * u_t`, `u_{t+1} = u_t - du_t` guarantees `0 <= u_{t+1} <= u_t`.
  3. Fire update `f_{t+1} = clamp((1 - sigmoid(y_decay)) * f_t + du_t, 0, 1)`.

## Setup

Requires Python 3.12 or 3.13, `uv`, and a CUDA GPU (tested on an 8 GB VRAM RTX 5060 Laptop GPU; peak VRAM stays under 2.1 GB).

```bash
uv sync --dev
uv run pytest -v
```

## Commands

Train FC-NCA, Unconstrained NCA, and 2D U-Net across seeds `42, 43, 44` and calibrate `RuleBasedCA` on the validation split:

```bash
uv run python -m src.train --config configs/default.yaml --models fc_nca unc_nca unet rule_ca --seeds 42 43 44
```

Evaluate all five models across seeds on the held-out `64x64` test split (saves `outputs/eval_summary.{csv,json}`, `outputs/eval_horizons.csv`, and plots under `outputs/figures/`):

```bash
uv run python -m src.eval --config configs/default.yaml
```

Run the three multi-seed case-study experiments (zero-shot `64 -> 128 -> 256` scaling, mid-rollout firebreak width sweep `1, 2, 3`, and long-range spotting failure mode):

```bash
uv run python -m src.experiments.case_studies --config configs/default.yaml
```

Launch the workbench at `http://127.0.0.1:8000`. It has three data modes (simulated, NDWS 1 km with chips 915, 346, 1387 and 1434, WSTS 375 m with windows 71, 85 and 19 at 64 or 128 cells). In simulated mode it loads `FC-NCA + 8-fire` (`16,144` params) and `U-Net (No-Norm) + TT` (`266,210` params) alongside the 4 base models, supports a `Thin 20%` partial-thinning brush (`T` key) and a one-click `Load thinning test` preset (`seed=30014`, width-3 strip thinned to 20% fuel), and lets you step back, paint a firebreak, thinned strip, or ignition, and continue from there. NDWS and WSTS load only when their tab is opened:

```bash
uv run uvicorn src.demo.server:app --host 127.0.0.1 --port 8000
```

Run the 3-seed real-world satellite case study on Next Day Wildfire Spread (`TheRootOf3/next-day-wildfire-spread`, auto-downloaded to `data_cache/ndws/`):

```bash
uv run python -m src.experiments.ndws_benchmark --config configs/ndws.yaml --seeds 42 43 44
```

Run the 5-seed multi-day (375 m VIIRS, `T = 5` days) benchmark on WildfireSpreadTS (`isp-uv-es/wildfirespreadts-taco`, ~1 GB HTTP byte-range subset cached to `data_cache/wsts/`):

```bash
uv run python -m src.experiments.wsts_benchmark --config configs/wsts.yaml --seeds 42 43 44 45 46 --skip-existing
```

Run the synthetic validation ablations and peer-review rebuttal experiments (outputs under `outputs/ablations/` and `outputs/rebuttal/`):

```bash
uv run python -m src.experiments.clamp_ablation
uv run python -m src.experiments.diagnose_step1
uv run python -m src.experiments.synthetic_ablations --models unc_nca_pinn fc_nca_t0 unet_pixel_ln --seeds 42 43 44
uv run python -m src.experiments.rebuttal_round1 --task all
uv run python -m src.experiments.rebuttal_round2 --task all
uv run python -m src.experiments.rebuttal_round3 --task all
uv run python -m src.experiments.rebuttal_round4 --task all
uv run python -m src.experiments.rebuttal_round5 --task all
uv run python -m src.experiments.fc_nca_v2_benchmark --task stage0_audit
uv run python -m src.experiments.fc_nca_v2_benchmark --task syn_root_cause --seeds 42 43 44 --skip-existing
uv run python -m src.experiments.fc_nca_v2_benchmark --task ndws_surface --seeds 42 43 44 --skip-existing
uv run python -m src.experiments.fc_nca_v2_benchmark --task ndws_spotting --seeds 42 43 44 --spotting-every 4 --spotting-levels 4 --skip-existing
uv run python -m src.experiments.fc_nca_v2_benchmark --task wsts_surface --seeds 42 43 44 45 46 --wsts-k 6 3 --skip-existing
uv run python -m src.experiments.audit_paper_numbers
uv run python -m src.experiments.make_paper_figures
```

## Benchmark Summary (3 Seeds: 42, 43, 44; RTX 5060 Laptop)

Physical violation rates use tolerance `eps = 1e-3` (`u_t < -1e-3` and `u_{t+1} - u_t > 1e-3`) to exclude sub-`1e-3` floating-point jitter; `mag` reports mean violation magnitude over violating entries.

### Held-Out 64x64 Test Set (48 Episodes, 32 Steps)

| Model | Params | IoU | F1 | PR-AUC | Neg Fuel (% / mag) | Fuel Inc (% / mag) | Final Fuel Drift (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence | 0 | 0.0113 ± 0.0000 | 0.0223 ± 0.0000 | 0.0695 ± 0.0000 | 0.00 / 0.0000 | 0.00 / 0.0000 | 42.36 |
| Rule-Based CA (val-cal) | 0 | 0.7006 ± 0.0000 | 0.8239 ± 0.0000 | 0.8557 ± 0.0000 | 0.00 / 0.0000 | 0.00 / 0.0000 | 1.90 |
| 2D U-Net (GroupNorm) | 266,690 | 0.7631 ± 0.0106 | 0.8656 ± 0.0068 | 0.9183 ± 0.0147 | 9.44 / 0.0295 | 21.26 / 0.0024 | 1.95 |
| Unconstrained NCA | 15,048 | 0.8405 ± 0.0087 | 0.9133 ± 0.0051 | 0.9605 ± 0.0055 | 5.39 / 0.0266 | 28.05 / 0.0035 | 1.94 |
| **FC-NCA (Ours)** | **15,048** | **0.8405 ± 0.0095** | **0.9133 ± 0.0056** | **0.9651 ± 0.0050** | **0.00 / 0.0000** | **0.00 / 0.0000** | **1.07** |

### Case Study 1: Zero-Shot Spatial Generalization (Trained on 64x64, Tested on 256x256, 32 Steps)

| Model | 64x64 IoU | 128x128 IoU | 256x256 IoU | 256x256 PR-AUC | 256x256 Fuel Drift (%) | 256x256 Latency (ms/step) |
|---|---:|---:|---:|---:|---:|---:|
| Rule-Based CA (val-cal) | 0.7045 | 0.7035 | 0.6508 | 0.7905 | 0.37 | 0.731 |
| 2D U-Net (GroupNorm) | 0.7468 ± 0.0297 | 0.7273 ± 0.0740 | 0.6367 ± 0.1551 | 0.7912 ± 0.1610 | 2.26 | 2.148 |
| Unconstrained NCA | 0.8389 ± 0.0095 | 0.8494 ± 0.0148 | 0.8092 ± 0.0266 | 0.9242 ± 0.0281 | 2.98 | 1.051 |
| **FC-NCA (Ours)** | **0.8482 ± 0.0076** | **0.8506 ± 0.0012** | **0.8360 ± 0.0071** | **0.9683 ± 0.0045** | **0.12** | **1.034** |

### Case Study 2: Mid-Rollout Firebreak Width Sweep (Inserted at t=8)

| Width | Model | Containment (%) | Bleed-Through Cells | Post-Firebreak IoU |
|---:|---|---:|---:|---:|
| 1 | **FC-NCA (Ours)** | **77.1 ± 3.6** | **62.3 ± 14.1** | **0.7801 ± 0.0077** |
| 1 | Unconstrained NCA | 4.2 ± 3.6 | 406.2 ± 23.2 | 0.6196 ± 0.0139 |
| 1 | 2D U-Net (GroupNorm) | 0.0 ± 0.0 | 408.2 ± 29.7 | 0.5615 ± 0.0274 |
| 2 | **FC-NCA (Ours)** | **100.0 ± 0.0** | **0.0 ± 0.0** | **0.8191 ± 0.0112** |
| 2 | Unconstrained NCA | 58.3 ± 25.3 | 88.7 ± 44.9 | 0.7780 ± 0.0368 |
| 2 | 2D U-Net (GroupNorm) | 75.0 ± 12.5 | 61.7 ± 14.8 | 0.7136 ± 0.0420 |
| 3 | **FC-NCA (Ours)** | **100.0 ± 0.0** | **0.0 ± 0.0** | **0.8191 ± 0.0113** |
| 3 | Unconstrained NCA | 70.8 ± 19.1 | 30.1 ± 10.8 | 0.8082 ± 0.0186 |
| 3 | 2D U-Net (GroupNorm) | 89.6 ± 13.0 | 9.8 ± 16.8 | 0.7338 ± 0.0526 |

At width 1, FC-NCA's three uncontained cases stem from a faint sub-threshold leading halo (`1e-4 < f < 1e-2`) crossing the line position before `t=8`, whereas Unconstrained NCA and 2D U-Net bleed directly across the barrier across widths 1 to 3.

### Case Study 3: Failure Mode (Long-Range Spotting, 5 to 10 Cell Downwind Jumps)

Enabling non-local ember spotting drops FC-NCA IoU from `0.8438 ± 0.0038` to `0.4691 ± 0.0012` (`99.7 ± 0.2%` ember spot-fire miss rate), closely matching Unconstrained NCA (`0.8476 -> 0.4786`, `99.6%` miss) and 2D U-Net (`0.7745 -> 0.4552`, `98.8%` miss). Handling long-range spotting requires an explicit non-local transport or stochastic spotting layer.

### Ablations: Normalization, 2x2 Reachability Masking, Compute, and Misspecification

Removing GroupNorm (**No-Norm 2D U-Net**, `266,210` params) cures U-Net's synthetic zero-shot scaling collapse (`0.872 -> 0.846` IoU on `64x64 -> 256x256`, or `0.869 -> 0.828` under fair `p_t0 = 0.25`, vs. `0.763 -> 0.637` for GroupNorm), confirming that spatial normalization caused U-Net's resolution drop. Unmasked `No-Norm U-Net` still violates fuel physics (`7.95%` negative fuel, `13.26%` fuel increase) and leaks across synthetic firebreaks (`0.0% / 25.0% / 50.0%` containment; `4.2% / 56.2% / 62.5%` at `p_t0 = 0.25`). Completing the **2x2 architecture x constraint matrix** shows that train-time geodesic fuel-reachability gating transfers strongly across architectures: **No-Norm 2D U-Net + Train-Time Reach. Mask** (`p_t0 = 0.25`) achieves **`0.897 ± 0.005`** IoU on both `64x64` and `256x256` (`0.986` PR-AUC, `0.00%` violations, `100.0%` firebreaks), whereas **FC-NCA (Final)** (`tau = 1e-2`, `p_t0 = 0.25`, `15,048` params) reaches `0.855` (`64x64`) and `0.847 ± 0.009` (`256x256`, `0.969` PR-AUC, `100.0%` firebreaks) at **`17.7x` fewer parameters**, **`4.16x` fewer FLOPs** (`64.1` vs. `266.6` GFLOPs/episode at `256x256`), and **`2.21x` faster single-scene latency** (`18.5` vs. `40.8` ms). Within the compact NCA family, train-time coupling outperforms post-hoc reachability masking on both satellite benchmarks (`0.244` vs. `0.230` NDWS `K=8` PR-AUC; `0.177` vs. `0.152` WSTS `128x128`).

Under two distinct non-monotonic misspecification simulators, **Regime A** (`src/sim/misspecified.py`, `7.32%` GT fuel increase) and **Regime B** (`src/sim/misspecified_b.py`, `12.72%` GT fuel increase), strict FC-NCA hits `0.506` and `0.796` IoU, whereas the **Simulator-Agnostic Scar-Gated Hybrid FC-NCA** (`src/models/hybrid_nca.py`, `15,179` params, `+131` params, zero hardcoded thresholds, cumulative burn tracker `b_t` + differentiable `ReLU(u_th - u_after)`) ranks first across all initializations `u_th,init in {0.30, 0.50, 0.70}` (**`0.666–0.671`** IoU in A; **`0.813–0.818`** IoU in B; mean `|dL/dtheta_u| = 6.1e-4` to `1.3e-3`) with `0.00%` negative fuel, `0.00%` unburned spontaneous ignition, and `0.0%` clean firebreak regrowth.

| Model | 64x64 IoU | 256x256 IoU | 64x64 Neg / Inc (%) | Containment w=1 / 2 / 3 (%) | 256x256 GFLOPs / b=1 (ms) |
|---|---:|---:|---:|---:|---:|
| **FC-NCA (Final: `tau=1e-2, p_t0=0.25`)** | 0.855 ± 0.005 | 0.847 ± 0.009 | **0.00 / 0.00** | **100.0 / 100.0 / 100.0** | **64.09 / 18.5** |
| **FC-NCA + 8-fire (`16,144` params)** | **0.879 ± 0.001** | **0.873 ± 0.005** | **0.00 / 0.00** | **100.0 / 100.0 / 100.0** | **68.69 / 36.7** |
| Anisotropic NCA (conductance, `9,006` params) | 0.818 ± 0.002 | 0.792 ± 0.003 | **0.00 / 0.00** | **100.0 / 100.0 / 100.0** | **37.26 / 21.0** |
| FC-NCA (Ablation: `tau=1e-4, p_t0=0`) | 0.841 ± 0.010 | 0.836 ± 0.007 | **0.00 / 0.00** | 77.1 / **100.0 / 100.0** | **64.09 / 18.5** |
| Unconstrained NCA | 0.841 ± 0.009 | 0.809 ± 0.027 | 5.39 / 28.05 | 4.2 / 58.3 / 70.8 | **64.09** / 18.7 |
| Unconstrained NCA + mono. clamp | 0.829 ± 0.005 | 0.798 ± 0.020 | **0.00 / 0.00** | 6.3 / 37.5 / 64.6 | **64.09** / – |
| Unconstrained NCA + PH Reach. Mask | 0.836 ± 0.002 | 0.834 ± 0.004 | **0.00 / 0.00** | **100.0 / 100.0 / 100.0** | **64.09** / 19.3 |
| Unconstrained NCA + Soft-Penalty (`lambda_phys=1.0`) | 0.837 ± 0.005 | 0.781 ± 0.033 | 1.61 / 17.66 | 2.1 / 43.8 / 66.7 | **64.09** / 18.7 |
| 2D U-Net (GroupNorm) | 0.763 ± 0.011 | 0.637 ± 0.155 | 9.44 / 21.26 | 0.0 / 75.0 / 89.6 | 266.56 / 57.6 |
| 2D U-Net (Tiled Cosine, stride 32) | N/A | 0.655 ± 0.142 | N/A | N/A | 816.33 / 225.5 |
| 2D U-Net (Per-Pixel LayerNorm) | 0.654 ± 0.014 | 0.566 ± 0.019 | 9.18 / 7.75 | 16.7 / 85.4 / 95.8 | 266.56 / – |
| 2D U-Net (No-Norm, `p_t0=0`) | 0.872 ± 0.007 | 0.846 ± 0.010 | 7.95 / 13.26 | 0.0 / 25.0 / 50.0 | 266.56 / 39.9 |
| 2D U-Net (No-Norm, `p_t0=0.25`) | 0.869 ± 0.018 | 0.828 ± 0.039 | 7.61 / 11.24 | 4.2 / 56.2 / 62.5 | 266.56 / 39.9 |
| 2D U-Net (No-Norm) + PH Reach. Mask | 0.870 ± 0.015 | 0.867 ± 0.018 | **0.00 / 0.00** | **100.0 / 100.0 / 100.0** | 266.56 / 40.8 |
| **2D U-Net (No-Norm) + TT Reach. Mask (`p_t0=0.25`)** | **0.897 ± 0.005** | **0.897 ± 0.005** | **0.00 / 0.00** | **100.0 / 100.0 / 100.0** | 266.56 / 40.8 |

Ground truth contains every firebreak at all three widths. Physical guarantees require coupling fire creation to fuel consumption inside the update rule itself, and they incur an explicit accuracy cost if real dynamics violate monotonicity.

### Zero-Shot Partial Fuel Thinning (Width-3 Strip at `t=8`, Protocol B, 3 Seeds)

No model sees thinned strips during training. At `r = 20%` retained fuel, ground truth extinguishes in `16/16` scenarios (`att_micro = 0.000`) while positive strip cells remain well above `1e-6` (median `0.134`, min `0.067`). Under the pre-specified test (commit `ddaf632`: one-sided paired Wilcoxon on 5-`r` GT-normalized error, `N = 16`, plus mean post-barrier IoU over `r in {0.2..0.5}` vs. `U-Net No-Norm + TT`): `FC-NCA v1` is falsified (`err = 0.197` vs. `0.217`, `p = 0.217`), train-time binary reachability masking degrades U-Net's partial thinning (`IoU: 0.672 -> 0.322`), unmasked U-Net fails non-monotonically at `r = 0%` (`att = 0.374 ± 0.460`, `10.0/16`), whereas **post-hoc reachability masking (`U-Net No-Norm + PH`)**, **`FC-NCA + 8-fire`**, and **`Anisotropic NCA`** all preserve both regimes. Specifically, `FC-NCA + 8-fire` (`16.1k` params) ties the follow-up `U-Net (No-Norm, p_t0=0.25) + PH` control (`266k` params: `err = 0.0618` vs. `0.0624`, `p = 0.5301`; `IoU = 0.6917` vs. `0.6945`; `13.3/16` vs. `12.7/16` at `r = 20%`, both `16/16` at `r = 0%`) at `16.5x` fewer parameters and `3.9x` fewer FLOPs, while cleanly beating `U-Net + TT` (`p = 3.05e-5`). `Anisotropic NCA` reaches the tightest thinning fit (`err = 0.0343`, `micro MAE = 0.0055`, `IoU = 0.7819`, `p = 0.0026` vs. uniform PH, `p = 0.41` vs. `p_t0=0.25` PH) at the cost of 32-step clean IoU drift. Note that the simulator burn rule (`du = m * b * u`) shares FC-NCA's multiplicative fuel proportionality.

| Model | `r=50%` att / IoU | `r=30%` att / IoU (cnt) | `r=20%` att / IoU (cnt) | `r=0%` (cnt) | 5-`r` Norm Err | Wilcoxon `p` vs `TT` |
|---|---:|---:|---:|---:|---:|---:|
| Ground Truth | 0.639 / 1.000 | 0.124 / 1.000 (11.0) | 0.000 / 1.000 (16.0) | 16.0 | 0.0000 | – |
| **FC-NCA + 8-fire (`16.1k`)** | 0.683 / 0.769 | 0.220 / 0.597 (7.7) | 0.085 / 0.833 (13.3) | **16.0** | **0.0618** | **`3.05e-5`** |
| Anisotropic NCA (`9.0k`) | **0.639 / 0.791** | **0.131 / 0.801 (11.0)** | **0.006 / 0.917 (14.7)** | **16.0** | **0.0343** | **`3.05e-5`** |
| U-Net (No-Norm, `p_t0=0.25`) + PH (`266k`) | 0.663 / 0.793 | 0.217 / 0.633 (10.0) | 0.120 / 0.792 (12.7) | **16.0** | **0.0624** | – |
| U-Net (No-Norm, uniform) + PH (`266k`) | 0.686 / 0.769 | 0.253 / 0.491 (7.0) | 0.099 / 0.812 (13.0) | **16.0** | 0.0695 | – |
| FC-NCA v1 (`15.0k`) | 0.727 / 0.631 | 0.475 / 0.170 (2.0) | 0.337 / 0.229 (3.7) | **16.0** | 0.1965 | `0.2166` |
| U-Net (No-Norm) + TT (`266k`) | 0.741 / 0.594 | 0.533 / 0.167 (2.3) | 0.416 / 0.229 (3.7) | **16.0** | 0.2174 | – |
| U-Net (No-Norm) unmasked (`266k`) | 0.669 / 0.782 | 0.220 / 0.595 (10.0) | 0.114 / 0.771 (12.3) | 10.0 | 0.0655 | – |

### Diagnostic: Synthetic Step-1 IoU and `t0 = 0` Verification

FC-NCA's IoU at `t=1` is `0.711 ± 0.005` against `0.937` (Unconstrained NCA) and `0.950` (2D U-Net), while it matches or beats both from `t=3` onward. The gap is pure under-prediction: precision `0.998`, recall `0.712`, about `10.4` missed cells per episode, all on the newly ignited front and `96%` of them with predicted intensity in `[0.075, 0.15)`, just below the `0.15` threshold. No ground-truth ignition falls outside the `m_t` mask. The cause is a regime the training windows rarely sample: windows start at a random `t0`, so the `t=0` ignition state (full fuel under a hot spot, `u = 0.76`, `f = 0.49` on active cells versus `u = 0.15`, `f = 0.31` mid-rollout) appears in roughly 1 of 25 windows, and the learned front burn rate is `27%` below the simulator there (`0.098` vs. `0.134`) compared with `10%` mid-rollout. Started from the ground-truth state at `t0 = 8` (`c_0 = 0`), FC-NCA's one-step IoU is `0.938`, equal to Unconstrained NCA. Lowering only the prediction cut to `0.10` lifts FC-NCA's `t=1` IoU to `0.840`. Retraining 3 seeds with `p_t0 = 0.25` (25% of training windows starting at `t0 = 0`, saved under `outputs/ablations/`) lifts step-1 IoU from `0.711 ± 0.005` to `0.809 ± 0.052` (recall `0.712 -> 0.820 ± 0.061`, closing 43% of the gap) while raising 32-step `64x64` IoU to `0.844 ± 0.008` and `256x256` zero-shot IoU to `0.844 ± 0.004` with exact `0.00%` physical violations.

## Real-World Satellite Case Study: Next Day Wildfire Spread (NDWS)

Evaluated on the official 64x64 daily splits (`14,979` train / `1,877` eval / `1,689` test) using all 11 standard NDWS static channels (`elevation, wx, wy, sph, erc, pdsi, tmmn, tmmx, pr, population, prev_valid_mask`), `f_0 = (PrevFireMask == 1)`, and `u_0 = norm(NDVI)` across 3 seeds (`42, 43, 44`). NCAs run `K = 8` internal local steps; 2D U-Net runs a standard single-step forward pass (`N/A` internal fuel rollout). Cloud/nodata pixels (`-1`) are strictly masked out of loss and metrics; thresholds are tuned on `eval`.

| Model | Params | PR-AUC | F1 | IoU | Neg / Inc Fuel (%) | GFLOPs / b=16 (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 0 | 0.1065 ± 0.0000 | 0.3093 ± 0.0000 | 0.1830 ± 0.0000 | N/A | – |
| 2D U-Net (GroupNorm, unmasked) | 268,177 | **0.2687 ± 0.0080** | **0.3540 ± 0.0074** | **0.2151 ± 0.0055** | N/A | **0.533** / 0.13 |
| 2D U-Net (No-Norm) + TT Mask (`K=8`) | 267,697 | 0.2442 ± 0.0096 | 0.3393 ± 0.0056 | 0.2044 ± 0.0041 | N/A | **0.533 / 0.12** |
| Unconstrained NCA (`K=8`) | 18,632 | 0.2349 ± 0.0042 | 0.3353 ± 0.0010 | 0.2015 ± 0.0007 | 96.51 / 7.63 | 1.253 / 0.35 |
| Unc. NCA (`K=8`) + PH Mask (fire-only) | 18,632 | 0.2301 ± 0.0040 | 0.3361 ± 0.0009 | 0.2020 ± 0.0006 | 96.51 / 7.63 | 1.253 / 0.36 |
| **FC-NCA (Final: `K=8, tau=1e-2`)** | **18,632** | 0.2440 ± 0.0013 | 0.3339 ± 0.0023 | 0.2004 ± 0.0017 | **0.00 / 0.00** | 1.253 / 0.36 |
| FC-NCA + 8-fire (`K=8, tau=1e-2`) | 19,728 | 0.2376 ± 0.0015 | 0.3334 ± 0.0005 | 0.2001 ± 0.0004 | **0.00 / 0.00** | 1.325 / 0.45 |
| FC-NCA + 8-fire (`K=4, tau=1e-2`) | 19,728 | 0.2297 ± 0.0036 | 0.3333 ± 0.0035 | 0.2000 ± 0.0025 | **0.00 / 0.00** | 0.662 / 0.23 |
| FC-NCA (`K=32, tau=1e-4`) | 18,632 | 0.2591 ± 0.0053 | 0.3318 ± 0.0045 | 0.1989 ± 0.0033 | **0.00 / 0.00** | 5.011 / 1.48 |
| **FC-NCA v1 + Spotting (`K=8, se=4`)** | **40,389** | **0.2768 ± 0.0053** | 0.3500 ± 0.0029 | 0.2121 ± 0.0021 | **0.00 / 0.00** | 1.320 / 1.02 |
| **FC-NCA + 8-fire + Spotting (`K=8, se=4`)** | **41,485** | **0.2715 ± 0.0032** | 0.3520 ± 0.0022 | 0.2136 ± 0.0016 | **0.00 / 0.00** | 1.392 / 1.14 |

### NDWS Diagnostic Subset Breakdown and `K`-Substep Reach Ablation (Test Split, 1,689 Chips)

Distance bands use Chebyshev (`L_inf`) distance (`max(|dy|, |dx|) <= K` km), matching the exact Moore-neighborhood causal cone of `K` `3x3` steps.

- **Local spread (`<= 8 km`, 727 chips, 43.0%):** FC-NCA (`K=8`) achieves `PR-AUC = 0.3411 ± 0.0012` vs. Unconstrained NCA `0.3242 ± 0.0073`, 2D U-Net `0.3625 ± 0.0099`, and Persistence `0.1701`.
- **Non-local jumps (`> 8 km`, 760 chips, 45.0%) & `K` ablation:** Raising FC-NCA internal substeps from `K = 8` to `16` and `32` closes over half the overall PR-AUC gap to 2D U-Net (`0.2465 -> 0.2520 -> 0.2591` vs. `0.2687`) while preserving `0.00%` fuel violations: `8 < d <= 16 km` (259 chips) climbs `0.230 -> 0.241 -> 0.244` (vs. U-Net `0.250`); `16 < d <= 32 km` (424 chips) climbs `0.128 -> 0.140 -> 0.149` (vs. `0.157`); `d > 32 km` (77 chips) stays at floor (`0.031 -> 0.035` vs. `0.070`). Training `Unconstrained NCA (K = 32)` yields only `0.040` on `d > 32 km` (and `0.238` overall pooled PR-AUC with `92.63%` negative fuel), isolating `3x3` locality rather than `m_t` gating as the primary reach ceiling. Binary F1 stays flat (`0.3339 -> 0.3318`) while batch inference latency scales `3.97x` (`74.1 -> 294.3 ms`). On chip-level paired tests (`test.zarr.zip` has no fire IDs; `n = 1,487` positive-target chips for PR-AUC, `n = 1,689` for F1/IoU), 2D U-Net leads both NCAs across all metrics (`Holm p < 1e-13`).
- **Optional fuel-constrained spotting (`SpottingPyramid`, 4 levels, fired every 4 substeps):** Attaching the bias-free, normalization-free spotting pyramid (`+21.8k` params, `+0.07` GFLOPs) to `FC-NCA v1` (`40,389` params) and `FC-NCA + 8-fire` (`41,485` params) lifts pooled NDWS test PR-AUC to **`0.2768 ± 0.0053`** and **`0.2715 ± 0.0032`**, surpassing 268k 2D U-Net (`0.2687 ± 0.0080`) at `6.6x` fewer parameters with exact `0.00% / 0.00%` fuel violations. Long-range bands climb above U-Net (`8–16 km`: `0.263` vs. `0.250`; `16–32 km`: `0.199` vs. `0.157`; `> 32 km`: `0.092` vs. `0.070`), and chip-level paired Wilcoxon tests (`n = 1,487` positive-target chips) favor both spotting variants over U-Net (`+0.046`, `835/1,487` wins, `p = 2.4e-13` for v1; `+0.048`, `855/1,487` wins, `p = 1.4e-16` for 8-fire).
- **Clear-sky overnight extinction (157 chips, 9.3%):** FC-NCA false-positive pixel rate is `0.084%` vs. 2D U-Net `0.075%`, Persistence `0.096%`, and Unconstrained NCA `0.131%`.
- **Heavy day-t cloud occlusion (`> 5%` masked, 99 chips, 5.9%):** FC-NCA `PR-AUC = 0.1259` vs. 2D U-Net `0.1619` and Unconstrained NCA `0.1213`, reflecting that day-t cloud gaps hide active fire seeds needed by the local ignition mask.

## Multi-Day Satellite Benchmark: WildfireSpreadTS (375 m VIIRS, `T = 5` Days)

Evaluated on a deterministic 125-fire subset pinned in `configs/wsts_manifest.json` (`2018, 2019, 2020, 2021`) with a strict temporal year-based split (`2018–2019` train: 632 windows / `2021` val: 129 windows / `2020` test: 25 fires, 107 windows) using 16 calibrated channels (7 SRTM terrain + MODIS IGBP fuel-group static channels and 9 daily gridMET observed meteorology + drought + `day_valid` channels; uncalibrated GFS forecast wind direction and inconsistent GFS forecast precipitation are excluded). All models train on `64x64` crops over a `T = 5` day autoregressive rollout (`K = 6` internal NCA steps/day = 30 total steps; 2D U-Net autoregressive `T = 5` daily steps) across 5 seeds (`42` to `46`) and are evaluated on both `64x64` and zero-shot `128x128` test chips using the `2021` validation-tuned threshold. We also evaluate sliding-window `64x64` Tiled 2D U-Net (`128x128`), Per-Pixel LayerNorm 2D U-Net (`269,257` params), **No-Norm 2D U-Net** (`268,777` params), **Native `128x128`-trained GroupNorm 2D U-Net** (`269,257` params), and **FC-NCA + Weak Fuel Depletion** (`lambda_dep = 1.0`, selected on 2021 validation for re-burn reduction subject to PR-AUC non-inferiority, with zero test-time leakage).

| Grid | Model | Params | PR-AUC | F1 | IoU | Re-burn FP (%) | GF / b=16 (ms/ex) |
|---|---|---:|---:|---:|---:|---:|---:|
| `64x64` | Persistence | 0 | 0.067 ± 0.000 | 0.214 ± 0.000 | 0.120 ± 0.000 | 54.5 ± 0.0 | – |
| `64x64` | 2D U-Net (AR, GN) | 269,257 | 0.184 ± 0.012 | 0.258 ± 0.014 | 0.148 ± 0.009 | **24.1 ± 3.1** | **2.71** / 0.60 |
| `64x64` | 2D U-Net (AR, No-Norm) | 268,777 | 0.208 ± 0.011 | 0.286 ± 0.009 | 0.167 ± 0.006 | 32.1 ± 2.9 | **2.71 / 0.52** |
| `64x64` | 2D U-Net (No-Norm) + TT Mask | 268,777 | **0.210 ± 0.007** | **0.296 ± 0.010** | **0.173 ± 0.007** | 31.5 ± 4.8 | **2.71** / 0.55 |
| `64x64` | 2D U-Net (AR, Per-Pixel LN) | 269,257 | 0.109 ± 0.016 | 0.201 ± 0.026 | 0.112 ± 0.016 | 58.9 ± 11.7 | **2.71** / – |
| `64x64` | Unconstrained NCA (38.4% neg. fuel) | 21,192 | 0.167 ± 0.005 | 0.257 ± 0.003 | 0.147 ± 0.002 | 42.6 ± 4.5 | 5.37 / 1.57 |
| `64x64` | FC-NCA (Baseline, 0% neg. fuel) | 21,192 | 0.194 ± 0.009 | 0.273 ± 0.007 | 0.158 ± 0.005 | 41.3 ± 1.9 | 5.37 / 1.60 |
| `64x64` | FC-NCA (Final: `lambda_dep=1.0`, 0% neg.) | 21,192 | 0.200 ± 0.003 | 0.283 ± 0.002 | 0.165 ± 0.002 | 30.3 ± 2.4 | 5.37 / 1.60 |
| `64x64` | FC-NCA + 8-fire (`K=6`, 0% neg.) | 22,288 | 0.202 ± 0.003 | 0.280 ± 0.004 | 0.163 ± 0.003 | 36.8 ± 1.6 | 5.64 / – |
| `64x64` | FC-NCA + 8-fire (`K=3`, slim, 0% neg.) | 22,288 | 0.193 ± 0.003 | 0.278 ± 0.005 | 0.161 ± 0.003 | 35.5 ± 5.7 | 2.82 / – |
| `128x128` | Persistence | 0 | 0.054 ± 0.000 | 0.209 ± 0.000 | 0.117 ± 0.000 | 53.9 ± 0.0 | – |
| `128x128` | 2D U-Net (AR, GN) | 269,257 | 0.147 ± 0.011 | 0.207 ± 0.009 | 0.115 ± 0.005 | 30.6 ± 3.9 | **10.83** / 2.39 |
| `128x128` | 2D U-Net (AR, GN, Native 128) | 269,257 | 0.145 ± 0.004 | 0.242 ± 0.007 | 0.138 ± 0.004 | 26.1 ± 3.3 | **10.83** / 2.39 |
| `128x128` | 2D U-Net (AR, No-Norm, Native 128) | 268,777 | 0.151 ± 0.013 | 0.252 ± 0.014 | 0.144 ± 0.009 | 26.2 ± 3.5 | **10.83 / 1.83** |
| `128x128` | 2D U-Net (AR, No-Norm, 64-trained) | 268,777 | **0.183 ± 0.009** | 0.271 ± 0.007 | 0.157 ± 0.005 | 30.3 ± 3.9 | **10.83 / 1.83** |
| `128x128` | **2D U-Net (No-Norm) + TT Mask** | 268,777 | **0.183 ± 0.003** | **0.278 ± 0.010** | **0.161 ± 0.007** | 29.7 ± 5.1 | **10.83** / 1.88 |
| `128x128` | 2D U-Net (AR, Tiled Cosine) | 269,257 | 0.130 ± 0.014 | 0.203 ± 0.022 | 0.113 ± 0.013 | **19.2 ± 4.6** | 24.37 / 8.22 |
| `128x128` | 2D U-Net (AR, Per-Pixel LN) | 269,257 | 0.091 ± 0.013 | 0.185 ± 0.026 | 0.102 ± 0.015 | 57.5 ± 11.7 | **10.83** / – |
| `128x128` | Unconstrained NCA (38.7% neg. fuel) | 21,192 | 0.148 ± 0.006 | 0.249 ± 0.003 | 0.142 ± 0.002 | 43.4 ± 4.4 | 21.49 / 8.20 |
| `128x128` | FC-NCA (Baseline, 0% neg. fuel) | 21,192 | 0.171 ± 0.007 | 0.260 ± 0.005 | 0.149 ± 0.003 | 40.3 ± 1.9 | 21.49 / 8.28 |
| `128x128` | **FC-NCA (Final: `lambda_dep=1.0`, 0% neg.)** | **21,192** | 0.177 ± 0.002 | 0.271 ± 0.002 | 0.157 ± 0.002 | 28.1 ± 2.5 | 21.49 / 9.76 |
| `128x128` | **FC-NCA + 8-fire (`K=6`, 0% neg.)** | **22,288** | **0.183 ± 0.003** | 0.270 ± 0.003 | 0.156 ± 0.002 | 34.0 ± 1.9 | 22.56 / 10.93 |
| `128x128` | FC-NCA + 8-fire (`K=3`, slim, 0% neg.) | 22,288 | 0.173 ± 0.003 | 0.267 ± 0.006 | 0.154 ± 0.004 | 33.6 ± 6.1 | 11.28 / 5.48 |

Zero-shot `64x64`-trained `FC-NCA (Final: lambda_dep = 1.0, tau = 1e-2)` beats full-grid (`+20.4%` PR-AUC, `+30.9%` F1), Tiled Cosine (`0.130`), Per-Pixel LN (`0.091`), Native `128x128` GroupNorm (`+22.1%` PR-AUC, `+12.0%` F1, `18/25` fires, raw `p = 0.0035`), Native `128x128` No-Norm (`+17.2%` PR-AUC, `+7.5%` F1, `17/25` fires, raw `p = 0.0126`), and post-hoc masked Unconstrained NCA (`0.152`). Removing GroupNorm on `64x64`-trained U-Net and adding train-time `R_6` reachability masking (`2D U-Net No-Norm + TT Mask`, `268,777` params) achieves the highest pooled `128x128` scores (`0.183` PR-AUC, `0.278` F1, `0.161` IoU, `1.88` ms/ex batched vs. `8.28` ms/ex for 30-substep FC-NCA), while `FC-NCA (Final)` uses `12.7x` fewer parameters, has `3x` tighter seed std, and slightly edges `No-Norm + TT Mask` on fire-level macro averages (`+0.002` PR-AUC, `p = 0.5677`; `+0.009` F1, `p = 0.6926`). On `128x128` downwind counterfactual firebreaks, unmasked Unconstrained NCA (`86.0%–96.0%`) and GN U-Net (`69.0%–74.5%`) breach sharply, whereas on all clean windows without a pre-existing day-0 spot inside the protected zone (`91/92` W2, `90/91` W3), **every** reachability-masked model and `FC-NCA (Final)` achieve exact `0.00%` breach. At matched baseline FC-NCA recall (`0.321`), weak fuel supervision cuts Re-burn FP from `40.3%` to `32.0%` (`-8.3 pp`, inside-scar PR-AUC `0.306 -> 0.329`), whereas at matched `No-Norm U-Net` recall (`0.341`), `No-Norm U-Net` retains lower Re-burn FP (`30.3%` vs. `34.2%`).

### Paired Fire-Level Statistics (FC-NCA Variants minus Baseline, `N = 25` Fires)

Scores are pooled per test fire (`N = 25` independent fires, 107 overlapping windows) and averaged over the 5 seeds before pairing. Each cell reports mean difference, 10,000-resample paired bootstrap 95% CI, and two-sided Wilcoxon signed-rank p-value (4 decimals for small values).

| Grid | Comparison | PR-AUC | F1 | IoU |
|---|---|---:|---:|---:|
| `64x64` | FC-NCA vs. 2D U-Net (AR, GN) | +0.005 [-0.006, +0.019], p = 0.6071 | +0.013 [-0.002, +0.029], p = 0.0918 | +0.008 [-0.001, +0.017], p = 0.1060 |
| `64x64` | FC-NCA vs. Unconstrained NCA | +0.013 [+0.003, +0.026], p = 0.0056 | +0.002 [-0.008, +0.014], p = 0.9308 | +0.001 [-0.006, +0.008], p = 0.9584 |
| `64x64` | FC-NCA (Base) vs. U-Net (No-Norm) | -0.032 [-0.085, +0.001], p = 0.0136 | -0.030 [-0.083, +0.003], p = 0.1886 | -0.028 [-0.080, +0.001], p = 0.1677 |
| `64x64` | FC-NCA (Final) vs. U-Net (No-Norm) | +0.012 [-0.012, +0.049], p = 0.4261 | +0.017 [-0.007, +0.053], p = 0.6612 | +0.016 [-0.004, +0.051], p = 0.7089 |
| `64x64` | FC-NCA (Final) vs. No-Norm + TT Mask | +0.002 [-0.007, +0.012], p = 1.0000 | +0.005 [-0.004, +0.015], p = 0.3392 | +0.003 [-0.003, +0.008], p = 0.3945 |
| `128x128` | FC-NCA vs. 2D U-Net (AR, GN) | +0.010 [+0.0004, +0.022], p = 0.1034 | +0.026 [+0.003, +0.049], p = 0.0370 | +0.017 [+0.003, +0.031], p = 0.0397 |
| `128x128` | FC-NCA vs. Unconstrained NCA | +0.016 [+0.004, +0.029], p = 0.0240 | -0.006 [-0.025, +0.012], p = 0.7971 | -0.003 [-0.014, +0.007], p = 0.7751 |
| `128x128` | FC-NCA vs. 2D U-Net (Tiled) | +0.022 [+0.006, +0.040], p = 0.0223 | +0.029 [+0.008, +0.050], p = 0.0086 | +0.018 [+0.006, +0.030], p = 0.0066 |
| `128x128` | FC-NCA vs. 2D U-Net (Per-Pixel LN) | +0.059 [+0.030, +0.093], p = 0.0002* | +0.046 [+0.025, +0.068], p = 0.0019 | +0.028 [+0.015, +0.041], p = 0.0016 |
| `128x128` | FC-NCA vs. 2D U-Net (Native 128 GN) | +0.014 [-0.004, +0.038], p = 0.3458 | +0.033 [+0.014, +0.052], p = 0.0047 | +0.018 [+0.008, +0.029], p = 0.0051 |
| `128x128` | FC-NCA (Final) vs. Native 128 GN | +0.015 [-0.002, +0.037], p = 0.3914 | +0.038 [+0.016, +0.060], p = 0.0035 | +0.022 [+0.009, +0.036], p = 0.0042 |
| `128x128` | FC-NCA (Final) vs. Native 128 No-Norm | +0.013 [-0.004, +0.035], p = 0.9544 | +0.023 [+0.007, +0.039], p = 0.0126 | +0.014 [+0.005, +0.024], p = 0.0126 |
| `128x128` | FC-NCA (Final) vs. No-Norm (64) | -0.004 [-0.014, +0.008], p = 0.1615 | +0.001 [-0.013, +0.017], p = 0.7103 | +0.001 [-0.007, +0.010], p = 0.7103 |
| `128x128` | FC-NCA (Final) vs. No-Norm + TT Mask | +0.002 [-0.008, +0.013], p = 0.5677 | +0.009 [-0.005, +0.025], p = 0.6926 | +0.005 [-0.003, +0.014], p = 0.7610 |

`*` denotes the single entry surviving exact unrounded Holm correction across the full 42-test table (`p_adj = 0.0068` PR-AUC, vs. degraded Per-Pixel LN U-Net). Across the 12 original core tests (`M = 12`), exact unrounded minimum Holm-adjusted `p = 0.0670` (`> 0.05`), and all comparisons against GroupNorm, Tiled, Native 128 GN, Native 128 No-Norm, 64-trained No-Norm, Train-Time Masked No-Norm U-Nets, and Unconstrained NCA remain suggestive (`p_adj >= 0.1366`).

