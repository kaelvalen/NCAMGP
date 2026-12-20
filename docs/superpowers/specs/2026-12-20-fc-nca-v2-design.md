# FC-NCA v2: Anisotropic Fuel-Constrained NCA, Partial Fuel Thinning, and Optional Spotting

Date: 2026-12-20. Approved direction: Approach A, revised after independent engineering + empirical review.

## Why

In the v1 controlled 2x2 study (`paper/FC-NCA_paper_final.pdf`), removing GroupNorm and adding train-time geodesic reachability masking (`src/models/reachability.py`) allows `U-Net (No-Norm) + train-time mask` to match or beat FC-NCA v1 across all three benchmarks while running 4.4x faster per batch on WildfireSpreadTS:

- **Simulator (`64x64` / `256x256`):** `0.855 / 0.847` (FC-NCA v1) vs. `0.897 / 0.897` (No-Norm U-Net + TT mask). Candidate causes include v1's four fixed linear filters (`Identity`, `Sobel_x`, `Sobel_y`, `Laplacian`), capacity (`15k` vs. `266k`), and receptive field; this design tests the filter/anisotropy hypothesis explicitly against a cheap `v1 + learnable 3x3 depthwise` control rather than assuming the root cause upfront.
- **Untested candidate separator (v1 Limitation 5 — prioritized experiment):** Binary reachability masking (`u > 1e-6`) only enforces zero-fuel strips (`u = 0`); it leaves positive-fuel thinned strips open, whereas `WildfireSimulator` scales fuel burn proportionally (`du = has_fire * burn_frac * u`, `src/sim/wildfire.py:333`). Whether explicit fuel-fire coupling (`du_t <= u_t`) actually beats a binary-masked U-Net under partial fuel thinning is an empirical question (FC-NCA can still leak if `r_loc * u > tau`, and U-Net may have learned partial attenuation from natural fuel heterogeneity during training). We therefore pre-register a falsification criterion and test it first on existing checkpoints.
- **WildfireSpreadTS compute:** v1 runs `K=6` heavy `128->64` passes/day (`21.5` GFLOPs, `8.28` ms/ex batched) vs. U-Net's `10.8` GFLOPs and `1.88` ms/ex. Reducing per-step MACs and evaluating `K in {3, 4, 6}` tests the accuracy-FLOPs frontier honestly (acknowledging that sequential kernel launch overhead dominates eager latency; both eager and `torch.compile` latency will be measured and reported honestly).
- **NDWS (`0.244` vs. `0.269`) and Case Study 3 spotting (`99.7%` miss):** Strict 3x3 local reach cannot cross >8 km daily jumps (45% of NDWS test chips) or 5-10 cell ember jumps. An **optional, explicitly secondary** fuel-constrained spotting add-on module addresses this without conflating spotting with the core local NCA contribution.

## Goals

1. **Primary model: Pure-surface `AnisotropicFCNCA` (`src/models/fc_nca_v2.py`, `use_spotting=False`, ~9k-14k params)** with strict architectural invariants (by construction, not empirical findings):
   - `0.00%` negative fuel (`u_{t+1} >= 0`) and `0.00%` fuel regrowth (`u_{t+1} <= u_t`) for all weights.
   - `0.00%` fuel burned in zero-fuel cells (`u_t = 0 => du_t = 0`, by construction of `du_t = r_eff * u_t`).
   - `0.00%` spontaneous ignition on fire-free grids (`f_t == 0 => f_{t+1} == 0, du_t == 0`).
   - `100.0%` containment across width 1/2/3 zero-fuel firebreaks (`spotting_active=False`).
   - Zero spatial normalization layers (`GroupNorm`/`BatchNorm`/`LayerNorm`); zero-shot spatial transfer (`64 -> 128 -> 256` synthetic; `64 -> 128` WSTS) is verified empirically rather than claimed as exact invariance.
2. **Test the root-cause hypothesis cleanly before committing compute:**
   - Compare `FC-NCA v1` (fixed 4 filters, `15.0k` params), **`FC-NCA v1 + 8 fire kernels` control** (frozen v1 bank + 8 learnable 3x3 kernels on the fire channel only, `~16.1k` params, `+1.1k`; plus optional `+8` elevation kernels `~17.2k`), and **`AnisotropicFCNCA`** (`~9.0k` params) on synthetic 1-seed smoke, reporting exact `(Params, GFLOPs)` side-by-side so capacity is never confounded with mechanism. Keep the simpler mechanism if 8 fire kernels alone close the gap.
3. **Zero-shot Partial Fuel Treatment (Thinning) generalization benchmark (prioritized first):**
   - Strictly zero-shot OOD counterfactual on clean-trained checkpoints (no model ever sees partial fuel thinning strips during training).
   - Run first on existing v1 / `No-Norm U-Net + TT mask` / `Unconstrained NCA` checkpoints, then add `AnisotropicFCNCA`.
4. **Honest accuracy-FLOPs-latency frontier on WSTS & NDWS:**
   - Target `< 10.8` GFLOPs on WSTS `128x128` (`K <= 4`, ~6.5-8.6 GFLOPs) while also evaluating `K=6` (~12.9 GFLOPs) to expose the exact reach-vs-FLOPs trade-off. Report both eager and `torch.compile` wall-clock latency honestly.
5. **Secondary optional add-on: Switchable Fuel-Constrained Spotting Module (evaluated last, with mandatory `v1 + spotting` control):**
   - Because a stride-2 encoder-decoder spotting module resembles a compact U-Net, primary paper tables always lead with the **surface-only** NCA rows (`spotting_active=False`), and spotting is presented strictly as an optional add-on module tested against **`FC-NCA v1 + spotting`** (and optionally `No-Norm U-Net + TT mask + spotting`) to attribute gains honestly.
6. **Updated 6-page IEEE manuscript (`paper/`):**
   - Lead with surface-only FC-NCA v2 + partial fuel thinning + qualitative 2D firebreak/thinning map figure (using the ~75% blank space on page 6), present spotting cleanly as an optional add-on, align Fig. 1 and Table I to the same `p_t0 = 0.25` No-Norm U-Net variant, and fill Table I/IV missing entries.

## Non-Goals

- Do not delete, overwrite, or break v1 `FuelConservingNCA`, `AgnosticScarGatedHybridNCA`, existing checkpoints under `outputs/`, or any of the 66 existing unit tests.
- Do not expand WildfireSpreadTS beyond the pinned 125-fire manifest (`configs/wsts_manifest.json`) or exceed the 8 GB VRAM budget (RTX 5060 Laptop).
- Do not re-run Misspecification Regimes A & B (Table II) unless explicitly requested; v1 `AgnosticScarGatedHybridNCA` already ranks first on both regimes.
- Do not modify `src/demo/` in this milestone.

## Anti-Goals

- Presenting a stride-2 spotting pyramid as a "pure NCA" without a `v1 + spotting` control or hiding surface-only rows.
- Claiming `0.00%` burn in zero-fuel cells as an empirical discovery (it is an algebraic invariant by definition).
- Claiming "exact zero-shot scale invariance" from removing normalization alone (padding and stride-2 downsampling produce boundary effects; verify empirically).
- Reporting eager latency as "competitive with U-Net" if kernel-launch overhead keeps sequential substeps slower.

## Approaches Considered

1. **Approach A (Chosen, refined):** Pure-surface `AnisotropicFCNCA` (validated against a `v1 + 8-fire` control) + prioritized zero-shot Partial Fuel Thinning counterfactual + optional switchable spotting add-on evaluated last with `v1 + spotting` control.
2. **Approach B (Subsumed as Stage 1A-2A):** Pure local anisotropic FC-NCA without spotting. Because our execution order completes and evaluates pure-surface + thinning first, Approach B is automatically produced as a standalone complete milestone before spotting is even touched.
3. **Approach C (Rejected as primary architecture):** Two-scale pyramid NCA as the main model, which blurs the NCA identity into a small U-Net.

## Architecture Design (`src/models/fc_nca_v2.py`)

### Shared Interface & State

Matches `FuelConservingNCA` (`step`, `rollout`, `init_hidden`, `count_parameters`):
- `static`: `(B, C_s, H, W)` or `(B, T_f, C_s, H, W)` (`C_s = 4` synthetic, `11` NDWS, `16` WSTS; channel-index agnostic).
- `fire`: `f_t` `(B, 1, H, W)` in `[0, 1]`; `fuel`: `u_t` `(B, 1, H, W)` in `[0, 1]`.
- `hidden`: `c_t` `(B, C_h, H, W)` initialized to `0`, default `C_h = 4`, contractive update `c_{t+1} = (1 - alpha) * c_t + alpha * tanh(dc)` (`alpha = 0.30`).

### 1. Control Baseline: `FuelConservingNCA` with 8 Learnable Fire Kernels (`v1 + 8-fire`)

Because v1's 4 filters (`Identity, Sobel_x, Sobel_y, Laplacian`) have rank at most 4 and cannot separate 8 individual neighbors even if made learnable, our Stage 1A control keeps v1's 4-filter bank frozen and appends **8 learnable 3x3 kernels on the fire channel only** (initialized as the 8 Moore one-hot shifts; `+72` kernel params + `+1,024` first-layer MLP weights = `~16.1k` params total, only `+1.1k` over v1). A second optional control adds 8 learnable 3x3 kernels on elevation (`~17.2k`). Exact `(Params, GFLOPs)` are always reported alongside `AnisotropicFCNCA` (`~9.0k`) so capacity and directional resolution are separated cleanly. If `v1 + 8-fire` matches `AnisotropicFCNCA`, we drop the conductance layer.

### 2. Primary Surface Core: `AnisotropicFCNCA` (`use_spotting=False`)

1. **8-Neighbor Fire Unfolding:** Fixed non-trainable `(8, 1, 3, 3)` one-hot shift bank extracts `f_nb` `(B, 8, H, W)` with zero padding on `f_t`.
2. **Local Ignition Gate & Peak Neighbor Intensity:**
   - `nb_max_f = torch.maximum(f_t, f_nb.amax(dim=1, keepdim=True))`.
   - `m_loc = (nb_max_f > tau).to(f_t.dtype)` (detached, default `tau = 1e-2`).
3. **Directional Conductance-Flux Layer:**
   - Pad `[static, u_t]` with `replicate` (1 px) and `c_t` with `constant=0.0` (1 px).
   - `Conv2d(C_s + 1 + C_h, D_cond, 3, padding=0)` + `SiLU` (`D_cond = 32`) -> `Conv2d(D_cond, 8 * H_f, 1)` (`H_f = 4` heads, bias `-1.0`).
   - Bounded positive conductance `g = 4.0 * torch.sigmoid(raw_g)` reshaped to `(B, H_f, 8, H, W)`.
   - Bilinear anisotropic neighbor flux: `phi = (g * f_nb.unsqueeze(1)).sum(dim=2)` -> `(B, H_f, H, W)`.
4. **Lightweight Depthwise Local Context:**
   - Learnable depthwise 3x3 conv (`2` filters/channel) on `[f_t, u_t, c_t]` (`replicate` for `u_t`, `zero` for `f_t, c_t`) -> `12` channels (`C_h = 4`).
5. **Compact Per-Cell Update MLP:**
   - Input `[static, f_t, u_t, c_t, nb_max_f, phi, dw_feats]` -> `1x1` conv MLP `(64, 48)` with `SiLU` -> linear head `(z_burn, z_decay, dc)` (`bias = [-2.0, -0.8, 0...]`).
   - **Parameters:** ~9.0k (synthetic), ~11.4k (NDWS), ~13.2k (WSTS).
   - **FLOPs estimate (`128x128` WSTS):** ~0.427 GFLOPs/substep (~13,036 MACs/px) -> ~6.4 GFLOPs (`K=3`, 5 days), ~8.54 GFLOPs (`K=4`, 5 days, below U-Net's `10.83`), ~12.82 GFLOPs (`K=6`, 5 days). Exact numbers verified in Stage 0 via `FlopCounterMode`.

### 3. Optional Secondary Add-On: Switchable Fuel-Constrained Spotting Module (`use_spotting=True`)

Constructed only when `use_spotting=True`, runtime-togglable via `spotting_active: bool = True`, and reusable as a standalone add-on wrapper on v1 (`v1 + spotting` control).

1. **Active-Fire Emission Gate:** `e_0 = f_t * torch.sigmoid(emit_proj([static, f_t, u_t]))` (`C_spot = 16`). Strictly `0` wherever `f_t == 0`.
2. **Measured Finite-Support Cone (parameter-free, configurable `pyramid_levels = L`):**
   - `sup_0 = (f_t > tau).to(f_t.dtype)` downsampled `L` times via `avg_pool2d(3, stride=2, padding=1)` and upsampled back with `F.interpolate(..., size=prev_hw, mode="bilinear")` + `3x3` average blur **at every upsample level**; `support_mask = (sup_out > 1e-6).to(f_t.dtype)`.
   - Empirically verified Chebyshev radii (re-checked in Stage 0 on **both `64x64` and `128x128`**): `L=3` -> radius **20 cells** (`1,004` cells; transport pyramid structural support is `29`, clipped to `20` by `support_mask`); `L=4` -> radius **37 cells** on `128x128` (`2,904` cells), and on `64x64` NDWS chips hits the border at radius **31** from center (`2,586` cells, **63% of the chip** — near-global reach, while still not exceeding 32 km from center). Never claim `L=4` "covers >32 km jumps"; report this geometry explicitly and always pair NDWS spotting with the `v1 + spotting` control.
3. **Bias-Free FiLM-Modulated Transport Pyramid (No Norm, No Full-Res Skip):**
   - `L` encoder levels (`Conv2d(16, 16, 3, stride=2, padding=1, bias=False)` + `SiLU` + multiplicative FiLM `1 + tanh(film_l(static_l))`), bottleneck (`Conv2d(16, 16, 3, padding=1, bias=False)` + `SiLU`), and `L` decoder levels (bilinear upsample + coarse skip connections at levels `l >= 1` only — no full-res `e_0` skip).
   - **Parameters:** at `L=3`, the 7 bias-free `16->16` 3x3 convs (`16,128`) plus emit/FiLM/head total **~16.5k** (synthetic), **~17.0k** (NDWS), **~17.3k** (WSTS); total `v2 + spotting` is **~26-31k** (~8-10x smaller than 268k U-Net; ~30-35k at `L=4`).
4. **Anti-Runaway, Non-Local-Only Spotting Head:**
   - Smooth transport energy `e_norm = (torch.sqrt(transport_out.pow(2).mean(dim=1, keepdim=True) + 1e-12) - 1e-6).clamp_min(0.0)` (`0` wherever `transport_out == 0`).
   - `spot_head([transport_out, static, u_t])` (`1x1` conv) initialized with **`weight = 0` (`nn.init.zeros_`) and `bias = -7.0`** (`sigmoid(-7.0) = 9.1e-4` uniformly everywhere at init with zero Kaiming logit tail above `tau`, ensuring `s_0 * u_max < tau / 10 = 1e-3` while retaining `O(1)` bias/weight gradients over the cone).
   - `s_t = (1.0 - m_loc) * support_mask * torch.tanh(e_norm) * torch.sigmoid(spot_logits)`.
   - Because `lambda_spot = 0.0` can let `spot_head.bias` drift above `tau` during multi-step training (turning diffuse risk haze into next-day `m_loc = 1` spread on WSTS or step-2 spread on Synthetic Spotting), Stage 2B always scans `lambda_spot in {0.0, 1e-3, 1e-2}` and logs spotting-triggered cell counts on validation.
   - Runs at `spotting_every = 1` (synthetic spotting) or `spotting_every = K` (once per day on NDWS/WSTS).

### 4. Unified Fuel-Conservation Update Layer

```python
r_loc = torch.sigmoid(z_burn)
delta_t = torch.sigmoid(z_decay)
a_t = m_loc * r_loc
r_eff = a_t + (1.0 - a_t) * s_t          # s_t == 0 when spotting_active=False
u_safe = fuel.clamp_min(0.0)
du_t = r_eff * u_safe                    # invariant: 0 <= du_t <= u_safe; du_t == 0 if u_safe == 0
u_next = (u_safe - du_t).clamp_min(0.0)  # invariant: 0 <= u_next <= u_safe
f_next = ((1.0 - delta_t) * fire + du_t).clamp(0.0, 1.0)
c_next = (1.0 - hidden_alpha) * hidden + hidden_alpha * torch.tanh(delta_c)
```

## Experimental Protocol & Execution Order

All new scripts live in `src/experiments/fc_nca_v2_benchmark.py` (unit tests in `tests/test_fc_nca_v2.py`), and all new artifacts write strictly under `outputs/fc_nca_v2/`.

### Split Provenance & Leakage Rules

- **Synthetic:** `train` (256 eps, offset 1000), `val` (40 eps, offset 5000), `test` (48 eps, offset 9000); Case Study 2 firebreaks & Partial Fuel Thinning (16 eps, zero-shot from clean checkpoints — no model sees thinned strips during training).
- **NDWS (`TheRootOf3/next-day-wildfire-spread`):** `train.zarr.zip` (14,979 chips, training), `eval.zarr.zip` (1,877 chips, **validation split** used strictly for hyperparameter & threshold selection), `test.zarr.zip` (1,689 chips, **held-out test split**, never used for tuning).
- **WildfireSpreadTS:** `2018-2019` train (632 windows), `2021` **validation split** (129 windows, used strictly for `K`, `lambda_spot`, and threshold selection), `2020` **held-out test split** (25 fires, 107 windows).

### Exact Protocols for New Benchmarks

1. **Zero-Shot Partial Fuel Treatment (Thinning) Generalization Test (Pre-Registered Statistical Criterion):**
   - Strictly zero-shot on clean-trained synthetic checkpoints (`FC-NCA v1`, `FC-NCA v2`, `No-Norm U-Net + TT mask`, `Unconstrained NCA`). While models see natural spatial fuel heterogeneity during training, **no model ever sees mid-rollout thinned strip interventions** (`u <- r * u`).
   - **Intervention state at `t = 8` (Primary vs. Secondary):**
     - *Primary (isolated strip physics, Protocol B):* At `t = 8`, force `(f_8, u_8)` to exact ground-truth simulator state before applying multiplicative strip thinning `u_8 <- r * u_8` (so early rollout drift between models does not leak into strip attenuation). For NCAs, hidden state `c_8` is initialized via a teacher-forced pass over GT `(f_0..f_7, u_0..u_7)`. For `No-Norm U-Net + TT mask`, the reachability mask at `t = 8` onward is computed on the thinned `u_8`. Then all models roll out freely over `t = 9..36`.
     - *Secondary (end-to-end free rollout, Protocol A):* Also report free rollout from `t = 0` with thinning applied to each model's own state at `t = 8` (matching Case Study 2's zero-fuel protocol) as supplementary diagnostic.
   - **Pre-registered statistical falsification criterion (applied identically to v1 and v2):**
     - *Primary test:* For each scenario `i in 1..16`, average the GT-normalized burned-area error `err_i(r) = |burned_behind_pred_i(r) - burned_behind_gt_i(r)| / max(burned_behind_gt_i(1.00), 1.0)` across **`r in {0.20, 0.30, 0.40, 0.50, 1.00}`** (including `r = 1.00` so an under-predicting/silent model pays a full `1.0` penalty there). Compare `FC-NCA` vs. `U-Net (No-Norm) + TT mask` using a one-sided paired Wilcoxon signed-rank test over `N = 16` scenarios (`alpha = 0.05`).
     - *Support condition (BOTH required):* (i) FC-NCA achieves significantly lower per-scenario error (`one-sided Wilcoxon p < 0.05`) **AND** (ii) FC-NCA achieves higher mean post-barrier IoU across `r in {0.20, 0.30, 0.40, 0.50}` (preventing an under-spreading model from winning on error alone).
     - *Falsification condition:* Either condition fails (`p >= 0.05`, U-Net has equal/lower error, or U-Net has equal/higher post-barrier IoU).
     - *Scope interpretation:* If v1 fails the criterion while v2 passes, the finding is explicitly framed as a **v2 anisotropic-coupling effect**, not generic fuel coupling.
   - **Geometry & exact CUDA micro GT anchors (`width = 3`, `t = 8`, seeds `30000..30015`, `device = cuda` RNG matching `clamp_ablation.py`):**
     Strip fuel is thinned multiplicatively (`u <- r * u`) for `r in {0.0, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00}` (strip placed 3.5 cells ahead of the front already has `f = 0` at `t = 8`). Confirmed in `src/sim/wildfire.py:333` (`du = has_fire * burn_frac * u`) and empirically measured on `WildfireSimulator` (`width = 3`, `cuda` RNG):
     - `r = 1.00`: `att_micro_gt = 1.000` (0/16 contained)
     - `r = 0.70`: `att_micro_gt = 0.852` (0/16 contained)
     - `r = 0.50`: `att_micro_gt = 0.639` (1/16 contained)
     - `r = 0.40`: `att_micro_gt = 0.419` (2/16 contained)
     - `r = 0.30`: `att_micro_gt = 0.124` (11/16 contained)
     - `r = 0.20`: `att_micro_gt = 0.000` (16/16 contained while all positive-fuel strip cells remain above `1e-6`: median `0.134`, min `0.067`, with 62/4,099 natural bare cells at `0`, leaving binary reachability masks open on every burnable strip cell)
     - `r = 0.00`: `att_micro_gt = 0.000` (16/16 contained, full firebreak)
   - **Secondary metrics (reported per `r`, never averaged alone without containment):**
     - **Pooled (micro) attenuation ratio:** `att_micro(r) = sum_i burned_behind_i(r) / sum_i burned_behind_i(1.00)`, scored against `att_micro_gt(r)` via micro MAE.
     - **Post-barrier IoU per `r` alongside `contained k/16`:** active-fire IoU behind the strip over steps `t = 9..36` (`fire_threshold = 0.15`), with exact empty-empty match defined as `IoU = 1.0` (matching `compute_fire_mask_metrics`), always printed per `r` with `contained k/16` so silent models cannot disguise themselves via empty-empty IoU at `r <= 0.20`.
     - **In-strip fuel-consumption MAE:** `|du_strip_pred - du_strip_gt|` inside the thinned strip over steps `t = 9..36`.
2. **Synthetic Spotting Benchmark (Secondary, Stage 2B):**
   - `WildfireSimulator` with `enable_spotting=True, spotting_rate=0.04` (matching Case Study 3): 128 train (**`seed_offset = 60000`**, strictly disjoint from Case Study 2's `30000..30015`), 20 val (`seed_offset = 65000`), 20 Case Study 3 test (`seed_offset = 40000`), 32 steps.
   - Metrics: full-grid **PR-AUC**, **non-local downwind spot-fire PR-AUC** (cells outside local 3x3 cone of prior fire), validation-tuned **F1 / IoU**, and fuel violations.
   - Baselines (3 seeds): `FC-NCA v2 (surface)`, `FC-NCA v2 (+spotting, L=3)`, `FC-NCA v1 (+spotting, L=3)` control, and unmasked `No-Norm U-Net`.

### Staged Execution Order (Highest-Signal First, Think First, Train Once)

1. **Stage 0 — Invariants, Measurements & Simulator Checks (~1 min):**
   - Unit tests verifying:
     1. Algebraic invariants (`neg_fuel == 0`, `fuel_inc == 0`, empty-map zero output, zero-fuel cell `du == 0`, `100%` firebreak containment with `spotting_active=False`).
     2. **Measured cone radius** for `L in {3, 4, 5}` on both `64x64` and `128x128` (confirming `L=3 -> 20` on both, `L=4 -> 31` on `64x64` and `37` on `128x128`).
     3. **Initial spotting anti-runaway test:** with `weight = 0, bias = -7.0`, after steps 1 and 2, verify BOTH that newly ignited cell count (`f > tau`) with `spotting_active=True` matches `spotting_active=False` AND that `max |f_on - f_off| < tau / 10 = 1e-3` (catching sub-threshold haze as well).
     4. **FLOPs & latency table by `K`:** exact `FlopCounterMode` GFLOPs + eager and `torch.compile` latency (`b=1` and `b=16`, bf16 on RTX 5060) for `v1`, `v1 + 8-fire`, `v2 surface`, and `v2 + spotting` across `K in {3, 4, 6}` (WSTS) and `K in {4, 8}` (NDWS).
     5. Non-zero finite gradients through every parameter and arbitrary grid sizes including **non-divisible sizes** (`64, 80, 96, 100, 128, 256`).
2. **Stage 1A — Thinning Generalization Check + 3-Seed Synthetic Root-Cause Control (~5-8 min):**
   - **First:** Run the zero-shot Partial Fuel Thinning sweep (Protocol B primary + Protocol A secondary) immediately on existing v1 checkpoints (`FC-NCA v1`, `No-Norm U-Net + TT mask`, `Unconstrained NCA`) under the pre-registered statistical criterion (~30 seconds).
   - **Second (3 seeds: `42, 43, 44` synthetic, `p_t0=0.25, tau=1e-2`):** Train `FC-NCA v1 + 8-fire` (`~16.1k` params, frozen v1 bank + 8 learnable fire kernels) and `AnisotropicFCNCA` (`~9.0k` params) across all 3 seeds (rather than deciding on a single noisy seed) and compare against v1 (`0.855 ± 0.005`, `15.0k`) and `No-Norm U-Net + TT mask` (`0.897 ± 0.005`, `266k`). Select the winning surface core from 3-seed mean ± std + Params/GFLOPs before launching Stage 1B satellite runs.
3. **Stage 1B — Surface-Only Satellite Calibration (Seed 42, Val Splits Only):**
   - NDWS validation (`eval.zarr.zip`): surface-only v2 at `K=8` and `K=4`.
   - WSTS validation (`2021`): surface-only v2 at `K in {3, 4, 6}` (`lambda_dep=1.0`) to map the exact accuracy-vs-FLOPs curve and pick slim `K* in {3, 4}`.
4. **Stage 2A — Full Multi-Seed Surface Core + Thinning (Standalone Paper-Ready Milestone):**
   - Synthetic (3 seeds: `42, 43, 44`): winning surface architecture on `64x64`, zero-shot `128x128` & `256x256`, width 1/2/3 zero-fuel firebreaks, and zero-shot Partial Fuel Thinning sweep.
   - NDWS (3 seeds): surface-only v2 at `K=8` and `K=4` (`test.zarr.zip`).
   - WSTS (5 seeds: `42..46`): surface-only v2 at `K=6` and `K=K*` (`64x64`, `128x128`, fire-level Wilcoxon + Holm `N=25`, re-burn FP, downwind firebreaks, eager & compiled latency).
5. **Stage 2B — Optional Spotting Add-On Module (Evaluated Last, With `v1 + spotting` Control):**
   - 1-seed validation calibration of `lambda_spot in {0.0, 1e-3, 1e-2}` -> multi-seed on Synthetic Spotting (`L=3`, 3 seeds), NDWS (`K=4, L=4`, 3 seeds), and WSTS (`K=K*, L=3`, 5 seeds, testing `spotting_active=False` and `True` on firebreaks), always paired with the **`FC-NCA v1 + spotting` control** to isolate whether gains belong to the pyramid alone or to `v2 + spotting`.
6. **Stage 3 — Paper & Figures Update:**
   - Update 300-DPI figures (`fig1` aligned with Table I's `p_t0 = 0.25` No-Norm U-Net, `fig4`, plus a new compact qualitative 2D firebreak + partial-thinning map figure using page 6's free space).
   - Update `fc_nca_paper.tex` (lead with surface core + thinning, spotting strictly as optional add-on, honest FLOPs + latency), fill Table I/IV dashes, and recompile `FC-NCA_paper_final.pdf`, `FC-NCA_paper_final.docx`, and `fc_nca_paper_latex.zip` within 6 IEEE pages.

## Left to the Builder

- Exact tensor contraction (`einsum` vs. broadcast multiply-sum) for the 8-neighbor conductance layer.
- Batch-size adjustment if peak BF16 VRAM approaches 6 GB during 16-step BPTT.
- Exact colormap and subplot spacing for the qualitative firebreak + partial-thinning figure.
