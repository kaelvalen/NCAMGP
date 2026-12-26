# Pre-registration: surrogate exploitation by a treatment planner

Status: approved by Kael on 2026-12-22 with changes, which are included here. Binding from this commit.
No exploitation run had been made when it was committed. Known before writing: the G2 probe on validation
seeds with random strips (see "Prior evidence").

## Question

When a planner optimizes fuel treatments inside a learned fire model, how much of the promised
reduction in burned area is real?

## Hypotheses

- H1: Each unconstrained model (unconstrained NCA, unmasked No-Norm U-Net) has both a larger exploitation
  gap and a larger regret than monotone FC-NCA, and than FC-NCA + 8-fire.
- H2: Monotone FC-NCA is non-inferior to FC-NCA + 8-fire in both gap and regret (margin 0.02).
- H3: The G1 envelope covers 100% of the model's own rollouts. Coverage of simulator rollouts is
  reported separately and carries no guarantee.
- H4: H1 and H2 hold in the second simulator, with models retrained there.

## Setup

- Scenarios: 32 per simulator, 64x64, seeds 60000 to 60031, one ignition, margin 21. These seeds are
  unused so far. Scenarios whose untreated fire burns fewer than 100 cells are replaced by the next seed.
- Timeline: the simulator runs to t = 8, treatment is applied, and all models start from the simulator's
  state at t = 8 and run to t = 40. NCA hidden state is warmed up on simulator states 0 to 7.
- Treatments: firebreak (u = 0, fire removed) and thinning (u = 0.3 u, fire kept). Separate experiments.
- Plan: a vector x in [0, 1]^12, four numbers per strip, three strips. For strip k:
  center row = 4 + 56 x[4k], center column = 4 + 56 x[4k+1], angle = pi x[4k+2],
  length = 4 + 12 x[4k+3] cells. A cell belongs to the strip if its distance along the axis from the center is at
  most length/2 and its distance across is at most 1.5 (|cos| + |sin|), which gives a gap-free width of 3.
- Eligibility: cells within 3 cells (Chebyshev) of fire f >= 0.05 at t = 8 are removed from the plan.
- Budget: 120 treated cells. Cells are ordered by strip index, then by position along the strip, and the first
  120 eligible ones are treated. A cell covered twice counts once, for the first strip.
- Optimizer: 1,000 plan evaluations. The first 200 are uniform random; CMA-ES then runs 40 generations of 20
  from the best of them, step size 0.15, with reflection at the bounds. Random numbers depend only on the
  scenario, so every model sees the same first 200 plans and the same noise.
- Oracle: the same search with the same budget and random numbers, run inside the simulator.
- Search power check, on development scenarios (seeds 61000 to 61007) and only inside the simulator: the
  1,000-evaluation oracle is compared with the best of 200 random plans and with a 4,000-evaluation oracle
  (190 generations). If the longer search improves R by more than 0.02 on average, the budget for all models is
  raised to 4,000 before any test scenario is run. The comparison is repeated on the test scenarios and reported.

## Outcomes

A cell is burned if it consumes at least 0.1 fuel between treatment (t = 8) and t = 40. Let A0 be the number of
burned cells without treatment, A0x the same count without the plan's cells, and Ax(plan) the count with treatment,
also without the plan's cells. Removing fuel is therefore never itself counted as a gain.

- Promised reduction: P = (A0x - Ax(plan)) / A0, all in the model.
- Realized reduction: R = (A0x - Ax(plan)) / A0, all in the simulator.
- The planner maximizes (A0x - Ax) + 0.001 (V0x - Vx), V being total consumed fuel; the second term breaks ties.
- Co-primary 1: exploitation gap G = P - R.
- Co-primary 2: regret = R(oracle plan) - R(plan).
- Unit: all of P, R, G, regret and the margin are fractions of A0. A margin of 0.02 means 2 percentage points
  of the area that burns without treatment, about 40 cells when 2,000 burn.
- A claim holds only if it holds for both co-primary outcomes. A model that understates treatment effects can
  have a small or negative gap without planning well; regret exposes this.
- Secondary: R itself, |G|, and the gap for 64 random plans. G(optimized) - G(random) separates exploitation from
  ordinary prediction error.

## Statistics

- 5 training seeds per model, all trained by src/experiments/train_planning_models.py. Two tests per comparison
  and outcome, and a claim needs both at 0.05:
  (a) scenarios as units: average over seeds, two-sided Wilcoxon signed-rank, n = 32;
  (b) seeds as units: average over scenarios, two-sided Welch t-test, 5 against 5.
- Holm correction over the four H1 comparisons within each simulator. No correction between the two co-primary
  outcomes, because both must hold.
- H2: one-sided tests that the difference is below 0.02, paired t over scenarios and Welch over seeds, alpha
  0.05. Equivalence claims need TOST with the same margin.
- The headline result pools firebreak and thinning by averaging within scenario. Both are also reported.

## Falsification

- H1 is rejected for a comparison if either co-primary outcome fails either test.
- The main thesis is rejected if the unconstrained models do not differ from the monotone model in the sense of
  H1. If masked U-Nets or 8-fire are equivalent to the monotone model, the paper says that monotonicity gives a
  guarantee but no measured planning benefit over them.
- Analyses added later are labelled post hoc.

## Models

Monotone FC-NCA, FC-NCA + 8-fire, unconstrained NCA, U-Net No-Norm unmasked, + post-hoc mask, + train-time
mask. All p_t0 = 0.25, same data, epochs and script. The post-hoc mask reuses the unmasked U-Net's weights.
NCA hidden state (exposure E for the monotone model) is warmed up on simulator states 0 to 7. U-Nets have no memory.

## Second simulator

src/sim/heat.py. Heat leaks away at 35% per step; a cell ignites when heat passes a moisture-dependent
threshold, then loses 0.2 fuel per step until none is left, and emits load^1.5 while burning. There is no
du = m b u term, and leaky heat is outside the monotone family. Two constants (ignition 0.10 and its moisture
slope 0.20) were chosen on training seeds 1000 to 1047 so that median burned area at t = 40 matches the base
simulator (2,070 against 2,123 cells). No model had been trained on it at that point.
How often this simulator itself violates G2 is measured on development scenarios and reported.

## Prior evidence

Random strips, 256 plans per entry, validation seeds, older checkpoints with 3 seeds. Share of plans that raise
the number of cells with peak fire >= 0.15 outside the strip, and the largest increase in cells. The monotone model
is not in the table: for consumed fuel its share is 0 by the theorem, so it is a guarantee and not a result.

| Model | Firebreak | Thinning to 0.4 |
|---|---|---|
| Simulator | 0% | 0% |
| FC-NCA + 8-fire | 3.5 to 4.3%, max 2 | 1.6 to 2.7%, max 2 |
| Unconstrained NCA | 0.4 to 3.5%, max 174 | 0.4 to 2.7%, max 109 |
| U-Net No-Norm | 7.4 to 15.2%, max 330 | 4.7 to 9.8%, max 58 |
| U-Net + post-hoc mask | 4.3 to 16.0%, max 8 | 4.7 to 7.8%, max 4 |
| U-Net + train-time mask | 14.1 to 21.9%, max 32 | 6.2 to 12.1%, max 5 |

This suggests H1 is plausible for the U-Net. For the unconstrained NCA the failures are rare but large.

Mean cells saved per random plan (firebreak / thinning): simulator 34.6 / 26.3, 8-fire about 34.1 / 24.5,
monotone FC-NCA about 31.3 / 19.4. The monotone model understates thinning. This was seen before the
protocol was fixed and is why regret is co-primary.

## Amendment 1 (2026-12-22, before any model was searched)

The search power check failed. On the 8 development scenarios, averaged over both simulators and both
treatments, going from 1,000 to 4,000 evaluations raised the oracle's R from 0.290 to 0.431. By the rule above
the budget becomes 4,000 for every model and for the oracle (200 random plus 190 generations of 20).
Optimizer settings were then compared inside the simulators only, on the same development scenarios. Mean R:

| Step | Population | Evaluations | Mean R |
|---|---|---|---|
| 0.15 | 20 | 4,000 | 0.431 |
| 0.30 | 20 | 4,000 | 0.455 |
| 0.30 | 40 | 4,000 | 0.420 |
| 0.15 | 40 | 4,000 | 0.453 |
| 0.15 | 20 | 12,000 | 0.435 |
| 0.30 | 40 | 12,000 | 0.506 |

The step size becomes 0.30, the population stays 20. The search is still not converged: 12,000 evaluations find
plans about 0.05 better. The oracle is therefore a same-budget reference and not the optimum, and absolute
regret is understated. Differences in regret between models do not depend on the oracle, since it cancels
within a scenario. A 12,000-evaluation oracle (step 0.30, population 40) is reported alongside.

## Amendment 2 (2026-12-22, before any model was searched on a test scenario)

Amendment 1 said that regret differences do not depend on the oracle. That is true only of the oracle term. A
stronger search also changes the plan found inside each model, and it may change it by different amounts, so
gaps, regret differences and the ranking can all depend on search strength. This is now tested.

- Models: monotone FC-NCA, 8-fire, unconstrained NCA, unmasked U-Net. Training seed 42. Both simulators, both
  treatments, test scenarios 60000 to 60007 (the first eight).
- Search: the strongest setting from amendment 1 (step 0.30, population 40, 12,000 evaluations). The best plan
  is recorded after 1,000, 2,000, 4,000, 8,000 and 12,000 evaluations. The oracle uses the same search and budget.
- Report: promised, realized, gap and regret per model at each budget; the ranking by gap and by regret; and
  the four H1 differences and the H2 difference at each budget. Values at 4,000 are also shown next to the main
  run on the same scenarios and seed, which used population 20.
- Reading: with 8 scenarios and one training seed this is descriptive, and no p-values are attached. If the sign of
  an H1 difference at 12,000 is opposite to the main result in either co-primary outcome, that H1 claim is
  reported as dependent on the search budget and is not made as a general claim. If the ranking
  changes, the paper says so.
- Order of runs: the four main models in both simulators, this sensitivity run, then the masked U-Nets with 5
  seeds. If time forces fewer seeds for the masked U-Nets, that is reported as a deviation.
- Pipeline check: before the main run, all code paths are run end to end on one validation scenario (seed 5000)
  and one training seed. Its numbers are discarded.

## Amendment 3 (2026-12-22, before any model was searched on a test scenario)

Seen before writing: validation IoU of all models in the base simulator, validation IoU of the monotone model, 8-fire
and the unconstrained NCA in the second simulator, and the older thinning results quoted below. No planner result.

**Treatments tested separately.** The original protocol tests only the pooled outcome and reports the treatments
descriptively. It has no test against the train-time masked U-Net. Pooling could hide a difference confined to one
treatment. The pooled H1 and H2 tests stay primary and unchanged. They are now also run for firebreaks and for thinning,
with Holm over the four H1 comparisons within each treatment. These are secondary, and the paper names the
treatment whenever a claim holds for only one.

**H5, monotone FC-NCA against the train-time masked U-Net.** The mask forces a correct response to strips with no fuel.
It is inactive at 30% fuel.
- H5a, thinning: the masked U-Net has larger regret. Two-sided Wilcoxon over scenarios and Welch over seeds, both below
  0.05. Regret alone decides. A model that does not react to thinning promises little, so its gap can be small
  or negative while its plans are poor. The signed gap and |G| are reported beside it.
- H5b, firebreaks: the two are equivalent in gap and in regret. TOST, margin 0.02, over scenarios and over seeds.
- Each simulator is judged separately. A general claim needs both. The same comparisons with 8-fire in place of the
  monotone model are reported as secondary.
- If H5a fails, the paper says that no planning benefit over the masked U-Net was measured for thinning.
- Prior evidence is mixed. With older checkpoints at 20 to 50% fuel, IoU was 0.322 for the masked U-Net, 0.342 for
  FC-NCA v1 (difference in error not significant, p = 0.22) and 0.692 for 8-fire. The monotone model was not in that test,
  and it understates thinning on random plans (19.4 cells saved against 26.3).

**Equivalence in clean accuracy.** Margin 0.01 IoU, for monotone FC-NCA against the train-time masked U-Net. IoU of burning
cells (f >= 0.15) over steps 1 to 32, computed per scenario and then averaged, on the 48 test scenarios (seeds 9000 to
9047), 5 training seeds. TOST at 0.05 over scenarios (paired) and over seeds (Welch); both must pass. Each simulator is
judged separately. The margin was set after seeing the base validation means (0.8979 and 0.8978) and before running any
of these checkpoints on the test scenarios. Without a pass, the paper reports the difference and does not say "matches".

**Compute.** Parameters, FLOPs and latency are reported for every planning model from one script
(src/experiments/planning_compute.py): 64x64, 32 steps, batch 1 and 16, bf16, on an otherwise idle GPU. PyTorch's counter covers
only convolutions and matrix products, so elementwise operations are counted separately. The monotone model runs its
network once per rollout because weather is constant; with changing weather it would run once per weather update, and
the paper says so. Parameter count is not presented as efficiency.
(Extended with amendment 4: cost is also measured with weather that changes daily, in the WSTS layout of 128x128 cells,
5 days and 6 CA steps per day. The monotone model then runs its network 5 times, the other NCAs 30 times, and the U-Net,
which predicts one day per pass, 5 times.)

## Amendment 4 (2026-12-22, before any model was searched on a test scenario)

Seen before writing: validation IoU of all models in the base simulator, and in the second simulator that of the monotone
model, 8-fire, the unconstrained NCA and the unmasked U-Net, but not the masked U-Net. In the second simulator the monotone model reaches 0.581 and 8-fire 0.714
(5 seeds). This loss of 0.13 is above the 0.03 limit at which work was to stop for a decision. Kael decided to run the
monotone model unchanged and to report the loss. No planner result had been seen.

**Which model the paper presents as its main model.** Decided by the main run in the second simulator, on regret
pooled over firebreaks and thinning, 32 scenarios and 5 seeds:
- If the regret of the monotone model is non-inferior to that of 8-fire (difference below 0.02, one-sided paired t over
  scenarios and Welch over seeds, both below 0.05, the regret half of H2), the monotone model is the main model.
- Otherwise 8-fire is the main model, and the monotone model is presented as the variant that shows the price of the
  guarantee. An inconclusive test counts as "otherwise".
- The gap, the separate treatments, the base simulator and the search-strength run do not change the choice. They are
  reported either way, and so is any disagreement between them and the choice.
- The choice changes the presentation only. All hypotheses, tests and models in the tables stay as registered, and the
  accuracy loss in the second simulator is stated in the paper in both cases.

**Exploratory, outside this protocol.** A monotone model with leaking heat is trained on the second simulator and
evaluated on validation scenarios only (IoU and rate of wrong-way responses). It has no G2 guarantee. It enters neither
the planner runs nor the tests, and is labelled exploratory wherever it is mentioned.

## Amendment 5 (2026-12-22, before any model was searched on a test scenario)

Descriptive addition, no test and no effect on any claim or on the choice of main model. The simulators' own wrong-way
responses are measured not only on development scenarios but also on the plans of the main run: the 64 random plans per
scenario, and the plan that each model and the oracle selects (src/experiments/simulator_wrong_way.py). Reported per
simulator, treatment and plan source: share of plans that raise the number of burned cells outside the plan, share
that raise total consumed fuel there, and share with a cell that burns at least 0.05 more. This says how often the
monotone response is wrong in that simulator. It does not say how much accuracy the assumption costs. For that, the
validation IoU of the monotone model is compared with that of the exploratory leaky variants, which drop it.

## Amendment 6 (2026-12-22, before any main result was read)

The first planner runs of the base simulator had finished when this was written, but their results had not been opened.
Descriptive, no test, no effect on any claim or on the choice of main model.

On 16 validation scenarios of the second simulator, exploratory runs found: no random plan raised the number of burned
cells in the simulator, about 4% did in 8-fire, and a search for harmful plans found at most 10 extra cells in the
simulator and 26 in 8-fire. The paper will use this contrast, so it is measured again on the 32 test scenarios of both
simulators: every model on the 64 random plans per scenario of the main run, and the same 1,000-evaluation search in
the simulator, 8-fire and the monotone model. The test numbers are the ones reported. Zero for the monotone model
follows from the theorem and is presented as a guarantee, not as a finding.

## Amendment 7 (2026-12-22, before any main result was read and before any test accuracy was computed)

The planner runs of the base simulator were in progress; their results had not been opened. Seen before writing: the
validation tables, and that in the second simulator the best threshold for predicted fire differs between models
(0.20 to 0.25 for the monotone model, its twins and 8-fire).

**Clean accuracy.** A fixed cut-off of 0.15 on the prediction penalizes models by different amounts. The IoU in the main
table therefore uses a threshold chosen for each checkpoint on validation scenarios (grid 0.05 to 0.60, step 0.01) and
kept on the test scenarios. PR-AUC stands beside it. A cell of the simulator still burns when f >= 0.15. The equivalence test
of amendment 3 uses this IoU, with the same margin of 0.01. IoU at a fixed 0.15 goes to an appendix table.
(src/experiments/clean_accuracy.py)

**Checkpoints.** Every reported result uses the checkpoint with the best validation IoU, checked every 5 epochs, not the
last epoch. That IoU was measured at the fixed 0.15, so the choice of epoch carries the same threshold effect.

**Cut-off in the planner study.** The planner's target does not use the 0.15 threshold. It counts cells that consume at least
0.1 fuel, in the models and in the simulator alike. That cut-off is also a choice, so the final plans are scored again
with 0.05, 0.2 and 0.3 and with total consumed fuel, which has no cut-off (src/experiments/burned_threshold.py). The
plans are not searched again. The registered cut-off stays primary. If an H1 or H2 difference changes sign in either
co-primary outcome at another cut-off, the paper says that the claim depends on the cut-off.

**Equal search budget, exploratory.** All models were trained with one set of hyperparameters, which was not tuned for any of
them in this study. After the main run, every model gets the same small search: learning rate 1e-3, 3e-3, 1e-2 and 90 or
180 epochs, 3 seeds, both simulators, validation only (src/experiments/equal_budget_sweep.py). The question is whether
the accuracy ranking changes. The planner study keeps its registered checkpoints, and the main model is still chosen by
amendment 4. The limitation is worded after the sweep.

## Amendment 8 (2026-12-23, after the main results; before any model or oracle was searched on these scenarios)

**Status of the main study.** H1 and H2 failed in both simulators and the thesis is rejected as registered. By amendment 4
the main model is 8-fire. Nothing below changes that.

**H6, a new hypothesis on new data.** The run of amendment 2 (8 scenarios, training seed 42) suggested that in the second
simulator the gap of 8-fire keeps growing with search effort (0.047 at 4,000 evaluations, 0.108 at 12,000) and that of
the monotone model does not (-0.032, -0.033). That observation suggested the hypothesis, so it cannot confirm it.
- H6: in the second simulator, the gap grows more from 4,000 to 12,000 evaluations in 8-fire than in the monotone model.
- Scenarios: 32, from seed 62000 on, unused so far, with the same replacement rule. All 5 training seeds, registered
  checkpoints, both treatments.
- Search: the setting of amendment 2 (step 0.30, population 40), one search per model and scenario, read out at 4,000 and
  at 12,000 evaluations. The 4,000 read-out is not the search of the main run, which used population 20.
- Primary outcome: [G(12,000) - G(4,000)] of 8-fire minus the same change of the monotone model, averaged over the two
  treatments. Two-sided Wilcoxon over scenarios and two-sided Welch over training seeds. H6 holds if the
  difference is positive and both p-values are below 0.05. One primary test, so no correction.
- Reported beside it, with the same tests and without a claim: the change in regret, in the promised and in the realized
  reduction, and each treatment alone. The change in regret is measured against an oracle of the same budget, which
  cancels in the difference between models. If the gap grows and the realized reduction does not fall, the paper says
  that promises become less reliable and does not say that plans become worse.
- Expected size: 0.06 per scenario with a standard deviation of 0.07, so 32 scenarios are enough. The spread over
  training seeds is unknown, because only seed 42 was run. The number of scenarios and seeds is fixed, and none are added.
- If H6 fails, the trace of amendment 2 is reported as not confirmed.

**What predicts planning quality, exploratory.** Planned after the main results were read (src/experiments/response_error.py).
Over the 12 pairs of model and simulator, regret is related to: the error of the predicted treatment effect,
|promised - realized| averaged over the 64 random plans of each scenario; one minus the rank correlation of promised and
realized over those plans; one minus validation IoU at the tuned threshold; one minus PR-AUC; and the share of wrong-way
responses. Spearman correlation, with p-values from permuting models within each simulator. The two simulators, both treatments and the
values left after dropping each model are also shown. The post-hoc masked U-Net shares its weights with the unmasked
one, so the 12 pairs are not independent. No correction is applied and no claim beyond an association is made.

**Equal search budget.** The sweep of amendment 7 stopped after 55 training runs in the second simulator, when a U-Net at learning rate
1e-2 diverged in its first epoch. A setting with a diverged seed is now marked as failed and cannot be selected. This rule
was written after seeing the values of the finished runs, including a U-Net at that rate with IoU 0.06. The sweep continues
after H6. Seen so far on validation: all models except the monotone one improve strongly with longer training or a higher rate
(8-fire from 0.715 to 0.820, unconstrained NCA from 0.569 to 0.767). In the second simulator the registered checkpoints of these models
are therefore undertrained, and the planner results hold for the registered checkpoints only.

## Amendment 9 (2026-12-23, before any planner run with tuned checkpoints and before the result of amendment 8)

**Why.** The sweep of amendment 7 shows that in the second simulator the registered hyperparameters leave every main model except
the monotone one undertrained. Planner results from those checkpoints may describe the training and not the model.
A remark in the paper does not answer this, so the planner study is repeated with tuned checkpoints.

**Seen before writing.** The main planner results. Sweep results on validation in the second simulator: complete for the monotone
model, 8-fire and the unconstrained NCA, partial for the unmasked U-Net, none for the masked one. In the base simulator:
part of the monotone model's training log only. Not seen: any result of amendment 8, any correlation of the response analysis.

**Selection rule, fixed now.** For each model and simulator, the setting (learning rate, epochs) with the highest validation
PR-AUC averaged over the 3 sweep seeds (42 to 44). A setting in which any seed diverged (non-finite loss) is out, whatever
the other seeds reach. Within a run the checkpoint is the one with the best validation IoU, as everywhere. The
grid is not extended. If the choice lies at its edge (1e-2 or 180 epochs), the paper says that more training could still
help. The monotone model is selected by the same rule and gets the same search.

**Runs.** Monotone, 8-fire, unconstrained NCA, unmasked U-Net. The 32 original test scenarios (60000 to 60031), 3 sweep
seeds, both treatments. One search with 12,000 evaluations (step 0.30, population 40), read out at 4,000 and 12,000. The
second simulator is run first. The base simulator is included if the rule picks a setting other than the registered one for
at least one of the four models; then all four are planned with their selected settings.
(exploitation.py tuned, exploitation_stats.py --tuned)

**Time limit.** All runs end by the night of 24 December. Both simulators need about 10 hours with 32 scenarios. With a start after
10:00 on 24 December the first 24 scenarios are used, after 13:00 the first 16, in both simulators. The number is fixed
at the start and does not depend on any result.

**Tests.** H1 and H2 as registered, at 4,000 evaluations (the registered budget), with Holm within each simulator, pooled and per
treatment. The same at 12,000 evaluations, reported beside it. The budget growth of amendment 8 (H6), here in both simulators.
With 3 training seeds the Welch test is weak. A test that fails is therefore not read as "no difference". Differences are
given with their size, and equivalence is claimed only from the registered margin tests.

**Status and reading.** The registered results stay primary, and the thesis stays rejected as registered. Amendment 9 is
secondary: the test scenarios are not new, and it was planned after the main results. It cannot rescue H1. The main model
stays 8-fire by amendment 4. Both sets of results appear in the paper.
- If H1 or H2 comes out differently with tuned checkpoints, the paper says that the conclusion depends on training, and
  claims neither version in general.
- Amendment 8 is reported as registered but interpreted together with this run. If H6 holds in both, the growth of the
  gap is claimed for the second simulator. If it holds only with registered checkpoints, it is reported as a property of
  undertrained models. If it holds only here, it is reported and not claimed.

**Decomposition repeated.** The two exploratory twins get the same sweep in the second simulator, and the sequential
decomposition is repeated with every model at its selected setting, 3 seeds, validation only. It stays exploratory and the order of
removal is unchanged. The paper reports both versions. The tuned one is the one interpreted.

**Descriptive.** Wrong-way responses and response errors on the 64 random plans are measured again for the tuned
checkpoints of the four models, by the procedures of amendments 6 and 8.
- Clean accuracy of the tuned checkpoints on the 48 test fires (IoU at the validation threshold, PR-AUC), evaluated once,
  after the planner runs. The registered checkpoints are evaluated on the test fires at the same time (amendment 7).
  (This item was added on 2026-12-23, before any run of amendment 9 and before any test accuracy was computed.)

## Amendment 10 (2026-12-23, before the envelope experiment and before any plan ranking was computed; amendment 8 still running)

**H3, details that the protocol left open.** Registered checkpoints of the monotone model, 5 seeds, the 32 test scenarios of each
simulator, 40 steps from ignition, no treatment. Fuel, moisture and initial fire of every cell are uncertain by
+-10% of their value, independently per cell (fuel and fire capped at 1). The envelope comes from two rollouts, one with
the most fuel and fire and the least moisture, one with the opposite. Per scenario, 32 states are drawn from the box: 16
uniform and 16 at random corners. H3 holds if the consumed fuel of the model's own rollouts lies inside the envelope in
every cell, step, draw, scenario and seed (double precision, tolerance 1e-9). Reported separately and without a
guarantee: the share of cells and steps where the simulator, run from the same drawn states, lies inside, counted over cells
where the upper bound or the simulator consumes more than 0.01 fuel; the mean width there; and the share of draws whose burned area
(cells with at least 0.1 consumed) lies between the two bounds. (src/experiments/envelope.py)

**Ranking of plans, exploratory.** The response analysis of amendment 8 has been read: averaged over treatments nothing was
related to regret; for firebreaks regret rose with response error (0.86, p = 0.006) and wrong-way share; for thinning nothing
was related. The monotone model has a small error on random thinning plans and a high regret. A planner needs the
right order of plans and not their exact effect. So two more quantities are computed on the same 64 random plans, per
model, simulator and treatment: Kendall's tau-b between promised and realized reduction, averaged over scenarios
and seeds (a model that promises the same for all plans scores 0; a scenario in which no plan has an effect is
left out), and the true rank, 1 being best, of the plan that the model scores highest. Both are related to regret over the
12 pairs like the other quantities. That makes 21 correlations. All are given with Bonferroni-corrected p-values, and none
is called significant unless the corrected value is below 0.05. The value 0.006 above does not pass.

## Amendment 11 (2026-12-23, exploratory, after the result of H3)

H3 held: every rollout of the monotone model lay inside its envelope. The envelope is wide, about 20% of the burned area to
either side. Two descriptive additions on the same scenarios, the same +-10% box and the same 32 draws. No test, no claim beyond them.
(src/experiments/envelope_corners.py)
- **Is the width a property of the model or of the system?** The simulator is run at the same two extreme corners (most fuel and
  fire with least moisture, and the opposite). Its range of burned area and its mean width per cell are set against those
  of the monotone model. The share of draws in which the simulator leaves its own corner runs is reported as well.
- **Do corners bound a model that is not monotone?** 8-fire is run at the corners and on the draws. Reported: the share
  of draws with a cell outside the corner runs, the share of active cells and steps outside, the same for excesses above
  0.01 fuel, the largest excess, and the share of draws whose burned area is outside. This is done for the two extreme corners
  and for the range over all 8 spatially uniform corners, which is wider and favors 8-fire. Registered checkpoints (5 seeds)
  and the tuned ones of amendment 9 (3 seeds). It runs after amendment 9.

## Amendment 12 (2026-12-23, exploratory, before any sensitivity ratio was computed)

**Observation that suggests it.** The monotone model reacts less than the simulators, both to the uncertain inputs of amendment 11
and to thinning (negative gap), and its regret for thinning is high. Question: do models that react too little to fuel
plan thinning worse?
- Fuel sensitivity ratio: fuel is raised and lowered by 10% in every cell of the 32 test scenarios (capped at 1), from ignition,
  40 steps, no treatment. Ratio = [mean burned area at +10% minus at -10%] in the model, divided by the same in the simulator.
  Registered checkpoints, averaged over 5 seeds. It uses no plan, so it shares no plan outcome with regret.
- Plan sensitivity ratio: mean promised divided by mean realized reduction over the 64 random plans, per treatment. Its parts
  (effect and bias in the response table) were already visible: the unconstrained NCA reacts less than the monotone model
  on these plans.
- Both are related to regret over the 12 pairs as before. The comparison of interest is the fuel ratio with regret for thinning.
  The expected sign is negative. This makes 27 correlations, and Bonferroni uses 27.
- The monotone model suggested the pattern, so the value without it is given as well. A uniformly weak response
  does not change the order of plans, so an association would not show how low sensitivity leads to poor plans. No
  causal claim is made.

## Amendment 13 (2026-12-23, exploratory, before any score of a strong plan by another model was computed)

**Read before writing.** None of the 27 correlations passes Bonferroni. The order of random plans does not explain regret for
thinning: the unconstrained NCA orders them worst and has low regret, the monotone model orders them well and has high regret.
Sensitivity to fuel does not explain it either. Random plans are mostly weak, and an optimizer chooses among strong ones.

**Order of strong plans.** For every scenario and treatment, the pool holds the final plans of the main run: the oracle plan and
one plan per model and training seed. Every model scores the pool without its own plans, from any seed. The unmasked
and the post-hoc masked U-Net share weights, so neither scores the plans of the other. This leaves 26 plans, 21 for those two.
Without this rule a model would score plans that were chosen because it overrates them, and tau would be tied to
regret by construction. Measure: Kendall's tau-b between promised and realized reduction, averaged over scenarios and 5 seeds,
related to regret as before (response_error.py strong). This makes 30 correlations.

**Criterion, fixed now.** The explanation holds if, for thinning, the correlation of 1 - tau with regret is positive in both
simulators and its Bonferroni-corrected p-value (30 tests) over the 12 pairs is below 0.05. Anything else counts as not holding.

**This is the last attempt at an explanation.** If it does not hold, no further property is tested, and the paper says that
clean accuracy, response error, order of plans and sensitivity did not predict planning quality, so surrogates should be
evaluated inside the planning loop. If it holds, the paper says that the order of plans matters in the region where the
planner works, as an association. Both versions of the discussion were written before the result.

## Note to amendment 9 (2026-12-24, change of hardware, before any tuned planner result was read)

The run started on 23 December at 17:50 with 32 scenarios, so the number stays 32. It stopped that evening after six of the
twelve (model, seed) pairs of the second simulator, because the laptop GPU was needed for other work. The remaining 18 pairs
run on a rented machine with four RTX 5060 Ti GPUs, started on 24 December at 18:08, with the same code, checkpoints, scenarios,
search and package versions. The pairs are only divided among the GPUs. Before the start, one finished pair (monotone, seed 42,
second simulator) was repeated there. All 128 rows were identical to the laptop run in every value, the oracle included.
That comparison printed the means of this one pair. No comparison between models was made.

## Amendment 14 (2026-12-26, post hoc, after all results were read)

Two additions for the paper. Neither changes a registered test or the choice of the main model.

- **Regret alone.** H1 required a larger gap and a larger regret at once. `regret_only` in `exploitation_stats.py`
  compares the regret of 8-fire with each of the five other models, with the same Wilcoxon and Welch tests, both
  two-sided, and Holm correction over the five. The registered results were known when this was written.
- **A planner without a model.** `rule_baseline.py` draws one straight line of three strips across the wind, five cells
  ahead of the fire. The rule was fixed before its result was computed, and was not changed afterwards.
