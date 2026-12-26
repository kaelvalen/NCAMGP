# FC-NCA for fuel treatment planning

Before a fire arrives, managers can clear or thin fuel in a limited number of cells. A learned fire model can score many such plans inside an optimizer, which will then look for the model's errors. This repository builds FC-NCA, a fuel-constrained neural cellular automaton, and tests it where it is used: each plan it chooses is carried out in a simulator and compared with what it promised.

In both simulators, with 4,000 evaluations per search, plans made with FC-NCA cut the burned area by 43.2% and 46.3%. The same search inside the simulators reached 46.9% and 51.5%, and a line of treatment drawn downwind of the fire 18.5% and 19.0%. FC-NCA had the lowest mean regret of six models, and again among the four that were tuned. A variant that guarantees that less fuel never causes more burning did not plan better.

Paper: [paper/planning_paper.pdf](paper/planning_paper.pdf) ([DOCX](paper/planning_paper.docx)), *FC-NCA: A Learned Fire Model Tested Inside a Fuel Treatment Planner*

## The models

- **FC-NCA** (16,144 parameters, `src/models/fc_nca_v2.py`, called FC-NCA + 8-fire or `fc8` in the results). Fuel cannot become negative or grow back, and fire cannot start in a cell without fire in its 3×3 neighborhood. Each cell sees four fixed filters (identity, two Sobel gradients, Laplacian) and eight learned 3×3 fire kernels, each initialized as one neighbor, so the model can learn from which direction fire arrives. A small MLP (128, 64) turns this into a burn rate and a decay. Its response to a treatment is not guaranteed: in the second simulator it predicts for 3.5% of random plans that removing fuel makes more cells burn, against 23.8% to 44.7% for the baselines.
- **FC-NCA + guarantee** (5,647 parameters, `src/models/fc_nca_mono.py`, called monotone FC-NCA in the paper). Less fuel never leads to more burned fuel in any cell. The network does not see fuel or moisture and sets nonnegative spread weights once per weather; the automaton then runs on accumulated heat. The proof needs constant weather and heat that does not leak.
- The baselines are an unconstrained NCA (15,048) and three U-Nets (266,210): without a mask, with a reachability mask applied after training, and with the mask used in training.

## The experiment

Each model scores plans of up to 120 cells in three strips, either firebreaks (all fuel removed) or thinning (30% left). The search starts from 200 random plans and continues with CMA-ES. The chosen plan is then carried out in the simulator that the model was trained on. The base simulator (`src/sim/wildfire.py`) shares its burn rule with FC-NCA; the second (`src/sim/heat.py`) has leaking heat and a burn law outside the model's family.

*Gap* is the promised minus the achieved reduction in burned cells. *Regret* is the reduction reached by the same search inside the simulator minus that of the model's plan, so lower is better.

Hypotheses, tests and the rule for choosing the main model were written down before any planner run, and later changes are dated amendments: [preregistration](docs/superpowers/specs/2026-12-22-exploitation-prereg.md).

## Results

Regret at 4,000 evaluations, averaged over firebreaks and thinning, on 32 test scenarios per simulator. The registered models share one training setting (5 seeds). The tuned models each had the same search over learning rate and training length (3 seeds). The registered results are primary.

| Model | Base, registered | Second, registered | Base, tuned | Second, tuned |
|---|---:|---:|---:|---:|
| FC-NCA | **0.036** | **0.053** | **0.021** | **0.029** |
| Monotone FC-NCA | 0.083 | 0.120 | 0.084 | 0.108 |
| Unconstrained NCA | 0.074 | 0.077 | 0.103 | 0.102 |
| U-Net | 0.076 | 0.084 | 0.059 | 0.050 |
| U-Net, post-hoc mask | 0.042 | 0.087 | not run | not run |
| U-Net, trained mask | 0.091 | 0.116 | not run | not run |

- The main hypothesis, that unconstrained models promise too much and plan worse than the constrained NCAs, held in none of its comparisons, with registered or tuned models. It required a larger gap and a larger regret at once. On regret alone, a comparison added after the results were read, FC-NCA is better than four of its five competitors in the base simulator and two in the second (Holm-corrected).
- FC-NCA has both constraints and eight learned kernels, and the unconstrained NCA has neither. No model with only one of them was tested, so the source of the advantage is open.
- The monotone model loses on thinning, whose effect it underestimates.
- With registered models, a search of 12,000 evaluations widened the gap of FC-NCA and not that of the monotone model. Tuned models did not confirm this, so it is not counted as a benefit of the guarantee.
- The tuned unconstrained NCA promised too much, and its gap widened with the larger search (0.113 to 0.179 in the base simulator, 0.039 to 0.125 in the second). This was not a registered test.
- After tuning, the monotone model is behind FC-NCA by 0.03 IoU in the base simulator and by 0.21 in the second.
- Accuracy, response error, the order of plans and sensitivity to fuel did not predict which models planned well.

The guarantee orders two runs when one has no more fuel in any cell. A planner compares plans that spend the same budget in different places, which the theorem does not order.

All plans were scored in simulators. Nothing here shows how a plan would perform on a real fire.

## Setup

Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/) and a CUDA GPU for training and planning. The tests also run on a CPU.

```bash
uv sync --dev
uv run pytest
```

## Reproducing the study

Result tables are in `results/planning/`. Checkpoints are not in the repository, so a full rerun starts with training. Use `--sim heat` for the second simulator.

```bash
# registered study
uv run python -m src.experiments.train_planning_models --sim base
uv run python -m src.experiments.exploitation run --sim base
uv run python -m src.experiments.exploitation_stats --sim base
uv run python -m src.experiments.rule_baseline   # both simulators, no model
uv run python -m src.experiments.clean_accuracy --sim base --test

# learning rate and training length, then planning with the selected settings
uv run python -m src.experiments.equal_budget_sweep --sim base
uv run python -m src.experiments.exploitation tuned --sim base
uv run python -m src.experiments.exploitation_stats --sim base --tuned

# numbers in the paper
uv run python -m src.experiments.paper_numbers paper/src/*.tex
```

`paper/numbers.csv` maps every result in the paper to a cell of a result file. The LaTeX source is `paper/src/draft.tex`. The other scripts in `src/experiments/` state their purpose and command in the docstring.

## Other folders

- `presentation/`: talk material, in Turkish. The current talk is [presentation/sunum/FC-NCA_sunum.html](presentation/sunum/FC-NCA_sunum.html), one offline file whose cover runs FC-NCA live in the browser; [sunum.pdf](presentation/sunum/sunum.pdf) is the static version. Speaker notes (`konusma_metni.md`) and slide sources are beside it, and `canli_kapak/` holds the WebAssembly model and its weights. `demo/` is the interactive page (run `python3 -m http.server` inside it) and `fc_nca_demo.mp4` the video. The other files belong to the earlier version of the talk.
- `src/demo/`: a local web demo, started with `uv run uvicorn src.demo.server:app --host 127.0.0.1 --port 8000`.
- `paper/archive/`: the earlier paper on spread prediction, its figures, and the [earlier README](paper/archive/README.md) with the satellite benchmarks (NDWS and WildfireSpreadTS).
