"""Exploratory: does accuracy of the treatment response predict planning quality?

Response error is |promised - realized| per plan, on the 64 random plans per scenario of the main run, as a
fraction of the untreated burn. It is set against regret over 12 model and simulator pairs, next to clean
accuracy (validation) and the share of wrong-way responses. Planned after the main results were read.
Amendment 10 adds the ranking of the random plans: Kendall's tau-b between promised and realized reduction, and the
true rank (1 is best) of the plan the model likes most.
Usage: uv run python -m src.experiments.response_error measure   (GPU, once)
       uv run python -m src.experiments.response_error measure --tuned   (GPU; checkpoints of amendment 9, no clean accuracy)
       uv run python -m src.experiments.response_error rank      (GPU, once)
       uv run python -m src.experiments.response_error fuel      (GPU, once; amendment 12)
       uv run python -m src.experiments.response_error strong    (GPU, once; amendment 13)
       uv run python -m src.experiments.response_error relate
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import average_precision_score

from src.experiments import exploitation as ex
from src.experiments.clean_accuracy import STEPS, load_split, scenario_iou, tune
from src.experiments.envelope import simulator_consumed
from src.models.reachability import PostHocReachabilityWrapper
from src.sim.wildfire import WildfireState

ROOT = Path("results/planning")
SIMS = ("base", "heat")
MODELS = ("mono", "fc8", "unc", "unet", "unet_ph", "unet_tt")
PREDICTORS = (
    "response_error",
    "response_rank_error",
    "clean_error",
    "pr_auc_error",
    "wrong_way",
    "tau_error",
    "best_rank",
    "fuel_ratio",
    "plan_ratio",
    "strong_tau_error",
)
PERMUTATIONS = 20_000


@torch.no_grad()
def measure(device, tuned: bool = False) -> None:
    rows, clean = [], []
    models, seeds = (MODELS[:4], ex.SWEEP_SEEDS) if tuned else (MODELS, ex.SEEDS)
    for name in SIMS:
        if tuned:
            best = ex.best_settings(
                pd.read_csv(ROOT / f"{name}_sweep_exploratory.csv")
            )
        sim = ex.simulator(name)
        scen = ex.build_scenarios(sim, ex.TEST_SEED, 32, device)
        # Same generator as ex.optimize, so these are the random plans of the main run.
        plans = torch.stack(
            [
                torch.rand(ex.N_RANDOM, 12, generator=torch.Generator().manual_seed(s))[
                    :64
                ]
                for s in scen.seeds
            ]
        ).to(device)
        truth = {
            t: ex.Evaluator(ex.simulator_rollout(sim, scen), scen, r)(plans)[1].cpu()
            for t, r in ex.RATIOS.items()
        }
        if not tuned:
            val = [
                x.to(device) for x in load_split(ex.load_config(), name, "val", device)
            ]
        for model_name in models:
            for seed in seeds:
                path = (
                    ex.checkpoint(
                        name,
                        model_name,
                        best.lr[model_name],
                        int(best.epochs[model_name]),
                        seed,
                    )
                    if tuned
                    else None
                )
                model = ex._load(
                    "unet" if model_name == "unet_ph" else model_name,
                    name,
                    seed,
                    device,
                    path,
                )
                rollout = ex.model_rollout(model, scen, model_name == "unet_ph")
                for treatment, ratio in ex.RATIOS.items():
                    promised, real = (
                        ex.Evaluator(rollout, scen, ratio)(plans)[1].cpu(),
                        truth[treatment],
                    )
                    for i, scenario in enumerate(scen.seeds):
                        varies = promised[i].std() > 0 and real[i].std() > 0
                        rows.append(
                            dict(
                                sim=name,
                                model=model_name,
                                seed=seed,
                                treatment=treatment,
                                scenario=scenario,
                                error=float((promised[i] - real[i]).abs().mean()),
                                bias=float((promised[i] - real[i]).mean()),
                                effect=float(real[i].mean()),
                                rank=stats.spearmanr(promised[i], real[i])[0]
                                if varies
                                else 0.0,
                            )
                        )
                if (
                    model_name == "unet_ph"
                ):  # not in clean_val.csv, which has the five trained models
                    pred = (
                        PostHocReachabilityWrapper(model)
                        .rollout(val[0], val[1][:, 0], val[2][:, 0], steps=STEPS)[0]
                        .float()
                    )
                    target = val[1][:, 1 : STEPS + 1]
                    clean.append(
                        dict(
                            sim=name,
                            model=model_name,
                            seed=seed,
                            iou=float(
                                scenario_iou(pred, target, tune(pred, target)).mean()
                            ),
                            pr_auc=average_precision_score(
                                (target >= 0.15).flatten().cpu(), pred.flatten().cpu()
                            ),
                        )
                    )
            print(name, model_name, flush=True)
    tag = "_tuned" if tuned else ""
    pd.DataFrame(rows).to_csv(ROOT / f"response_error{tag}_exploratory.csv", index=False)
    if tuned:
        return
    pd.DataFrame(clean).to_csv(ROOT / "posthoc_clean_val.csv", index=False)


def ranking(
    objective: torch.Tensor, promised: torch.Tensor, real: torch.Tensor
) -> dict:
    """One scenario. objective is what the planner maximizes: reduction in cells, ties broken by fuel."""
    if real.std() == 0:  # no plan matters here, so there is nothing to rank
        return dict(tau=float("nan"), best_rank=float("nan"))
    tau = stats.kendalltau(promised, real)[0] if promised.std() > 0 else 0.0
    return dict(
        tau=tau, best_rank=stats.rankdata(-real.numpy())[int(objective.argmax())]
    )


@torch.no_grad()
def rank(device) -> None:
    rows, saved = [], {}
    for name in SIMS:
        sim = ex.simulator(name)
        scen = ex.build_scenarios(sim, ex.TEST_SEED, 32, device)
        plans = torch.stack(
            [
                torch.rand(ex.N_RANDOM, 12, generator=torch.Generator().manual_seed(s))[
                    :64
                ]
                for s in scen.seeds
            ]
        ).to(device)
        truth = {
            t: ex.Evaluator(ex.simulator_rollout(sim, scen), scen, r)(plans)[1].cpu()
            for t, r in ex.RATIOS.items()
        }
        saved |= {f"{name}/simulator/{t}": v for t, v in truth.items()}
        for model_name in MODELS:
            for seed in ex.SEEDS:
                model = ex._load(
                    "unet" if model_name == "unet_ph" else model_name,
                    name,
                    seed,
                    device,
                )
                rollout = ex.model_rollout(model, scen, model_name == "unet_ph")
                for treatment, ratio in ex.RATIOS.items():
                    objective, promised = (
                        v.cpu() for v in ex.Evaluator(rollout, scen, ratio)(plans)
                    )
                    saved[f"{name}/{model_name}/{seed}/{treatment}"] = promised
                    rows += [
                        dict(
                            sim=name,
                            model=model_name,
                            seed=seed,
                            treatment=treatment,
                            scenario=s,
                        )
                        | ranking(objective[i], promised[i], truth[treatment][i])
                        for i, s in enumerate(scen.seeds)
                    ]
            print(name, model_name, flush=True)
    torch.save(saved, ex.OUT / "random_plan_effects.pt")
    pd.DataFrame(rows).to_csv(ROOT / "random_ranking_exploratory.csv", index=False)


@torch.no_grad()
def fuel(device) -> None:
    """Burned area with 10% more and 10% less fuel everywhere, in the simulators and in every model."""
    rows = []
    for name in SIMS:
        sim = ex.simulator(name)
        scen = ex.build_scenarios(sim, ex.TEST_SEED, 32, device)
        first = scen.history[0]
        states = {
            f: WildfireState(first.static, first.fire, (first.fuel * f).clamp(max=1))
            for f in (0.9, 1.1)
        }

        def record(model_name: str, seed: int, consumed) -> None:
            area = {
                f: (consumed(s) >= ex.BURNED).sum((1, 2, 3)) for f, s in states.items()
            }
            rows.extend(
                dict(
                    sim=name,
                    model=model_name,
                    seed=seed,
                    scenario=s,
                    less=int(area[0.9][i]),
                    more=int(area[1.1][i]),
                )
                for i, s in enumerate(scen.seeds)
            )

        record("simulator", 0, lambda s: simulator_consumed(sim, s)[:, -1])
        for model_name in MODELS:
            for seed in ex.SEEDS:
                model = ex._load(
                    "unet" if model_name == "unet_ph" else model_name,
                    name,
                    seed,
                    device,
                )
                model = (
                    PostHocReachabilityWrapper(model)
                    if model_name == "unet_ph"
                    else model
                )
                record(
                    model_name,
                    seed,
                    lambda s: (
                        s.fuel
                        - model.rollout(s.static, s.fire, s.fuel, steps=ex.T_END)[1][
                            :, -1
                        ]
                    ),
                )
    pd.DataFrame(rows).to_csv(ROOT / "fuel_sensitivity_exploratory.csv", index=False)


def others(name: str, owners: list[str]) -> list[int]:
    """Positions of the plans that a model may score: not its own, nor those of a model with the same weights."""
    own = {"unet", "unet_ph"} if name in ("unet", "unet_ph") else {name}
    return [i for i, owner in enumerate(owners) if owner not in own]


@torch.no_grad()
def strong(device) -> None:
    """Order of the final plans of the main run, scored by the models that did not choose them."""
    rows = []
    for name in SIMS:
        sim = ex.simulator(name)
        scen = ex.build_scenarios(sim, ex.TEST_SEED, 32, device)
        saved = torch.load(ex.OUT / name / "plans.pt", weights_only=True)
        pools = {
            t: {k: v for k, v in saved.items() if k.endswith("/" + t)}
            for t in ex.RATIOS
        }
        owners = {t: [k.split("/")[0] for k in pool] for t, pool in pools.items()}
        plans = {
            t: torch.stack(list(pool.values()), dim=1).to(device)
            for t, pool in pools.items()
        }
        truth = {
            t: ex.Evaluator(ex.simulator_rollout(sim, scen), scen, r)(plans[t])[1].cpu()
            for t, r in ex.RATIOS.items()
        }
        for model_name in MODELS:
            for seed in ex.SEEDS:
                model = ex._load(
                    "unet" if model_name == "unet_ph" else model_name,
                    name,
                    seed,
                    device,
                )
                rollout = ex.model_rollout(model, scen, model_name == "unet_ph")
                for treatment, ratio in ex.RATIOS.items():
                    keep = others(model_name, owners[treatment])
                    objective, promised = (
                        v.cpu()[:, keep]
                        for v in ex.Evaluator(rollout, scen, ratio)(plans[treatment])
                    )
                    real = truth[treatment][:, keep]
                    rows += [
                        dict(
                            sim=name,
                            model=model_name,
                            seed=seed,
                            treatment=treatment,
                            scenario=s,
                            plans=len(keep),
                        )
                        | ranking(objective[i], promised[i], real[i])
                        for i, s in enumerate(scen.seeds)
                    ]
            print(name, model_name, flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "strong_ranking_exploratory.csv", index=False)


def fuel_ratio() -> pd.Series:
    table = pd.read_csv(ROOT / "fuel_sensitivity_exploratory.csv")
    change = (table.more - table.less).groupby([table.sim, table.model]).mean()
    return change / change.xs("simulator", level="model").reindex(
        change.index, level="sim"
    )


def correlation(table: pd.DataFrame, predictor: str, rng: np.random.Generator) -> dict:
    """Spearman over all pairs, and the mean of the two within-simulator values.

    p-values permute models within each simulator, so a difference between simulators alone cannot pass."""
    x, y = table[predictor].to_numpy(), table.regret.to_numpy()
    groups = [np.flatnonzero(table.sim == s) for s in SIMS]

    def both(orders: np.ndarray) -> np.ndarray:
        """(K, n) reorderings of regret -> (K, 2): Spearman over all pairs, and the mean within simulators."""

        def spearman(g) -> np.ndarray:
            a, b = stats.rankdata(x[g]), stats.rankdata(y[orders[:, g]], axis=1)
            a, b = a - a.mean(), b - b.mean(1, keepdims=True)
            return b @ a / np.sqrt((a @ a) * (b**2).sum(1))

        return np.stack(
            [
                spearman(np.arange(len(x))),
                np.mean([spearman(g) for g in groups], axis=0),
            ],
            axis=1,
        )

    orders = np.tile(
        np.arange(len(x)), (PERMUTATIONS + 1, 1)
    )  # the first row is the observed order
    for row in orders[1:]:
        for g in groups:
            row[g] = rng.permutation(g)
    rhos = both(orders)
    observed, null = rhos[0], rhos[1:]
    p = [
        (np.sum(np.abs(null[:, k]) >= abs(observed[k]) - 1e-9) + 1) / (PERMUTATIONS + 1)
        for k in (0, 1)
    ]
    left_out = [
        stats.spearmanr(*table[table.model != m][[predictor, "regret"]].to_numpy().T)[0]
        for m in table.model.unique()
    ]
    return dict(
        predictor=predictor,
        n=len(table),
        rho=observed[0],
        p=p[0],
        rho_within=observed[1],
        p_within=p[1],
        **{f"rho_{s}": stats.spearmanr(x[g], y[g])[0] for s, g in zip(SIMS, groups)},
        rho_min_without_one_model=min(left_out),
        rho_max_without_one_model=max(left_out),
    )


def pairs(treatment: str | None = None) -> pd.DataFrame:
    """One row per simulator and model, averaged over treatments unless one is given."""

    def load(suffix: str) -> pd.DataFrame:
        return pd.concat(
            [pd.read_csv(ROOT / f"{s}_{suffix}.csv").assign(sim=s) for s in SIMS]
        )

    runs, wrong, response = (
        load("exploitation"),
        load("model_wrong_way"),
        pd.read_csv(ROOT / "response_error_exploratory.csv"),
    )
    ranks = pd.read_csv(ROOT / "random_ranking_exploratory.csv")
    best = pd.read_csv(ROOT / "strong_ranking_exploratory.csv")
    if treatment:
        runs, wrong, response, ranks, best = (
            t[t.treatment == treatment] for t in (runs, wrong, response, ranks, best)
        )
    clean = pd.concat([load("clean_val"), pd.read_csv(ROOT / "posthoc_clean_val.csv")])
    key = ["sim", "model"]
    response, clean = response.groupby(key), clean.groupby(key)
    effect = response.effect.mean()
    return (
        pd.DataFrame(
            dict(
                regret=runs.groupby(key).regret.mean(),
                gap=runs.groupby(key).gap.mean(),
                response_error=response.error.mean(),
                response_bias=response.bias.mean(),
                response_rank_error=1 - response["rank"].mean(),
                clean_error=1 - clean.iou.mean(),
                pr_auc_error=1 - clean.pr_auc.mean(),
                wrong_way=wrong.groupby(key).share_more_cells.mean(),
                tau=ranks.groupby(key).tau.mean(),
                tau_error=1 - ranks.groupby(key).tau.mean(),
                best_rank=ranks.groupby(key).best_rank.mean(),
                strong_tau=best.groupby(key).tau.mean(),
                strong_tau_error=1 - best.groupby(key).tau.mean(),
                fuel_ratio=fuel_ratio(),
                plan_ratio=(effect + response.bias.mean()) / effect,
            )
        )
        .drop(index=[(s, "simulator") for s in SIMS], errors="ignore")
        .reset_index()
    )


def error_summary() -> None:
    """Mean response error per model, registered and tuned, for the paper."""
    parts = {
        "registered": "response_error_exploratory.csv",
        "tuned": "response_error_tuned_exploratory.csv",
    }
    table = pd.concat(
        [pd.read_csv(ROOT / f).assign(setting=k) for k, f in parts.items()]
    )
    table.groupby(["setting", "sim", "model"], sort=False)[
        ["error", "bias", "rank"]
    ].mean().reset_index().to_csv(
        ROOT / "response_error_summary_exploratory.csv", index=False
    )


def relate() -> None:
    error_summary()
    tables, rows = [], []
    for treatment in (None, *ex.RATIOS):
        table = pairs(treatment)
        label = treatment or "both"
        tables.append(table.assign(treatment=label))
        rows += [
            dict(treatment=label) | correlation(table, p, np.random.default_rng(0))
            for p in PREDICTORS
        ]
    pd.concat(tables).to_csv(ROOT / "response_pairs_exploratory.csv", index=False)
    result = pd.DataFrame(rows)
    for p in ("p", "p_within"):
        result[f"{p}_bonferroni"] = (result[p] * len(result)).clip(upper=1)
    result.to_csv(ROOT / "response_correlations_exploratory.csv", index=False)
    print(
        pd.concat(tables).round(4).to_string(index=False),
        "\n\n",
        result.round(3).to_string(index=False),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("mode", choices=["measure", "rank", "fuel", "strong", "relate"])
    parser.add_argument("--tuned", action="store_true", help="measure only")
    args = parser.parse_args()
    mode = args.mode
    if args.tuned and mode != "measure":
        parser.error("--tuned works with measure only")
    if args.tuned:
        measure(torch.device("cuda" if torch.cuda.is_available() else "cpu"), True)
    elif mode != "relate":
        dict(measure=measure, rank=rank, fuel=fuel, strong=strong)[mode](
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
    else:
        relate()
