import pandas as pd
import torch

from src.experiments import exploitation as ex
from src.experiments.burned_threshold import reduction
from src.experiments.clean_accuracy import scenario_iou, tune
from src.experiments.equal_budget_sweep import best_settings, cell_config
from src.experiments.train_planning_models import load_config


def test_tuned_threshold_undoes_a_miscalibrated_prediction():
    torch.manual_seed(0)
    truth = torch.rand(3, 4, 1, 8, 8) * (torch.rand(3, 4, 1, 8, 8) > 0.5)
    pred = 2 * truth  # same ranking, wrong scale: the right threshold is 0.30
    assert abs(tune(pred, truth) - 0.30) < 0.011
    assert (
        scenario_iou(pred, truth, tune(pred, truth)) > scenario_iou(pred, truth, 0.15)
    ).all()
    assert (scenario_iou(truth, truth, 0.15) == 1).all()


def test_longer_training_scales_the_curriculum_and_leaves_the_config_alone():
    cfg = load_config()
    assert cell_config(cfg, 1e-2, 180)["training"]["rollout_schedule"] == [
        [0, 4],
        [40, 8],
        [90, 16],
    ]
    assert (
        cell_config(cfg, 3e-3, 90)["training"]
        == cfg["training"]
        == load_config()["training"]
    )


def test_registered_cutoff_reproduces_the_planner_score():
    sim, cpu = ex.simulator("heat"), torch.device("cpu")
    scen = ex.build_scenarios(sim, 5000, 2, cpu)
    rollout, plans = (
        ex.simulator_rollout(sim, scen),
        torch.rand(2, 12, generator=torch.Generator().manual_seed(1)),
    )
    expected = ex.Evaluator(rollout, scen, 0.3)(plans[:, None])[1][:, 0]
    assert torch.allclose(reduction(rollout, scen, plans, 0.3)[ex.BURNED], expected)


def test_best_setting_uses_pr_auc_and_drops_diverged_or_unfinished_settings():
    rows = []
    for (lr, epochs), auc, iou, diverged, seeds in (
        ((3e-3, 90), 0.70, 0.9, False, 3),
        ((3e-3, 180), 0.80, 0.5, False, 3),
        ((1e-2, 90), 0.95, 0.9, True, 3),
        ((1e-2, 180), 0.99, 0.9, False, 2),
    ):
        rows += [
            dict(
                model="m",
                lr=lr,
                epochs=epochs,
                seed=s,
                pr_auc=auc,
                iou=iou,
                diverged=diverged and s == 0,
            )
            for s in range(seeds)
        ]
    best = best_settings(pd.DataFrame(rows))
    assert (best.lr["m"], best.epochs["m"]) == (3e-3, 180)


def test_ranking_reads_the_plan_the_model_likes_most():
    from src.experiments.response_error import ranking

    real = torch.tensor([0.0, 0.1, 0.2, 0.3])
    assert ranking(real, real, real) == dict(tau=1.0, best_rank=1.0)
    assert ranking(-real, -real, real) == dict(tau=-1.0, best_rank=4.0)
    assert ranking(real, torch.zeros(4), real) == dict(
        tau=0.0, best_rank=1.0
    )  # fuel breaks the tie
    assert ranking(real, real, torch.zeros(4))["tau"] != 0  # nan: no plan matters


def test_spill_counts_only_what_leaves_the_corner_runs():
    from src.experiments.envelope_corners import CORNERS, spill

    corners = torch.stack([torch.full((1, 1, 2, 2), v) for v in (0.6, 0.2)]).double()
    draws = torch.stack([torch.full((1, 1, 2, 2), v) for v in (0.4, 0.4)]).double()
    assert spill(corners, draws)["draws_out"] == 0
    draws[1, 0, 0, 0, 0] = 0.7
    out = spill(corners, draws)
    assert (
        out["draws_out"] == 0.5
        and out["cells_out"] == 1 / 8
        and abs(out["worst"] - 0.1) < 1e-6
    )
    assert len(set(CORNERS)) == 8


def test_fuel_ratio_divides_by_the_simulator_of_the_same_name(tmp_path, monkeypatch):
    from src.experiments import response_error as r

    rows = [
        ("base", "simulator", 100, 200),
        ("base", "m", 100, 150),
        ("heat", "simulator", 0, 10),
        ("heat", "m", 0, 20),
    ]
    pd.DataFrame(rows, columns=["sim", "model", "less", "more"]).to_csv(
        tmp_path / "fuel_sensitivity_exploratory.csv", index=False
    )
    monkeypatch.setattr(r, "ROOT", tmp_path)
    ratio = r.fuel_ratio()
    assert ratio["base", "m"] == 0.5 and ratio["heat", "m"] == 2.0


def test_a_model_never_scores_its_own_plans():
    from src.experiments.response_error import others

    owners = ["oracle", "mono", "unet", "unet_ph", "mono", "fc8"]
    assert others("mono", owners) == [0, 2, 3, 5]
    assert (
        others("unet", owners) == others("unet_ph", owners) == [0, 1, 4, 5]
    )  # same weights
