import numpy as np
import pandas as pd
import pytest

from src.experiments.exploitation_stats import holm, hypotheses
from src.experiments.paper_numbers import macro, typed_decimals


def _fake(gap_unc, regret_unc, mono_shift=0.0):
    rng, rows = np.random.default_rng(0), []
    levels = {
        "mono": (mono_shift, mono_shift),
        "fc8": (0.0, 0.0),
        "unc": (gap_unc, regret_unc),
        "unet": (0.2, 0.2),
    }
    for model, (gap, regret) in levels.items():
        for seed in range(5):
            for scenario in range(32):
                for treatment in ("firebreak", "thinning"):
                    noise = rng.normal(0, 0.02, 2)
                    rows.append(
                        dict(
                            model=model,
                            seed=seed,
                            scenario=scenario,
                            treatment=treatment,
                            gap=gap + noise[0],
                            regret=regret + noise[1],
                        )
                    )
    table = hypotheses(pd.DataFrame(rows))
    return (
        table[table.treatment == "both"].set_index(["hypothesis", "a", "b"]).supported
    )


def test_h1_needs_both_outcomes_and_h2_uses_the_margin():
    good = _fake(0.2, 0.2)
    assert good.all()
    assert not _fake(0.2, 0.0)["H1", "unc", "fc8"]  # larger gap alone is not enough
    assert not _fake(-0.2, -0.2)[
        "H1", "unc", "mono"
    ]  # significant in the wrong direction
    assert not _fake(0.2, 0.2, mono_shift=0.03)["H2", "mono", "fc8"]


def test_holm():
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_macros_come_from_one_cell_and_typed_decimals_are_caught(tmp_path):
    (tmp_path / "t.csv").write_text("model,iou\na,0.8791\nb,0.5\n")
    spec = pd.Series(
        dict(
            name="iouA",
            file="t.csv",
            where="model=a",
            column="iou",
            scale="100",
            digits="1",
        )
    )
    assert macro(spec, tmp_path) == r"\newcommand{\iouA}{87.9}"
    spec["where"] = "model=c"
    with pytest.raises(ValueError):
        macro(spec, tmp_path)
    tex = "\\begin{document} \\iouA, 97.9\\% \\const{0.30} \\includegraphics[width=0.8\\textwidth]{x}"
    assert typed_decimals(tex) == ["97.9"]


def test_missing_file_is_pending_and_true_rows_are_counted(tmp_path):
    (tmp_path / "h.csv").write_text(
        "h,supported\nH1,True\nH1,False\nH1,True\nH2,True\n"
    )
    spec = pd.Series(
        dict(
            name="n",
            file="h.csv",
            where="h=H1",
            column="count:supported",
            scale="1",
            digits="0",
        )
    )
    assert macro(spec, tmp_path) == "\\newcommand{\\n}{2}"
    assert (
        macro(spec.replace("h.csv", "later.csv"), tmp_path)
        == "\\newcommand{\\n}{\\pending}"
    )
    assert (
        macro(
            spec.replace(
                {"h.csv": "later:h.csv", "h=H1": "h=H9", "count:supported": "p"}
            ),
            tmp_path,
        )
        == "\\newcommand{\\n}{=\\pending}"
    )
