"""Figure 2: one fire, thinning plans of two registered models, promise against result.

uv run python paper/figures/plan_maps.py   (reads results/planning/plan_maps.npz)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BURNED = 0.1  # fuel consumed, as in the paper
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 8, "pdf.fonttype": 42})

data = np.load(HERE.parents[1] / "results/planning/plan_maps.npz")
fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.2))
fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.12, wspace=0.05)
for i, (key, name) in enumerate((("fc8", "FC-NCA + 8-fire"), ("mono", "Monotone FC-NCA"))):
    for j, (after, before, value, label) in enumerate(
        (
            ("promised", f"{key}_before", "promised", "promised"),
            ("real", "sim_before", "realized", "achieved"),
        )
    ):
        ax = axes[2 * i + j]
        was, now = data[before] >= BURNED, data[f"{key}_{after}"] >= BURNED
        cells = np.ones((64, 64, 3))
        cells[was & ~now] = (0.97, 0.80, 0.70)
        cells[now] = (0.80, 0.25, 0.12)
        cells[data[f"{key}_mask"]] = 0.1
        ax.imshow(cells, interpolation="nearest")
        ax.contour(data["elevation"], 8, colors="k", linewidths=0.25, alpha=0.35)
        ax.set(xticks=[], yticks=[])
        ax.set_xlabel(f"{label} {100 * float(data[f'{key}_{value}_value']):.0f}%", labelpad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
    fig.text(0.255 + 0.495 * i, 0.99, name, ha="center", va="top")
fig.savefig(HERE / "plan_maps.pdf")
