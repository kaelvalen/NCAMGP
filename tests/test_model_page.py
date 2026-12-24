"""The architecture page recomputes the model in JavaScript; it must agree with the Python model."""

import json
import math
import shutil
import subprocess

import pytest
import torch

from src.demo.server import STATIC_DIR
from src.models.fc_nca_mono import MonotoneFCNCA

ANGLES = range(0, 360, 15)
SPEEDS = (0.0, 0.25, 0.5, 0.75, 1.0)
GROUND = ((0.0, 0.3), (0.1, 0.05), (-0.07, 0.85))  # (rise per cell eastward, moisture)
EXPOSURES = (0.0, 0.02, 0.1, 0.5, 3.0)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_page_arithmetic_matches_the_model_over_wind_angle_and_speed():
    torch.manual_seed(0)
    model = MonotoneFCNCA().double()
    with torch.no_grad():
        for p in model.parameters():  # far from the near-constant initialization
            p.add_(0.3 * torch.randn_like(p))
    cases = [(a, v, z, q) for a in ANGLES for v in SPEEDS for z, q in GROUND]

    script = (STATIC_DIR / "model.html").read_text().split("<script>")[1]
    arithmetic = script[
        script.index("const softplus") : script.index("function paint(")
    ]
    weights = {k: v.squeeze().tolist() for k, v in model.state_dict().items()}
    program = f"""{arithmetic}
    W = {json.dumps(weights)}; beta = {model.BETA};
    console.log(JSON.stringify({json.dumps(cases)}.map((c) => {{
      const r = forward(...c);
      return [...r.weights, r.decay, r.theta, ...{json.dumps(EXPOSURES)}.map(hazard(r.theta))];
    }})));"""
    done = subprocess.run(
        ["node", "-"], input=program, capture_output=True, text=True, check=True
    )
    page = torch.tensor(json.loads(done.stdout), dtype=torch.float64)

    angle, speed, rise, moisture = torch.tensor(cases, dtype=torch.float64).T
    static = torch.empty(len(cases), 4, 3, 3, dtype=torch.float64)
    static[:, 0] = rise[:, None, None] * torch.arange(3.0)
    static[:, 1] = (speed * torch.cos(angle * math.pi / 180))[:, None, None]
    static[:, 2] = (speed * torch.sin(angle * math.pi / 180))[:, None, None]
    static[:, 3] = moisture[:, None, None]
    with torch.no_grad():
        rates = [r[:, :, 1, 1] for r in model.rates(static)]
        hazards = model._hazard(torch.tensor(EXPOSURES, dtype=torch.float64), rates[2])
    expected = torch.cat([*rates, hazards], dim=1)

    assert expected[:, :9].std(dim=0).min() > 0.01  # the grid really moves the weights
    assert torch.allclose(page, expected, atol=1e-9, rtol=1e-9)
