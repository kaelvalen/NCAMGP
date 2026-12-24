"""*.src.html ve *.src.tex dosyalarını sayılarla doldurur. Bütün sayılar results/ ve paper/numbers.tex dosyalarından gelir.

Ek 9 bitince: uv run python -m src.experiments.paper_numbers, sonra uv run python presentation/olustur.py
Eksik sonuçlar slaytta "??" olarak kalır. {{ad}}: paper makrosu; [[y|...||n|...||?|...]]: \\budgetclaim'e göre metin.
"""

import base64
import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / "results/planning"
INK, MUTED, RULE, FIRE, BLUE, GREY = (
    "#2b2622",
    "#665e56",
    "#c8cdc2",
    "#d4401f",
    "#2d64b8",
    "#8d877f",
)
NAMES = {
    "fc8": "8-fire",
    "mono": "Monoton",
    "unc": "Kısıtsız NCA",
    "unet": "U-Net",
    "unet_ph": "U-Net, sonradan maske",
    "unet_tt": "U-Net, maskeli eğitim",
}
COLOR = {"fc8": FIRE, "mono": BLUE}


def tr(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def text(x, y, s, size=17, color=INK, anchor="start", weight=400) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def line(x1, y1, x2, y2, color=RULE, width=1.5, dash="") -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'


def dot(x, y, color, r=7) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>'


def svg(w, h, body, label) -> str:
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}">{"".join(body)}</svg>'


def spread(ys: list[float], gap: float) -> list[float]:
    """Moves label positions apart so that no two are closer than `gap`; keeps their order."""
    order, out = sorted(range(len(ys)), key=lambda i: ys[i]), list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def regret() -> str:
    """Slide 6: regret of every model, both simulators, mean and spread over 5 training seeds."""
    body, top, step = [], 70, 52
    for p, (sim, title) in enumerate(
        (("base", "Ana simülatör"), ("heat", "İkinci simülatör"))
    ):
        d = (
            pd.read_csv(R / f"{sim}_summary.csv")
            .query("treatment == 'both'")
            .set_index("model")
        )
        x0 = 230 + p * 470
        x = lambda v: x0 + v / 0.16 * 390
        body.append(text(x0, 26, title, 20, weight=700))
        for v in (0, 0.05, 0.10, 0.15):
            body += [
                line(x(v), 44, x(v), top + 6 * step - 24),
                text(x(v), top + 6 * step, tr(v, 2), 14, MUTED, "middle"),
            ]
        for i, (m, name) in enumerate(NAMES.items()):
            y, c, mean, sd = (
                top + i * step,
                COLOR.get(m, GREY),
                d.regret_mean[m],
                d.regret_std[m],
            )
            if p == 0:
                body.append(
                    text(
                        0,
                        y + 6,
                        name,
                        18,
                        c if m in COLOR else INK,
                        weight=700 if m in COLOR else 400,
                    )
                )
            body += [
                line(x(max(mean - sd, 0)), y, x(mean + sd), y, c, 3),
                dot(x(mean), y, c, 8),
                text(
                    x(mean + sd) + 10,
                    y + 6,
                    tr(mean),
                    16,
                    c if m in COLOR else INK,
                    weight=700 if m in COLOR else 400,
                ),
            ]
    return svg(1160, top + 6 * step + 10, body, "Modellerin regret değerleri")


def budget() -> str:
    """Slide 8: gap at 4,000 and 12,000 evaluations in the second simulator, registered and tuned checkpoints."""
    body = []
    for p, (file, title) in enumerate(
        (
            ("heat_budget_hypothesis.csv", "Ön-kayıtlı modeller, 5 seed"),
            ("heat_tuned_budget_hypothesis.csv", "Ayarlı modeller, 3 seed"),
        )
    ):
        x1, x2 = 90 + p * 590, 390 + p * 590
        y = lambda v: 200 - v / 0.10 * 135
        body.append(text(x1 - 40, 26, title, 20, weight=700))
        for v in (-0.05, 0, 0.05, 0.10):
            body += [
                line(x1 - 10, y(v), x2 + 10, y(v), INK if v == 0 else RULE),
                text(x1 - 20, y(v) + 5, tr(v, 2), 14, MUTED, "end"),
            ]
        body += [
            text(x1, 312, "4.000", 16, MUTED, "middle"),
            text(x2, 312, "12.000 değerlendirme", 16, MUTED, "middle"),
        ]
        if not (R / file).exists():
            body.append(
                text(
                    (x1 + x2) / 2,
                    y(0.05) + 28,
                    "?? Ek 9 sürüyor",
                    22,
                    FIRE,
                    "middle",
                    700,
                )
            )
            continue
        row = (
            pd.read_csv(R / file)
            .query("treatment == 'both' and outcome == 'gap'")
            .iloc[0]
        )
        for m in ("fc8", "mono"):
            end, start, c = (
                row[f"end_{m}"],
                row[f"end_{m}"] - row[f"growth_{m}"],
                COLOR[m],
            )
            body += [
                line(x1, y(start), x2, y(end), c, 4),
                dot(x1, y(start), c),
                dot(x2, y(end), c),
                text(x1 + 4, y(start) - 14, tr(start), 16, c, "start", 700),
                text(x2 + 16, y(end) + 6, f"{NAMES[m]} {tr(end)}", 17, c, "start", 700),
            ]
    return svg(1160, 322, body, "Arama bütçesi büyüdükçe gap")


def ordering() -> str:
    """Slide 7: what Proposition 1 orders (nested treatments) and what a planner compares (same budget, two places)."""
    here = {(r, 2) for r in range(1, 7)}
    more, there = here | {(6, c) for c in range(2, 7)}, {(1, c) for c in range(1, 7)}
    n, cell = 8, 25

    def grid(x: float, plan: set) -> str:
        cells = [
            f'<rect x="{x + c * cell}" y="{58 + r * cell}" width="{cell}" height="{cell}" '
            f'fill="{INK if (r, c) in plan else "#f6f6f6"}" stroke="{RULE}"/>'
            for r in range(n)
            for c in range(n)
        ]
        fire = f'<circle cx="{x + 4.5 * cell}" cy="{58 + 3.5 * cell}" r="15" fill="{FIRE}"/>'
        return "".join(cells) + fire

    return svg(
        1160,
        310,
        [
            text(0, 26, "Teorem: aynı plan, üstüne bir şerit daha", 20, weight=700),
            grid(0, here),
            text(255, 168, "≥", 44, BLUE, "middle", 700),
            grid(310, more),
            text(0, 296, "Yanan yakıt hiçbir hücrede artamaz.", 18, BLUE, weight=700),
            text(640, 26, "Planlayıcı: aynı bütçe, iki farklı yer", 20, weight=700),
            grid(640, here),
            text(895, 168, "?", 44, FIRE, "middle", 700),
            grid(950, there),
            text(640, 296, "Teorem hangisinin iyi olduğunu söylemez.", 18, FIRE, weight=700),
        ],
        "Teoremin sıraladığı planlar ile planlayıcının karşılaştırdığı planlar",
    )


def protocol() -> str:
    """Slide 11: validation IoU with the shared and with the tuned setting."""
    body = []
    for p, (sim, title, lo, hi) in enumerate(
        (
            ("base", "Ana simülatör", 0.83, 0.96),
            ("heat", "İkinci simülatör", 0.55, 0.84),
        )
    ):
        d = pd.read_csv(R / f"{sim}_sweep_ranking_exploratory.csv").set_index("model")
        x1, x2 = 60 + p * 590, 320 + p * 590
        y = lambda v: 345 - (v - lo) / (hi - lo) * 295
        body += [
            text(x1, 24, title, 20, weight=700),
            text(x1, 378, "ortak ayar", 16, MUTED, "middle"),
            text(x2, 378, "eşit ayar bütçesi", 16, MUTED, "middle"),
        ]
        models = list(d.index)
        left, right = (
            spread([y(v) for v in d[c]], 19) for c in ("iou_registered", "iou")
        )
        for m, ly, ry in zip(models, left, right):
            c, w = COLOR.get(m, GREY), 700 if m in COLOR else 400
            body += [
                line(
                    x1,
                    y(d.iou_registered[m]),
                    x2,
                    y(d.iou[m]),
                    c,
                    4 if m in COLOR else 2,
                ),
                dot(x1, y(d.iou_registered[m]), c, 6),
                dot(x2, y(d.iou[m]), c, 6),
                text(
                    x1 - 12,
                    ly + 5,
                    tr(d.iou_registered[m]),
                    15,
                    c if m in COLOR else INK,
                    "end",
                    w,
                ),
                text(
                    x2 + 12,
                    ry + 5,
                    f"{tr(d.iou[m])} {NAMES[m]}",
                    16,
                    c if m in COLOR else INK,
                    "start",
                    w,
                ),
            ]
    return svg(1160, 388, body, "Ortak ve eşit bütçeli ayarda doğrulama IoU")


def loss() -> str:
    """Slide 9: where the tuned IoU loss of the monotone model in the second simulator comes from."""
    d = (
        pd.read_csv(R / "heat_twin_decomposition_tuned.csv")
        .query("metric == 'iou'")
        .set_index("step")
    )
    sign, rest, total = (
        d.gain["sign constraints"],
        d.gain["structure and inputs"],
        d.gain["total"],
    )
    start, x = d.value_start["total"], lambda v: 20 + v / 0.85 * 1100
    a, b, c = x(start), x(start + sign), x(start + total)
    return svg(
        1160,
        190,
        [
            f'<rect x="{x(0):.1f}" y="60" width="{a - x(0):.1f}" height="58" fill="{BLUE}"/>',
            f'<rect x="{a:.1f}" y="60" width="{b - a:.1f}" height="58" fill="{INK}"/>',
            f'<rect x="{b:.1f}" y="60" width="{c - b:.1f}" height="58" fill="{RULE}"/>',
            text(x(0) + 16, 96, f"Monoton model {tr(start)}", 19, "#fff", weight=700),
            text((b + c) / 2, 96, tr(rest), 19, INK, "middle", 700),
            text(c, 44, f"8-fire {tr(d.value_end['total'])}", 19, FIRE, "end", 700),
            line(c, 52, c, 126, FIRE, 4),
            text(a - 4, 152, f"işaret kısıtı {tr(sign)}", 18, INK, "end", 700),
            text(
                a - 4,
                176,
                f"%95 aralık {tr(d.ci_low['sign constraints'])} ile {tr(d.ci_high['sign constraints'])}",
                15,
                MUTED,
                "end",
            ),
            text(b + 14, 152, "yapı ve girdiler", 18, INK, weight=700),
            text(b + 14, 176, "yakıtı görmeyen ağ, biriken ısı", 15, MUTED),
        ],
        "Monoton modelin doğruluk kaybının ayrıştırması",
    )


def offline() -> str:
    """Slide 10: rank correlation of offline measures with regret."""
    d = (
        pd.read_csv(R / "response_correlations_exploratory.csv")
        .set_index(["treatment", "predictor"])
        .rho
    )
    rows = [
        ("clean_error", "1 − doğrulama IoU"),
        ("response_error", "Tepki hatası"),
        ("wrong_way", "Ters tepki oranı"),
        ("tau_error", "Rastgele planlarda sıralama hatası"),
        ("strong_tau_error", "Güçlü planlarda sıralama hatası"),
        ("fuel_ratio", "Yakıta duyarlılık"),
    ]
    x, body = (lambda v: 740 + v * 360), []
    for v in (-1, -0.5, 0, 0.5, 1):
        body += [
            line(x(v), 40, x(v), 335, INK if v == 0 else RULE),
            text(x(v), 358, tr(v, 1), 14, MUTED, "middle"),
        ]
    body += [
        dot(380, 14, FIRE),
        text(394, 20, "inceltme", 17, FIRE, weight=700),
        dot(490, 14, GREY),
        text(504, 20, "yangın şeridi", 17, MUTED),
    ]
    for i, (key, name) in enumerate(rows):
        y, thin, fire = 66 + i * 49, d["thinning", key], d["firebreak", key]
        near = abs(thin - fire) < 0.06
        body += [
            text(0, y + 6, name, 19),
            dot(x(fire), y + (6 if near else 0), GREY, 7),
            dot(x(thin), y - (6 if near else 0), FIRE, 8),
            text(
                x(thin), y - (18 if near else 14), tr(thin, 2), 15, FIRE, "middle", 700
            ),
        ]
    return svg(1160, 366, body, "Çevrimdışı ölçütlerin regret ile korelasyonu")


def burn_map(z, before: str, after: str, mask: str) -> str:
    """Burned area after the plan (red), area saved by it (pale) and the treated cells (ink)."""
    b, a, m = z[before] >= 0.1, z[after] >= 0.1, z[mask]
    image = np.full((*b.shape, 3), 246, dtype=np.uint8)
    for where, rgb in (
        (b & ~a, (240, 190, 170)),
        (a, (212, 64, 31)),
        (z["fire"] >= 0.05, (120, 30, 12)),
        (m, (43, 38, 34)),
    ):
        image[where] = rgb
    fig = plt.figure(figsize=(4, 4), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image, interpolation="nearest")
    ax.contour(z["elevation"], 9, colors=INK, linewidths=0.5, alpha=0.35)
    ax.axis("off")
    buffer = io.BytesIO()
    fig.savefig(buffer)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}" alt="Yanan alan haritası">'


def macros() -> dict[str, str]:
    found = re.findall(
        r"\\newcommand\{\\(\w+)\}\{(.*)\}$",
        (ROOT / "paper/numbers.tex").read_text(),
        re.M,
    )
    clean = lambda v: (
        "??"
        if "pending" in v
        else re.sub(r"\\ensuremath\{(.*)\}", r"\1", v)
        .lstrip("=")
        .replace(",", "@")
        .replace(".", ",")
        .replace("@", ".")
        .replace("-", "−")
        .replace("<", "&lt; ")
    )
    return {k: clean(v) for k, v in found}


def main() -> None:
    values = macros()
    claim = re.search(
        r"\\newcommand\{\\budgetclaim\}\{(.)\}",
        (ROOT / "paper/src/draft.tex").read_text(),
    ).group(1)
    choose = lambda s: re.sub(
        r"\[\[(.*?)\]\]",
        lambda m: dict(part.split("|", 1) for part in m.group(1).split("||"))[claim],
        s,
        flags=re.S,
    )
    fill = lambda s: re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], choose(s))
    notes = (
        fill((HERE / "savunma_notlari.src.tex").read_text())
        .replace("−", "$-$")
        .replace("&lt; ", "$<$ ")
    )
    (HERE / "savunma_notlari.tex").write_text(notes)
    z = np.load(HERE / "haritalar.npz")
    values |= {
        f"{m}_{k}_yuzde": f"%{100 * float(z[f'{m}_{k}_value']):.0f}"
        for m in ("fc8", "mono")
        for k in ("promised", "realized")
    }
    values |= {
        f"{m}_{k}_harita": burn_map(
            z,
            f"{m}_before" if k == "promised" else "sim_before",
            f"{m}_{'promised' if k == 'promised' else 'real'}",
            f"{m}_mask",
        )
        for m in ("fc8", "mono")
        for k in ("promised", "realized")
    }
    # Video haritaların üstünü kaplar; açılmazsa ya da PDF alınırsa haritalar görünür.
    values["demo"] = (
        '<video src="demo.mp4" muted playsinline preload="auto" onerror="this.remove()"></video>'
        if (HERE / "demo.mp4").exists()
        else ""
    )
    values |= dict(
        senaryo=str(z["scenario"]),
        regret=regret(),
        siralama=ordering(),
        butce=budget(),
        protokol=protocol(),
        kayip=loss(),
        cevrimdisi=offline(),
    )
    html = fill((HERE / "planlama_5dk.src.html").read_text())
    (HERE / "planlama_5dk.html").write_text(html)
    slots = [int(s) for s in re.findall(r'data-sec="(\d+)"', html)]
    notes = re.findall(r'data-notes="([^"]*)"', html)
    for i, (sec, note) in enumerate(zip(slots, notes), 1):
        words = len(note.split())
        print(
            f"slayt {i:2}: {sec:3} sn, {words:3} kelime, saniyede {words / sec if sec else 0:.1f}"
        )
    print("toplam", sum(slots), "sn; bekleyen sayı:", html.count("??"))


if __name__ == "__main__":
    main()
