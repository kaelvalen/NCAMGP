"""Demo videosu (demo_senaryosu.md): 35 sn, sessiz, 1280x720.

uv run python presentation/video.py arama   GPU, tek senaryo: ara planlar; son plan kayıtlı planla karşılaştırılır
uv run python presentation/video.py kareler CPU: kareler ve demo.mp4
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.experiments import exploitation as ex  # noqa: E402

SEED, TREATMENT, FPS, W, H = 42, "thinning", 25, 1280, 720
MODELS = {
    "fc8": ("8-fire, tepki garantisi yok", (212, 64, 31)),
    "mono": ("Monoton, tepki garantili", (45, 100, 184)),
}
PAPER, INK, MUTED = (241, 243, 238), (43, 38, 34), (102, 94, 86)
EVERY = tuple(ex.N_RANDOM + (g + 1) * ex.POP for g in range(ex.GENS))


def scenario() -> tuple:
    number = int(np.load(HERE / "haritalar.npz")["scenario"])
    sim = ex.simulator("heat")
    return (
        number,
        sim,
        ex.build_scenarios(sim, number, 1, "cuda"),
    )  # rastgele sayılar cihaza bağlı


@torch.no_grad()
def search(device: str = "cuda") -> None:
    number, sim, scen = scenario()
    saved = torch.load(ex.OUT / "heat" / "plans.pt", weights_only=True)
    out = {}
    runs = np.genfromtxt(
        HERE.parent / "results/planning/heat_exploitation.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )
    row = sorted(set(runs["scenario"])).index(number)
    for name in MODELS:
        score = ex.Evaluator(
            ex.model_rollout(ex._load(name, "heat", SEED, device), scen),
            scen,
            ex.RATIOS[TREATMENT],
        )
        found = ex.optimize(score, scen.seeds, checkpoints=EVERY)
        final = saved[f"{name}/{SEED}/{TREATMENT}"][row]
        masks = [
            ex.rasterize(x.cpu()[None], scen.eligible.cpu())
            for x in (found["x"][0], final)
        ]
        same = bool((masks[0] == masks[1]).all())
        print(
            name,
            "vaat",
            round(float(found["p"][0]), 3),
            "kayıtlı planla aynı hücreler:",
            same,
        )
        out |= {
            f"{name}_random": found["random_x"][0].cpu().numpy(),
            f"{name}_final": final.numpy(),
            f"{name}_same": same,
            f"{name}_best": torch.stack(
                [found["start_x"][0]] + [found["trace"][k][0][0] for k in EVERY]
            )
            .cpu()
            .numpy(),
        }
    np.savez_compressed(HERE / "arama.npz", **out)


def to_cpu(scen: ex.Scenarios) -> ex.Scenarios:
    history = [
        type(h)(**{k: v.cpu() for k, v in vars(h).items()}) for h in scen.history
    ]
    return ex.Scenarios(scen.static.cpu(), history, scen.eligible.cpu(), scen.seeds)


@torch.no_grad()
def spread(rollout, mask: torch.Tensor, ratio: float) -> list[np.ndarray]:
    """Burned cells after every step from the treatment on; the rollouts read the horizon from the module."""
    end, out = ex.T_END, []
    try:
        for t in range(ex.T_TREAT, end + 1):
            ex.T_END = t
            out.append(
                (
                    rollout(torch.zeros(1, dtype=torch.long), mask, ratio)[0, 0]
                    >= ex.BURNED
                ).numpy()
            )
    finally:
        ex.T_END = end
    return out


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = subprocess.run(
        [
            "fc-match",
            "-f",
            "%{file}",
            f"Overpass,Calibri,DejaVu Sans:weight={200 if bold else 80}",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return ImageFont.truetype(path, size)


class Canvas:
    def __init__(self, elevation: np.ndarray, front: np.ndarray) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(4, 4), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.contour(elevation, 9, colors="k", linewidths=0.7)
        ax.set(xlim=(-0.5, 63.5), ylim=(63.5, -0.5))
        ax.axis("off")
        fig.patch.set_alpha(0)
        fig.canvas.draw()
        alpha = np.asarray(fig.canvas.buffer_rgba())[..., 3]
        self.lines, self.front = Image.fromarray((alpha * 0.32).astype(np.uint8)), front
        self.fonts = {
            (s, b): font(s, b) for s in (20, 24, 30, 40) for b in (False, True)
        }

    def frame(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        image = Image.new("RGB", (W, H), PAPER)
        return image, ImageDraw.Draw(image)

    def map(
        self,
        image,
        x: int,
        y: int,
        size: int,
        burned=None,
        saved=None,
        plan=None,
        front=None,
    ) -> None:
        cells = np.full((64, 64, 3), 246, dtype=np.uint8)
        for where, rgb in (
            (saved, (240, 190, 170)),
            (burned, (212, 64, 31)),
            (self.front if front is None else front, (120, 30, 12)),
            (plan, INK),
        ):
            if where is not None:
                cells[where] = rgb
        tile = Image.fromarray(cells).resize((size, size), Image.NEAREST)
        tile.paste((43, 38, 34), mask=self.lines.resize((size, size), Image.LANCZOS))
        image.paste(tile, (x, y))
        ImageDraw.Draw(image).rectangle(
            (x, y, x + size, y + size), outline=(200, 205, 194)
        )

    def text(self, draw, x, y, s, size=24, bold=False, color=INK, anchor="la") -> None:
        draw.text((x, y), s, font=self.fonts[size, bold], fill=color, anchor=anchor)


def percent(before: np.ndarray, after: np.ndarray, plan: np.ndarray) -> str:
    return (
        f"%{100 * ((before & ~plan).sum() - (after & ~plan).sum()) / before.sum():.0f}"
    )


@torch.no_grad()
def frames():
    number, sim, scen = scenario()
    scen, data, ratio = to_cpu(scen), np.load(HERE / "arama.npz"), ex.RATIOS[TREATMENT]
    raster = lambda x: ex.rasterize(torch.as_tensor(x)[None], scen.eligible)
    front = (scen.history[-1].fire[0, 0] >= 0.05).numpy()
    c, none = Canvas(scen.static[0, 0].numpy(), front), torch.zeros_like(scen.eligible)
    truth, worlds = ex.simulator_rollout(sim, scen), {}
    for name in MODELS:
        model, mask = (
            ex.model_rollout(ex._load(name, "heat", SEED, "cpu"), scen),
            raster(data[f"{name}_final"]),
        )
        worlds[name] = dict(
            plan=mask[0, 0].numpy(),
            vaat=(spread(model, none, 1.0), spread(model, mask, ratio)),
            sonuç=(spread(truth, none, 1.0), spread(truth, mask, ratio)),
        )
    note = f"İkinci simülatör, inceltme, senaryo {number}, regret farkında 32 senaryonun medyanı"
    temsili = "" if all(data[f"{m}_same"] for m in MODELS) else " (ara planlar temsili)"

    def finish(image, draw):
        c.text(draw, 60, 684, note, 20, color=MUTED)
        c.text(
            draw,
            1220,
            684,
            "siyah inceltilen, kırmızı yanan, açık kurtulan",
            20,
            color=MUTED,
            anchor="ra",
        )
        return image

    for i in range(5 * FPS):  # yangın başlar, 8 adım
        step = min(int(i / (4 * FPS) * (ex.T_TREAT + 1)), ex.T_TREAT)
        image, draw = c.frame()
        c.text(draw, 60, 40, "Yangın başlıyor", 40, True)
        burned = (scen.history[0].fuel - scen.history[step].fuel)[
            0, 0
        ].numpy() >= ex.BURNED
        c.map(
            image,
            370,
            118,
            540,
            burned=burned,
            front=(scen.history[step].fire[0, 0] >= 0.05).numpy(),
        )
        c.text(draw, 60, 130, f"adım {step}", 30)
        yield finish(image, draw)
    masks = {
        m: [
            raster(x)[0, 0].numpy()
            for x in np.concatenate([data[f"{m}_random"], data[f"{m}_best"]])
        ]
        for m in MODELS
    }
    random, best = len(data["fc8_random"]), len(EVERY) + 1
    for i in range(
        7 * FPS
    ):  # arama: önce rastgele planlar, sonra o ana kadarki en iyi plan
        early = i < 2.5 * FPS
        k = (
            int(i / (2.5 * FPS) * random)
            if early
            else random + min(int((i - 2.5 * FPS) / (3.8 * FPS) * best), best - 1)
        )
        count = k + 1 if early else ex.N_RANDOM + (k - random) * ex.POP
        image, draw = c.frame()
        c.text(
            draw,
            60,
            40,
            ("Rastgele planlar" if early else "Arama, şimdiye kadarki en iyi plan")
            + temsili,
            40,
            True,
        )
        c.text(
            draw, 1220, 46, f"{count:,}".replace(",", ".") + " plan", 30, anchor="ra"
        )
        for j, (m, (label, color)) in enumerate(MODELS.items()):
            c.map(image, 130 + j * 540, 160, 480, plan=masks[m][k])
            c.text(draw, 130 + j * 540, 120, label, 24, True, color)
        yield finish(image, draw)
    for m, (label, color) in MODELS.items():  # vaat ve sonuç
        for i in range(8 * FPS):
            t = min(int(i / (5 * FPS) * 33), 32)
            image, draw = c.frame()
            c.text(draw, 60, 40, label, 40, True, color)
            for j, (key, title) in enumerate(
                (("vaat", "Modelin içinde"), ("sonuç", "Simülatörde, aynı plan"))
            ):
                before, after = worlds[m][key]
                c.map(
                    image,
                    130 + j * 540,
                    150,
                    460,
                    burned=after[t],
                    saved=before[t] & ~after[t],
                    plan=worlds[m]["plan"],
                )
                c.text(draw, 130 + j * 540, 112, title, 24)
                if i > 5.2 * FPS:
                    c.text(
                        draw,
                        130 + j * 540,
                        622,
                        f"{key} {percent(before[-1], after[-1], worlds[m]['plan'])} daha az yanan alan",
                        30,
                        True,
                    )
            yield finish(image, draw)
    image, draw = c.frame()  # dört harita
    c.text(draw, 60, 40, "Aynı yangın, aynı arama, iki model", 40, True)
    for j, (m, key) in enumerate((m, k) for m in MODELS for k in ("vaat", "sonuç")):
        x, (before, after) = 60 + j * 280 + (j // 2) * 40, worlds[m][key]
        c.map(
            image,
            x,
            210,
            262,
            burned=after[-1],
            saved=before[-1] & ~after[-1],
            plan=worlds[m]["plan"],
        )
        c.text(
            draw,
            x,
            488,
            f"{key} {percent(before[-1], after[-1], worlds[m]['plan'])}",
            30,
            True,
        )
        if key == "vaat":
            c.text(draw, x, 168, MODELS[m][0], 24, True, MODELS[m][1])
    finish(image, draw)
    for _ in range(7 * FPS):
        yield image


def render() -> None:
    ffmpeg = sys.argv[2]
    pipe = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(HERE / "demo.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    count = 0
    for image in frames():
        pipe.stdin.write(image.tobytes())
        count += 1
    pipe.stdin.close()
    assert pipe.wait() == 0
    print(count, "kare,", count / FPS, "sn")


if __name__ == "__main__":
    render() if sys.argv[1] == "kareler" else search()
