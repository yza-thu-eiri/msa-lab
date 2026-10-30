#!/usr/bin/env python3
"""从 C06 原始 metrics.jsonl 重建 Router 调查图表。"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/learning/assets/router_training_diagnostic"
RUNS = {
    "joint": ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/metrics.jsonl",
    "frozen_1x": ROOT / "runs/c06_b25_frozen_main_lr_sweep/index_lr_1x/metrics.jsonl",
    "fixed_10x": ROOT
    / "runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_10x/metrics.jsonl",
}
FUNCTION_AUDIT = ROOT / (
    "runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/"
    "fixed_batch_function_audit.json"
)

WIDTH, HEIGHT = 1500, 820
BG = "#F8FAFC"
INK = "#172033"
MUTED = "#667085"
GRID = "#D9E0EA"
BLUE = "#2563EB"
ORANGE = "#E56B2F"
GREEN = "#17845C"
PURPLE = "#7656C9"
RED = "#C83E4D"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD_PATH if bold else FONT_PATH, size)


def load_rows(name: str) -> list[dict]:
    with RUNS[name].open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def series(rows: list[dict], key: str) -> list[tuple[float, float]]:
    result = []
    for row in rows:
        value = row.get("extras", {}).get(key)
        if value is not None:
            result.append((float(row["global_step"]), float(value)))
    return result


def moving_average(points: list[tuple[float, float]], window: int) -> list[tuple[float, float]]:
    if window <= 1:
        return points
    values = [value for _, value in points]
    smoothed = []
    for index, (step, _) in enumerate(points):
        lo = max(0, index - window // 2)
        hi = min(len(points), index + window // 2 + 1)
        smoothed.append((step, mean(values[lo:hi])))
    return smoothed


def fmt_step(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000:g}k"
    return f"{value:g}"


class Canvas:
    def __init__(self, title: str, subtitle: str):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        self.draw = ImageDraw.Draw(self.image)
        self.draw.text((70, 38), title, fill=INK, font=font(34, bold=True))
        self.draw.text((70, 86), subtitle, fill=MUTED, font=font(19))

    def panel(
        self,
        box: tuple[int, int, int, int],
        title: str,
        lines: list[tuple[str, list[tuple[float, float]], str]],
        *,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        x_ticks: int = 5,
        y_ticks: int = 5,
        verticals: list[tuple[float, str, str]] | None = None,
    ) -> None:
        left, top, right, bottom = box
        plot_left, plot_top = left + 92, top + 58
        plot_right, plot_bottom = right - 28, bottom - 62
        self.draw.rounded_rectangle(box, radius=18, fill="white", outline="#E5EAF1", width=2)
        self.draw.text((left + 28, top + 20), title, fill=INK, font=font(21, bold=True))

        all_points = [point for _, points, _ in lines for point in points]
        if not all_points:
            raise ValueError(f"panel {title!r} has no data")
        xs = [x for x, _ in all_points]
        ys = [y for _, y in all_points]
        xmin, xmax = xlim or (min(xs), max(xs))
        ymin, ymax = ylim or (min(ys), max(ys))
        if ymax == ymin:
            pad = max(abs(ymax) * 0.05, 1e-3)
            ymin, ymax = ymin - pad, ymax + pad

        def px(x: float) -> float:
            return plot_left + (x - xmin) / (xmax - xmin) * (plot_right - plot_left)

        def py(y: float) -> float:
            return plot_bottom - (y - ymin) / (ymax - ymin) * (plot_bottom - plot_top)

        for index in range(y_ticks + 1):
            value = ymin + (ymax - ymin) * index / y_ticks
            y = py(value)
            self.draw.line((plot_left, y, plot_right, y), fill=GRID, width=1)
            label = f"{value:.3f}" if abs(ymax - ymin) < 1 else f"{value:.2f}"
            self.draw.text((plot_left - 12, y), label, fill=MUTED, font=font(15), anchor="rm")
        for index in range(x_ticks + 1):
            value = xmin + (xmax - xmin) * index / x_ticks
            x = px(value)
            self.draw.line((x, plot_top, x, plot_bottom), fill=GRID, width=1)
            self.draw.text((x, plot_bottom + 15), fmt_step(value), fill=MUTED, font=font(15), anchor="ma")

        for value, label, color in verticals or []:
            if xmin <= value <= xmax:
                x = px(value)
                self.draw.line((x, plot_top, x, plot_bottom), fill=color, width=2)
                self.draw.text((x + 7, plot_top + 7), label, fill=color, font=font(14, bold=True))

        for label, points, color in lines:
            clipped = [(x, y) for x, y in points if xmin <= x <= xmax]
            coords = [(px(x), py(y)) for x, y in clipped]
            if len(coords) >= 2:
                self.draw.line(coords, fill=color, width=4, joint="curve")
            elif coords:
                x, y = coords[0]
                self.draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)

        legend_x = plot_left
        for label, _, color in lines:
            self.draw.line((legend_x, bottom - 27, legend_x + 34, bottom - 27), fill=color, width=5)
            self.draw.text((legend_x + 43, bottom - 27), label, fill=INK, font=font(15), anchor="lm")
            legend_x += 58 + self.draw.textlength(label, font=font(15))
        self.draw.text((plot_right, plot_bottom + 38), "training step", fill=MUTED, font=font(15), anchor="ra")

    def note(self, xy: tuple[int, int], title: str, body: str, color: str = BLUE) -> None:
        x, y = xy
        self.draw.rounded_rectangle((x, y, x + 520, y + 70), radius=12, fill="#F1F5F9")
        self.draw.rectangle((x, y, x + 7, y + 70), fill=color)
        self.draw.text((x + 22, y + 13), title, fill=color, font=font(16, bold=True))
        self.draw.text((x + 22, y + 39), body, fill=INK, font=font(15))

    def save(self, filename: str) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        self.image.save(OUT / filename, optimize=True)


def figure_joint(rows: list[dict]) -> None:
    loss = series(rows, "eval_loss")
    kl = series(rows, "eval_routing_kl")
    loss_min = min(loss, key=lambda point: point[1])
    canvas = Canvas(
        "Clue 1 — LM converges, Router tracking deteriorates",
        "R0 · layer 1 MSA · Main and Index trained jointly · held-out metrics",
    )
    canvas.panel(
        (50, 135, 735, 740),
        "Held-out language-model loss",
        [("validation LM loss", loss, BLUE)],
        ylim=(1.60, 2.90),
        verticals=[(loss_min[0], f"minimum {loss_min[0]:.0f}", GREEN)],
    )
    canvas.panel(
        (765, 135, 1450, 740),
        "Held-out routing KL",
        [("validation routing KL", kl, ORANGE)],
        ylim=(0.0, 0.38),
        verticals=[(loss_min[0], "LM minimum", GREEN)],
    )
    canvas.save("01_joint_training_divergence.png")


def figure_frozen(rows: list[dict]) -> None:
    train = moving_average(series(rows, "routing_kl"), 21)
    valid = series(rows, "eval_routing_kl")
    valid_min = min(valid, key=lambda point: point[1])
    canvas = Canvas(
        "Clue 2 — Frozen Main, same plateau",
        "R2 · only Index trains · changing batches · LR multiplier 1× · train curve is a 21-point moving average",
    )
    canvas.panel(
        (80, 145, 1420, 675),
        "Routing KL under a stationary teacher",
        [("train KL (smoothed)", train, BLUE), ("held-out KL", valid, ORANGE)],
        ylim=(0.235, 0.252),
        verticals=[(valid_min[0], f"held-out minimum {valid_min[0]:.0f}", GREEN)],
    )
    early = mean(value for _, value in valid[:100])
    late = mean(value for _, value in valid[-100:])
    canvas.note(
        (490, 704),
        "Net change is negligible",
        f"first 100 held-out mean {early:.6f}  →  last 100 mean {late:.6f}",
        PURPLE,
    )
    canvas.save("02_frozen_main_1x_plateau.png")


def figure_fixed(rows: list[dict]) -> None:
    train = series(rows, "routing_kl")
    valid = series(rows, "eval_routing_kl")
    train_min = min(train, key=lambda point: point[1])
    valid_max = max(valid, key=lambda point: point[1])
    canvas = Canvas(
        "Clue 3 — The repeated batch improves; held-out tracking worsens",
        "R3 · only Index trains · exact same 32×128 batch every step · LR multiplier 10×",
    )
    common = [("fixed-batch train KL", train, BLUE), ("held-out KL", valid, ORANGE)]
    canvas.panel(
        (50, 145, 735, 735),
        "First 10k steps",
        common,
        xlim=(0, 10_000),
        ylim=(0.20, 0.30),
        verticals=[(valid_max[0], f"held-out max {valid_max[0]:.0f}", RED)],
    )
    canvas.panel(
        (765, 145, 1450, 735),
        "Full run",
        common,
        xlim=(0, 245_540),
        ylim=(0.20, 0.30),
        verticals=[(train_min[0], f"train min {train_min[0]:.0f}", GREEN)],
    )
    canvas.save("03_fixed_batch_10x_overfit.png")


def figure_motion(rows: list[dict]) -> None:
    q_delta = series(rows, "q_index_parameter_delta")
    k_delta = series(rows, "k_index_parameter_delta")
    q_grad = moving_average(series(rows, "q_index_grad_norm"), 101)
    k_grad = moving_average(series(rows, "k_index_grad_norm"), 101)
    canvas = Canvas(
        "Clue 4 — Parameters keep moving after the loss plateaus",
        "R3 · distances are measured from the probe start · gradient curves use a 101-point moving average",
    )
    canvas.panel(
        (50, 145, 735, 735),
        "Index parameter distance from start",
        [("Q distance", q_delta, PURPLE), ("K distance", k_delta, GREEN)],
        ylim=(0, 33),
        verticals=[(16_200, "train KL minimum", RED)],
    )
    canvas.panel(
        (765, 145, 1450, 735),
        "Pre-clipping gradient norm",
        [("Q grad norm", q_grad, PURPLE), ("K grad norm", k_grad, GREEN)],
        ylim=(0, 0.085),
        verticals=[(16_200, "train KL minimum", RED)],
    )
    canvas.save("04_parameter_motion_after_plateau.png")


def figure_function_audit() -> None:
    audit = json.loads(FUNCTION_AUDIT.read_text(encoding="utf-8"))
    records = audit["records"]
    steps = [0 if row["label"] == "source" else row["global_step"] for row in records]
    m0 = [(step, row["effective_m_relative_delta_from_source_per_group"][0]) for step, row in zip(steps, records)]
    m1 = [(step, row["effective_m_relative_delta_from_source_per_group"][1]) for step, row in zip(steps, records)]
    transitions = [(step, row) for step, row in zip(steps, records) if "from_previous" in row]
    logit_ratio = [
        (step, row["from_previous"]["centered_logit_delta_over_previous_rms"])
        for step, row in transitions
    ]
    improved = [
        (step, row["from_previous"]["row_kl_improved_fraction"])
        for step, row in transitions
    ]
    worsened = [
        (step, row["from_previous"]["row_kl_worsened_fraction"])
        for step, row in transitions
    ]
    xmax = max(steps)
    canvas = Canvas(
        "Clue 5 — The operator moves; the fixed-batch function barely does",
        "R4 formal · same fixed batch replayed at six checkpoints · source is plotted at experiment step 0",
    )
    canvas.panel(
        (25, 145, 495, 735),
        "Effective M drift from source",
        [("group 0", m0, PURPLE), ("group 1", m1, GREEN)],
        xlim=(0, xmax),
        ylim=(0, 5.5),
        x_ticks=4,
    )
    canvas.panel(
        (515, 145, 985, 735),
        "Centered-logit change ratio",
        [("delta / previous RMS", logit_ratio, BLUE)],
        xlim=(0, xmax),
        ylim=(0, 0.12),
        x_ticks=4,
    )
    canvas.panel(
        (1005, 145, 1475, 735),
        "Rows improving vs worsening",
        [("improved", improved, GREEN), ("worsened", worsened, RED)],
        xlim=(0, xmax),
        ylim=(0.30, 0.70),
        x_ticks=4,
    )
    canvas.save("05_fixed_batch_function_audit.png")


def main() -> None:
    joint = load_rows("joint")
    frozen = load_rows("frozen_1x")
    fixed = load_rows("fixed_10x")
    figure_joint(joint)
    figure_frozen(frozen)
    figure_fixed(fixed)
    figure_motion(fixed)
    if FUNCTION_AUDIT.is_file():
        figure_function_audit()

    joint_loss = series(joint, "eval_loss")
    frozen_valid = series(frozen, "eval_routing_kl")
    fixed_train = series(fixed, "routing_kl")
    fixed_valid = series(fixed, "eval_routing_kl")
    print(f"joint LM min: {min(joint_loss, key=lambda point: point[1])}")
    print(f"frozen 1x held-out KL min: {min(frozen_valid, key=lambda point: point[1])}")
    print(f"fixed 10x train KL min: {min(fixed_train, key=lambda point: point[1])}")
    print(f"fixed 10x held-out KL max: {max(fixed_valid, key=lambda point: point[1])}")
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
