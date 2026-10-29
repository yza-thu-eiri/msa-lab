#!/usr/bin/env python3
"""从 attention morphology summary 绘制不依赖 matplotlib 的最小证据图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
DEFAULT_STEM = "layer1_step50000_attention_block_morphology"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-stem", default=DEFAULT_STEM)
    args = parser.parse_args()
    if Path(args.input_stem).name != args.input_stem:
        parser.error("--input-stem 只能是文件名，不能包含目录")
    return args


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PATH.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if bold else FONT_PATH
    return ImageFont.truetype(path, size=size)


def panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    *,
    y_min: float,
    y_max: float,
    y_ticks: list[float],
) -> tuple[float, float, float, float]:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=12, fill="#FFFFFF", outline="#D1D5DB", width=2)
    draw.text((left + 18, top + 14), title, font=font(21, bold=True), fill="#111827")
    plot = (left + 70, top + 62, right - 24, bottom - 54)
    x0, y0, x1, y1 = plot
    for tick in y_ticks:
        y = y1 - (tick - y_min) / (y_max - y_min) * (y1 - y0)
        draw.line((x0, y, x1, y), fill="#E5E7EB", width=1)
        label = f"{tick:.2f}" if y_max <= 1.0 else f"{tick:g}"
        label_box = draw.textbbox((0, 0), label, font=font(14))
        draw.text((x0 - (label_box[2] - label_box[0]) - 8, y - 8), label, font=font(14), fill="#4B5563")
    draw.line((x0, y1, x1, y1), fill="#6B7280", width=1)
    return plot


def draw_series(
    draw: ImageDraw.ImageDraw,
    plot: tuple[float, float, float, float],
    values: list[float],
    *,
    y_min: float,
    y_max: float,
    color: str,
) -> None:
    x0, y0, x1, y1 = plot
    points = []
    for offset, value in enumerate(values):
        x = x0 + offset / (len(values) - 1) * (x1 - x0)
        y = y1 - (value - y_min) / (y_max - y_min) * (y1 - y0)
        points.append((x, y))
    draw.line(points, fill=color, width=4, joint="curve")
    for x, y in points:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)


def draw_x_axis(
    draw: ImageDraw.ImageDraw,
    plot: tuple[float, float, float, float],
) -> None:
    x0, _y0, x1, y1 = plot
    for offset in (0, 3, 7, 11, 15):
        x = x0 + offset / 15 * (x1 - x0)
        label = str(offset)
        box = draw.textbbox((0, 0), label, font=font(14))
        draw.text((x - (box[2] - box[0]) / 2, y1 + 10), label, font=font(14), fill="#4B5563")
    label = "query offset inside local block"
    box = draw.textbbox((0, 0), label, font=font(13))
    draw.text(((x0 + x1 - (box[2] - box[0])) / 2, y1 + 31), label, font=font(13), fill="#6B7280")


def draw_legend(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    items = [
        ("local", "#2563EB"),
        ("peak-selected nonlocal", "#DC2626"),
        ("total-selected nonlocal", "#059669"),
    ]
    cursor = x
    for label, color in items:
        draw.line((cursor, y + 8, cursor + 28, y + 8), fill=color, width=4)
        draw.text((cursor + 36, y), label, font=font(14), fill="#374151")
        cursor += 210 if label == "local" else 300


def main() -> None:
    args = parse_args()
    summary_path = AUDIT_DIR / f"{args.input_stem}.json"
    output_path = AUDIT_DIR / f"{args.input_stem}.png"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    offsets = summary["by_block_offset"]

    metric_names = [
        ("local_neff", "local_neff_fraction"),
        ("peak_nonlocal_neff", "peak_nonlocal_neff_fraction"),
        ("total_nonlocal_neff", "total_nonlocal_neff_fraction"),
    ]
    absolute = [[offsets[str(i)]["metrics"][name]["mean"] for i in range(16)] for name, _ in metric_names]
    normalized = [[offsets[str(i)]["metrics"][name]["mean"] for i in range(16)] for _, name in metric_names]
    agreement = [offsets[str(i)]["peak_total_nonlocal_block_match_rate"] for i in range(16)]

    image = Image.new("RGB", (1800, 720), "#F3F4F6")
    draw = ImageDraw.Draw(image)
    draw.text((38, 18), "Layer 1 / step 50k — FULL attention block morphology", font=font(29, bold=True), fill="#111827")
    draw.text((1110, 26), "mean over held-out [token, KV-group] rows", font=font(17), fill="#4B5563")

    draw_legend(draw, 390, 66)
    first = panel(draw, (25, 100, 590, 695), "A. Effective tokens  N_eff", y_min=0.0, y_max=4.0, y_ticks=[0, 1, 2, 3, 4])
    second = panel(draw, (617, 100, 1183, 695), "B. N_eff / visible tokens", y_min=0.0, y_max=1.0, y_ticks=[0, 0.25, 0.50, 0.75, 1.0])
    third = panel(draw, (1210, 100, 1775, 695), "C. Peak/total nonlocal identity", y_min=0.0, y_max=1.0, y_ticks=[0, 0.25, 0.50, 0.75, 1.0])

    colors = ["#2563EB", "#DC2626", "#059669"]
    for values, color in zip(absolute, colors):
        draw_series(draw, first, values, y_min=0.0, y_max=4.0, color=color)
    for values, color in zip(normalized, colors):
        draw_series(draw, second, values, y_min=0.0, y_max=1.0, color=color)
    draw_series(draw, third, agreement, y_min=0.0, y_max=1.0, color="#7C3AED")
    for plot in (first, second, third):
        draw_x_axis(draw, plot)

    image.save(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
