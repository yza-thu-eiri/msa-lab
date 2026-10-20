from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs" / "c06_c_historical_paired_audit"
SUMMARY_PATH = AUDIT_DIR / "layer1_step50000_token_effects_summary.json"
CSV_PATH = AUDIT_DIR / "layer1_step50000_token_effects.csv"
OUTPUT_PATH = (
    ROOT
    / "docs"
    / "learning"
    / "assets"
    / "router_training_diagnostic"
    / "06_layer1_token_effect_chain.png"
)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PATH.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if bold else FONT_PATH
    return ImageFont.truetype(path, size=size)


def _load_ntp_gaps() -> np.ndarray:
    values: list[float] = []
    with CSV_PATH.open(newline="") as handle:
        for row in csv.DictReader(handle):
            values.append(float(row["token_ntp_gap"]))
    return np.asarray(values, dtype=np.float64)


def _text_center(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
) -> None:
    box = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=3)
    width = box[2] - box[0]
    draw.multiline_text(
        (xy[0] - width / 2, xy[1]),
        text,
        font=font,
        fill="#111827",
        align="center",
        spacing=3,
    )


def _panel_frame(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=12, fill="#FFFFFF", outline="#D1D5DB", width=2)
    draw.text((left + 20, top + 16), title, font=_font(23, bold=True), fill="#111827")
    return left + 64, top + 72, right - 22, bottom - 70


def _draw_relative_rms(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    metrics: dict[str, dict[str, float]],
) -> None:
    left, top, right, bottom = _panel_frame(draw, box, "A. Internal relative RMS")
    stages = [
        ("Attention", "attention_output_relative_rms"),
        ("Block", "block_output_relative_rms"),
        ("Final norm", "final_norm_output_relative_rms"),
        ("Logits", "centered_logits_relative_rms"),
    ]
    quantiles = [("P50", "#3B82F6"), ("P90", "#F59E0B"), ("P99", "#EF4444")]
    min_log, max_log = math.log10(0.1), math.log10(100.0)

    for tick in [0.1, 1.0, 10.0, 100.0]:
        y = bottom - (math.log10(tick) - min_log) / (max_log - min_log) * (bottom - top)
        draw.line((left, y, right, y), fill="#E5E7EB", width=1)
        draw.text((left - 53, y - 9), f"{tick:g}%", font=_font(15), fill="#4B5563")

    group_width = (right - left) / len(stages)
    bar_width = 22
    for index, (label, key) in enumerate(stages):
        center = left + group_width * (index + 0.5)
        for q_index, (quantile, color) in enumerate(quantiles):
            value = 100.0 * metrics[key][quantile.lower()]
            y = bottom - (math.log10(value) - min_log) / (max_log - min_log) * (bottom - top)
            x0 = center + (q_index - 1) * (bar_width + 4) - bar_width / 2
            draw.rectangle((x0, y, x0 + bar_width, bottom), fill=color)
        _text_center(draw, (center, bottom + 12), label, _font(16))

    legend_x = right - 205
    for index, (label, color) in enumerate(quantiles):
        x = legend_x + index * 70
        draw.rectangle((x, top + 4, x + 14, top + 18), fill=color)
        draw.text((x + 19, top + 1), label, font=_font(14), fill="#374151")


def _draw_ntp_histogram(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    ntp_gap: np.ndarray,
) -> None:
    left, top, right, bottom = _panel_frame(draw, box, "B. Token NTP gap (P01–P99)")
    lo, hi = np.quantile(ntp_gap, [0.01, 0.99])
    visible = ntp_gap[(ntp_gap >= lo) & (ntp_gap <= hi)]
    counts, _ = np.histogram(visible, bins=90, range=(lo, hi))
    heights = 100.0 * counts / ntp_gap.size
    max_height = float(heights.max())
    for index, height in enumerate(heights):
        x0 = left + index / len(heights) * (right - left)
        x1 = left + (index + 1) / len(heights) * (right - left)
        y = bottom - height / max_height * (bottom - top)
        draw.rectangle((x0, y, max(x0 + 1, x1), bottom), fill="#6366F1")
    zero_x = left + (0.0 - lo) / (hi - lo) * (right - left)
    draw.line((zero_x, top, zero_x, bottom), fill="#111827", width=2)
    draw.line((left, bottom, right, bottom), fill="#6B7280", width=1)
    draw.text((left, bottom + 12), f"P01 {lo:.3f}", font=_font(15), fill="#374151")
    _text_center(draw, ((left + right) / 2, bottom + 12), f"median {np.median(ntp_gap):.6f}", _font(15))
    end_label = f"P99 {hi:.3f}"
    end_box = draw.textbbox((0, 0), end_label, font=_font(15))
    draw.text(
        (right - (end_box[2] - end_box[0]), bottom + 12),
        end_label,
        font=_font(15),
        fill="#374151",
    )
    draw.text((left + 8, top + 5), "Sparse NLL − Full NLL", font=_font(15), fill="#374151")


def _draw_outcomes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    outcome: dict[str, int],
) -> None:
    left, top, right, bottom = _panel_frame(draw, box, "C. FULL → SPARSE correctness")
    items = [
        ("correct\n→ correct", outcome["full_correct_sparse_correct"], "#10B981"),
        ("correct\n→ wrong", outcome["full_correct_sparse_wrong"], "#EF4444"),
        ("wrong\n→ correct", outcome["full_wrong_sparse_correct"], "#3B82F6"),
        ("wrong\n→ wrong", outcome["full_wrong_sparse_wrong"], "#9CA3AF"),
    ]
    maximum = max(count for _, count, _ in items)
    group_width = (right - left) / len(items)
    for index, (label, count, color) in enumerate(items):
        center = left + group_width * (index + 0.5)
        bar_width = group_width * 0.52
        height = count / maximum * (bottom - top)
        draw.rectangle(
            (center - bar_width / 2, bottom - height, center + bar_width / 2, bottom),
            fill=color,
        )
        _text_center(draw, (center, max(top, bottom - height - 27)), f"{count:,}", _font(16, bold=True))
        _text_center(draw, (center, bottom + 10), label, _font(15))
    draw.line((left, bottom, right, bottom), fill="#6B7280", width=1)


def main() -> None:
    with SUMMARY_PATH.open() as handle:
        summary = json.load(handle)
    ntp_gap = _load_ntp_gaps()

    image = Image.new("RGB", (1800, 650), "#F3F4F6")
    draw = ImageDraw.Draw(image)
    _text_center(
        draw,
        (900, 18),
        "Layer 1 / step 50k: sparse perturbation from attention to NTP",
        _font(30, bold=True),
    )

    panels = [(25, 75, 590, 625), (617, 75, 1183, 625), (1210, 75, 1775, 625)]
    _draw_relative_rms(draw, panels[0], summary["metrics"])
    _draw_ntp_histogram(draw, panels[1], ntp_gap)
    _draw_outcomes(draw, panels[2], summary["outcome_category_counts"])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
