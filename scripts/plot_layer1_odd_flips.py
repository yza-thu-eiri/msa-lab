from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs" / "c06_c_historical_paired_audit"
SOURCE_JSON = AUDIT_DIR / "layer1_step50000_odd_flip_replay.json"
OUTPUT_PATH = (
    ROOT
    / "docs"
    / "learning"
    / "assets"
    / "router_training_diagnostic"
    / "08_layer1_odd_flip_probability_flow.png"
)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PATH.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if bold else FONT_PATH
    return ImageFont.truetype(path, size=size)


def centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    text_font: ImageFont.FreeTypeFont,
) -> None:
    box = draw.multiline_textbbox((0, 0), text, font=text_font, align="center", spacing=3)
    draw.multiline_text(
        (xy[0] - (box[2] - box[0]) / 2, xy[1]),
        text,
        font=text_font,
        fill="#111827",
        align="center",
        spacing=3,
    )


def draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    summary: dict,
) -> None:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=12, fill="#FFFFFF", outline="#D1D5DB", width=2)
    centered_text(draw, ((left + right) / 2, top + 16), title, font(21, bold=True))

    chart_top = top + 80
    chart_bottom = bottom - 98
    colors = {"target": "#3B82F6", "competitor": "#EF4444", "residual": "#9CA3AF"}
    bar_width = 105
    centers = [left + (right - left) * 0.34, left + (right - left) * 0.66]
    for arm, center in zip(("full", "sparse"), centers, strict=True):
        target = summary["target_probability"][arm]["mean"]
        competitor = summary["highest_non_target_probability"][arm]["mean"]
        residual = summary["residual_probability_mass"][arm]["mean"]
        cursor = chart_bottom
        for label, value in (("target", target), ("competitor", competitor), ("residual", residual)):
            height = value * (chart_bottom - chart_top)
            draw.rectangle(
                (center - bar_width / 2, cursor - height, center + bar_width / 2, cursor),
                fill=colors[label],
            )
            if value >= 0.07:
                centered_text(draw, (center, cursor - height / 2 - 9), f"{value:.3f}", font(14, bold=True))
            cursor -= height
        centered_text(draw, (center, chart_bottom + 12), arm.upper(), font(16, bold=True))
        entropy = summary["entropy"][arm]["mean"]
        margin = summary["target_margin"][arm]["mean"]
        centered_text(draw, (center, chart_bottom + 40), f"H={entropy:.3f}\nmargin={margin:+.3f}", font(13))


def main() -> None:
    with SOURCE_JSON.open() as handle:
        data = json.load(handle)
    summaries = data["summaries"]

    image = Image.new("RGB", (1800, 700), "#F3F4F6")
    draw = ImageDraw.Draw(image)
    centered_text(draw, (900, 18), "Layer 1 / step 50k: probability-mass flow in top-1 flips", font(30, bold=True))

    panels = [
        (25, 80, 447, 670),
        (467, 80, 889, 670),
        (911, 80, 1333, 670),
        (1353, 80, 1775, 670),
    ]
    draw_panel(draw, panels[0], "Odd C: NLL improves", summaries["odd_c_nll_improved"])
    draw_panel(draw, panels[1], "Control C: NLL worsens", summaries["control_c_median_gap"])
    draw_panel(draw, panels[2], "Odd D: NLL worsens", summaries["odd_d_nll_worsened"])
    draw_panel(draw, panels[3], "Control D: NLL improves", summaries["control_d_median_gap"])

    legend = [("target", "#3B82F6"), ("highest non-target", "#EF4444"), ("remaining vocabulary", "#9CA3AF")]
    start_x = 610
    for index, (label, color) in enumerate(legend):
        x = start_x + index * 230
        draw.rectangle((x, 57, x + 15, 72), fill=color)
        draw.text((x + 21, 54), label, font=font(14), fill="#374151")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
