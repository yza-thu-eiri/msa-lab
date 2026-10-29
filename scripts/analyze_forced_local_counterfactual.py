#!/usr/bin/env python3
"""把 forced-local counterfactual 的三层证据连接到同一 token identity。"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
STEM = "layer1_step50000_forced_local_counterfactual"
SOURCE_JSON = AUDIT_DIR / f"{STEM}.json"
GROUP_CSV = AUDIT_DIR / f"{STEM}_changed_group_rows.csv"
TOKEN_CSV = AUDIT_DIR / f"{STEM}_affected_tokens.csv"
OUTPUT_JSON = AUDIT_DIR / f"{STEM}_progression.json"
OUTPUT_CSV = AUDIT_DIR / f"{STEM}_progression_by_affected_token.csv"
OUTPUT_PNG = AUDIT_DIR / f"{STEM}_progression.png"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "forced_win_rate": float((values > 1e-12).mean()),
        "unforced_win_rate": float((values < -1e-12).mean()),
        "tie_rate": float((np.abs(values) <= 1e-12).mean()),
    }


def sign(value: float) -> str:
    if value > 1e-12:
        return "F"
    if value < -1e-12:
        return "U"
    return "T"


def transition(left: list[str], right: list[str]) -> dict[str, Any]:
    pairs = Counter(zip(left, right))
    comparable = sum(count for (a, b), count in pairs.items() if "T" not in (a, b))
    same = sum(count for (a, b), count in pairs.items() if a == b and a != "T")
    return {
        "pair_counts": {f"{a}->{b}": count for (a, b), count in sorted(pairs.items())},
        "non_tie_count": comparable,
        "same_winner_rate": same / comparable if comparable else float("nan"),
        "winner_flip_rate": 1.0 - same / comparable if comparable else float("nan"),
    }


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PATH.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if bold else FONT_PATH
    return ImageFont.truetype(path, size=size)


def draw_line_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, str, list[float]]],
    *,
    y_max: float,
) -> None:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=12, fill="#FFFFFF", outline="#D1D5DB", width=2)
    draw.text((left + 18, top + 14), title, font=font(21, bold=True), fill="#111827")
    x0, y0, x1, y1 = left + 70, top + 70, right - 25, bottom - 62
    for tick in np.linspace(0.0, y_max, 5):
        y = y1 - tick / y_max * (y1 - y0)
        draw.line((x0, y, x1, y), fill="#E5E7EB", width=1)
        draw.text((x0 - 52, y - 8), f"{tick:.2f}", font=font(13), fill="#4B5563")
    for label, color, values in series:
        points = []
        for offset, value in enumerate(values):
            x = x0 + offset / 15 * (x1 - x0)
            y = y1 - value / y_max * (y1 - y0)
            points.append((x, y))
        draw.line(points, fill=color, width=4)
        for x, y in points:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    for offset in (0, 3, 7, 11, 15):
        x = x0 + offset / 15 * (x1 - x0)
        draw.text((x - 6, y1 + 10), str(offset), font=font(13), fill="#4B5563")
    cursor = left + 90
    for label, color, _ in series:
        draw.line((cursor, bottom - 28, cursor + 25, bottom - 28), fill=color, width=4)
        draw.text((cursor + 32, bottom - 37), label, font=font(13), fill="#374151")
        cursor += 165


def draw_overall_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    layers: dict[str, dict[str, float]],
) -> None:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=12, fill="#FFFFFF", outline="#D1D5DB", width=2)
    draw.text((left + 18, top + 14), "C. Winner share on affected tokens", font=font(21, bold=True), fill="#111827")
    names = [("Coverage", "coverage"), ("Attention", "attention"), ("Block", "block"), ("NLL", "nll")]
    x0, x1 = left + 105, right - 25
    y = top + 100
    for label, key in names:
        forced = layers[key]["forced_win_rate"]
        unforced = layers[key]["unforced_win_rate"]
        tie = layers[key]["tie_rate"]
        draw.text((left + 18, y - 7), label, font=font(15, bold=True), fill="#374151")
        split_f = x0 + forced * (x1 - x0)
        split_u = split_f + unforced * (x1 - x0)
        draw.rectangle((x0, y, split_f, y + 34), fill="#2563EB")
        draw.rectangle((split_f, y, split_u, y + 34), fill="#DC2626")
        if tie:
            draw.rectangle((split_u, y, x1, y + 34), fill="#9CA3AF")
        draw.text((x0 + 8, y + 7), f"F {forced:.1%}", font=font(13), fill="#FFFFFF")
        draw.text((max(split_f + 8, x1 - 100), y + 7), f"U {unforced:.1%}", font=font(13), fill="#FFFFFF")
        y += 90
    draw.text((left + 26, bottom - 48), "Blue: forced-local wins   Red: unforced Max wins", font=font(14), fill="#4B5563")


def main() -> None:
    source = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    hkv = 2
    coverage_by_token: dict[tuple[int, int], list[float]] = defaultdict(list)
    with GROUP_CSV.open(newline="") as handle:
        group_rows = list(csv.DictReader(handle))
    for row in group_rows:
        key = (int(row["validation_window"]), int(row["query_position"]))
        coverage_by_token[key].append(float(row["coverage_advantage"]))

    with TOKEN_CSV.open(newline="") as handle:
        token_rows = list(csv.DictReader(handle))
    joined: list[dict[str, Any]] = []
    for row in token_rows:
        key = (int(row["validation_window"]), int(row["query_position"]))
        group_values = coverage_by_token[key]
        affected_group_count = int(row["affected_group_count"])
        if len(group_values) != affected_group_count:
            raise RuntimeError("affected token 与 changed group rows 无法对齐")
        values = {
            "coverage": sum(group_values) / hkv,
            "attention": float(row["attention_error_advantage"]),
            "block": float(row["block_error_advantage"]),
            "nll": float(row["nll_advantage"]),
        }
        signs = {name: sign(value) for name, value in values.items()}
        joined.append(
            {
                **row,
                "coverage_advantage": values["coverage"],
                "coverage_winner": signs["coverage"],
                "attention_winner": signs["attention"],
                "block_winner": signs["block"],
                "nll_winner": signs["nll"],
                "winner_path": ">".join(
                    signs[name] for name in ("coverage", "attention", "block", "nll")
                ),
            }
        )

    metric_fields = {
        "coverage": "coverage_advantage",
        "attention": "attention_error_advantage",
        "block": "block_error_advantage",
        "nll": "nll_advantage",
    }
    arrays = {
        name: np.asarray([float(row[field]) for row in joined])
        for name, field in metric_fields.items()
    }
    signs = {
        name: [str(row[f"{name}_winner"]) for row in joined]
        for name in arrays
    }
    offsets = np.asarray([int(row["block_offset"]) for row in joined])
    layers = {name: stats(values) for name, values in arrays.items()}
    result = {
        "source": str(SOURCE_JSON.relative_to(ROOT)),
        "affected_tokens": len(joined),
        "sign_convention": "F=forced-local wins, U=unforced Max wins, T=exact tie",
        "layers": layers,
        "transitions": {
            "coverage_to_attention": transition(signs["coverage"], signs["attention"]),
            "attention_to_block": transition(signs["attention"], signs["block"]),
            "block_to_nll": transition(signs["block"], signs["nll"]),
            "attention_to_nll": transition(signs["attention"], signs["nll"]),
        },
        "winner_paths": dict(sorted(Counter(row["winner_path"] for row in joined).items())),
        "by_block_offset": {},
        "checks": {
            "changed_group_rows": len(group_rows),
            "changed_group_rows_match_source": len(group_rows)
            == source["group_rows"]["changed_group_rows"],
            "affected_tokens_match_source": len(joined)
            == source["affected_tokens"]["affected_tokens"],
            "affected_group_counts_close": sum(int(row["affected_group_count"]) for row in joined)
            == len(group_rows),
        },
    }
    for offset in range(16):
        mask = offsets == offset
        result["by_block_offset"][str(offset)] = {
            "affected_tokens": int(mask.sum()),
            "affected_token_rate": source["by_block_offset"][str(offset)]["tokens"][
                "affected_token_rate"
            ],
            "layers": {name: stats(values[mask]) for name, values in arrays.items()},
        }

    OUTPUT_JSON.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fieldnames = list(joined[0])
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(joined)

    affected_rates = [
        result["by_block_offset"][str(offset)]["affected_token_rate"]
        for offset in range(16)
    ]
    win_series = []
    colors = {"coverage": "#7C3AED", "attention": "#2563EB", "nll": "#059669"}
    for name in ("coverage", "attention", "nll"):
        win_series.append(
            (
                name,
                colors[name],
                [
                    result["by_block_offset"][str(offset)]["layers"][name][
                        "forced_win_rate"
                    ]
                    for offset in range(16)
                ],
            )
        )
    image = Image.new("RGB", (1800, 650), "#F3F4F6")
    draw = ImageDraw.Draw(image)
    draw.text((35, 18), "Forced-local vs unforced Max — evidence progression", font=font(29, bold=True), fill="#111827")
    draw_line_panel(
        draw,
        (25, 75, 590, 625),
        "A. Support-affected token rate",
        [("affected", "#F59E0B", affected_rates)],
        y_max=0.40,
    )
    draw_line_panel(
        draw,
        (617, 75, 1183, 625),
        "B. Forced win rate by offset",
        win_series,
        y_max=1.0,
    )
    draw_overall_panel(draw, (1210, 75, 1775, 625), layers)
    image.save(OUTPUT_PNG)

    print(json.dumps({"layers": layers, "transitions": result["transitions"], "checks": result["checks"]}, indent=2, ensure_ascii=False))
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)
    print(OUTPUT_PNG)


if __name__ == "__main__":
    main()
