from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs" / "c06_c_historical_paired_audit"
SOURCE_CSV = AUDIT_DIR / "layer1_step50000_token_effects.csv"
SUMMARY_JSON = AUDIT_DIR / "layer1_step50000_token_cohort_summary.json"
MEMBERSHIP_CSV = AUDIT_DIR / "layer1_step50000_token_cohort_membership.csv"
TABLE_CSV = AUDIT_DIR / "layer1_step50000_token_cohort_table.csv"
FIGURE_PATH = (
    ROOT
    / "docs"
    / "learning"
    / "assets"
    / "router_training_diagnostic"
    / "07_layer1_token_cohorts.png"
)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

COHORT_LABELS = {
    "all_active": "All active",
    "large_internal_small_task": "A: large internal\nsmall task",
    "small_internal_large_task": "B: small internal\nlarge task",
    "full_correct_sparse_wrong": "C: correct\n→ wrong",
    "full_wrong_sparse_correct": "D: wrong\n→ correct",
}

FLOAT_COLUMNS = [
    "attention_mass_loss_mean",
    "attention_output_relative_rms",
    "block_output_relative_rms",
    "final_norm_output_relative_rms",
    "centered_logits_delta_rms",
    "centered_logits_relative_rms",
    "output_kl_full_to_sparse",
    "full_true_token_probability",
    "sparse_true_token_probability",
    "true_token_probability_delta",
    "target_logit_delta",
    "logsumexp_delta",
    "token_ntp_gap",
]


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_PATH.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf") if bold else FONT_PATH
    return ImageFont.truetype(path, size=size)


def _load_rows() -> tuple[list[dict[str, str]], dict[str, np.ndarray]]:
    with SOURCE_CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    arrays = {
        column: np.asarray([float(row[column]) for row in rows], dtype=np.float64)
        for column in FLOAT_COLUMNS
    }
    arrays["abs_token_ntp_gap"] = np.abs(arrays["token_ntp_gap"])
    arrays["target_nll_contribution"] = -arrays["target_logit_delta"]
    arrays["normalizer_nll_contribution"] = arrays["logsumexp_delta"]
    return rows, arrays


def _distribution(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
    }


def _cohort_summary(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    target = arrays["target_nll_contribution"][mask]
    normalizer = arrays["normalizer_nll_contribution"][mask]
    gap = arrays["token_ntp_gap"][mask]
    opposite_sign = target * normalizer < 0
    return {
        "count": int(mask.sum()),
        "population_fraction": float(mask.mean()),
        "metrics": {
            key: _distribution(values[mask])
            for key, values in arrays.items()
        },
        "decomposition": {
            "mean_target_nll_contribution": float(target.mean()),
            "mean_normalizer_nll_contribution": float(normalizer.mean()),
            "mean_reconstructed_gap": float((target + normalizer).mean()),
            "max_identity_error": float(np.max(np.abs(target + normalizer - gap))),
            "opposite_sign_fraction": float(opposite_sign.mean()),
            "target_abs_dominates_fraction": float((np.abs(target) > np.abs(normalizer)).mean()),
            "normalizer_abs_dominates_fraction": float((np.abs(normalizer) > np.abs(target)).mean()),
        },
    }


def _categorical_summary(
    mask: np.ndarray,
    rows: list[dict[str, str]],
    gap: np.ndarray,
) -> dict[str, Any]:
    outcome = np.asarray([int(row["outcome_category"]) for row in rows], dtype=np.int64)[mask]
    top1_changed = np.asarray(
        [row["top1_changed"].lower() == "true" for row in rows],
        dtype=bool,
    )[mask]
    selected_gap = gap[mask]
    return {
        "ntp_gap_positive_count": int((selected_gap > 1e-6).sum()),
        "ntp_gap_negative_count": int((selected_gap < -1e-6).sum()),
        "ntp_gap_near_zero_count": int((np.abs(selected_gap) <= 1e-6).sum()),
        "top1_changed_count": int(top1_changed.sum()),
        "outcome_counts": {
            "full_correct_sparse_correct": int((outcome == 0).sum()),
            "full_correct_sparse_wrong": int((outcome == 1).sum()),
            "full_wrong_sparse_correct": int((outcome == 2).sum()),
            "full_wrong_sparse_wrong": int((outcome == 3).sum()),
        },
    }


def _build_masks(
    rows: list[dict[str, str]],
    arrays: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    logit_delta = arrays["centered_logits_delta_rms"]
    abs_gap = arrays["abs_token_ntp_gap"]
    thresholds = {
        "centered_logits_delta_rms_p50": float(np.quantile(logit_delta, 0.50)),
        "centered_logits_delta_rms_p90": float(np.quantile(logit_delta, 0.90)),
        "abs_token_ntp_gap_p50": float(np.quantile(abs_gap, 0.50)),
        "abs_token_ntp_gap_p90": float(np.quantile(abs_gap, 0.90)),
    }
    outcome = np.asarray([int(row["outcome_category"]) for row in rows], dtype=np.int64)
    masks = {
        "all_active": np.ones(len(rows), dtype=bool),
        "large_internal_small_task": (
            (logit_delta >= thresholds["centered_logits_delta_rms_p90"])
            & (abs_gap <= thresholds["abs_token_ntp_gap_p50"])
        ),
        "small_internal_large_task": (
            (logit_delta <= thresholds["centered_logits_delta_rms_p50"])
            & (abs_gap >= thresholds["abs_token_ntp_gap_p90"])
        ),
        "full_correct_sparse_wrong": outcome == 1,
        "full_wrong_sparse_correct": outcome == 2,
    }
    return thresholds, masks


def _write_membership(
    rows: list[dict[str, str]],
    masks: dict[str, np.ndarray],
) -> None:
    cohort_keys = [key for key in masks if key != "all_active"]
    fieldnames = [
        "source_row",
        "validation_window",
        "query_position",
        "validation_input_offset",
        "input_token_id",
        "target_token_id",
        *cohort_keys,
        "centered_logits_delta_rms",
        "token_ntp_gap",
        "target_logit_delta",
        "logsumexp_delta",
        "outcome_category",
    ]
    with MEMBERSHIP_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "source_row": index,
                    "validation_window": row["validation_window"],
                    "query_position": row["query_position"],
                    "validation_input_offset": row["validation_input_offset"],
                    "input_token_id": row["input_token_id"],
                    "target_token_id": row["target_token_id"],
                    **{key: int(masks[key][index]) for key in cohort_keys},
                    "centered_logits_delta_rms": row["centered_logits_delta_rms"],
                    "token_ntp_gap": row["token_ntp_gap"],
                    "target_logit_delta": row["target_logit_delta"],
                    "logsumexp_delta": row["logsumexp_delta"],
                    "outcome_category": row["outcome_category"],
                }
            )


def _write_table(summaries: dict[str, dict[str, Any]]) -> None:
    fields = [
        "cohort",
        "count",
        "population_fraction",
        "mass_loss_mean",
        "mass_loss_p50",
        "attention_relative_rms_p50",
        "block_relative_rms_p50",
        "final_norm_relative_rms_p50",
        "centered_logits_relative_rms_p50",
        "output_kl_p50",
        "target_logit_delta_mean",
        "logsumexp_delta_mean",
        "token_ntp_gap_mean",
        "token_ntp_gap_p10",
        "token_ntp_gap_p50",
        "token_ntp_gap_p90",
        "opposite_sign_fraction",
        "target_abs_dominates_fraction",
        "top1_changed_count",
    ]
    with TABLE_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, summary in summaries.items():
            metrics = summary["metrics"]
            writer.writerow(
                {
                    "cohort": key,
                    "count": summary["count"],
                    "population_fraction": summary["population_fraction"],
                    "mass_loss_mean": metrics["attention_mass_loss_mean"]["mean"],
                    "mass_loss_p50": metrics["attention_mass_loss_mean"]["p50"],
                    "attention_relative_rms_p50": metrics["attention_output_relative_rms"]["p50"],
                    "block_relative_rms_p50": metrics["block_output_relative_rms"]["p50"],
                    "final_norm_relative_rms_p50": metrics["final_norm_output_relative_rms"]["p50"],
                    "centered_logits_relative_rms_p50": metrics["centered_logits_relative_rms"]["p50"],
                    "output_kl_p50": metrics["output_kl_full_to_sparse"]["p50"],
                    "target_logit_delta_mean": metrics["target_logit_delta"]["mean"],
                    "logsumexp_delta_mean": metrics["logsumexp_delta"]["mean"],
                    "token_ntp_gap_mean": metrics["token_ntp_gap"]["mean"],
                    "token_ntp_gap_p10": metrics["token_ntp_gap"]["p10"],
                    "token_ntp_gap_p50": metrics["token_ntp_gap"]["p50"],
                    "token_ntp_gap_p90": metrics["token_ntp_gap"]["p90"],
                    "opposite_sign_fraction": summary["decomposition"]["opposite_sign_fraction"],
                    "target_abs_dominates_fraction": summary["decomposition"]["target_abs_dominates_fraction"],
                    "top1_changed_count": summary["categorical"]["top1_changed_count"],
                }
            )


def _centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
) -> None:
    box = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=3)
    draw.multiline_text(
        (xy[0] - (box[2] - box[0]) / 2, xy[1]),
        text,
        font=font,
        fill="#111827",
        align="center",
        spacing=3,
    )


def _panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=12, fill="#FFFFFF", outline="#D1D5DB", width=2)
    draw.text((left + 20, top + 16), title, font=_font(22, bold=True), fill="#111827")
    return left + 70, top + 65, right - 24, bottom - 58


def _draw_counts(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    summaries: dict[str, dict[str, Any]],
) -> None:
    left, top, right, bottom = _panel(draw, box, "A. Cohort size")
    keys = list(COHORT_LABELS)[1:]
    colors = ["#8B5CF6", "#F59E0B", "#EF4444", "#3B82F6"]
    maximum = max(summaries[key]["count"] for key in keys)
    width = (right - left) / len(keys)
    for index, (key, color) in enumerate(zip(keys, colors, strict=True)):
        count = summaries[key]["count"]
        center = left + width * (index + 0.5)
        height = count / maximum * (bottom - top)
        draw.rectangle((center - 35, bottom - height, center + 35, bottom), fill=color)
        _centered_text(draw, (center, bottom - height - 24), f"{count:,}", _font(15, bold=True))
        _centered_text(draw, (center, bottom + 8), COHORT_LABELS[key], _font(13))
    draw.line((left, bottom, right, bottom), fill="#6B7280", width=1)


def _draw_internal_chain(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    summaries: dict[str, dict[str, Any]],
) -> None:
    left, top, right, bottom = _panel(draw, box, "B. Median relative RMS by cohort")
    cohort_keys = list(COHORT_LABELS)[1:]
    stage_keys = [
        ("Attention", "attention_output_relative_rms"),
        ("Block", "block_output_relative_rms"),
        ("Final norm", "final_norm_output_relative_rms"),
        ("Logits", "centered_logits_relative_rms"),
    ]
    colors = ["#8B5CF6", "#F59E0B", "#EF4444", "#3B82F6"]
    max_value = max(
        100.0 * summaries[cohort]["metrics"][metric]["p50"]
        for cohort in cohort_keys
        for _, metric in stage_keys
    )
    group_width = (right - left) / len(stage_keys)
    bar_width = 18
    for stage_index, (label, metric) in enumerate(stage_keys):
        center = left + group_width * (stage_index + 0.5)
        for cohort_index, (cohort, color) in enumerate(zip(cohort_keys, colors, strict=True)):
            value = 100.0 * summaries[cohort]["metrics"][metric]["p50"]
            height = value / max_value * (bottom - top)
            x = center + (cohort_index - 1.5) * (bar_width + 3)
            draw.rectangle((x - bar_width / 2, bottom - height, x + bar_width / 2, bottom), fill=color)
        _centered_text(draw, (center, bottom + 10), label, _font(14))
    draw.line((left, bottom, right, bottom), fill="#6B7280", width=1)
    draw.text((left, top - 2), f"scale max {max_value:.1f}%", font=_font(13), fill="#4B5563")
    legend_x = right - 245
    for index, (label, color) in enumerate(zip(("A", "B", "C", "D"), colors, strict=True)):
        x = legend_x + index * 58
        draw.rectangle((x, top, x + 14, top + 14), fill=color)
        draw.text((x + 19, top - 3), label, font=_font(13), fill="#374151")


def _draw_decomposition(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    summaries: dict[str, dict[str, Any]],
) -> None:
    left, top, right, bottom = _panel(draw, box, "C. Mean NTP-gap decomposition")
    keys = list(COHORT_LABELS)[1:]
    components = [
        ("normalizer", "mean_normalizer_nll_contribution", "#14B8A6"),
        ("− target", "mean_target_nll_contribution", "#F97316"),
        ("gap", "mean_reconstructed_gap", "#111827"),
    ]
    values = [summaries[key]["decomposition"][field] for key in keys for _, field, _ in components]
    limit = max(abs(value) for value in values) * 1.15
    zero_y = top + (limit / (2 * limit)) * (bottom - top)
    draw.line((left, zero_y, right, zero_y), fill="#6B7280", width=1)
    group_width = (right - left) / len(keys)
    bar_width = 21
    for key_index, key in enumerate(keys):
        center = left + group_width * (key_index + 0.5)
        for component_index, (_, field, color) in enumerate(components):
            value = summaries[key]["decomposition"][field]
            y = zero_y - value / (2 * limit) * (bottom - top)
            x = center + (component_index - 1) * (bar_width + 4)
            draw.rectangle((x - bar_width / 2, min(y, zero_y), x + bar_width / 2, max(y, zero_y)), fill=color)
        _centered_text(draw, (center, bottom + 8), COHORT_LABELS[key].split("\n")[0], _font(14))
    legend_x = left + 4
    for index, (label, _, color) in enumerate(components):
        x = legend_x + index * 125
        draw.rectangle((x, top, x + 14, top + 14), fill=color)
        draw.text((x + 19, top - 3), label, font=_font(13), fill="#374151")


def _draw_ntp_intervals(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    summaries: dict[str, dict[str, Any]],
) -> None:
    left, top, right, bottom = _panel(draw, box, "D. Token NTP gap P10 / P50 / P90")
    keys = list(COHORT_LABELS)[1:]
    colors = ["#8B5CF6", "#F59E0B", "#EF4444", "#3B82F6"]
    all_values = [
        summaries[key]["metrics"]["token_ntp_gap"][quantile]
        for key in keys
        for quantile in ("p10", "p90")
    ]
    low, high = min(all_values), max(all_values)
    pad = 0.08 * (high - low)
    low, high = low - pad, high + pad
    zero_x = left + (0.0 - low) / (high - low) * (right - left)
    draw.line((zero_x, top, zero_x, bottom), fill="#9CA3AF", width=1)
    row_height = (bottom - top) / len(keys)
    for index, (key, color) in enumerate(zip(keys, colors, strict=True)):
        stats = summaries[key]["metrics"]["token_ntp_gap"]
        y = top + row_height * (index + 0.5)
        x10 = left + (stats["p10"] - low) / (high - low) * (right - left)
        x50 = left + (stats["p50"] - low) / (high - low) * (right - left)
        x90 = left + (stats["p90"] - low) / (high - low) * (right - left)
        draw.line((x10, y, x90, y), fill=color, width=7)
        draw.ellipse((x50 - 6, y - 6, x50 + 6, y + 6), fill="#111827")
        draw.text((left, y - 27), COHORT_LABELS[key].replace("\n", " "), font=_font(13), fill="#374151")
    draw.text((left, bottom + 9), f"{low:.2f}", font=_font(13), fill="#4B5563")
    end = f"{high:.2f}"
    end_box = draw.textbbox((0, 0), end, font=_font(13))
    draw.text((right - (end_box[2] - end_box[0]), bottom + 9), end, font=_font(13), fill="#4B5563")


def _write_figure(summaries: dict[str, dict[str, Any]]) -> None:
    image = Image.new("RGB", (1800, 1120), "#F3F4F6")
    draw = ImageDraw.Draw(image)
    _centered_text(draw, (900, 18), "Layer 1 / step 50k: predeclared token cohorts", _font(30, bold=True))
    panels = [
        (25, 75, 882, 575),
        (918, 75, 1775, 575),
        (25, 605, 882, 1095),
        (918, 605, 1775, 1095),
    ]
    _draw_counts(draw, panels[0], summaries)
    _draw_internal_chain(draw, panels[1], summaries)
    _draw_decomposition(draw, panels[2], summaries)
    _draw_ntp_intervals(draw, panels[3], summaries)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.save(FIGURE_PATH)


def main() -> None:
    rows, arrays = _load_rows()
    thresholds, masks = _build_masks(rows, arrays)
    summaries = {key: _cohort_summary(mask, arrays) for key, mask in masks.items()}
    for key, mask in masks.items():
        summaries[key]["categorical"] = _categorical_summary(
            mask,
            rows,
            arrays["token_ntp_gap"],
        )
    overlap = {
        f"{left}__and__{right}": int((masks[left] & masks[right]).sum())
        for index, left in enumerate(masks)
        for right in list(masks)[index + 1 :]
        if left != "all_active" and right != "all_active"
    }
    result = {
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "population_count": len(rows),
        "definitions": {
            "large_internal_small_task": "centered_logits_delta_rms >= population p90 and abs(token_ntp_gap) <= population p50",
            "small_internal_large_task": "centered_logits_delta_rms <= population p50 and abs(token_ntp_gap) >= population p90",
            "full_correct_sparse_wrong": "outcome_category == 1",
            "full_wrong_sparse_correct": "outcome_category == 2",
        },
        "thresholds": thresholds,
        "cohorts": summaries,
        "pairwise_overlap_counts": overlap,
    }
    with SUMMARY_JSON.open("w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    _write_membership(rows, masks)
    _write_table(summaries)
    _write_figure(summaries)
    print(SUMMARY_JSON)
    print(MEMBERSHIP_CSV)
    print(TABLE_CSV)
    print(FIGURE_PATH)


if __name__ == "__main__":
    main()
