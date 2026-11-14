"""从 NCU CLI 导出的 raw CSV/details 生成可验证的 G2 回读摘要。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from capture_lib import NCU_SECTION_DISPLAY_NAMES, write_json


def analyze_ncu_exports(
    csv_path: Path,
    details_path: Path,
    requested_sections: Sequence[str],
    profiler_log_path: Path | None = None,
) -> dict[str, object]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        raise ValueError("NCU raw CSV 缺少 header/unit/data rows")
    header = rows[0]
    data_rows = [row for row in rows[2:] if any(cell.strip() for cell in row)]
    if not data_rows or any(len(row) != len(header) for row in data_rows):
        raise ValueError("NCU raw CSV data row 为空或列数不一致")
    try:
        kernel_index = header.index("Kernel Name")
        passes_index = header.index("profiler__replayer_passes")
    except ValueError as exc:
        raise ValueError("NCU raw CSV 缺 Kernel Name 或 profiler__replayer_passes") from exc

    kernel_names = sorted({row[kernel_index] for row in data_rows if row[kernel_index]})
    replay_passes = []
    for row in data_rows:
        try:
            value = float(row[passes_index])
        except ValueError as exc:
            raise ValueError("NCU profiler__replayer_passes 不是数值") from exc
        if value <= 0 or not value.is_integer():
            raise ValueError("NCU replay pass 必须为正整数")
        replay_passes.append(int(value))

    details = details_path.read_text(encoding="utf-8")
    requested = list(requested_sections)
    observed = [
        identifier
        for identifier in requested
        if NCU_SECTION_DISPLAY_NAMES[identifier] in details
    ]
    missing = [identifier for identifier in requested if identifier not in observed]
    profiler_log = (
        profiler_log_path.read_text(encoding="utf-8", errors="replace")
        if profiler_log_path is not None and profiler_log_path.is_file()
        else ""
    )
    warning_lines = [
        line.strip()
        for line in (details + "\n" + profiler_log).splitlines()
        if "warning" in line.lower() or "==warn" in line.lower() or line.lstrip().startswith("WRN")
    ]
    reduction_markers = (
        "cannot be collected", "could not be collected", "not collected",
        "skipped metric", "metrics were skipped", "unavailable metric",
    )
    metric_reduction_warnings = [
        line for line in warning_lines if any(marker in line.lower() for marker in reduction_markers)
    ]
    return {
        "schema_version": 1,
        "data_row_count": len(data_rows),
        "kernel_names": kernel_names,
        "actual_replay_passes": replay_passes,
        "requested_sections": requested,
        "observed_sections": observed,
        "missing_sections": missing,
        "warning_lines": warning_lines,
        "metric_reduction_warnings": metric_reduction_warnings,
        "silent_metric_reduction_detected": bool(missing or metric_reduction_warnings),
    }


def write_ncu_readback(
    csv_path: Path,
    details_path: Path,
    output_path: Path,
    requested_sections: Sequence[str],
    imports: dict[str, object],
    profiler_log_path: Path | None = None,
) -> dict[str, object]:
    result = {
        "imports": imports,
        **analyze_ncu_exports(
            csv_path, details_path, requested_sections,
            profiler_log_path=profiler_log_path,
        ),
        "target_identity_verified": "NOT_VERIFIED",
        "key_metrics_verified": "NOT_VERIFIED",
    }
    write_json(output_path, result)
    return result
