"""只读导出 NSYS SQLite 的 Kernel/Graph/NVTX/诊断摘要；不改原生报告。"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from capture_lib import sha256_file, write_json


REQUIRED_TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUDA_GRAPH_NODE_EVENTS",
    "NVTX_EVENTS",
    "DIAGNOSTIC_EVENT",
    "StringIds",
}
EXPORT_HEADERS = {
    "kernels.csv": (
        "kernel_name", "graph_id", "graph_node_id", "start_ns", "end_ns", "duration_ns",
        "stream_id", "correlation_id", "grid_x", "grid_y", "grid_z", "block_x", "block_y",
        "block_z", "registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes",
    ),
    "graph_nodes.csv": (
        "name", "graph_id", "graph_node_id", "original_graph_node_id", "event_class",
        "start_ns", "end_ns",
    ),
    "nvtx_ranges.csv": ("text", "start_ns", "end_ns", "event_type", "range_id"),
    "diagnostics.csv": ("timestamp_ns", "timestamp_type", "source", "severity", "text"),
}


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> int:
    materialized = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(materialized)
    return len(materialized)


def export_nsys_sqlite(sqlite_path: Path, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True) as connection:
        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("NSYS SQLite quick_check 失败")
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        missing = sorted(REQUIRED_TABLES - tables)
        if missing:
            raise ValueError(f"NSYS SQLite 缺少表: {missing}")

        kernels = connection.execute(
            """
            SELECT COALESCE(s.value, '<unknown>'), k.graphId, k.graphNodeId,
                   k.start, k.end, k.end-k.start, k.streamId, k.correlationId,
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory
              FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
              LEFT JOIN StringIds AS s ON s.id = k.shortName
             ORDER BY k.start
            """
        ).fetchall()
        graph_nodes = connection.execute(
            """
            SELECT COALESCE(s.value, '<unknown>'), e.graphId, e.graphNodeId,
                   e.originalGraphNodeId, e.eventClass, e.start, e.end
              FROM CUDA_GRAPH_NODE_EVENTS AS e
              LEFT JOIN StringIds AS s ON s.id = e.nameId
             ORDER BY e.start, e.graphNodeId
            """
        ).fetchall()
        nvtx = connection.execute(
            """
            SELECT COALESCE(e.text, s.value, '<unknown>'), e.start, e.end,
                   e.eventType, e.rangeId
              FROM NVTX_EVENTS AS e
              LEFT JOIN StringIds AS s ON s.id = e.textId
             WHERE e.end IS NOT NULL
             ORDER BY e.start
            """
        ).fetchall()
        diagnostics = connection.execute(
            """
            SELECT timestamp, timestampType, source, severity, text
              FROM DIAGNOSTIC_EVENT
             ORDER BY timestamp
            """
        ).fetchall()

    counts = {
        "kernels": _write_csv(output_dir / "kernels.csv", EXPORT_HEADERS["kernels.csv"], kernels),
        "graph_nodes": _write_csv(
            output_dir / "graph_nodes.csv", EXPORT_HEADERS["graph_nodes.csv"], graph_nodes
        ),
        "nvtx_ranges": _write_csv(
            output_dir / "nvtx_ranges.csv", EXPORT_HEADERS["nvtx_ranges.csv"], nvtx
        ),
        "diagnostics": _write_csv(
            output_dir / "diagnostics.csv", EXPORT_HEADERS["diagnostics.csv"], diagnostics
        ),
    }
    diagnostic_text = [str(row[4]) for row in diagnostics]
    summary = {
        "schema_version": 1,
        "sqlite_quick_check": "ok",
        "source_sqlite": sqlite_path.name,
        "source_sqlite_bytes": sqlite_path.stat().st_size,
        "source_sqlite_sha256": sha256_file(sqlite_path),
        "row_counts": counts,
        "kernel_names": sorted({str(row[0]) for row in kernels}),
        "graph_ids": sorted({row[1] for row in kernels if row[1] is not None}),
        "graph_node_ids": sorted({row[2] for row in kernels if row[2] is not None}),
        "kernel_time_bounds_ns": (
            None if not kernels else {"start": min(row[3] for row in kernels), "end": max(row[4] for row in kernels)}
        ),
        "streams": sorted({row[6] for row in kernels}),
        "nvtx_ranges": [str(row[0]) for row in nvtx],
        "diagnostic_messages": diagnostic_text,
        "dropped_or_lost_event_diagnostics": [
            text for text in diagnostic_text if "drop" in text.lower() or "lost" in text.lower()
        ],
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def validate_nsys_exports(output_dir: Path) -> list[str]:
    errors: list[str] = []
    summary_path = output_dir / "summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ["corrupt:nsys/derived/summary.json"]
    if summary.get("sqlite_quick_check") != "ok":
        errors.append("contract:nsys_derived_quick_check")
    counts = summary.get("row_counts")
    if not isinstance(counts, dict) or int(counts.get("kernels", 0)) <= 0:
        errors.append("contract:nsys_derived_kernel_rows_empty")
    if not summary.get("kernel_names") or not summary.get("nvtx_ranges"):
        errors.append("contract:nsys_derived_identity_or_nvtx_empty")
    for name, expected_header in EXPORT_HEADERS.items():
        path = output_dir / name
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
        except (OSError, UnicodeDecodeError, csv.Error):
            errors.append(f"corrupt:nsys/derived/{name}")
            continue
        if not rows or tuple(rows[0]) != expected_header:
            errors.append(f"contract:nsys_derived_header:{name}")
    return errors
