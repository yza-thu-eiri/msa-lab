"""G0 CPU-only preflight；不 import torch/triton，不创建 run 目录。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from capture_lib import (
    build_capture_plan, expand_matrix, json_modules_guard, load_json, matrix_counts,
    validate_compatibility, validate_metrics,
)


EXPECTED = {"timing_enabled": 30, "ncu_enabled": 18, "ncu_optional": 4, "nsys_enabled": 13}


def historical_timing_inventory(perf_dir: Path) -> dict[str, object]:
    found: set[tuple[int, int, str]] = set()
    corrupt = []
    for manifest_path in perf_dir.glob("stage_a_*_isolated_*/results/*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            obj = manifest["object"]
            n = int(manifest["case"]["sequence_length"])
            k_sel = int(manifest["case"]["k_sel"])
            if manifest.get("status") == "EXECUTION_PASS_PERFORMANCE_UNREVIEWED":
                summary = manifest_path.with_name("summary.json")
                record = json.loads(summary.read_text(encoding="utf-8"))
                if int(record["sample_count"]) == 60:
                    found.add((n, k_sel, obj))
        except (KeyError, ValueError, json.JSONDecodeError, FileNotFoundError) as exc:
            corrupt.append({"path": str(manifest_path), "error": type(exc).__name__})
    expected = {(n, k, obj) for n in (1024, 4096, 8192) for k in (8, 32)
                for obj in ("index", "selection", "main", "joint", "dense")}
    return {
        "found_count": len(found), "expected_count": 30,
        "missing": sorted(f"n{n}/k{k}/{obj}" for n, k, obj in expected - found),
        "corrupt_candidates": corrupt,
        "read_only": True,
    }


def run() -> dict[str, object]:
    here = Path(__file__).resolve().parent
    repo_root = here.parents[2]
    perf_dir = here.parent
    matrix = load_json(here / "capture_matrix.json")
    metrics = load_json(here / "metrics_manifest.json")
    compatibility = load_json(here / "tool_compatibility.json")
    assert isinstance(matrix, dict) and isinstance(metrics, dict) and isinstance(compatibility, dict)
    specs = expand_matrix(matrix)
    counts = matrix_counts(specs)
    if counts != EXPECTED:
        raise AssertionError(f"matrix counts: {counts} != {EXPECTED}")
    validate_metrics(metrics)
    validate_compatibility(compatibility)
    plans = []
    for spec in specs:
        if spec.enabled:
            plans.append(build_capture_plan(
                spec, repo_root=repo_root, run_dir=Path("<RUN_DIR>"),
                python=repo_root / ".venv/bin/python",
            ))
    optional_readiness = {}
    for spec in (item for item in specs if item.optional):
        optional_readiness[spec.key] = {
            "status": spec.readiness,
            "reason": spec.readiness_reason,
        }
        if spec.readiness != "NOT_READY":
            raise AssertionError(f"optional plan 未保守标记 NOT_READY: {spec.key}")
        try:
            build_capture_plan(
                spec, repo_root=repo_root, run_dir=Path("<RUN_DIR>"),
                python=repo_root / ".venv/bin/python",
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"NOT_READY optional plan 生成了可执行命令: {spec.key}")
    history = historical_timing_inventory(perf_dir)
    if history["missing"]:
        raise AssertionError(f"历史 timing 缺失: {history['missing']}")
    guard = json_modules_guard()
    if any(guard.values()):
        raise AssertionError(f"G0 意外 import CUDA 栈: {guard}")
    return {
        "status": "PASS", "matrix_counts": counts, "generated_plan_count": len(plans),
        "historical_timing": history, "stdlib_plan_guard": guard,
        "optional_ncu_readiness": optional_readiness,
        "gpu_actions_executed": 0,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
