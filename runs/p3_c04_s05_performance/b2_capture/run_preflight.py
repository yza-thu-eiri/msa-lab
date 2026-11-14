"""G0 CPU-only preflight；不 import torch/triton，不创建 run 目录。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from capture_lib import (
    G2_TASKS, NCU_G2_SECTIONS, build_capture_plan, expand_matrix, g2_spec,
    json_modules_guard, load_json, matrix_counts, parse_ncu_section_identifiers,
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
    section_inventory = load_json(here / "ncu_section_inventory.json")
    assert isinstance(matrix, dict) and isinstance(metrics, dict) and isinstance(compatibility, dict)
    specs = expand_matrix(matrix)
    counts = matrix_counts(specs)
    if counts != EXPECTED:
        raise AssertionError(f"matrix counts: {counts} != {EXPECTED}")
    validate_metrics(metrics)
    validate_compatibility(compatibility)
    if not isinstance(section_inventory, dict):
        raise AssertionError("NCU section inventory 不是 JSON object")
    ncu = shutil.which("ncu")
    if ncu is None:
        raise AssertionError("本机找不到 ncu，无法核实 G2 sections")
    listed = subprocess.run(
        [ncu, "--list-sections"], check=False, capture_output=True, text=True
    )
    if listed.returncode != 0:
        raise AssertionError(f"ncu --list-sections 失败: {listed.stderr}")
    observed_sections = parse_ncu_section_identifiers(listed.stdout)
    missing_sections = sorted(set(NCU_G2_SECTIONS) - observed_sections)
    if missing_sections:
        raise AssertionError(f"本机 NCU 缺 G2 sections: {missing_sections}")
    if section_inventory.get("required_g2_sections") != list(NCU_G2_SECTIONS):
        raise AssertionError("section inventory 与代码中的 G2 sections 不一致")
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
    g2_document = matrix.get("g2_representative")
    if not isinstance(g2_document, dict) or not isinstance(g2_document.get("tasks"), list):
        raise AssertionError("capture matrix 缺 G2 representative tasks")
    matrix_tasks = {
        item["id"]: (item["mode"], item["object"], item["n"], item["k_sel"])
        for item in g2_document["tasks"]
    }
    if matrix_tasks != G2_TASKS:
        raise AssertionError(f"G2 identity mapping 不一致: {matrix_tasks} != {G2_TASKS}")
    g2_plans = {}
    evidence_root = perf_dir / "b2_evidence"
    if not evidence_root.is_dir() or not os.access(evidence_root, os.W_OK | os.X_OK):
        raise AssertionError(f"G2 output root 不可写或不可进入: {evidence_root}")
    for task_id in G2_TASKS:
        plan = build_capture_plan(
            g2_spec(task_id), repo_root=repo_root, run_dir=Path("<RUN_DIR>"),
            python=repo_root / ".venv/bin/python", ncu_profile="g2-directed",
        )
        command = plan["command"]
        if "full" in command:
            raise AssertionError(f"G2 plan 意外使用 full set: {task_id}")
        if plan["spec"]["mode"] == "ncu" and plan["requested_ncu_sections"] != list(NCU_G2_SECTIONS):
            raise AssertionError(f"G2 NCU sections 不完整: {task_id}")
        command_text = json.dumps(command)
        if "<RUN_DIR>" not in command_text:
            raise AssertionError(f"G2 plan 未把产物限制在独立 run dir: {task_id}")
        g2_plans[task_id] = plan
    return {
        "status": "PASS", "matrix_counts": counts, "generated_plan_count": len(plans),
        "historical_timing": history, "stdlib_plan_guard": guard,
        "optional_ncu_readiness": optional_readiness,
        "ncu_section_inventory": {
            "command": [ncu, "--list-sections"],
            "observed_count": len(observed_sections),
            "required": list(NCU_G2_SECTIONS),
            "missing": missing_sections,
        },
        "g2_representative_plan_count": len(g2_plans),
        "g2_task_ids": list(g2_plans),
        "g2_output_root": {
            "path": str(evidence_root),
            "exists": True,
            "writable_and_searchable": True,
            "free_bytes": shutil.disk_usage(evidence_root).free,
        },
        "gpu_actions_executed": 0,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
