"""验证 B2 run 的采集结果与失败现场；现场完整不等于采集成功。"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any

from capture_lib import sha256_file, write_json


REQUIRED_SCENE = (
    "run_manifest.json",
    "command.txt",
    "environment.json",
    "exit_code.txt",
    "stdout_stderr.log",
)
COMPILE_KINDS = {"ttir", "ttgir", "llir", "ptx", "cubin", "sass"}


def _load_json(path: Path, errors: list[str], label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors.append(f"corrupt:{label}")
        return None


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _layer(status: str, evidence: str) -> dict[str, str]:
    return {"status": status, "evidence": evidence}


def _validate_compile(
    run_dir: Path, errors: list[str], manifest: dict[str, object] | None = None
) -> dict[str, dict[str, str]]:
    index_path = run_dir / "compiled/artifact_index.json"
    layers = {
        "file_exists": _layer("FAIL", "compiled/artifact_index.json 缺失或为空"),
        "report_readable": _layer("FAIL", "编译索引尚未通过 JSON/产物合同校验"),
        "target_identity_verified": _layer("NOT_VERIFIED", "等待 G1 回读实际 target/variant 身份"),
        "key_metrics_verified": _layer("NOT_VERIFIED", "等待 G1 回读寄存器、spill 与 shared-memory 资源"),
    }
    if not _nonempty(index_path):
        errors.append("missing_or_empty_success_artifact:compiled/artifact_index.json")
        return layers
    layers["file_exists"] = _layer("PASS", "compiled/artifact_index.json 非空")
    index = _load_json(index_path, errors, "compiled/artifact_index.json")
    if not isinstance(index, dict):
        return layers
    artifacts = index.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("contract:compile_artifacts_empty")
        return layers
    cache_root = Path(str(index.get("cache_root", "")))
    compiled_count = 0
    for position, artifact in enumerate(artifacts):
        if not isinstance(artifact, dict):
            errors.append(f"contract:compile_artifact_invalid:{position}")
            continue
        relative = artifact.get("path")
        size = artifact.get("bytes")
        digest = artifact.get("sha256")
        kind = artifact.get("kind")
        actual = cache_root / str(relative)
        if not relative or not isinstance(size, int) or size <= 0 or not _nonempty(actual):
            errors.append(f"contract:compile_artifact_missing_or_empty:{position}")
            continue
        if actual.stat().st_size != size or sha256_file(actual) != digest:
            errors.append(f"contract:compile_artifact_identity_mismatch:{position}")
            continue
        if kind in COMPILE_KINDS:
            compiled_count += 1
    if compiled_count == 0:
        errors.append("contract:no_compiled_ir_or_binary_artifact")
        return layers
    layers["report_readable"] = _layer(
        "PASS", f"索引与实际 cache 文件一致，编译 IR/二进制产物数={compiled_count}"
    )
    return layers


def _validate_ncu(
    run_dir: Path, errors: list[str], manifest: dict[str, object] | None = None
) -> dict[str, dict[str, str]]:
    report = run_dir / "ncu/report.ncu-rep"
    csv_path = run_dir / "ncu/report.csv"
    details_path = run_dir / "ncu/details.txt"
    readback_path = run_dir / "ncu/readback.json"
    layers = {
        "file_exists": _layer("FAIL", "report.ncu-rep 缺失或为空"),
        "report_readable": _layer("FAIL", "NCU import 回读合同未通过"),
        "target_identity_verified": _layer("NOT_VERIFIED", "需在 G1 报告中核对实际 Kernel 名称与 filter"),
        "key_metrics_verified": _layer("NOT_VERIFIED", "需在 G1 报告中核对 section、warning 与非空指标"),
    }
    if not _nonempty(report):
        errors.append("missing_or_empty_success_artifact:ncu/report.ncu-rep")
        return layers
    layers["file_exists"] = _layer("PASS", "report.ncu-rep 非空")
    readback = _load_json(readback_path, errors, "ncu/readback.json") if _nonempty(readback_path) else None
    if readback is None:
        if not _nonempty(readback_path):
            errors.append("missing_or_empty_success_artifact:ncu/readback.json")
        return layers
    imports = readback.get("imports") if isinstance(readback, dict) else None
    if not isinstance(imports, dict):
        errors.append("contract:ncu_readback_imports_missing")
        return layers
    expected = (("raw_csv", csv_path), ("details", details_path))
    for name, output in expected:
        record = imports.get(name)
        if not isinstance(record, dict) or record.get("returncode") != 0 or not _nonempty(output):
            errors.append(f"contract:ncu_readback_failed:{name}")
    if any(item.startswith("contract:ncu_readback_failed:") for item in errors):
        return layers
    requested = manifest.get("requested_ncu_sections", []) if isinstance(manifest, dict) else []
    if requested:
        if readback.get("requested_sections") != requested:
            errors.append("contract:ncu_requested_sections_mismatch")
        if readback.get("missing_sections"):
            errors.append("contract:ncu_sections_missing_or_silently_reduced")
        if readback.get("metric_reduction_warnings"):
            errors.append("contract:ncu_metrics_skipped_by_profiler")
        passes = readback.get("actual_replay_passes")
        if not isinstance(passes, list) or not passes or any(
            not isinstance(item, int) or item <= 0 for item in passes
        ):
            errors.append("contract:ncu_actual_replay_passes_missing")
        if not readback.get("kernel_names"):
            errors.append("contract:ncu_kernel_names_missing")
        if any(item.startswith("contract:ncu_") for item in errors):
            return layers
    layers["report_readable"] = _layer("PASS", "NCU CLI 已成功 import raw CSV 与 details，且导出非空")
    return layers


def _validate_nsys(
    run_dir: Path, errors: list[str], manifest: dict[str, object] | None = None
) -> dict[str, dict[str, str]]:
    report = run_dir / "nsys/report.nsys-rep"
    sqlite_path = run_dir / "nsys/report.sqlite"
    layers = {
        "file_exists": _layer("FAIL", "report.nsys-rep 缺失或为空"),
        "report_readable": _layer("FAIL", "SQLite 导出尚未通过完整性/表合同校验"),
        "target_identity_verified": _layer("NOT_VERIFIED", "需在 G1 回读 Graph node 与目标 Kernel 序列"),
        "key_metrics_verified": _layer("NOT_VERIFIED", "需在 G1 回读窗口、gap、同步与 dropped-event diagnostics"),
    }
    if not _nonempty(report):
        errors.append("missing_or_empty_success_artifact:nsys/report.nsys-rep")
        return layers
    layers["file_exists"] = _layer("PASS", "report.nsys-rep 非空")
    if not _nonempty(sqlite_path):
        errors.append("missing_or_empty_success_artifact:nsys/report.sqlite")
        return layers
    try:
        with sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True) as connection:
            integrity = connection.execute("PRAGMA quick_check").fetchone()
            table_count = connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
            ).fetchone()
    except sqlite3.DatabaseError:
        errors.append("corrupt:nsys/report.sqlite")
        return layers
    if integrity != ("ok",) or table_count is None or int(table_count[0]) == 0:
        errors.append("contract:nsys_sqlite_not_readable_or_empty")
        return layers
    layers["report_readable"] = _layer(
        "PASS", f"SQLite quick_check=ok，表数量={int(table_count[0])}"
    )
    safety = manifest.get("safety_contract") if isinstance(manifest, dict) else None
    if isinstance(safety, dict) and int(safety.get("schema_version", 0)) >= 2:
        from nsys_export import validate_nsys_exports

        derived_errors = validate_nsys_exports(run_dir / "nsys/derived")
        errors.extend(derived_errors)
        if derived_errors:
            layers["report_readable"] = _layer("FAIL", "NSYS SQLite 派生摘要合同失败")
    return layers


def timing_summary_contract(
    summary: object, expected_object: str | None = None
) -> tuple[int, list[str]]:
    """兼容单对象 summary 与 benchmark_isolated_suite 的顶层 objects summary。"""
    contract_errors: list[str] = []
    if not isinstance(summary, dict):
        return 0, ["contract:timing_summary_not_object"]
    direct_count = summary.get("sample_count")
    if isinstance(direct_count, int) and direct_count > 0:
        return direct_count, contract_errors
    objects = summary.get("objects")
    if not isinstance(objects, dict) or not objects:
        return 0, ["contract:timing_sample_count_missing_or_zero"]
    if expected_object is not None and set(objects) != {expected_object}:
        contract_errors.append("contract:timing_suite_object_identity_mismatch")
    total = 0
    for obj, record in objects.items():
        count = record.get("sample_count") if isinstance(record, dict) else None
        if not isinstance(count, int) or count <= 0:
            contract_errors.append(f"contract:timing_object_sample_count:{obj}")
        else:
            total += count
    return total, contract_errors


def _validate_timing(
    run_dir: Path, errors: list[str], manifest: dict[str, object] | None = None
) -> dict[str, dict[str, str]]:
    summary_path = run_dir / "timing/summary.json"
    layers = {
        "file_exists": _layer("FAIL", "timing/summary.json 缺失或为空"),
        "report_readable": _layer("FAIL", "timing summary 尚未通过 JSON/sample_count 合同"),
        "target_identity_verified": _layer("NOT_VERIFIED", "需要 manifest/source identity 交叉回读"),
        "key_metrics_verified": _layer("NOT_VERIFIED", "需要样本与统计量人工回读"),
    }
    if not _nonempty(summary_path):
        errors.append("missing_or_empty_success_artifact:timing/summary.json")
        return layers
    layers["file_exists"] = _layer("PASS", "timing/summary.json 非空")
    summary = _load_json(summary_path, errors, "timing/summary.json")
    expected_object = None
    if isinstance(manifest, dict):
        spec = manifest.get("spec")
        if isinstance(spec, dict) and isinstance(spec.get("object"), str):
            expected_object = spec["object"]
    sample_count, contract_errors = timing_summary_contract(summary, expected_object)
    errors.extend(contract_errors)
    if contract_errors:
        return layers
    layers["report_readable"] = _layer("PASS", f"validated_sample_count={sample_count}")
    if expected_object is not None:
        layers["target_identity_verified"] = _layer(
            "PASS", f"suite objects 与计划对象一致: {expected_object}"
        )
    return layers


def _validate_report_size_contract(
    run_dir: Path, mode: str | None, manifest: dict[str, object] | None, errors: list[str]
) -> None:
    safety = manifest.get("safety_contract") if isinstance(manifest, dict) else None
    if not isinstance(safety, dict) or int(safety.get("schema_version", 0)) < 2:
        return
    limits = safety.get("report_size_bytes")
    if not isinstance(limits, dict) or mode not in ("ncu", "nsys"):
        return
    mode_limits = limits.get(mode)
    if not isinstance(mode_limits, dict):
        errors.append(f"contract:{mode}_report_size_limits_missing")
        return
    report = run_dir / ("ncu/report.ncu-rep" if mode == "ncu" else "nsys/report.nsys-rep")
    if not report.is_file():
        return
    size = report.stat().st_size
    minimum = mode_limits.get("minimum")
    maximum = mode_limits.get("maximum")
    if not isinstance(minimum, int) or not isinstance(maximum, int) or not minimum <= size <= maximum:
        errors.append(f"contract:{mode}_report_size_out_of_bounds:{size}")


def validate_run(run_dir: Path) -> dict[str, object]:
    errors: list[str] = []
    for name in REQUIRED_SCENE:
        if not (run_dir / name).is_file():
            errors.append(f"missing:{name}")

    exit_code = None
    if (run_dir / "exit_code.txt").is_file():
        try:
            exit_code = int((run_dir / "exit_code.txt").read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError, ValueError):
            errors.append("invalid:exit_code.txt")

    manifest = _load_json(run_dir / "run_manifest.json", errors, "run_manifest.json") \
        if (run_dir / "run_manifest.json").is_file() else None
    command = _load_json(run_dir / "command.txt", errors, "command.txt") \
        if (run_dir / "command.txt").is_file() else None
    environment = _load_json(run_dir / "environment.json", errors, "environment.json") \
        if (run_dir / "environment.json").is_file() else None
    if command is not None and not isinstance(command, list):
        errors.append("contract:command_not_list")
    if environment is not None and not isinstance(environment, dict):
        errors.append("contract:environment_not_object")

    evidence_preserved = not errors
    if exit_code is not None and exit_code != 0:
        errors.append(f"execution_failed:{exit_code}")

    mode = manifest.get("spec", {}).get("mode") if isinstance(manifest, dict) else None
    acceptance = {
        "file_exists": _layer("NOT_VERIFIED", "mode 或目标产物尚未验证"),
        "report_readable": _layer("NOT_VERIFIED", "mode 或目标产物尚未验证"),
        "target_identity_verified": _layer("NOT_VERIFIED", "等待 G1 回读"),
        "key_metrics_verified": _layer("NOT_VERIFIED", "等待 G1 回读"),
    }
    if exit_code == 0:
        validators = {
            "compile": _validate_compile,
            "ncu": _validate_ncu,
            "nsys": _validate_nsys,
            "timing": _validate_timing,
        }
        validator = validators.get(mode)
        if validator is None:
            errors.append(f"contract:unknown_mode:{mode}")
        else:
            acceptance = validator(run_dir, errors, manifest if isinstance(manifest, dict) else None)
            _validate_report_size_contract(
                run_dir, mode, manifest if isinstance(manifest, dict) else None, errors
            )

    files = []
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        files.append({
            "path": str(path.relative_to(run_dir)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return {
        "status": "PASS" if not errors else "FAIL",
        "evidence_preserved": evidence_preserved,
        "errors": errors,
        "exit_code": exit_code,
        "mode": mode,
        "acceptance_layers": acceptance,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_run(args.run_dir)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
