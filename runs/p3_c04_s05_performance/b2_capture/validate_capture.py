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


def _validate_compile(run_dir: Path, errors: list[str]) -> dict[str, dict[str, str]]:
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


def _validate_ncu(run_dir: Path, errors: list[str]) -> dict[str, dict[str, str]]:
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
    layers["report_readable"] = _layer("PASS", "NCU CLI 已成功 import raw CSV 与 details，且导出非空")
    return layers


def _validate_nsys(run_dir: Path, errors: list[str]) -> dict[str, dict[str, str]]:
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
    return layers


def _validate_timing(run_dir: Path, errors: list[str]) -> dict[str, dict[str, str]]:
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
    if not isinstance(summary, dict) or not isinstance(summary.get("sample_count"), int) or summary["sample_count"] <= 0:
        errors.append("contract:timing_sample_count_missing_or_zero")
        return layers
    layers["report_readable"] = _layer("PASS", f"sample_count={summary['sample_count']}")
    return layers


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
            acceptance = validator(run_dir, errors)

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
