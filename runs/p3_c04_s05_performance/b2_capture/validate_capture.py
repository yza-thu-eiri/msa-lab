"""验证 B2 run 现场完整性；失败现场也必须保留命令、日志和退出码。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from capture_lib import sha256_file, write_json


def validate_run(run_dir: Path) -> dict[str, object]:
    errors = []
    required = ("run_manifest.json", "command.txt", "environment.json", "exit_code.txt", "stdout_stderr.log")
    for name in required:
        if not (run_dir / name).is_file():
            errors.append(f"missing:{name}")
    exit_code = None
    if (run_dir / "exit_code.txt").is_file():
        try:
            exit_code = int((run_dir / "exit_code.txt").read_text().strip())
        except ValueError:
            errors.append("invalid:exit_code.txt")
    manifest = {}
    if (run_dir / "run_manifest.json").is_file():
        try:
            manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            errors.append("corrupt:run_manifest.json")
    mode = manifest.get("spec", {}).get("mode") if isinstance(manifest, dict) else None
    if exit_code == 0:
        expected = {
            "compile": run_dir / "compiled/artifact_index.json",
            "ncu": run_dir / "ncu/report.ncu-rep",
            "nsys": run_dir / "nsys/report.nsys-rep",
            "timing": run_dir / "timing/summary.json",
        }.get(mode)
        if expected is None or not expected.is_file() or expected.stat().st_size == 0:
            errors.append(f"missing_or_empty_success_artifact:{expected}")
    files = []
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        files.append({"path": str(path.relative_to(run_dir)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "exit_code": exit_code, "files": files}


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
