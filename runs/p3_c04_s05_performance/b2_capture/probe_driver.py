"""B2 单对象计划/采集入口；默认不会执行 GPU，执行需双重显式放行。"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from capture_lib import (
    G2_TASKS, SAFETY_CONTRACT, CaptureSpec, build_capture_plan, create_run_dir,
    exclusive_g2_lock, generate_run_id, json_modules_guard, run_preserving_failure,
    source_identity, write_json,
)


SOURCES = [
    "runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py",
    "runs/p3_c03_selection_learner/selection_experiment.py",
    "runs/p3_c04_sparse_main_learner/sparse_main_experiment.py",
    "runs/p3_c04_s05_performance/benchmark_stage_a.py",
    "runs/p3_c04_s05_performance/benchmark_isolated.py",
    "runs/p3_c04_s05_performance/benchmark_isolated_suite.py",
]


def validate_g1_request(args: argparse.Namespace) -> None:
    if args.mode not in ("compile", "ncu", "nsys"):
        raise ValueError("G1 只允许 compile、NCU basic 与 NSYS smoke")
    if (args.n, args.k_sel, args.object) != (1024, 8, "main"):
        raise ValueError("G1 只允许固定对象 N1024/K8 Main")
    if args.mode == "ncu" and args.ncu_profile != "basic":
        raise ValueError("G1 NCU 必须固定使用 basic set")


def validate_g2_request(args: argparse.Namespace) -> None:
    identity = (args.mode, args.object, args.n, args.k_sel)
    if identity not in G2_TASKS.values():
        raise ValueError(f"G2 对象不在固定代表性矩阵: {identity}")
    if args.mode == "ncu" and args.ncu_profile != "g2-directed":
        raise ValueError("G2 NCU 必须使用经过本机核实的 g2-directed sections")


def final_exit_code(child_code: int, validation: dict[str, object]) -> int:
    if child_code != 0:
        return child_code
    return 0 if validation.get("status") == "PASS" else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", choices=("index", "selection", "main", "joint", "dense"), required=True)
    parser.add_argument("--n", type=int, choices=(1024, 4096, 8192), required=True)
    parser.add_argument("--k-sel", type=int, choices=(8, 32), required=True)
    parser.add_argument("--mode", choices=("compile", "ncu", "nsys", "timing"), required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan-only", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--gate", choices=("G1", "G2", "G3"))
    parser.add_argument("--acknowledge-gpu-smoke", action="store_true")
    parser.add_argument("--acknowledge-g2", action="store_true")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--ncu-profile", choices=("basic", "g2-directed"), default="g2-directed"
    )
    return parser.parse_args()


def execute_capture(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    python: Path,
    spec: CaptureSpec,
) -> int:
    root = args.output_root or repo_root / "runs/p3_c04_s05_performance/b2_evidence"
    if args.gate == "G2":
        free = shutil.disk_usage(root if root.exists() else root.parent).free
        required = int(SAFETY_CONTRACT["minimum_free_bytes_before_capture"])
        if free < required:
            raise RuntimeError(f"G2 可用磁盘不足: free={free}, required={required}")
    run_id = args.run_id or generate_run_id(spec)
    run_dir = create_run_dir(root, run_id)
    for name in ("compiled", "ncu", "nsys", "validation"):
        (run_dir / name).mkdir()
    plan = build_capture_plan(
        spec, repo_root=repo_root, run_dir=run_dir, python=python,
        ncu_profile=args.ncu_profile,
    )
    identities = source_identity(repo_root, SOURCES)
    write_json(run_dir / "run_manifest.json", {
        "run_id": run_id, "gate": args.gate, **plan, "source_identity": identities,
    })
    (run_dir / "source_sha256.txt").write_text(
        "".join(f"{item['sha256']}  {item['path']}\n" for item in identities), encoding="utf-8"
    )
    write_json(run_dir / "capture_matrix.json", json.loads((Path(__file__).with_name("capture_matrix.json")).read_text()))
    write_json(run_dir / "environment.json", {
        "platform": platform.platform(), "python": platform.python_version(),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip(),
        "ncu": shutil.which("ncu"), "nsys": shutil.which("nsys"),
    })
    code = run_preserving_failure(plan["command"], run_dir=run_dir, env_overrides=plan["environment_overrides"])
    if code == 0 and args.mode == "compile":
        from compile_index import build_index
        write_json(run_dir / "compiled/artifact_index.json", build_index(run_dir / "compiled/cache", repo_root, SOURCES))
    if code == 0 and args.mode == "ncu":
        report = run_dir / "ncu/report.ncu-rep"
        with (run_dir / "ncu/report.csv").open("w", encoding="utf-8") as csv_out:
            export = subprocess.run(["ncu", "--import", str(report), "--csv", "--page", "raw"],
                                    stdout=csv_out, stderr=subprocess.PIPE, text=True, check=False)
        with (run_dir / "ncu/details.txt").open("w", encoding="utf-8") as details:
            detail = subprocess.run(["ncu", "--import", str(report), "--page", "details"],
                                    stdout=details, stderr=subprocess.PIPE, text=True, check=False)
        imports = {
            "raw_csv": {"returncode": export.returncode, "stderr": export.stderr},
            "details": {"returncode": detail.returncode, "stderr": detail.stderr},
        }
        if export.returncode or detail.returncode:
            code = export.returncode or detail.returncode
        else:
            try:
                from ncu_readback import write_ncu_readback
                write_ncu_readback(
                    run_dir / "ncu/report.csv", run_dir / "ncu/details.txt",
                    run_dir / "ncu/readback.json", plan["requested_ncu_sections"], imports,
                    profiler_log_path=run_dir / "stdout_stderr.log",
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                code = 1
                with (run_dir / "stdout_stderr.log").open("a", encoding="utf-8") as log:
                    log.write(f"\nNCU structured readback failure: {exc}\n")
        if code != 0:
            with (run_dir / "stdout_stderr.log").open("a", encoding="utf-8") as log:
                log.write("\nNCU post-export failure\n" + export.stderr + detail.stderr)
            (run_dir / "exit_code.txt").write_text(f"{code}\n", encoding="utf-8")
    if code == 0 and args.mode == "nsys":
        try:
            from nsys_export import export_nsys_sqlite
            export_nsys_sqlite(run_dir / "nsys/report.sqlite", run_dir / "nsys/derived")
        except (OSError, UnicodeDecodeError, ValueError, subprocess.SubprocessError) as exc:
            code = 1
            with (run_dir / "stdout_stderr.log").open("a", encoding="utf-8") as log:
                log.write(f"\nNSYS SQLite derived export failure: {exc}\n")
            (run_dir / "exit_code.txt").write_text(f"{code}\n", encoding="utf-8")
    from validate_capture import validate_run
    validation = validate_run(run_dir)
    write_json(run_dir / "validation/validation.json", validation)
    print(f"RUN_DIR={run_dir}")
    return final_exit_code(code, validation)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[3]
    python = repo_root / ".venv/bin/python"
    spec = CaptureSpec(args.mode, args.object, args.n, args.k_sel)
    placeholder = Path("<RUN_DIR>")
    if args.plan_only:
        plan = build_capture_plan(
            spec, repo_root=repo_root, run_dir=placeholder, python=python,
            ncu_profile=args.ncu_profile,
        )
        plan["stdlib_plan_guard"] = json_modules_guard()
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    if args.gate == "G1" and not args.acknowledge_gpu_smoke:
        raise SystemExit("拒绝执行：G1 需要 --acknowledge-gpu-smoke")
    if args.gate == "G2" and not args.acknowledge_g2:
        raise SystemExit("拒绝执行：G2 需要 --acknowledge-g2")
    if args.gate not in ("G1", "G2"):
        raise SystemExit("拒绝执行：当前入口只准备到 G2；G3 尚未授权")
    if args.gate == "G1":
        try:
            validate_g1_request(args)
        except ValueError as exc:
            raise SystemExit(f"拒绝执行：{exc}") from exc
    if args.gate == "G2":
        try:
            validate_g2_request(args)
        except ValueError as exc:
            raise SystemExit(f"拒绝执行：{exc}") from exc
        try:
            with exclusive_g2_lock(repo_root):
                code = execute_capture(args, repo_root=repo_root, python=python, spec=spec)
        except RuntimeError as exc:
            raise SystemExit(f"拒绝执行：{exc}") from exc
    else:
        code = execute_capture(args, repo_root=repo_root, python=python, spec=spec)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
