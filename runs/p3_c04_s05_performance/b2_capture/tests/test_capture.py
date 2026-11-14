from __future__ import annotations

import argparse
import builtins
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from capture_lib import (  # noqa: E402
    CaptureSpec, build_capture_plan, create_run_dir, expand_matrix, generate_run_id,
    json_modules_guard, matrix_counts, run_preserving_failure,
)
from compile_index import build_index  # noqa: E402
from gpu_target import load_profiler_runtime  # noqa: E402
from probe_driver import final_exit_code, validate_g1_request  # noqa: E402
from run_preflight import run as run_preflight  # noqa: E402
from validate_capture import validate_run  # noqa: E402


def write_scene(root: Path, *, mode: str, exit_code: int = 0) -> None:
    for name, text in {
        "command.txt": "[]\n",
        "environment.json": "{}\n",
        "exit_code.txt": f"{exit_code}\n",
        "stdout_stderr.log": "mock output\n",
        "run_manifest.json": json.dumps({"spec": {"mode": mode}}) + "\n",
    }.items():
        (root / name).write_text(text, encoding="utf-8")


class CapturePreflightTests(unittest.TestCase):
    def test_matrix_counts_and_optional_not_ready(self) -> None:
        doc = json.loads((HERE / "capture_matrix.json").read_text())
        specs = expand_matrix(doc)
        self.assertEqual(matrix_counts(specs), {
            "timing_enabled": 30, "ncu_enabled": 18, "ncu_optional": 4, "nsys_enabled": 13,
        })
        optional = [spec for spec in specs if spec.optional]
        self.assertEqual(len(optional), 4)
        self.assertTrue(all(spec.readiness == "NOT_READY" and spec.readiness_reason for spec in optional))
        repo = HERE.parents[2]
        for spec in optional:
            with self.assertRaises(RuntimeError):
                build_capture_plan(
                    spec, repo_root=repo, run_dir=Path("R"), python=repo / ".venv/bin/python"
                )

    def test_plan_semantics(self) -> None:
        repo = HERE.parents[2]
        ncu = build_capture_plan(CaptureSpec("ncu", "main", 1024, 8), repo_root=repo,
                                 run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--profile-from-start", ncu["command"])
        self.assertIn("--launch-count", ncu["command"])
        self.assertEqual(ncu["command"][ncu["command"].index("--set") + 1], "full")
        nsys = build_capture_plan(CaptureSpec("nsys", "joint", 8192, 32), repo_root=repo,
                                  run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--capture-range=cudaProfilerApi", nsys["command"])
        self.assertEqual(nsys["expected_graph_nodes"], 3)
        timing = build_capture_plan(CaptureSpec("timing", "dense", 8192, 32), repo_root=repo,
                                    run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--acknowledge-large-n", timing["command"])

    def test_g1_request_is_fixed_and_ncu_is_basic(self) -> None:
        base = {
            "mode": "ncu", "object": "main", "n": 1024, "k_sel": 8, "ncu_set": "basic",
        }
        validate_g1_request(argparse.Namespace(**base))
        for change in (
            {"object": "selection"}, {"n": 4096}, {"k_sel": 32}, {"ncu_set": "full"},
            {"mode": "timing"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_g1_request(argparse.Namespace(**(base | change)))

    def test_compile_mode_does_not_import_cuda_bindings(self) -> None:
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "cuda.bindings" or name.startswith("cuda.bindings."):
                raise AssertionError("compile mode 不得导入 cuda.bindings")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            self.assertIsNone(load_profiler_runtime("compile"))

    def test_invalid_config_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            CaptureSpec("ncu", "joint", 1024, 8).validate()
        with self.assertRaises(ValueError):
            CaptureSpec("bad", "main", 1024, 8).validate()

    def test_unique_run_id_and_no_overwrite(self) -> None:
        spec = CaptureSpec("compile", "main", 1024, 8)
        now = datetime(2026, 11, 14, tzinfo=timezone.utc)
        ids = {generate_run_id(spec, now) for _ in range(64)}
        self.assertEqual(len(ids), 64)
        with tempfile.TemporaryDirectory() as tmp:
            path = create_run_dir(Path(tmp), next(iter(ids)))
            self.assertTrue(path.is_dir())
            with self.assertRaises(FileExistsError):
                create_run_dir(Path(tmp), path.name)

    def test_failure_scene_is_preserved_by_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = run_preserving_failure(
                [sys.executable, "-c", "import sys; print('failure-marker'); sys.exit(7)"], run_dir=root,
            )
            self.assertEqual(code, 7)
            self.assertEqual((root / "exit_code.txt").read_text().strip(), "7")
            self.assertIn("failure-marker", (root / "stdout_stderr.log").read_text())

    def test_nonzero_exit_is_capture_fail_but_evidence_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="ncu", exit_code=9)
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertTrue(result["evidence_preserved"])
            self.assertIn("execution_failed:9", result["errors"])
            self.assertTrue(all(item["sha256"] for item in result["files"]))

    def test_zero_exit_missing_target_report_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="ncu")
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["acceptance_layers"]["file_exists"]["status"], "FAIL")

    def test_zero_exit_corrupt_nsys_report_contract_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="nsys")
            (root / "nsys").mkdir()
            (root / "nsys/report.nsys-rep").write_bytes(b"nonempty-mock-report")
            (root / "nsys/report.sqlite").write_bytes(b"not-a-sqlite-database")
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertEqual(result["acceptance_layers"]["file_exists"]["status"], "PASS")
            self.assertEqual(result["acceptance_layers"]["report_readable"]["status"], "FAIL")
            self.assertIn("corrupt:nsys/report.sqlite", result["errors"])

    def test_ncu_four_layer_acceptance_stops_at_cpu_verifiable_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="ncu")
            (root / "ncu").mkdir()
            (root / "ncu/report.ncu-rep").write_bytes(b"mock-report")
            (root / "ncu/report.csv").write_text("ID,Kernel\n1,target\n")
            (root / "ncu/details.txt").write_text("mock details\n")
            (root / "ncu/readback.json").write_text(json.dumps({
                "imports": {"raw_csv": {"returncode": 0}, "details": {"returncode": 0}}
            }))
            result = validate_run(root)
            self.assertEqual(result["status"], "PASS")
            layers = result["acceptance_layers"]
            self.assertEqual(layers["file_exists"]["status"], "PASS")
            self.assertEqual(layers["report_readable"]["status"], "PASS")
            self.assertEqual(layers["target_identity_verified"]["status"], "NOT_VERIFIED")
            self.assertEqual(layers["key_metrics_verified"]["status"], "NOT_VERIFIED")

    def test_compile_index_exists_but_actual_artifacts_empty_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="compile")
            (root / "compiled").mkdir()
            (root / "compiled/artifact_index.json").write_text(json.dumps({
                "cache_root": str(root / "compiled/cache"),
                "artifacts": [],
                "unique_artifacts_by_sha256": [],
                "deduplicated_count": 0,
            }))
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("contract:compile_artifacts_empty", result["errors"])

    def test_compile_index_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cache = root / "cache"; cache.mkdir()
            (cache / "a.ptx").write_text("same")
            (cache / "b.ptx").write_text("same")
            source = root / "source.py"; source.write_text("x=1")
            result = build_index(cache, root, ["source.py"])
            self.assertEqual(result["deduplicated_count"], 1)
            self.assertEqual(len(result["artifacts"]), 2)

    def test_validator_rejects_corrupt_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="ncu")
            (root / "run_manifest.json").write_text("{broken\n")
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertFalse(result["evidence_preserved"])
            self.assertIn("corrupt:run_manifest.json", result["errors"])

    def test_validation_fail_turns_zero_child_exit_nonzero(self) -> None:
        self.assertEqual(final_exit_code(0, {"status": "FAIL"}), 1)
        self.assertEqual(final_exit_code(0, {"status": "PASS"}), 0)
        self.assertEqual(final_exit_code(17, {"status": "PASS"}), 17)

    def test_g1_shell_stops_before_next_mode_after_driver_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            capture_dir = repo / "runs/p3_c04_s05_performance/b2_capture"
            capture_dir.mkdir(parents=True)
            shutil.copy2(HERE / "run_capture.sh", capture_dir / "run_capture.sh")
            fake_python = repo / ".venv/bin/python"
            fake_python.parent.mkdir(parents=True)
            fake_python.write_text(
                "#!/usr/bin/env bash\n"
                "mode=''\n"
                "while (( $# )); do\n"
                "  if [[ \"$1\" == '--mode' ]]; then mode=\"$2\"; shift 2; else shift; fi\n"
                "done\n"
                "printf '%s\\n' \"$mode\" >> \"$B2_MOCK_LOG\"\n"
                "# ncu 以 1 模拟 child exit 0 但 validation FAIL 后的 Driver 最终状态。\n"
                "if [[ \"$mode\" == 'ncu' ]]; then exit 1; fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            log = repo / "modes.log"
            env = os.environ.copy()
            env["B2_MOCK_LOG"] = str(log)
            completed = subprocess.run(
                ["bash", str(capture_dir / "run_capture.sh"), "gpu-smoke", "--acknowledge-gpu-smoke"],
                cwd=repo, env=env, check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 1)
            self.assertEqual(log.read_text().splitlines(), ["compile", "ncu"])

    def test_g1_shell_rejects_appended_parameters(self) -> None:
        completed = subprocess.run(
            ["bash", str(HERE / "run_capture.sh"), "gpu-smoke", "--acknowledge-gpu-smoke",
             "--object", "selection"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("禁止附加参数", completed.stderr)

    def test_full_preflight_and_no_cuda_import(self) -> None:
        result = run_preflight()
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(all(
            item["status"] == "NOT_READY" for item in result["optional_ncu_readiness"].values()
        ))
        self.assertEqual(json_modules_guard(), {
            "torch": False,
            "triton": False,
            "cuda.bindings": False,
            "cuda.bindings.runtime": False,
        })


if __name__ == "__main__":
    unittest.main()
