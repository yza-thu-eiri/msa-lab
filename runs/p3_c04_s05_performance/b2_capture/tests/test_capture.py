from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from capture_lib import (  # noqa: E402
    CaptureSpec, build_capture_plan, create_run_dir, expand_matrix, generate_run_id,
    json_modules_guard, matrix_counts, run_preserving_failure,
)
from compile_index import build_index  # noqa: E402
from run_preflight import run as run_preflight  # noqa: E402
from validate_capture import validate_run  # noqa: E402


class CapturePreflightTests(unittest.TestCase):
    def test_matrix_counts(self) -> None:
        doc = json.loads((HERE / "capture_matrix.json").read_text())
        self.assertEqual(matrix_counts(expand_matrix(doc)), {
            "timing_enabled": 30, "ncu_enabled": 18, "ncu_optional": 4, "nsys_enabled": 13,
        })

    def test_plan_semantics(self) -> None:
        repo = HERE.parents[2]
        ncu = build_capture_plan(CaptureSpec("ncu", "main", 1024, 8), repo_root=repo,
                                 run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--profile-from-start", ncu["command"])
        self.assertIn("--launch-count", ncu["command"])
        nsys = build_capture_plan(CaptureSpec("nsys", "joint", 8192, 32), repo_root=repo,
                                  run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--capture-range=cudaProfilerApi", nsys["command"])
        self.assertEqual(nsys["expected_graph_nodes"], 3)
        timing = build_capture_plan(CaptureSpec("timing", "dense", 8192, 32), repo_root=repo,
                                    run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--acknowledge-large-n", timing["command"])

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

    def test_failure_scene_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = run_preserving_failure(
                [sys.executable, "-c", "import sys; print('failure-marker'); sys.exit(7)"], run_dir=root,
            )
            self.assertEqual(code, 7)
            self.assertEqual((root / "exit_code.txt").read_text().strip(), "7")
            self.assertIn("failure-marker", (root / "stdout_stderr.log").read_text())

    def test_compile_index_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cache = root / "cache"; cache.mkdir()
            (cache / "a.ptx").write_text("same")
            (cache / "b.ptx").write_text("same")
            source = root / "source.py"; source.write_text("x=1")
            result = build_index(cache, root, ["source.py"])
            self.assertEqual(result["deduplicated_count"], 1)
            self.assertEqual(len(result["artifacts"]), 2)

    def test_validator_rejects_missing_success_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in {
                "command.txt": "[]\n", "environment.json": "{}\n", "exit_code.txt": "0\n",
                "stdout_stderr.log": "", "run_manifest.json": '{"spec":{"mode":"ncu"}}\n',
            }.items():
                (root / name).write_text(text)
            self.assertEqual(validate_run(root)["status"], "FAIL")

    def test_validator_rejects_corrupt_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in {
                "command.txt": "[]\n", "environment.json": "{}\n", "exit_code.txt": "0\n",
                "stdout_stderr.log": "", "run_manifest.json": "{broken\n",
            }.items():
                (root / name).write_text(text)
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("corrupt:run_manifest.json", result["errors"])

    def test_failed_execution_can_have_complete_preserved_scene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in {
                "command.txt": "[]\n", "environment.json": "{}\n", "exit_code.txt": "9\n",
                "stdout_stderr.log": "real failure\n",
                "run_manifest.json": '{"spec":{"mode":"ncu"}}\n',
            }.items():
                (root / name).write_text(text)
            result = validate_run(root)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["exit_code"], 9)
            self.assertTrue(all(item["sha256"] for item in result["files"]))

    def test_full_preflight_and_no_cuda_import(self) -> None:
        self.assertEqual(run_preflight()["status"], "PASS")
        self.assertEqual(json_modules_guard(), {"torch": False, "triton": False})


if __name__ == "__main__":
    unittest.main()
