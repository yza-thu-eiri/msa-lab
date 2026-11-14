from __future__ import annotations

import argparse
import builtins
import importlib.util
import json
import os
import signal
import shutil
import sqlite3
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
    G2_TASKS, NCU_G2_SECTIONS, NCU_SECTION_DISPLAY_NAMES, SAFETY_CONTRACT,
    CaptureSpec, build_capture_plan, create_run_dir, exclusive_g2_lock, expand_matrix,
    generate_run_id, g2_spec, json_modules_guard, matrix_counts,
    parse_ncu_section_identifiers, run_preserving_failure,
)
from compile_index import build_index  # noqa: E402
from gpu_target import load_profiler_runtime  # noqa: E402
from ncu_readback import analyze_ncu_exports  # noqa: E402
from nsys_export import export_nsys_sqlite, validate_nsys_exports  # noqa: E402
from probe_driver import final_exit_code, validate_g1_request, validate_g2_request  # noqa: E402
from run_preflight import run as run_preflight  # noqa: E402
from validate_capture import timing_summary_contract, validate_run  # noqa: E402


def load_batch_module():
    """以独立 module name 载入 runner，避免污染单任务模块的全局状态。"""
    path = HERE / "b2_batch_collect.py"
    spec = importlib.util.spec_from_file_location("b2_batch_collect_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    def test_batch_alt_index_commit_push_preserves_user_state_and_resume_inventory(self) -> None:
        """临时 bare remote 验证批量归档不会吞掉用户暂存的 S04 证据。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote.git"
            repo = root / "repo"
            subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            for args in (
                ("config", "user.name", "B2 test"),
                ("config", "user.email", "b2-test@example.invalid"),
                ("checkout", "-q", "-b", "learn/phase3"),
                ("remote", "add", "origin", str(remote)),
            ):
                subprocess.run(["git", *args], cwd=repo, check=True)
            (repo / "source.py").write_text("source = 1\n", encoding="utf-8")
            settings = repo / ".vscode/settings.json"
            settings.parent.mkdir()
            settings.write_text('{"base": true}\n', encoding="utf-8")
            subprocess.run(["git", "add", "source.py", ".vscode/settings.json"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
            subprocess.run(["git", "push", "-qu", "origin", "learn/phase3"], cwd=repo, check=True)

            # 此三类变化模拟真实 checkout：未暂存设置、已暂存 S04、未跟踪 backup。
            settings.write_text('{"user": "local"}\n', encoding="utf-8")
            s04 = repo / "runs/p3_c04_sparse_main_learner/s04_user/raw.txt"
            s04.parent.mkdir(parents=True)
            s04.write_text("staged S04\n", encoding="utf-8")
            subprocess.run(["git", "add", str(s04.relative_to(repo))], cwd=repo, check=True)
            backup = repo / ".vscode/settings.json.backup-user"
            backup.write_text("backup\n", encoding="utf-8")

            batch = load_batch_module()
            evidence = repo / "runs/p3_c04_s05_performance/b2_evidence"
            run = evidence / "b2-mock-run"
            run.mkdir(parents=True)
            (run / "run_manifest.json").write_text("{}\n", encoding="utf-8")
            with patch.object(batch, "REPO", repo), patch.object(batch, "EVIDENCE", evidence), patch.object(batch, "SOURCE_FILES", ("source.py",)):
                state = batch.assert_git_and_sources()
                self.assertEqual(batch.unarchived_completed_paths({
                    "completed": {"mock": {"run_dir": str(run)}}
                }), [run])
                commit = batch.commit_and_push([run], state)
                self.assertEqual(batch.git("rev-parse", "HEAD"), commit)
                self.assertEqual(
                    batch.git("ls-remote", "origin", "refs/heads/learn/phase3").split()[0], commit
                )
                self.assertEqual(batch.snapshot_user_index(), state["protected_state"])
                self.assertEqual(batch.unarchived_completed_paths({
                    "completed": {"mock": {"run_dir": str(run)}}
                }), [])
                changed = batch.git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines()
                self.assertEqual(changed, ["runs/p3_c04_s05_performance/b2_evidence/b2-mock-run/run_manifest.json"])

    def test_batch_worker_timeout_terminates_profiler_process_group(self) -> None:
        batch = load_batch_module()

        class TimedOutWorker:
            pid = 4321

            def __init__(self) -> None:
                self.wait_calls = 0

            def wait(self, timeout: int | None = None) -> int:
                self.wait_calls += 1
                if self.wait_calls == 1:
                    raise subprocess.TimeoutExpired("mock-worker", timeout)
                return 0

        fake = TimedOutWorker()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(batch.subprocess, "Popen", return_value=fake), \
                patch.object(batch.os, "killpg") as killpg:
            log = Path(tmp) / "batch.log"
            self.assertEqual(batch.execute_worker({}, "mock-id", log, 60), 124)
            killpg.assert_called_once_with(4321, signal.SIGTERM)
            self.assertIn("TIMEOUT after 60s: process group terminated", log.read_text())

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
        self.assertNotIn("full", ncu["command"])
        self.assertNotIn("--set", ncu["command"])
        self.assertEqual(ncu["requested_ncu_sections"], list(NCU_G2_SECTIONS))
        self.assertEqual(ncu["command"].count("--section"), len(NCU_G2_SECTIONS))
        nsys = build_capture_plan(CaptureSpec("nsys", "joint", 8192, 32), repo_root=repo,
                                  run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--capture-range=cudaProfilerApi", nsys["command"])
        self.assertEqual(nsys["expected_graph_nodes"], 3)
        timing = build_capture_plan(CaptureSpec("timing", "dense", 8192, 32), repo_root=repo,
                                    run_dir=Path("R"), python=repo / ".venv/bin/python")
        self.assertIn("--acknowledge-large-n", timing["command"])

    def test_g1_request_is_fixed_and_ncu_is_basic(self) -> None:
        base = {
            "mode": "ncu", "object": "main", "n": 1024, "k_sel": 8,
            "ncu_profile": "basic",
        }
        validate_g1_request(argparse.Namespace(**base))
        for change in (
            {"object": "selection"}, {"n": 4096}, {"k_sel": 32},
            {"ncu_profile": "g2-directed"},
            {"mode": "timing"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_g1_request(argparse.Namespace(**(base | change)))

    def test_g2_matrix_and_driver_gate_are_fixed(self) -> None:
        for task_id, identity in G2_TASKS.items():
            spec = g2_spec(task_id)
            self.assertEqual((spec.mode, spec.object, spec.n, spec.k_sel), identity)
            validate_g2_request(argparse.Namespace(
                mode=spec.mode, object=spec.object, n=spec.n, k_sel=spec.k_sel,
                ncu_profile="g2-directed",
            ))
        with self.assertRaises(ValueError):
            validate_g2_request(argparse.Namespace(
                mode="ncu", object="main", n=4096, k_sel=8,
                ncu_profile="g2-directed",
            ))
        with self.assertRaises(ValueError):
            validate_g2_request(argparse.Namespace(
                mode="ncu", object="main", n=8192, k_sel=8,
                ncu_profile="basic",
            ))

    def test_exclusive_g2_lock_rejects_concurrent_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with exclusive_g2_lock(root):
                with self.assertRaises(RuntimeError):
                    with exclusive_g2_lock(root):
                        self.fail("第二个 G2 lock 不应成功")

    def test_ncu_list_sections_parser_and_directed_readback(self) -> None:
        listing = "Identifier Display Name\n" + "\n".join(
            f"{name} display" for name in NCU_G2_SECTIONS
        )
        self.assertEqual(parse_ncu_section_identifiers(listing), set(NCU_G2_SECTIONS))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "report.csv"
            csv_path.write_text(
                '"Kernel Name","profiler__replayer_passes"\n"",""\n'
                '"sparse_main_forward_kernel","37.000000"\n',
                encoding="utf-8",
            )
            details = root / "details.txt"
            details.write_text(
                "\n".join(NCU_SECTION_DISPLAY_NAMES[name] for name in NCU_G2_SECTIONS),
                encoding="utf-8",
            )
            result = analyze_ncu_exports(csv_path, details, NCU_G2_SECTIONS)
            self.assertEqual(result["actual_replay_passes"], [37])
            self.assertEqual(result["missing_sections"], [])
            self.assertEqual(result["kernel_names"], ["sparse_main_forward_kernel"])
            details.write_text("Launch Statistics\n", encoding="utf-8")
            reduced = analyze_ncu_exports(csv_path, details, NCU_G2_SECTIONS)
            self.assertTrue(reduced["silent_metric_reduction_detected"])
            self.assertIn("Occupancy", reduced["missing_sections"])
            details.write_text(
                "\n".join(NCU_SECTION_DISPLAY_NAMES[name] for name in NCU_G2_SECTIONS),
                encoding="utf-8",
            )
            profiler_log = root / "stdout_stderr.log"
            profiler_log.write_text(
                "==WARNING== metrics were skipped because a counter was unavailable\n",
                encoding="utf-8",
            )
            warned = analyze_ncu_exports(
                csv_path, details, NCU_G2_SECTIONS, profiler_log_path=profiler_log
            )
            self.assertEqual(warned["missing_sections"], [])
            self.assertTrue(warned["metric_reduction_warnings"])
            self.assertTrue(warned["silent_metric_reduction_detected"])

    def test_real_historical_suite_summary_contract_read_only(self) -> None:
        summary_path = (
            HERE.parent / "stage_a_20261113_231843_isolated_zsMGin/results/summary.json"
        )
        before = summary_path.stat().st_mtime_ns
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        count, errors = timing_summary_contract(summary)
        self.assertEqual(count, 300)
        self.assertEqual(errors, [])
        self.assertEqual(summary_path.stat().st_mtime_ns, before)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="timing")
            (root / "run_manifest.json").write_text(json.dumps({
                "spec": {"mode": "timing", "object": "main"}
            }), encoding="utf-8")
            (root / "timing").mkdir()
            (root / "timing/summary.json").write_text(json.dumps({
                "n": summary["n"], "k_sel": summary["k_sel"],
                "objects": {"main": summary["objects"]["main"]},
            }), encoding="utf-8")
            result = validate_run(root)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(
                result["acceptance_layers"]["target_identity_verified"]["status"], "PASS"
            )
            self.assertIn(
                "validated_sample_count=60",
                result["acceptance_layers"]["report_readable"]["evidence"],
            )

    def test_nsys_sqlite_read_only_export_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "report.sqlite"
            with sqlite3.connect(database) as connection:
                connection.executescript("""
                    CREATE TABLE StringIds(id INTEGER, value TEXT);
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                      start INTEGER, end INTEGER, streamId INTEGER, correlationId INTEGER,
                      shortName INTEGER, graphId INTEGER, graphNodeId INTEGER,
                      gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                      blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                      registersPerThread INTEGER, staticSharedMemory INTEGER,
                      dynamicSharedMemory INTEGER);
                    CREATE TABLE CUDA_GRAPH_NODE_EVENTS(
                      start INTEGER, end INTEGER, eventClass INTEGER, nameId INTEGER,
                      graphNodeId INTEGER, originalGraphNodeId INTEGER, graphId INTEGER);
                    CREATE TABLE NVTX_EVENTS(
                      start INTEGER, end INTEGER, eventType INTEGER, rangeId INTEGER,
                      text TEXT, textId INTEGER);
                    CREATE TABLE DIAGNOSTIC_EVENT(
                      timestamp INTEGER, timestampType INTEGER, source INTEGER,
                      severity INTEGER, text TEXT);
                    INSERT INTO StringIds VALUES(1, 'sparse_main_forward_kernel');
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(
                      10, 30, 7, 9, 1, 2, 99, 4096, 1, 1, 128, 1, 1, 64, 0, 10752);
                    INSERT INTO CUDA_GRAPH_NODE_EVENTS VALUES(1, 1, 77, 1, 99, NULL, 2);
                    INSERT INTO NVTX_EVENTS VALUES(5, 35, 59, 1, 'b2/main/n8192/k8', NULL);
                    INSERT INTO DIAGNOSTIC_EVENT VALUES(0, 1, 3, 1, 'Profiling started');
                """)
            before = database.stat().st_mtime_ns
            summary = export_nsys_sqlite(database, root / "derived")
            self.assertEqual(database.stat().st_mtime_ns, before)
            self.assertEqual(summary["kernel_names"], ["sparse_main_forward_kernel"])
            self.assertEqual(summary["graph_node_ids"], [99])
            self.assertEqual(validate_nsys_exports(root / "derived"), [])

    def test_report_size_contract_fails_closed_without_deleting_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, mode="ncu")
            manifest = {
                "spec": {"mode": "ncu"},
                "requested_ncu_sections": [],
                "safety_contract": {
                    "schema_version": 2,
                    "report_size_bytes": {"ncu": {"minimum": 1, "maximum": 4}},
                },
            }
            (root / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (root / "ncu").mkdir()
            report = root / "ncu/report.ncu-rep"
            report.write_bytes(b"too-large")
            (root / "ncu/report.csv").write_text("ID,Kernel\n1,target\n")
            (root / "ncu/details.txt").write_text("details\n")
            (root / "ncu/readback.json").write_text(json.dumps({
                "imports": {
                    "raw_csv": {"returncode": 0}, "details": {"returncode": 0},
                }
            }))
            result = validate_run(root)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("contract:ncu_report_size_out_of_bounds:9", result["errors"])
            self.assertEqual(report.read_bytes(), b"too-large")

    def test_g2_shell_plan_has_six_tasks_and_no_full_set(self) -> None:
        completed = subprocess.run(
            ["bash", str(HERE / "run_capture.sh"), "g2-plan"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.count("G2_TASK="), 6)
        self.assertNotIn('"full"', completed.stdout)
        self.assertEqual(completed.stdout.count('"--section"'), 5 * len(NCU_G2_SECTIONS))

    def test_g2_shell_runs_only_one_fixed_task_and_rejects_extra_args(self) -> None:
        rejected = subprocess.run(
            ["bash", str(HERE / "run_capture.sh"), "g2-task", "main-n8192-k8",
             "--acknowledge-g2", "--object", "dense"],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("禁止附加参数", rejected.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            capture_dir = repo / "runs/p3_c04_s05_performance/b2_capture"
            capture_dir.mkdir(parents=True)
            shutil.copy2(HERE / "run_capture.sh", capture_dir / "run_capture.sh")
            fake_python = repo / ".venv/bin/python"
            fake_python.parent.mkdir(parents=True)
            fake_python.write_text(
                "#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$B2_MOCK_LOG\"\nexit 0\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            log = repo / "calls.log"
            env = os.environ.copy()
            env["B2_MOCK_LOG"] = str(log)
            completed = subprocess.run(
                ["bash", str(capture_dir / "run_capture.sh"), "g2-task", "main-n8192-k8",
                 "--acknowledge-g2"],
                cwd=repo, env=env, check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            calls = log.read_text().splitlines()
            self.assertEqual(len(calls), 1)
            self.assertIn("--object main --n 8192 --k-sel 8 --mode ncu", calls[0])
            self.assertIn("--execute --gate G2 --acknowledge-g2", calls[0])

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
