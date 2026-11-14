#!/usr/bin/env python3
"""MSA Stage B2: one-shot collection, fail-closed verification, safe Git archive.

Place this file beside capture_lib.py / probe_driver.py in the local msa-lab checkout.
This is an integration candidate: run CPU-only plan/test before GPU execution.

Usage:
    python b2_batch_collect.py --plan
    python b2_batch_collect.py --execute --acknowledge-full-b2
    python b2_batch_collect.py --execute --acknowledge-full-b2 --batch-id <id> --resume

This script never changes learner kernels, frozen references or CURRENT_STATE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVIDENCE = HERE.parent / "b2_evidence"
SOURCE_FILES = (
    "runs/p3_c03_index_blockmax_learner/index_blockmax_experiment.py",
    "runs/p3_c03_selection_learner/selection_experiment.py",
    "runs/p3_c04_sparse_main_learner/sparse_main_experiment.py",
    "runs/p3_c04_s05_performance/benchmark_stage_a.py",
    "runs/p3_c04_s05_performance/benchmark_isolated.py",
    "runs/p3_c04_s05_performance/benchmark_isolated_suite.py",
)
ALLOWED_EVIDENCE_PREFIX = "runs/p3_c04_s05_performance/b2_evidence/"
EXPECTED_GIT_BRANCH = "learn/phase3"
PER_FILE_PUSH_LIMIT = 50 * 1024 * 1024  # Conservative: do not surprise GitHub with huge binary blobs.
MIN_DISK_FREE = 8 * 1024 ** 3
DEFAULT_TIMEOUT = 3 * 60 * 60


def git(*args: str, env: dict[str, str] | None = None, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=REPO, env=env, text=True,
                       capture_output=True, check=False)
    if check and p.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed [{p.returncode}]: {p.stderr}")
    return p.stdout.strip()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unchanged_sources() -> dict[str, str]:
    return {s: sha256(REPO / s) for s in SOURCE_FILES}


def snapshot_user_index() -> dict[str, object]:
    """Protect staged S04 + .vscode, including index modes and working-tree content."""
    # S04 paths may have different names; snapshot every path outside B2 evidence,
    # including its content and Git index record, but not generated reports.
    z = subprocess.run(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
                       cwd=REPO, stdout=subprocess.PIPE, check=True).stdout
    entries = [x.decode("utf-8", "surrogateescape") for x in z.split(b"\0") if x]
    protected = []
    for e in entries:
        path = e[3:]  # Porcelain v1 uses XY<space>path (rename entries are not expected).
        if path.startswith(ALLOWED_EVIDENCE_PREFIX):
            continue
        protected.append((e, path))
    paths = [path for _, path in protected]
    index = subprocess.run(["git", "ls-files", "--stage", "-z", "--", *paths], cwd=REPO,
                           stdout=subprocess.PIPE, check=True).stdout
    staged = subprocess.run(["git", "diff", "--cached", "--name-only", "-z"], cwd=REPO,
                            stdout=subprocess.PIPE, check=True).stdout
    files = {}
    for _, path in protected:
        p = REPO / path
        files[path] = sha256(p) if p.is_file() else ("DIR" if p.is_dir() else "MISSING")
    return {
        "status_entries": sorted(e for e, _ in protected),
        "protected_content_sha256": files,
        "index_entries_sha256": hashlib.sha256(index).hexdigest(),
        "staged_paths": sorted(x.decode("utf-8", "surrogateescape") for x in staged.split(b"\0") if x),
    }


def assert_git_and_sources(state: dict | None = None) -> dict:
    branch = git("branch", "--show-current")
    if branch != EXPECTED_GIT_BRANCH:
        raise RuntimeError(f"Refuse non-{EXPECTED_GIT_BRANCH} branch: {branch}")
    if Path(git("rev-parse", "--show-toplevel")).resolve() != REPO.resolve():
        raise RuntimeError("Wrong checkout root")
    remote = git("ls-remote", "origin", f"refs/heads/{EXPECTED_GIT_BRANCH}").split()
    if not remote or remote[0] != git("rev-parse", "HEAD"):
        raise RuntimeError("Local/remote HEAD mismatch; no automatic pull/rebase/reset")
    sources = unchanged_sources()
    user = snapshot_user_index()
    if state:
        if state["source_sha256"] != sources:
            raise RuntimeError("Source hash changed since batch began")
        if state["protected_state"] != user:
            raise RuntimeError("User's staged/dirty files changed; stop before writing")
    return {"source_sha256": sources, "protected_state": user}


def plans() -> list[dict]:
    from capture_lib import expand_matrix
    doc = json.loads((HERE / "capture_matrix.json").read_text(encoding="utf-8"))
    specs = expand_matrix(doc)
    enabled = [s for s in specs if s.enabled]
    if len(enabled) != 61 or len([s for s in specs if s.optional]) != 4:
        raise RuntimeError("Unexpected 61-enabled/4-optional capture contract")
    ordered = []
    # Compile one main object per N/K, which also executes Index/Selection producers.
    for n in (1024, 4096, 8192):
        for k in (8, 32):
            ordered.append(dict(mode="compile", object="main", n=n, k_sel=k))
    # All 18 requested NCU profiles, including previously measured cases.
    for s in sorted((s for s in enabled if s.mode == "ncu"),
                    key=lambda s: (0 if s.object == "main" else 1, s.n, s.k_sel, s.object)):
        ordered.append(dict(mode=s.mode, object=s.object, n=s.n, k_sel=s.k_sel))
    for s in sorted((s for s in enabled if s.mode == "nsys"),
                    key=lambda s: (s.n, s.k_sel, s.object)):
        ordered.append(dict(mode=s.mode, object=s.object, n=s.n, k_sel=s.k_sel))
    for s in sorted((s for s in enabled if s.mode == "timing"),
                    key=lambda s: (s.n, s.k_sel, s.object)):
        ordered.append(dict(mode=s.mode, object=s.object, n=s.n, k_sel=s.k_sel))
    if len(ordered) != 67:
        raise RuntimeError(f"Expected 67 total actions (61+6 compile), found {len(ordered)}")
    return ordered


def key(spec: dict) -> str:
    return f"{spec['mode']}-n{spec['n']}-k{spec['k_sel']}-{spec['object']}"


def write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def unarchived_completed_paths(state: dict) -> list[Path]:
    """找出断点恢复时已验证、但当前 HEAD 尚未归档的 run 目录。

    该逻辑保持 CPU-only：它只检查 Git tree，不执行或导入任何 GPU 路径。
    独立函数使断电恢复的 Git 覆盖合同可以用临时仓库回归测试。
    """
    pending: list[Path] = []
    for prior in state["completed"].values():
        prior_path = Path(prior["run_dir"])
        relative = prior_path.resolve().relative_to(REPO.resolve()).as_posix()
        if not relative.startswith(ALLOWED_EVIDENCE_PREFIX):
            raise RuntimeError(f"Resume evidence path escaped authorized root: {relative}")
        tracked = subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:{relative}/run_manifest.json"],
            cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0
        if not tracked:
            if not prior_path.is_dir():
                raise RuntimeError(f"Previously complete run missing locally: {prior_path}")
            pending.append(prior_path)
    return pending


def evaluate(run_dir: Path, spec: dict) -> dict:
    """Stronger automatic evidence check than file_exists; never do causal analysis."""
    from validate_capture import validate_run
    validation = validate_run(run_dir)
    if validation["status"] != "PASS":
        raise RuntimeError(f"capture validator FAIL: {validation['errors']}")
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    actual = manifest["spec"]
    for name in ("mode", "object", "n", "k_sel"):
        if actual[name] != spec[name]:
            raise RuntimeError(f"run_manifest identity mismatch: {name}")
    obj, mode = spec["object"], spec["mode"]
    evidence = {"validation": "PASS", "mode": mode, "object": obj}
    if mode == "ncu":
        d = json.loads((run_dir / "ncu/readback.json").read_text())
        if d.get("data_row_count") != 1 or len(d.get("kernel_names", [])) != 1:
            raise RuntimeError("NCU must contain exactly one kernel data row")
        name = d["kernel_names"][0]
        expect = {"main": "sparse_main_forward_kernel", "index": "index_blockmax_kernel",
                  "selection": "selection_kernel"}.get(obj)
        if expect and name != expect:
            raise RuntimeError(f"NCU wrong kernel: {name} != {expect}")
        if obj == "dense" and not re.search(r"flash|fmha", name, re.I):
            raise RuntimeError(f"Dense actual kernel identity not verified: {name}")
        if d.get("missing_sections") or d.get("metric_reduction_warnings") or d.get("silent_metric_reduction_detected"):
            raise RuntimeError("NCU metric/section reduction detected")
        if len(d.get("observed_sections", [])) != 8 or d.get("requested_sections") != d.get("observed_sections"):
            raise RuntimeError("NCU directed 8-section completeness mismatch")
        if d.get("actual_replay_passes", [0])[0] <= 0:
            raise RuntimeError("Invalid NCU replay passes")
        evidence.update(kernel=name, replay_passes=d["actual_replay_passes"][0],
                        observed_sections=d["observed_sections"])
    elif mode == "nsys":
        d = json.loads((run_dir / "nsys/derived/summary.json").read_text())
        expected_nodes = {"joint": 3, "main": 1, "selection": 1, "index": 1, "dense": 1}[obj]
        if d.get("row_counts", {}).get("kernels") != 3 * expected_nodes:
            raise RuntimeError("NSYS kernel row count does not match 3 graph replays")
        if len(d.get("graph_node_ids", [])) != expected_nodes:
            raise RuntimeError("NSYS graph node identities do not match expected graph")
        names = d.get("kernel_names", [])
        required = ({"joint": ["index_blockmax_kernel", "selection_kernel", "sparse_main_forward_kernel"],
                     "main": ["sparse_main_forward_kernel"], "selection": ["selection_kernel"],
                     "index": ["index_blockmax_kernel"]}.get(obj))
        if required and not all(any(exp in got for got in names) for exp in required):
            raise RuntimeError(f"NSYS unexpected kernel list: {names}")
        if obj == "dense" and not any(re.search(r"flash|fmha", name, re.I) for name in names):
            raise RuntimeError(f"NSYS Dense backend not identified: {names}")
        if f"b2/{obj}/n{spec['n']}/k{spec['k_sel']}" not in d.get("nvtx_ranges", []):
            raise RuntimeError("NSYS target NVTX range absent")
        if d.get("dropped_or_lost_event_diagnostics"):
            raise RuntimeError("NSYS dropped/lost events")
        evidence.update(kernel_names=names, actual_kernel_rows=d["row_counts"]["kernels"])
    elif mode == "timing":
        d = json.loads((run_dir / "timing/summary.json").read_text())
        rec = d.get("objects", {}).get(obj)
        if not isinstance(rec, dict) or rec.get("sample_count") != 60:
            raise RuntimeError("Timing must contain 60 samples of the selected object")
        evidence["samples"] = 60
    elif mode == "compile":
        d = json.loads((run_dir / "compiled/artifact_index.json").read_text())
        artifacts = d.get("artifacts", [])
        if not any("sparse_main_forward_kernel" in str(x.get("path", "")) and
                   x.get("kind") in ("ttir", "ttgir", "llir", "ptx", "cubin") for x in artifacts):
            raise RuntimeError("Sparse Main compiled artifact missing")
        evidence["compile_artifacts"] = len(artifacts)
    else:
        raise RuntimeError(f"Unexpected mode {mode}")
    # Make the independent machine check a durable, non-destructive additional artifact.
    (run_dir / "batch_review.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    return evidence


def worker(spec: dict, run_id: str) -> int:
    """Only the parent launcher may enter here with an ephemeral authorization token."""
    from capture_lib import CaptureSpec
    from probe_driver import execute_capture
    from argparse import Namespace
    args = Namespace(mode=spec["mode"], gate="G3", output_root=EVIDENCE, run_id=run_id,
                     ncu_profile="g2-directed")
    # G3 here is explicitly authorized by the parent one-shot command, with all safety
    # limits enforced by the parent and the same underlying capture validators as G2.
    return execute_capture(args, repo_root=REPO, python=REPO / ".venv/bin/python",
                           spec=CaptureSpec(**spec))


def execute_worker(spec: dict, run_id: str, log: Path, timeout: int) -> int:
    env = os.environ.copy()
    env["B2_BATCH_WORKER_TOKEN"] = str(uuid.uuid4())
    cmd = [str(REPO / ".venv/bin/python"), "-u", str(HERE / "b2_batch_collect.py"),
           "--worker", json.dumps(spec), "--worker-id", run_id]
    with log.open("a", encoding="utf-8") as handle:
        handle.write("EXEC " + json.dumps(cmd, ensure_ascii=False) + "\n")
        handle.flush()
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=handle,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            handle.write(f"TIMEOUT after {timeout}s: process group terminated\n")
            return 124
        except KeyboardInterrupt:
            # Child runs in a separate session, so Ctrl-C against the parent
            # must explicitly terminate the entire profiler process group.
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            handle.write("INTERRUPTED: profiler process group terminated\n")
            raise


def commit_and_push(owned: list[Path], state: dict) -> str:
    """Use a separate temporary Git index to NEVER stage or commit user's S04 files."""
    if not owned:
        return git("rev-parse", "HEAD")
    assert_git_and_sources(state)
    rel = []
    for path in owned:
        q = path.resolve().relative_to(REPO.resolve()).as_posix()
        if not q.startswith(ALLOWED_EVIDENCE_PREFIX):
            raise RuntimeError(f"Refusing non-evidence path: {q}")
        if path.is_dir():
            for file in path.rglob("*"):
                if file.is_file() and file.stat().st_size > PER_FILE_PUSH_LIMIT:
                    raise RuntimeError(f"File >50MiB; archive locally, do not push: {file}")
        elif path.stat().st_size > PER_FILE_PUSH_LIMIT:
            raise RuntimeError(f"File >50MiB; archive locally, do not push: {path}")
        rel.append(q)
    fd, index = tempfile.mkstemp(prefix="b2-alt-index-")
    os.close(fd)
    os.unlink(index)
    env = os.environ.copy()
    env["GIT_INDEX_FILE"] = index
    try:
        git("read-tree", "HEAD", env=env)
        git("add", "-f", "-A", "--", *rel, env=env)
        staged = git("diff", "--cached", "--name-only", env=env).splitlines()
        if not staged or any(not s.startswith(ALLOWED_EVIDENCE_PREFIX) for s in staged):
            raise RuntimeError(f"Unexpected staged paths in temporary index: {staged}")
        git("commit", "-m", f"perf(p3-c04): auto archive {len(owned)} B2 evidence paths", env=env)
        new_head = git("rev-parse", "HEAD")
        changed = git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").splitlines()
        if not changed or any(not p.startswith(ALLOWED_EVIDENCE_PREFIX) for p in changed):
            raise RuntimeError(f"Unexpected committed paths: {changed}")
        # The alternate-index commit advanced HEAD, but the real index still lacks
        # its new evidence paths. Refresh ONLY those paths; leave staged S04 intact.
        git("add", "-f", "-A", "--", *rel)
        if snapshot_user_index() != state["protected_state"]:
            raise RuntimeError("Protected S04/.vscode content or index changed; stop before push")
        git("push", "origin", f"HEAD:refs/heads/{EXPECTED_GIT_BRANCH}")
        if git("ls-remote", "origin", f"refs/heads/{EXPECTED_GIT_BRANCH}").split()[0] != new_head:
            raise RuntimeError("Remote HEAD verification failed")
        return new_head
    finally:
        Path(index).unlink(missing_ok=True)
        Path(index + ".lock").unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    select = ap.add_mutually_exclusive_group(required=True)
    select.add_argument("--plan", action="store_true")
    select.add_argument("--execute", action="store_true")
    select.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", help=argparse.SUPPRESS)
    ap.add_argument("--acknowledge-full-b2", action="store_true")
    ap.add_argument("--batch-id", help="Existing batch ID to resume, or new ID for first execution")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument("--commit-every", type=int, default=5)
    args = ap.parse_args()
    if args.worker is not None:
        if not os.getenv("B2_BATCH_WORKER_TOKEN") or not args.worker_id:
            raise RuntimeError("Internal worker invocation refused")
        return worker(json.loads(args.worker), args.worker_id)
    task_list = plans()
    if args.plan:
        print(json.dumps({"total": len(task_list), "enabled_matrix": 61,
                          "additional_compile": 6, "optional_not_ready": 4,
                          "tasks": [key(s) for s in task_list]}, indent=2))
        return 0
    if not args.acknowledge_full_b2:
        ap.error("--execute requires --acknowledge-full-b2")
    if args.timeout_seconds < 60 or args.commit_every < 1:
        ap.error("Invalid timeout or commit-every")
    from capture_lib import exclusive_g2_lock, generate_run_id, CaptureSpec
    batch_id = args.batch_id or ("batch-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8])
    if not re.fullmatch(r"batch-[A-Za-z0-9_.-]+", batch_id):
        ap.error("Invalid batch ID")
    batch_dir = EVIDENCE / "_batches" / batch_id
    state_path = batch_dir / "batch_state.json"
    with exclusive_g2_lock(REPO):
        # Preserve the locally validated 61-plan / section / historical-data contract
        # before launching any GPU action; this is CPU-only and fail-closed.
        from run_preflight import run as run_preflight
        preflight = run_preflight()
        if preflight.get("status") != "PASS" or preflight.get("gpu_actions_executed") != 0:
            raise RuntimeError("CPU-only Stage B2 preflight failed")
        if args.resume:
            if not state_path.is_file():
                raise RuntimeError(f"Resume state missing: {state_path}")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if [key(s) for s in task_list] != state["task_keys"]:
                raise RuntimeError("Matrix changed, refusing resume")
            assert_git_and_sources(state)
        else:
            if batch_dir.exists():
                raise RuntimeError(f"Batch already exists; use --resume: {batch_dir}")
            protected = assert_git_and_sources()
            batch_dir.mkdir(parents=True)
            state = {"schema": 1, "batch_id": batch_id, "created_at": time.time(),
                     "task_keys": [key(s) for s in task_list], "completed": {},
                     "failed": {}, "commits": [], "status": "RUNNING", **protected}
            write_state(state_path, state)
        task_log = batch_dir / "batch_execution.log"
        # Recover completed but unpushed runs after power loss / interruption.
        # Otherwise --resume would skip them permanently and lose Git coverage.
        pending = unarchived_completed_paths(state)
        for pos, spec in enumerate(task_list, 1):
            name = key(spec)
            if name in state["completed"]:
                continue
            if name in state["failed"] and not args.retry_failed:
                raise RuntimeError(f"Previously failed: {name}; use --retry-failed to try new run")
            assert_git_and_sources(state)
            if not EVIDENCE.exists() or os.statvfs(EVIDENCE).f_bavail * os.statvfs(EVIDENCE).f_frsize < MIN_DISK_FREE:
                raise RuntimeError("Insufficient free disk (<8GiB); stopping before next task")
            run_id = generate_run_id(CaptureSpec(**spec))
            run_dir = EVIDENCE / run_id
            print(f"[{pos}/{len(task_list)}] START {name} -> {run_id}", flush=True)
            try:
                code = execute_worker(spec, run_id, task_log, args.timeout_seconds)
            except KeyboardInterrupt:
                state["failed"][name] = {"run_dir": str(run_dir), "error": "INTERRUPTED"}
                state["status"] = "INTERRUPTED_STOPPED"
                write_state(state_path, state)
                print(f"INTERRUPTED {name}; partial evidence kept: {run_dir}", file=sys.stderr)
                return 130
            try:
                if code != 0:
                    raise RuntimeError(f"worker exit {code}")
                evidence = evaluate(run_dir, spec)
            except Exception as exc:
                state["failed"][name] = {"run_dir": str(run_dir), "error": str(exc)}
                state["status"] = "FAILED_STOPPED"
                write_state(state_path, state)
                if pending:
                    head = commit_and_push(pending + [state_path], state)
                    state["commits"].append(head)
                    pending.clear()
                print(f"STOP {name}: {exc}; full partial evidence retained at {run_dir}", file=sys.stderr)
                return 1
            state["completed"][name] = {"run_dir": str(run_dir), "evidence": evidence}
            state["failed"].pop(name, None)
            write_state(state_path, state)
            pending.append(run_dir)
            print(f"[{pos}/{len(task_list)}] PASS {name}", flush=True)
            if len(pending) >= args.commit_every:
                head = commit_and_push(pending + [state_path], state)
                state["commits"].append(head)
                pending.clear()
                print(f"PUSHED {head}", flush=True)
        state["status"] = "EVIDENCE_COLLECTED_UNREVIEWED"
        write_state(state_path, state)
        if pending or (state_path.exists() and git("status", "--porcelain", "--", str(state_path.relative_to(REPO)))):
            head = commit_and_push(pending + [state_path], state)
            state["commits"].append(head)
            # The commit SHA cannot be embedded inside its own commit. It is in stdout
            # and remote history; do NOT rewrite batch_state after the final push.
            print(f"FINAL PUSHED {head}")
        print(f"COMPLETE: {len(state['completed'])}/{len(task_list)}. Optional NCU=4 NOT_READY; learner analysis not performed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
