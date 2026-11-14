"""Stage B2 采集计划的纯 CPU/标准库核心。
本模块禁止 import torch、triton 或 CUDA binding。GPU/JIT 入口仅存在于
``gpu_target.py``，使 G0 测试能够验证矩阵、命令和归档合同而不创建 CUDA Context。
"""

from __future__ import annotations

import hashlib
import fcntl
import json
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence


OBJECTS = ("index", "selection", "main", "joint", "dense")
MODES = ("compile", "ncu", "nsys", "timing")
NS = (1024, 4096, 8192)
KSELS = (8, 32)
SINGLE_KERNEL_OBJECTS = ("index", "selection", "main")
EXPECTED_GRAPH_NODES = {"index": 1, "selection": 1, "main": 1, "joint": 3, "dense": 1}
STATUS_VALUES = {"SUPPORTED", "UNSUPPORTED", "NOT_VERIFIED", "BLOCKED"}
PLAN_READINESS_VALUES = {"READY", "NOT_READY"}

KERNEL_FILTERS = {
    "index": r"regex:.*index_blockmax_kernel.*",
    "selection": r"regex:.*selection_kernel.*",
    "main": r"regex:.*sparse_main_forward_kernel.*",
    # PyTorch Flash SDPA 的实际函数名依 build/backend 而变；G1 必须回读报告确认。
    "dense": r"regex:.*(flash|fmha|attention).*(fwd|forward|kernel).*",
}

# 这八个 identifier 已由本机 Nsight Compute 2025.1.1 的
# ``ncu --list-sections`` 核实。G2 使用显式 section，不使用高开销且边界过宽的 full set。
NCU_G2_SECTIONS = (
    "LaunchStats",
    "Occupancy",
    "SchedulerStats",
    "WarpStateStats",
    "InstructionStats",
    "ComputeWorkloadAnalysis",
    "MemoryWorkloadAnalysis",
    "SpeedOfLight",
)
NCU_SECTION_DISPLAY_NAMES = {
    "LaunchStats": "Launch Statistics",
    "Occupancy": "Occupancy",
    "SchedulerStats": "Scheduler Statistics",
    "WarpStateStats": "Warp State Statistics",
    "InstructionStats": "Instruction Statistics",
    "ComputeWorkloadAnalysis": "Compute Workload Analysis",
    "MemoryWorkloadAnalysis": "Memory Workload Analysis",
    "SpeedOfLight": "GPU Speed Of Light Throughput",
}

G2_TASKS = {
    "main-n8192-k8": ("ncu", "main", 8192, 8),
    "main-n8192-k32": ("ncu", "main", 8192, 32),
    "selection-n8192-k32": ("ncu", "selection", 8192, 32),
    "index-n8192-k8": ("ncu", "index", 8192, 8),
    "dense-n8192": ("ncu", "dense", 8192, 8),
    "joint-n8192-k32-nsys": ("nsys", "joint", 8192, 32),
}

SAFETY_CONTRACT = {
    "schema_version": 2,
    "single_task_only": True,
    "automatic_retry": False,
    "stop_after_failure": True,
    "preserve_complete_log": True,
    "minimum_free_bytes_before_capture": 8 * 1024**3,
    "report_size_bytes": {
        "ncu": {"minimum": 1024, "maximum": 2 * 1024**3},
        "nsys": {"minimum": 1024, "maximum": 1024**3},
    },
}


@dataclass(frozen=True)
class CaptureSpec:
    mode: str
    object: str
    n: int
    k_sel: int
    enabled: bool = True
    optional: bool = False
    variant: str = "default"
    readiness: str = "READY"
    readiness_reason: str = ""

    @property
    def key(self) -> str:
        return f"{self.mode}-n{self.n}-k{self.k_sel}-{self.object}-{self.variant}"

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"未知 mode: {self.mode}")
        if self.object not in OBJECTS:
            raise ValueError(f"未知 object: {self.object}")
        if self.n not in NS or self.k_sel not in KSELS:
            raise ValueError(f"非法几何 N={self.n}, Ksel={self.k_sel}")
        if self.readiness not in PLAN_READINESS_VALUES:
            raise ValueError(f"非法 plan readiness: {self.readiness}")
        if self.enabled and self.readiness != "READY":
            raise ValueError("enabled plan 必须为 READY")
        if self.readiness == "NOT_READY" and not self.readiness_reason:
            raise ValueError("NOT_READY plan 必须说明原因")
        if self.mode == "ncu" and not self.optional and self.object == "joint":
            raise ValueError("默认 NCU 矩阵只允许单 Kernel；Joint Graph 必须标 optional")


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def expand_matrix(document: Mapping[str, object]) -> list[CaptureSpec]:
    specs: list[CaptureSpec] = []
    timing = document["timing"]
    assert isinstance(timing, dict)
    for n in timing["n"]:
        for k_sel in timing["k_sel"]:
            for obj in timing["objects"]:
                specs.append(CaptureSpec("timing", obj, n, k_sel))

    ncu = document["ncu"]
    assert isinstance(ncu, dict)
    for obj, configs in ncu["enabled"].items():
        for n, k_sel in configs:
            specs.append(CaptureSpec("ncu", obj, n, k_sel))
    for item in ncu.get("optional", []):
        specs.append(
            CaptureSpec(
                "ncu", item["object"], item["n"], item["k_sel"],
                enabled=False, optional=True, variant=item["variant"],
                readiness=item["readiness"], readiness_reason=item["reason"],
            )
        )

    nsys = document["nsys"]
    assert isinstance(nsys, dict)
    for obj, configs in nsys["enabled"].items():
        for n, k_sel in configs:
            specs.append(CaptureSpec("nsys", obj, n, k_sel))

    for spec in specs:
        spec.validate()
    keys = [spec.key for spec in specs]
    if len(keys) != len(set(keys)):
        raise ValueError("capture matrix 存在重复 identity")
    return specs


def matrix_counts(specs: Iterable[CaptureSpec]) -> dict[str, int]:
    materialized = list(specs)
    return {
        "timing_enabled": sum(s.mode == "timing" and s.enabled for s in materialized),
        "ncu_enabled": sum(s.mode == "ncu" and s.enabled for s in materialized),
        "ncu_optional": sum(s.mode == "ncu" and s.optional for s in materialized),
        "nsys_enabled": sum(s.mode == "nsys" and s.enabled for s in materialized),
    }


def g2_spec(task_id: str) -> CaptureSpec:
    try:
        mode, obj, n, k_sel = G2_TASKS[task_id]
    except KeyError as exc:
        raise ValueError(f"未知 G2 task: {task_id}") from exc
    spec = CaptureSpec(mode, obj, n, k_sel)
    spec.validate()
    return spec


def parse_ncu_section_identifiers(output: str) -> set[str]:
    """解析 ``ncu --list-sections`` 的 identifier 列，不依赖固定安装路径。"""
    identifiers: set[str] = set()
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("-") or stripped.startswith("Identifier"):
            continue
        first = stripped.split(maxsplit=1)[0]
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", first):
            identifiers.add(first)
    return identifiers


def generate_run_id(spec: CaptureSpec, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"b2-{timestamp}-{spec.key}-{uuid.uuid4().hex[:8]}"


def create_run_dir(root: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_id):
        raise ValueError("run_id 只能包含字母、数字、点、下划线和连字符")
    path = root / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


@contextmanager
def exclusive_g2_lock(repo_root: Path):
    """同一 checkout 同时只允许一个 G2 任务，避免多个高开销 profiler 竞争 GPU。"""
    key = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:16]
    lock_path = Path("/tmp") / f"msa-lab-b2-g2-{key}.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"已有 G2 任务持有锁: {lock_path}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()}\n")
        handle.flush()
        try:
            yield lock_path
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(repo_root: Path, paths: Iterable[str]) -> list[dict[str, object]]:
    result = []
    for relative in paths:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        result.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return result


def common_target_args(spec: CaptureSpec, output_dir: Path) -> list[str]:
    return [
        "--object", spec.object,
        "--n", str(spec.n),
        "--k-sel", str(spec.k_sel),
        "--output-dir", str(output_dir),
    ]


def build_capture_plan(
    spec: CaptureSpec,
    *,
    repo_root: Path,
    run_dir: Path,
    python: Path,
    ncu: str = "ncu",
    nsys: str = "nsys",
    ncu_profile: str = "g2-directed",
) -> dict[str, object]:
    spec.validate()
    if spec.readiness != "READY":
        raise RuntimeError(
            f"拒绝生成 {spec.key}：{spec.readiness} ({spec.readiness_reason})"
        )
    if ncu_profile not in ("basic", "g2-directed"):
        raise ValueError(f"未知 NCU profile: {ncu_profile}")
    capture_dir = repo_root / "runs/p3_c04_s05_performance/b2_capture"
    target = capture_dir / "gpu_target.py"
    suite = repo_root / "runs/p3_c04_s05_performance/benchmark_isolated_suite.py"
    env: dict[str, str] = {}
    if spec.mode == "timing":
        command = [
            str(python), "-u", str(suite), "--case", "isolated",
            "--n", str(spec.n), "--k-sel", str(spec.k_sel),
            "--objects", spec.object, "--output-dir", str(run_dir / "timing"),
            "--prewarm-seconds", "10", "--rounds", "3", "--samples", "20",
            "--replays-per-sample", "10", "--round-warmup", "10", "--capture-warmup", "5",
        ]
        if spec.n == 8192:
            command.append("--acknowledge-large-n")
    elif spec.mode == "compile":
        env["TRITON_CACHE_DIR"] = str(run_dir / "compiled/cache")
        command = [str(python), "-u", str(target), "--mode", "compile"] + common_target_args(
            spec, run_dir / "metadata"
        )
    elif spec.mode == "ncu":
        if spec.object == "joint" and not spec.optional:
            raise ValueError("Joint NCU 只能由 optional graph plan 生成")
        kernel_filter = KERNEL_FILTERS.get(spec.object)
        if kernel_filter is None:
            raise ValueError(f"{spec.object} 没有 NCU kernel filter")
        profile_args = (
            ["--set", "basic"]
            if ncu_profile == "basic"
            else [item for section in NCU_G2_SECTIONS for item in ("--section", section)]
        )
        command = [
            ncu,
            "--profile-from-start", "off",
            "--target-processes", "application-only",
        ] + profile_args + [
            "--replay-mode", "kernel" if spec.object != "joint" else "range",
            "--graph-profiling", "node",
            "--kernel-name-base", "function",
            "--kernel-name", kernel_filter,
            "--launch-count", "1",
            "--cache-control", "all",
            "--clock-control", "base",
            "--import-source", "yes",
            "--export", str(run_dir / "ncu" / "report"),
            str(python), "-u", str(target), "--mode", "ncu",
        ] + common_target_args(spec, run_dir / "metadata")
    else:
        command = [
            nsys, "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--cuda-graph-trace=node",
            "--export=sqlite",
            f"--output={run_dir / 'nsys' / 'report'}",
            str(python), "-u", str(target), "--mode", "nsys", "--trace-replays", "3",
        ] + common_target_args(spec, run_dir / "metadata")
    return {
        "spec": spec.__dict__,
        "command": command,
        "environment_overrides": env,
        "expected_graph_nodes": EXPECTED_GRAPH_NODES[spec.object],
        "producer_outside_target": {
            "index": [],
            "selection": ["index"],
            "main": ["index", "selection"],
            "joint": [],
            "dense": [],
        }[spec.object],
        "target_scope": {
            "timing": "hot single-call CUDA Graph replay",
            "compile": "correctness + JIT only; no profiler",
            "ncu": "one matching eager kernel; profiler start/stop range",
            "nsys": "three short Graph replays; profiler start/stop range",
        }[spec.mode],
        "kernel_filter_status": (
            "NOT_APPLICABLE" if spec.mode != "ncu" else "NOT_VERIFIED_UNTIL_G1_REPORT_READBACK"
        ),
        "ncu_profile": ncu_profile if spec.mode == "ncu" else None,
        "requested_ncu_sections": (
            list(NCU_G2_SECTIONS)
            if spec.mode == "ncu" and ncu_profile == "g2-directed"
            else []
        ),
        "safety_contract": SAFETY_CONTRACT,
    }


def run_preserving_failure(
    command: Sequence[str],
    *,
    run_dir: Path,
    env_overrides: Mapping[str, str] | None = None,
) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "command.txt").write_text(
        json.dumps(list(command), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env.update(env_overrides or {})
    with (run_dir / "stdout_stderr.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(list(command), stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
    (run_dir / "exit_code.txt").write_text(f"{completed.returncode}\n", encoding="utf-8")
    return completed.returncode


def validate_compatibility(document: Mapping[str, object]) -> None:
    entries = document.get("capabilities")
    if not isinstance(entries, list) or not entries:
        raise ValueError("tool_compatibility 缺 capabilities")
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("status") not in STATUS_VALUES:
            raise ValueError(f"非法 capability status: {entry}")
        if not entry.get("evidence"):
            raise ValueError(f"capability 缺 evidence: {entry.get('id')}")


def validate_metrics(document: Mapping[str, object]) -> None:
    required = {"acceptance_levels", "compile_resources", "ncu_counters", "nsys_timeline"}
    missing = required - set(document)
    if missing:
        raise ValueError(f"metrics manifest 缺少: {sorted(missing)}")
    levels = document["acceptance_levels"]
    expected = {
        "file_exists", "report_readable", "target_identity_verified", "key_metrics_verified",
    }
    if not isinstance(levels, dict) or set(levels) != expected:
        raise ValueError("metrics manifest 的四层验收合同不完整")


def json_modules_guard() -> dict[str, bool]:
    return {
        "torch": "torch" in sys.modules,
        "triton": "triton" in sys.modules,
        "cuda.bindings": "cuda.bindings" in sys.modules,
        "cuda.bindings.runtime": "cuda.bindings.runtime" in sys.modules,
    }
