"""P3-C02 S05：采集 Dense FA2 指定 Warp 配置的完整编译与资源证据。"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import torch
import triton


QO_ROWS = 32
QK_COLS = 64
KV_ROWS = 70
VO_COLS = 32

BLOCK_QO_ROWS = 16
BLOCK_QK_COLS = 64
BLOCK_KV_ROWS = 32
BLOCK_VO_COLS = 32
GRID = (2,)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="保存本次完整编译产物的新目录",
    )
    parser.add_argument(
        "--num-warps",
        type=int,
        choices=(4, 8),
        default=4,
        help="本次编译的 Warp 数；默认保持 4-Warp baseline",
    )
    return parser.parse_args()


def json_default(value: Any) -> Any:
    """把 Triton metadata 中的 namedtuple/dataclass 转为可保存 JSON。"""

    if hasattr(value, "_asdict"):
        return value._asdict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    return repr(value)


def save_json_exclusive(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, default=json_default)
        file.write("\n")


def save_text_exclusive(path: Path, value: str) -> None:
    with path.open("x", encoding="utf-8") as file:
        file.write(value)


def save_bytes_exclusive(path: Path, value: bytes) -> None:
    with path.open("xb") as file:
        file.write(value)


def load_s04_kernel(repo_root: Path) -> Any:
    """只导入 S04 JITFunction；不调用其 main，也不修改 learner-owned 文件。"""

    source_path = (
        repo_root
        / "runs"
        / "p3_c02_dense_fa2_learner"
        / "dense_fa2_forward_experiment.py"
    )
    module_name = "p3_c02_s04_dense_fa2_source"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 S04 源码：{source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.dense_fa2_forward_kernel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    repo_root = Path(__file__).resolve().parents[2]

    print(f"torch_version={torch.__version__}", flush=True)
    print(f"torch_cuda_version={torch.version.cuda}", flush=True)
    print(f"triton_version={triton.__version__}", flush=True)
    print(f"cuda_available={torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    device_index = torch.cuda.current_device()
    device_properties = torch.cuda.get_device_properties(device_index)
    capability = torch.cuda.get_device_capability(device_index)
    environment = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "triton_version": triton.__version__,
        "device_index": device_index,
        "device_name": torch.cuda.get_device_name(device_index),
        "device_capability": capability,
        "device_total_memory_bytes": device_properties.total_memory,
        "device_multi_processor_count": device_properties.multi_processor_count,
        "kernel_launch_performed": False,
    }
    save_json_exclusive(args.output_dir / "environment.json", environment)

    print(f"device_name={environment['device_name']}", flush=True)
    print(f"device_capability={capability}", flush=True)
    print(
        "specialization="
        f"Q[{QO_ROWS},{QK_COLS}], K[{KV_ROWS},{QK_COLS}], "
        f"V[{KV_ROWS},{VO_COLS}], O[{QO_ROWS},{VO_COLS}], "
        f"grid={GRID}, num_warps={args.num_warps}",
        flush=True,
    )

    kernel = load_s04_kernel(repo_root)
    scale = 1.0 / math.sqrt(QK_COLS)

    # dtype 参数会由 Triton warmup 包成 MockTensor：不分配输入/输出 Tensor，也不 Launch。
    compiled = kernel.warmup(
        torch.float16,
        torch.float16,
        torch.float16,
        torch.float16,
        torch.float32,
        QO_ROWS,
        QK_COLS,
        KV_ROWS,
        VO_COLS,
        QK_COLS,
        1,
        QK_COLS,
        1,
        VO_COLS,
        1,
        VO_COLS,
        1,
        scale,
        BLOCK_QO_ROWS=BLOCK_QO_ROWS,
        BLOCK_QK_COLS=BLOCK_QK_COLS,
        BLOCK_KV_ROWS=BLOCK_KV_ROWS,
        BLOCK_VO_COLS=BLOCK_VO_COLS,
        grid=GRID,
        num_warps=args.num_warps,
    )

    metadata = compiled.metadata._asdict()
    save_json_exclusive(args.output_dir / "compile_metadata.json", metadata)
    save_json_exclusive(args.output_dir / "cache_manifest.json", compiled.metadata_group)

    saved_artifacts: list[Path] = []
    initial_asm_keys = sorted(compiled.asm.keys())
    print(f"available_asm_before_sass={initial_asm_keys}", flush=True)
    for name in initial_asm_keys:
        value = compiled.asm[name]
        output_path = args.output_dir / f"dense_fa2_forward.{name}"
        if isinstance(value, bytes):
            save_bytes_exclusive(output_path, value)
        else:
            save_text_exclusive(output_path, str(value))
        saved_artifacts.append(output_path)
        print(f"saved_{name}={output_path.resolve()}", flush=True)

    sass_status: dict[str, Any]
    try:
        sass = compiled.asm["sass"]
        sass_path = args.output_dir / "dense_fa2_forward.sass"
        save_text_exclusive(sass_path, sass)
        saved_artifacts.append(sass_path)
        sass_status = {"status": "available", "path": str(sass_path.resolve())}
        print(f"saved_sass={sass_path.resolve()}", flush=True)
    except Exception as error:  # 保留可选反汇编失败，但不掩盖已成功的编译证据。
        error_path = args.output_dir / "sass_error.log"
        save_text_exclusive(error_path, traceback.format_exc())
        saved_artifacts.append(error_path)
        sass_status = {
            "status": "unavailable",
            "error_type": type(error).__name__,
            "error": str(error),
            "path": str(error_path.resolve()),
        }
        print(f"sass_unavailable={type(error).__name__}: {error}", flush=True)

    # 读取 run property 只加载 cubin/初始化句柄，不提交 Grid，不执行 Kernel。
    _ = compiled.run
    target = compiled.metadata.target
    shared_bytes = getattr(compiled.metadata, "shared", None)
    driver_local_words = compiled.n_spills
    resources = {
        "compiled_hash": compiled.hash,
        "kernel_name": compiled.name,
        "target": target,
        "metadata_num_warps": compiled.metadata.num_warps,
        "warp_size": target.warp_size,
        "threads_per_program": compiled.metadata.num_warps * target.warp_size,
        "metadata_shared_bytes": shared_bytes,
        "driver_num_regs_per_thread": compiled.n_regs,
        "driver_local_size_words_per_thread_as_n_spills": driver_local_words,
        "driver_local_size_bytes_per_thread_reconstructed": driver_local_words * 4,
        "driver_max_threads_per_block": compiled.n_max_threads,
        "spill_field_warning": (
            "Triton 3.6.0 的 n_spills 来自 CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4；"
            "它不是 spill load/store 指令计数。请结合本次 ptxas 原始日志和 SASS。"
        ),
        "sass": sass_status,
        "kernel_launch_performed": False,
    }
    save_json_exclusive(args.output_dir / "resources.json", resources)

    manifest_sources = sorted(
        path
        for path in args.output_dir.iterdir()
        if path.is_file() and path.name != "artifact_manifest.json"
    )
    artifact_manifest = {
        path.name: {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in manifest_sources
    }
    save_json_exclusive(args.output_dir / "artifact_manifest.json", artifact_manifest)

    print(f"compiled_hash={compiled.hash}", flush=True)
    print(f"metadata_shared_bytes={shared_bytes}", flush=True)
    print(f"driver_num_regs_per_thread={compiled.n_regs}", flush=True)
    print(
        "driver_local_size_words_per_thread_as_n_spills="
        f"{driver_local_words}",
        flush=True,
    )
    print(f"driver_max_threads_per_block={compiled.n_max_threads}", flush=True)
    print("kernel_launch_performed=False", flush=True)
    print(f"artifact_count={len(artifact_manifest)}", flush=True)


if __name__ == "__main__":
    main()
