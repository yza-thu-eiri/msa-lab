"""P3-C02 S05：Dense FA2 4/8-Warp 大输入 correctness 与 CUDA Event 对照。"""

from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import triton


QO_ROWS = 1024
KV_ROWS = 1024
QK_COLS = 64
VO_COLS = 32

BLOCK_QO_ROWS = 16
BLOCK_QK_COLS = 64
BLOCK_KV_ROWS = 32
BLOCK_VO_COLS = 32
GRID = (QO_ROWS // BLOCK_QO_ROWS,)
WARP_CONFIGS = (4, 8)

SEED = 20261105
WARMUP_ROUNDS = 25
TIMING_ROUNDS = 50
LAUNCHES_PER_SAMPLE = 20

O_RTOL = 2.0e-2
O_ATOL = 2.0e-2
LSE_RTOL = 2.0e-2
LSE_ATOL = 2.0e-2


def load_s04_kernel(repo_root: Path) -> Any:
    """只导入已通过 correctness 的 learner-owned Kernel，不调用其 main。"""

    source_path = (
        repo_root
        / "runs"
        / "p3_c02_dense_fa2_learner"
        / "dense_fa2_forward_experiment.py"
    )
    module_name = "p3_c02_s04_dense_fa2_timing_source"
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法导入 S04 Kernel：{source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.dense_fa2_forward_kernel


def make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 CPU 上使用固定 seed 生成输入，再一次性转到 GPU。"""

    generator = torch.Generator(device="cpu").manual_seed(SEED)
    q_cpu = torch.randn((QO_ROWS, QK_COLS), generator=generator) * 0.5
    k_cpu = torch.randn((KV_ROWS, QK_COLS), generator=generator) * 0.5
    v_cpu = torch.randn((KV_ROWS, VO_COLS), generator=generator) * 0.5
    return (
        q_cpu.to(device="cuda", dtype=torch.float16),
        k_cpu.to(device="cuda", dtype=torch.float16),
        v_cpu.to(device="cuda", dtype=torch.float16),
    )


def allocate_outputs() -> tuple[torch.Tensor, torch.Tensor]:
    """计时前分配输出；每次 Kernel Launch 都覆盖全部有效位置。"""

    o = torch.full(
        (QO_ROWS, VO_COLS),
        float("nan"),
        device="cuda",
        dtype=torch.float16,
    )
    lse = torch.full(
        (QO_ROWS,),
        float("nan"),
        device="cuda",
        dtype=torch.float32,
    )
    return o, lse


def launch(
    kernel: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    num_warps: int,
) -> None:
    """提交一次固定 Shape/Tile 的 Dense FA2 Kernel，只改变 num_warps。"""

    scale = 1.0 / math.sqrt(QK_COLS)
    kernel[GRID](
        q,
        k,
        v,
        o,
        lse,
        QO_ROWS,
        QK_COLS,
        KV_ROWS,
        VO_COLS,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        o.stride(0),
        o.stride(1),
        scale,
        BLOCK_QO_ROWS=BLOCK_QO_ROWS,
        BLOCK_QK_COLS=BLOCK_QK_COLS,
        BLOCK_KV_ROWS=BLOCK_KV_ROWS,
        BLOCK_VO_COLS=BLOCK_VO_COLS,
        num_warps=num_warps,
    )


def build_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """使用独立 PyTorch FP32 Score/Softmax/累加路径生成 Reference。"""

    scale = 1.0 / math.sqrt(QK_COLS)
    scores = torch.matmul(q.float(), k.float().transpose(0, 1)) * scale
    probabilities = torch.softmax(scores, dim=1)
    reference_o_fp32 = torch.matmul(probabilities, v.float())
    reference_o = reference_o_fp32.to(torch.float16)
    reference_lse = torch.logsumexp(scores, dim=1)
    return reference_o_fp32, reference_o, reference_lse


def check_correctness(
    kernel: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    reference_o_fp32: torch.Tensor,
    reference_o: torch.Tensor,
    reference_lse: torch.Tensor,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """分别执行 4/8-Warp，打印原始数值摘要并做完整 Tensor 对齐。"""

    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    sample_rows = [0, 15, 16, 511, 1023]
    sample_cols = 4

    print("correctness_begin=True", flush=True)
    print(f"reference_o_fp32_sample={reference_o_fp32[sample_rows, :sample_cols]}")
    print(f"reference_lse_sample={reference_lse[sample_rows]}")

    for num_warps in WARP_CONFIGS:
        o, lse = allocate_outputs()
        launch(kernel, q, k, v, o, lse, num_warps)
        torch.cuda.synchronize()

        o_abs_error = torch.abs(o.float() - reference_o_fp32)
        lse_abs_error = torch.abs(lse - reference_lse)
        o_close = torch.isclose(o, reference_o, rtol=O_RTOL, atol=O_ATOL)
        lse_close = torch.isclose(
            lse,
            reference_lse,
            rtol=LSE_RTOL,
            atol=LSE_ATOL,
        )
        o_mismatch = torch.nonzero(~o_close, as_tuple=False)
        lse_mismatch = torch.nonzero(~lse_close, as_tuple=False).flatten()

        print(f"correctness_num_warps={num_warps}")
        print(f"kernel_o_sample={o[sample_rows, :sample_cols]}")
        print(f"kernel_lse_sample={lse[sample_rows]}")
        print(f"o_mismatch_count={o_mismatch.shape[0]}")
        print(f"o_mismatch_first_16={o_mismatch[:16]}")
        print(f"o_max_abs_error={o_abs_error.max().item():.9g}")
        print(f"lse_mismatch_count={lse_mismatch.shape[0]}")
        print(f"lse_mismatch_first_16={lse_mismatch[:16]}")
        print(f"lse_max_abs_error={lse_abs_error.max().item():.9g}")

        torch.testing.assert_close(o, reference_o, rtol=O_RTOL, atol=O_ATOL)
        torch.testing.assert_close(
            lse,
            reference_lse,
            rtol=LSE_RTOL,
            atol=LSE_ATOL,
        )
        outputs[num_warps] = (o, lse)
        print(f"correctness_num_warps={num_warps}, status=PASS", flush=True)

    o_4, lse_4 = outputs[4]
    o_8, lse_8 = outputs[8]
    print(f"warp_4_vs_8_o_max_abs_diff={torch.max(torch.abs(o_4.float() - o_8.float())).item():.9g}")
    print(f"warp_4_vs_8_lse_max_abs_diff={torch.max(torch.abs(lse_4 - lse_8)).item():.9g}")
    print("correctness_end=True", flush=True)
    return outputs


def measure_launch_batch(
    kernel: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    num_warps: int,
) -> float:
    """用 CUDA Event 测量一批 Kernel Launch，返回每次 Launch 的毫秒数。"""

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(LAUNCHES_PER_SAMPLE):
        launch(kernel, q, k, v, o, lse, num_warps)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / LAUNCHES_PER_SAMPLE


def percentile(values: list[float], fraction: float) -> float:
    """对排序样本使用线性插值计算分位数。"""

    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float | int]:
    """摘要不替代 raw samples；主指标是 median 与 MAD。"""

    median = statistics.median(values)
    absolute_deviations = [abs(value - median) for value in values]
    return {
        "count": len(values),
        "median_ms": median,
        "mad_ms": statistics.median(absolute_deviations),
        "min_ms": min(values),
        "p10_ms": percentile(values, 0.10),
        "p90_ms": percentile(values, 0.90),
        "max_ms": max(values),
        "mean_ms": statistics.fmean(values),
        "pstdev_ms": statistics.pstdev(values),
    }


def run_timing(
    kernel: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """先交错预热，再交错收集 4/8-Warp 的全部 CUDA Event 样本。"""

    print("timing_begin=True", flush=True)
    print(f"warmup_rounds={WARMUP_ROUNDS}")
    print(f"timing_rounds={TIMING_ROUNDS}")
    print(f"launches_per_sample={LAUNCHES_PER_SAMPLE}")
    print("timing_boundary=start_event -> repeated_kernel_launches -> end_event")
    print("timing_excludes=jit,input_allocation,output_allocation,reference,host_summary")
    print("timing_order=alternating_4_then_8_and_8_then_4")

    for _ in range(WARMUP_ROUNDS):
        for num_warps in WARP_CONFIGS:
            o, lse = outputs[num_warps]
            launch(kernel, q, k, v, o, lse, num_warps)
    torch.cuda.synchronize()
    print("warmup_complete=True", flush=True)

    samples: dict[int, list[float]] = {4: [], 8: []}
    for round_index in range(TIMING_ROUNDS):
        order = WARP_CONFIGS if round_index % 2 == 0 else tuple(reversed(WARP_CONFIGS))
        for num_warps in order:
            o, lse = outputs[num_warps]
            sample_ms = measure_launch_batch(kernel, q, k, v, o, lse, num_warps)
            samples[num_warps].append(sample_ms)

    torch.cuda.synchronize()
    summaries = {num_warps: summarize(samples[num_warps]) for num_warps in WARP_CONFIGS}
    for num_warps in WARP_CONFIGS:
        print(
            f"raw_samples_ms_num_warps_{num_warps}="
            f"{json.dumps(samples[num_warps])}"
        )
        print(
            f"summary_num_warps_{num_warps}="
            f"{json.dumps(summaries[num_warps], sort_keys=True)}"
        )

    ratio = summaries[8]["median_ms"] / summaries[4]["median_ms"]
    print(f"median_ratio_8_over_4={ratio:.9g}")
    print("timing_end=True", flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    torch.set_float32_matmul_precision("highest")
    print(f"device_name={torch.cuda.get_device_name(0)}")
    print(f"device_capability={torch.cuda.get_device_capability(0)}")
    print(
        "contract="
        f"Q[{QO_ROWS},{QK_COLS}], K[{KV_ROWS},{QK_COLS}], "
        f"V[{KV_ROWS},{VO_COLS}], O[{QO_ROWS},{VO_COLS}], "
        f"grid={GRID}, warps={WARP_CONFIGS}"
    )
    print(
        "tiles="
        f"BLOCK_QO_ROWS={BLOCK_QO_ROWS}, BLOCK_KV_ROWS={BLOCK_KV_ROWS}, "
        f"BLOCK_QK_COLS={BLOCK_QK_COLS}, BLOCK_VO_COLS={BLOCK_VO_COLS}"
    )
    print(f"seed={SEED}")
    print(
        f"tolerances=O(rtol={O_RTOL},atol={O_ATOL}),"
        f"LSE(rtol={LSE_RTOL},atol={LSE_ATOL})"
    )

    kernel = load_s04_kernel(repo_root)
    q, k, v = make_inputs()
    print(f"Q_shape={tuple(q.shape)}, Q_stride={q.stride()}, Q_dtype={q.dtype}")
    print(f"K_shape={tuple(k.shape)}, K_stride={k.stride()}, K_dtype={k.dtype}")
    print(f"V_shape={tuple(v.shape)}, V_stride={v.stride()}, V_dtype={v.dtype}")

    reference_o_fp32, reference_o, reference_lse = build_reference(q, k, v)
    outputs = check_correctness(
        kernel,
        q,
        k,
        v,
        reference_o_fp32,
        reference_o,
        reference_lse,
    )
    run_timing(kernel, q, k, v, outputs)
    print("all_checks_passed=True", flush=True)


if __name__ == "__main__":
    main()
