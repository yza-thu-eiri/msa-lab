"""P3-C03 S05：只复用既有 S03/S04 Kernel 的 correctness 与性能测量。"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import triton


REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = REPO_ROOT / "runs/p3_c03_index_blockmax_learner"
SELECTION_DIR = REPO_ROOT / "runs/p3_c03_selection_learner"
sys.path.insert(0, str(INDEX_DIR))
sys.path.insert(0, str(SELECTION_DIR))

from index_blockmax_experiment import (  # noqa: E402
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    index_blockmax_kernel,
    triton_index_blockmax,
)
from selection_experiment import (  # noqa: E402
    selection_kernel,
    triton_select_blocks,
)
from msa_lab.reference.index_blockmax import causal_index_blockmax  # noqa: E402
from msa_lab.reference.selection import select_topk_blocks  # noqa: E402


@dataclass(frozen=True)
class BenchCase:
    name: str
    batch_size: int
    sequence_length: int
    num_kv_groups: int
    index_dim: int
    block_size: int
    k_sel: int
    seed: int
    block_m: int = 16

    @property
    def num_blocks(self) -> int:
        return triton.cdiv(self.sequence_length, self.block_size)

    @property
    def block_d(self) -> int:
        return max(16, triton.next_power_of_2(self.index_dim))


CASES = {
    "fast_only": BenchCase("fast_only", 1, 9, 2, 32, 4, 3, 20261108),
    "main": BenchCase("main", 1, 1024, 4, 32, 64, 8, 20261105),
    "n2048": BenchCase("n2048", 1, 2048, 4, 32, 64, 8, 20261109),
}


def make_inputs(case: BenchCase) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(case.seed)
    q = torch.randn(
        case.batch_size,
        case.sequence_length,
        case.num_kv_groups,
        case.index_dim,
        generator=generator,
        dtype=torch.float32,
    ).mul_(0.5).to("cuda", torch.float16).contiguous()
    k = torch.randn(
        case.batch_size,
        case.sequence_length,
        1,
        case.index_dim,
        generator=generator,
        dtype=torch.float32,
    ).mul_(0.5).to("cuda", torch.float16).contiguous()
    return q, k


def allocate_midx(case: BenchCase) -> torch.Tensor:
    return torch.empty(
        case.batch_size,
        case.sequence_length,
        case.num_kv_groups,
        case.num_blocks,
        device="cuda",
        dtype=torch.float32,
    )


def allocate_metadata(case: BenchCase) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.empty(
        case.batch_size,
        case.sequence_length,
        case.num_kv_groups,
        case.k_sel,
        device="cuda",
        dtype=torch.int64,
    )
    count = torch.empty(
        case.batch_size,
        case.sequence_length,
        case.num_kv_groups,
        device="cuda",
        dtype=torch.int64,
    )
    return ids, count


def launch_index(
    case: BenchCase,
    q: torch.Tensor,
    k: torch.Tensor,
    midx: torch.Tensor,
    *,
    block_k: int,
) -> None:
    grid = (
        triton.cdiv(case.sequence_length, case.block_m),
        triton.cdiv(case.sequence_length, block_k),
        case.batch_size * case.num_kv_groups,
    )
    index_blockmax_kernel[grid](
        q,
        k,
        midx,
        case.sequence_length,
        case.num_kv_groups,
        case.index_dim,
        case.block_size,
        1.0 / math.sqrt(case.index_dim),
        *q.stride(),
        *k.stride(),
        *midx.stride(),
        BLOCK_M=case.block_m,
        BLOCK_D=case.block_d,
        BLOCK_K=block_k,
        num_warps=4,
    )


def launch_selection(
    case: BenchCase,
    midx: torch.Tensor,
    ids: torch.Tensor,
    count: torch.Tensor,
    *,
    num_warps: int,
) -> None:
    grid = (
        triton.cdiv(case.sequence_length, case.block_m),
        case.batch_size * case.num_kv_groups,
    )
    selection_kernel[grid](
        midx,
        ids,
        count,
        case.sequence_length,
        case.num_kv_groups,
        case.num_blocks,
        case.block_size,
        case.k_sel,
        *midx.stride(),
        *ids.stride(),
        *count.stride(),
        BLOCK_M=case.block_m,
        BLOCK_NB=triton.next_power_of_2(case.num_blocks),
        BLOCK_SEL=triton.next_power_of_2(case.k_sel),
        num_warps=num_warps,
    )


def percentile(samples: list[float], q: float) -> float:
    ordered = sorted(samples)
    position = (len(ordered) - 1) * q
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def summarize(samples_us: list[float]) -> dict[str, object]:
    return {
        "unit": "us",
        "count": len(samples_us),
        "median": statistics.median(samples_us),
        "p10": percentile(samples_us, 0.10),
        "p90": percentile(samples_us, 0.90),
        "samples": samples_us,
    }


def cuda_event_samples(
    fn: Callable[[], None], *, warmup: int, samples: int, repeats: int = 20
) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        end.synchronize()
        # 单个 raw sample 是 repeats 次正常 launch 的平均值；没有使用 CUDA Graph。
        # 该口径复用 C02 S05，避免当前 WSL 环境中单次 Event 的粗粒度量化。
        values.append(float(start.elapsed_time(end) * 1000.0 / repeats))
    return values


def cuda_event_interleaved_samples(
    functions: dict[str, Callable[[], None]],
    *,
    warmup_cycles: int,
    samples: int,
    repeats: int,
) -> dict[str, list[float]]:
    """在相近设备状态下轮流测多个变体，避免顺序漂移伪装成配置差异。"""
    names = list(functions)
    for _ in range(warmup_cycles):
        for name in names:
            functions[name]()
    torch.cuda.synchronize()

    values = {name: [] for name in names}
    for sample_id in range(samples):
        # 每轮旋转首个对象，避免固定顺序总让同一配置首先遇到状态变化。
        order = names[sample_id % len(names):] + names[:sample_id % len(names)]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                functions[name]()
            end.record()
            end.synchronize()
            values[name].append(float(start.elapsed_time(end) * 1000.0 / repeats))
    return values


def host_wall_samples(fn: Callable[[], object], *, warmup: int, samples: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter_ns() - start) / 1000.0)
    return values


def cuda_graph_samples(
    fn: Callable[[], None], *, repeats: int, warmup: int, samples: int
) -> list[float]:
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            fn()
    torch.cuda.synchronize()

    values = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end) * 1000.0 / repeats))
    return values


def correctness(
    case: BenchCase,
    q: torch.Tensor,
    k: torch.Tensor,
    midx_by_block_k: dict[int, torch.Tensor],
    metadata: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, object]:
    reference_midx = causal_index_blockmax(q, k, block_size=case.block_size)
    reference_fp32 = reference_midx.float()
    index_result = {}
    selection_result = {}

    for block_k, midx in midx_by_block_k.items():
        launch_index(case, q, k, midx, block_k=block_k)
        torch.cuda.synchronize()
        torch.testing.assert_close(midx, reference_fp32, rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL)
        assert not torch.isnan(midx).any()
        finite = torch.isfinite(midx) & torch.isfinite(reference_fp32)
        max_abs = float((midx - reference_fp32).abs()[finite].max().item()) if finite.any() else 0.0
        index_result[str(block_k)] = {"passed": True, "max_finite_abs_error": max_abs}

    baseline_midx = midx_by_block_k[128]
    expected_ids, expected_count = select_topk_blocks(
        baseline_midx, block_size=case.block_size, k=case.k_sel
    )
    for num_warps, (ids, count) in metadata.items():
        launch_selection(case, baseline_midx, ids, count, num_warps=num_warps)
        torch.cuda.synchronize()
        assert torch.equal(ids, expected_ids)
        assert torch.equal(count, expected_count)
        selection_result[str(num_warps)] = {"passed": True, "mismatch_rows": 0}

    p2_ids, p2_count = select_topk_blocks(
        reference_midx, block_size=case.block_size, k=case.k_sel
    )
    cross_rows = (expected_ids != p2_ids).any(dim=-1) | (expected_count != p2_count)
    return {
        "index": index_result,
        "selection_same_midx": selection_result,
        "cross_producer_changed_rows": int(cross_rows.sum().item()),
        "cross_producer_total_rows": cross_rows.numel(),
    }


def benchmark_case(case: BenchCase, event_samples: int, host_samples: int) -> dict[str, object]:
    print(f"CASE_BEGIN {case.name}", flush=True)
    q, k = make_inputs(case)
    midx_by_block_k = {64: allocate_midx(case), 128: allocate_midx(case)}
    metadata = {4: allocate_metadata(case), 8: allocate_metadata(case)}

    check = correctness(case, q, k, midx_by_block_k, metadata)
    print(f"correctness={json.dumps(check, sort_keys=True)}", flush=True)

    triton_functions = {}
    for block_k in (64, 128):
        index_fn = lambda bk=block_k: launch_index(
            case, q, k, midx_by_block_k[bk], block_k=bk
        )
        joint_fn = lambda bk=block_k: (
            launch_index(case, q, k, midx_by_block_k[bk], block_k=bk),
            launch_selection(case, midx_by_block_k[bk], *metadata[4], num_warps=4),
        )
        triton_functions[f"index_bk{block_k}"] = index_fn
        triton_functions[f"joint_bk{block_k}"] = joint_fn

    for num_warps in (4, 8):
        selection_fn = lambda nw=num_warps: launch_selection(
            case, midx_by_block_k[128], *metadata[nw], num_warps=nw
        )
        triton_functions[f"selection_w{num_warps}"] = selection_fn

    interleaved = cuda_event_interleaved_samples(
        triton_functions,
        warmup_cycles=100,
        samples=event_samples,
        repeats=200,
    )
    kernel_event = {name: summarize(values) for name, values in interleaved.items()}

    p2_fn = lambda: select_topk_blocks(
        causal_index_blockmax(q, k, block_size=case.block_size),
        block_size=case.block_size,
        k=case.k_sel,
    )
    kernel_event["p2_callable_stream"] = summarize(
        cuda_event_samples(p2_fn, warmup=20, samples=event_samples)
    )

    host_wall = {
        "index_api_bk128": summarize(
            host_wall_samples(
                lambda: triton_index_blockmax(
                    q, k, block_size=case.block_size, block_k=128,
                    block_m=case.block_m, num_warps=4,
                ),
                warmup=20,
                samples=host_samples,
            )
        ),
        "selection_api_w4": summarize(
            host_wall_samples(
                lambda: triton_select_blocks(
                    midx_by_block_k[128], block_size=case.block_size,
                    k_sel=case.k_sel, block_m=case.block_m,
                ),
                warmup=20,
                samples=host_samples,
            )
        ),
        "joint_api_bk128_w4": summarize(
            host_wall_samples(
                lambda: triton_select_blocks(
                    triton_index_blockmax(
                        q, k, block_size=case.block_size, block_k=128,
                        block_m=case.block_m, num_warps=4,
                    ),
                    block_size=case.block_size,
                    k_sel=case.k_sel,
                    block_m=case.block_m,
                ),
                warmup=20,
                samples=host_samples,
            )
        ),
        "p2_callable": summarize(
            host_wall_samples(p2_fn, warmup=20, samples=host_samples)
        ),
    }

    graph_result = {}
    if case.name == "main":
        index_fn = lambda: launch_index(case, q, k, midx_by_block_k[128], block_k=128)
        selection_fn = lambda: launch_selection(
            case, midx_by_block_k[128], *metadata[4], num_warps=4
        )
        joint_fn = lambda: (index_fn(), selection_fn())
        for name, fn in (("index_bk128", index_fn), ("selection_w4", selection_fn), ("joint_bk128", joint_fn)):
            graph_result[name] = summarize(
                cuda_graph_samples(fn, repeats=20, warmup=10, samples=event_samples)
            )

    logical_midx_bytes = case.batch_size * case.sequence_length * case.num_kv_groups * case.num_blocks * 4
    full_token_score_bytes_fp32 = (
        case.batch_size * case.sequence_length * case.num_kv_groups * case.sequence_length * 4
    )
    result = {
        "case": asdict(case),
        "shapes": {
            "q": list(q.shape),
            "q_stride": list(q.stride()),
            "k": list(k.shape),
            "k_stride": list(k.stride()),
            "midx": list(midx_by_block_k[128].shape),
            "midx_stride": list(midx_by_block_k[128].stride()),
            "ids": list(metadata[4][0].shape),
            "ids_stride": list(metadata[4][0].stride()),
        },
        "grids": {
            "index_bk64": [triton.cdiv(case.sequence_length, case.block_m), triton.cdiv(case.sequence_length, 64), case.batch_size * case.num_kv_groups],
            "index_bk128": [triton.cdiv(case.sequence_length, case.block_m), triton.cdiv(case.sequence_length, 128), case.batch_size * case.num_kv_groups],
            "selection": [triton.cdiv(case.sequence_length, case.block_m), case.batch_size * case.num_kv_groups],
        },
        "logical_bytes": {
            "midx_capacity": logical_midx_bytes,
            "midx_one_logical_write": logical_midx_bytes,
            "midx_full_capacity_read_upper_bound": logical_midx_bytes,
            "full_token_score_fp16_capacity": full_token_score_bytes_fp32 // 2,
            "full_token_score_fp32_capacity": full_token_score_bytes_fp32,
        },
        "correctness": check,
        "timing_contract": {
            "kernel_event_triton_launches_per_sample": 200,
            "kernel_event_p2_calls_per_sample": 20,
            "kernel_event_interleaves_triton_objects": True,
            "kernel_event_uses_cuda_graph": False,
            "host_wall_launches_per_sample": 1,
            "cuda_graph_nodes_per_replay_per_object": 20 if case.name == "main" else 0,
        },
        "kernel_event": kernel_event,
        "host_wall": host_wall,
        "cuda_graph_amortized": graph_result,
    }
    print(f"CASE_RESULT {json.dumps(result, sort_keys=True)}", flush=True)
    print(f"CASE_END {case.name}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=(*CASES, "all"), default="all")
    parser.add_argument("--event-samples", type=int, default=50)
    parser.add_argument("--host-samples", type=int, default=30)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    if args.event_samples < 30 or args.host_samples < 30:
        parser.error("正式证据要求 CUDA Event 和 Host wall 各不少于 30 个样本")

    print(f"git_sha={__import__('subprocess').check_output(['git','rev-parse','HEAD'], cwd=REPO_ROOT, text=True).strip()}")
    print(f"torch={torch.__version__}, triton={triton.__version__}, cuda={torch.version.cuda}")
    print(f"device={torch.cuda.get_device_name(0)}, capability={torch.cuda.get_device_capability(0)}")
    selected = CASES.values() if args.case == "all" else (CASES[args.case],)
    results = [benchmark_case(case, args.event_samples, args.host_samples) for case in selected]
    args.output_json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"output_json={args.output_json}")


if __name__ == "__main__":
    main()
