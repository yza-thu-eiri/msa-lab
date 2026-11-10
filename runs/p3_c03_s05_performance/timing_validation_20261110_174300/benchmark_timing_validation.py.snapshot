"""P3-C03 S05 补充计时：配对比较普通 Launch 与 CUDA Graph Replay。

本脚本只复用已经通过正确性验证的 S03/S04 Kernel。Normal Event 的 Event 区间
包含 Python 逐次提交普通 Kernel 的过程；CUDA Graph 的 Event 区间只包含 replay，
Graph 内预先捕获相同数量的逻辑调用。两者是不同测量边界，不能把差值直接解释为
精确的 CPU Launch 开销。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable, NamedTuple

import torch
import triton


REPO_ROOT = Path(__file__).resolve().parents[2]
S05_DIR = REPO_ROOT / "runs/p3_c03_s05_performance"
sys.path.insert(0, str(S05_DIR))

from benchmark import (  # noqa: E402
    CASES,
    BenchCase,
    allocate_metadata,
    allocate_midx,
    launch_index,
    launch_selection,
    make_inputs,
    percentile,
)
from index_blockmax_experiment import DEFAULT_ATOL, DEFAULT_RTOL  # noqa: E402
from msa_lab.reference.index_blockmax import causal_index_blockmax  # noqa: E402
from msa_lab.reference.selection import select_topk_blocks  # noqa: E402


OBJECT_NAMES = (
    "index_bk64",
    "index_bk128",
    "selection_w4",
    "joint_bk64_w4",
    "joint_bk128_w4",
)


class ObjectState(NamedTuple):
    fn: Callable[[], None]
    midx: torch.Tensor
    ids: torch.Tensor | None
    count: torch.Tensor | None


class GraphState(NamedTuple):
    graph: torch.cuda.CUDAGraph
    repeats: int
    object_state: ObjectState


def git_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()


def command_line() -> str:
    return " ".join(subprocess.list2cmdline([arg]) for arg in sys.argv)


def environment_snapshot() -> dict[str, object]:
    props = torch.cuda.get_device_properties(0)
    return {
        "git_sha": git_sha(),
        "command": command_line(),
        "platform": platform.platform(),
        "uname": " ".join(platform.uname()),
        "python": sys.version,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": props.total_memory,
        },
    }


def build_object_states(
    case: BenchCase,
    q: torch.Tensor,
    k: torch.Tensor,
    selection_input: torch.Tensor,
) -> dict[str, ObjectState]:
    """为每个测量对象分配独立输出，避免不同对象共享可变状态。"""
    states: dict[str, ObjectState] = {}

    for block_k in (64, 128):
        midx = allocate_midx(case)

        def index_fn(bk: int = block_k, out: torch.Tensor = midx) -> None:
            launch_index(case, q, k, out, block_k=bk)

        states[f"index_bk{block_k}"] = ObjectState(index_fn, midx, None, None)

    selection_midx = selection_input.clone()
    selection_ids, selection_count = allocate_metadata(case)

    def selection_fn() -> None:
        launch_selection(
            case,
            selection_midx,
            selection_ids,
            selection_count,
            num_warps=4,
        )

    states["selection_w4"] = ObjectState(
        selection_fn, selection_midx, selection_ids, selection_count
    )

    for block_k in (64, 128):
        midx = allocate_midx(case)
        ids, count = allocate_metadata(case)

        def joint_fn(
            bk: int = block_k,
            out_midx: torch.Tensor = midx,
            out_ids: torch.Tensor = ids,
            out_count: torch.Tensor = count,
        ) -> None:
            # 同一 stream 中先写 Midx，再由 Selection 消费本次写入。
            launch_index(case, q, k, out_midx, block_k=bk)
            launch_selection(case, out_midx, out_ids, out_count, num_warps=4)

        states[f"joint_bk{block_k}_w4"] = ObjectState(
            joint_fn, midx, ids, count
        )

    assert tuple(states) == OBJECT_NAMES
    return states


def check_state(
    name: str,
    state: ObjectState,
    reference_midx: torch.Tensor,
) -> dict[str, object]:
    """验证一个普通或 Graph 对象的最终输出。"""
    torch.testing.assert_close(
        state.midx, reference_midx, rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL
    )
    assert not torch.isnan(state.midx).any(), f"{name}: Midx 出现 NaN"
    finite = torch.isfinite(state.midx) & torch.isfinite(reference_midx)
    max_abs = (
        float((state.midx - reference_midx).abs()[finite].max().item())
        if finite.any()
        else 0.0
    )
    return {"passed": True, "max_finite_abs_error": max_abs}


def check_objects(
    case: BenchCase,
    states: dict[str, ObjectState],
    reference_midx: torch.Tensor,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, state in states.items():
        state.fn()
        torch.cuda.synchronize()
        if name == "selection_w4":
            expected_ids, expected_count = select_topk_blocks(
                state.midx, block_size=case.block_size, k=case.k_sel
            )
            assert state.ids is not None and state.count is not None
            assert torch.equal(state.ids, expected_ids)
            assert torch.equal(state.count, expected_count)
            result[name] = {"passed": True, "mismatch_rows": 0}
            continue

        index_check = check_state(name, state, reference_midx)
        if name.startswith("joint_"):
            expected_ids, expected_count = select_topk_blocks(
                state.midx, block_size=case.block_size, k=case.k_sel
            )
            assert state.ids is not None and state.count is not None
            assert torch.equal(state.ids, expected_ids)
            assert torch.equal(state.count, expected_count)
            index_check["selection_mismatch_rows"] = 0
        result[name] = index_check
    return result


def capture_graph(
    state: ObjectState,
    *,
    repeats: int,
    warmup: int,
) -> GraphState:
    """在 side stream 预热，再捕获固定数量的逻辑调用。"""
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(warmup):
            state.fn()
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            state.fn()
    torch.cuda.synchronize()
    return GraphState(graph, repeats, state)


def check_graph_objects(
    case: BenchCase,
    graphs: dict[str, GraphState],
    reference_midx: torch.Tensor,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, graph_state in graphs.items():
        graph_state.graph.replay()
        torch.cuda.synchronize()
        state = graph_state.object_state
        if name == "selection_w4":
            expected_ids, expected_count = select_topk_blocks(
                state.midx, block_size=case.block_size, k=case.k_sel
            )
            assert state.ids is not None and state.count is not None
            assert torch.equal(state.ids, expected_ids)
            assert torch.equal(state.count, expected_count)
            result[name] = {"passed": True, "mismatch_rows": 0}
            continue

        index_check = check_state(name, state, reference_midx)
        if name.startswith("joint_"):
            expected_ids, expected_count = select_topk_blocks(
                state.midx, block_size=case.block_size, k=case.k_sel
            )
            assert state.ids is not None and state.count is not None
            assert torch.equal(state.ids, expected_ids)
            assert torch.equal(state.count, expected_count)
            index_check["selection_mismatch_rows"] = 0
        result[name] = index_check
    return result


def event_time_normal(fn: Callable[[], None], repeats: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / repeats)


def event_time_graph(graph_state: GraphState) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph_state.graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / graph_state.repeats)


def summarize_values(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "p10_us": percentile(values, 0.10),
        "median_us": statistics.median(values),
        "p90_us": percentile(values, 0.90),
    }


def sample_case(
    case: BenchCase,
    *,
    rounds: int,
    samples: int,
    normal_repeats: int,
    graph_repeats: int,
    capture_warmup: int,
    round_warmup_cycles: int,
) -> dict[str, object]:
    print(f"CASE_BEGIN {case.name}", flush=True)
    q, k = make_inputs(case)
    reference_midx = causal_index_blockmax(q, k, block_size=case.block_size).float()

    # 固定 Selection 输入来自已经验证的 BK128 Triton producer。
    selection_input = allocate_midx(case)
    launch_index(case, q, k, selection_input, block_k=128)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        selection_input, reference_midx, rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL
    )

    normal_states = build_object_states(case, q, k, selection_input)
    graph_object_states = build_object_states(case, q, k, selection_input)
    normal_correctness = check_objects(case, normal_states, reference_midx)

    graphs = {
        name: capture_graph(
            state, repeats=graph_repeats, warmup=capture_warmup
        )
        for name, state in graph_object_states.items()
    }
    graph_correctness = check_graph_objects(case, graphs, reference_midx)
    correctness = {
        "normal": normal_correctness,
        "cuda_graph": graph_correctness,
    }
    print(f"CORRECTNESS {case.name} {json.dumps(correctness, sort_keys=True)}", flush=True)

    units: list[tuple[str, str]] = [
        (mode, name)
        for name in OBJECT_NAMES
        for mode in ("normal_event", "cuda_graph_amortized")
    ]
    raw_samples: list[dict[str, object]] = []

    for round_id in range(rounds):
        # 每轮重新热身全部对象；轮次仍连续运行，用于观察时间漂移而非宣称统计独立。
        for warmup_id in range(round_warmup_cycles):
            order = units[warmup_id % len(units):] + units[:warmup_id % len(units)]
            for mode, name in order:
                if mode == "normal_event":
                    normal_states[name].fn()
                else:
                    graphs[name].graph.replay()
        torch.cuda.synchronize()

        for sample_id in range(samples):
            offset = (round_id * samples + sample_id) % len(units)
            order = units[offset:] + units[:offset]
            for order_position, (mode, name) in enumerate(order):
                if mode == "normal_event":
                    value = event_time_normal(normal_states[name].fn, normal_repeats)
                    repeats = normal_repeats
                else:
                    value = event_time_graph(graphs[name])
                    repeats = graph_repeats
                raw_samples.append(
                    {
                        "case": case.name,
                        "round": round_id,
                        "sample": sample_id,
                        "order_position": order_position,
                        "mode": mode,
                        "object": name,
                        "logical_calls_per_sample": repeats,
                        "us_per_logical_call": value,
                    }
                )
        print(f"ROUND_END case={case.name} round={round_id}", flush=True)

    summaries: list[dict[str, object]] = []
    for mode in ("normal_event", "cuda_graph_amortized"):
        for name in OBJECT_NAMES:
            for round_id in range(rounds):
                values = [
                    float(row["us_per_logical_call"])
                    for row in raw_samples
                    if row["mode"] == mode
                    and row["object"] == name
                    and row["round"] == round_id
                ]
                summaries.append(
                    {
                        "case": case.name,
                        "mode": mode,
                        "object": name,
                        "round": round_id,
                        **summarize_values(values),
                    }
                )
            aggregate = [
                float(row["us_per_logical_call"])
                for row in raw_samples
                if row["mode"] == mode and row["object"] == name
            ]
            summaries.append(
                {
                    "case": case.name,
                    "mode": mode,
                    "object": name,
                    "round": "all",
                    **summarize_values(aggregate),
                }
            )

    result = {
        "case": asdict(case),
        "shapes": {
            "q": list(q.shape),
            "q_stride": list(q.stride()),
            "k": list(k.shape),
            "k_stride": list(k.stride()),
            "midx": list(selection_input.shape),
            "midx_stride": list(selection_input.stride()),
        },
        "grids": {
            "index_bk64": [
                triton.cdiv(case.sequence_length, case.block_m),
                triton.cdiv(case.sequence_length, 64),
                case.batch_size * case.num_kv_groups,
            ],
            "index_bk128": [
                triton.cdiv(case.sequence_length, case.block_m),
                triton.cdiv(case.sequence_length, 128),
                case.batch_size * case.num_kv_groups,
            ],
            "selection": [
                triton.cdiv(case.sequence_length, case.block_m),
                case.batch_size * case.num_kv_groups,
            ],
        },
        "timing_contract": {
            "normal_event": "Event 包围 Python 循环中的普通 Triton launch",
            "cuda_graph_amortized": "Event 包围一次 Graph replay，并除以捕获的逻辑调用数",
            "normal_repeats": normal_repeats,
            "graph_repeats": graph_repeats,
            "rounds": rounds,
            "samples_per_round": samples,
            "interleaved": True,
            "rotating_first_unit": True,
            "joint_order": "Index -> Selection on the same stream for every logical call",
        },
        "correctness": correctness,
        "raw_samples": raw_samples,
        "summary": summaries,
    }
    print(f"CASE_END {case.name}", flush=True)
    return result


def write_summary_csv(path: Path, results: list[dict[str, object]]) -> None:
    fieldnames = [
        "case",
        "mode",
        "object",
        "round",
        "count",
        "p10_us",
        "median_us",
        "p90_us",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerows(result["summary"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("main", "n2048", "all"), default="all")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--normal-repeats", type=int, default=200)
    parser.add_argument("--graph-repeats", type=int, default=200)
    parser.add_argument("--capture-warmup", type=int, default=20)
    parser.add_argument("--round-warmup-cycles", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.rounds < 3 or args.samples < 50:
        parser.error("正式证据要求至少 3 轮、每轮 50 个样本")
    if args.normal_repeats < 1 or args.graph_repeats < 1:
        parser.error("repeats 必须为正整数")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "raw_results.json").exists():
        parser.error("output-dir 已含 raw_results.json，拒绝覆盖旧证据")
    env = environment_snapshot()
    print(f"ENVIRONMENT {json.dumps(env, sort_keys=True)}", flush=True)

    selected = (CASES["main"], CASES["n2048"]) if args.case == "all" else (CASES[args.case],)
    results = [
        sample_case(
            case,
            rounds=args.rounds,
            samples=args.samples,
            normal_repeats=args.normal_repeats,
            graph_repeats=args.graph_repeats,
            capture_warmup=args.capture_warmup,
            round_warmup_cycles=args.round_warmup_cycles,
        )
        for case in selected
    ]
    payload = {
        "schema_version": 1,
        "environment": env,
        "results": results,
    }
    raw_path = args.output_dir / "raw_results.json"
    summary_path = args.output_dir / "summary.csv"
    raw_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_summary_csv(summary_path, results)
    print(f"raw_results={raw_path}", flush=True)
    print(f"summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
