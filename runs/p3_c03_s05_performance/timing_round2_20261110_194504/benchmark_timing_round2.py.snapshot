"""P3-C03 S05 Timing Round 2：单次调用与连续 200 次调用边界。

本脚本只调用既有 S03 Index 与 S04 Selection Kernel。它分别保存 GPU Event、
Host Wall、Static/Updated 输入以及单次/连续吞吐结果，不把不同边界相减为精确成本。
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
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch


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


BLOCK_KS = (64, 128)
POOL_SIZE = 200


@dataclass
class JointState:
    case: BenchCase
    block_k: int
    q: torch.Tensor
    k: torch.Tensor
    midx: torch.Tensor
    ids: torch.Tensor
    count: torch.Tensor

    def launch(self) -> None:
        launch_index(self.case, self.q, self.k, self.midx, block_k=self.block_k)
        launch_selection(
            self.case, self.midx, self.ids, self.count, num_warps=4
        )

    def fill_sentinel(self) -> None:
        self.midx.fill_(float("nan"))
        self.ids.fill_(-999)
        self.count.fill_(-999)


@dataclass(frozen=True)
class GraphRunner:
    name: str
    graph: torch.cuda.CUDAGraph
    logical_calls: int

    def replay(self) -> None:
        self.graph.replay()


@dataclass(frozen=True)
class MeasureUnit:
    strategy: str
    mode: str
    block_k: int | None
    window: str
    timer: str
    logical_calls: int
    includes_input_update: bool
    timed_fn: Callable[[int], None]
    prepare_fn: Callable[[int], None] | None = None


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
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": {
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": props.total_memory,
        },
        "stream_contract": "all copies, kernels and events use torch current stream; each timed sample synchronizes before the next unit",
    }


def make_joint_state(
    case: BenchCase,
    block_k: int,
    q: torch.Tensor,
    k: torch.Tensor,
) -> JointState:
    ids, count = allocate_metadata(case)
    return JointState(case, block_k, q, k, allocate_midx(case), ids, count)


def make_input_pool(
    case: BenchCase, pool_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(case.seed + 200_000)
    q = torch.randn(
        pool_size,
        case.batch_size,
        case.sequence_length,
        case.num_kv_groups,
        case.index_dim,
        generator=generator,
        dtype=torch.float32,
    ).mul_(0.5).to("cuda", torch.float16).contiguous()
    k = torch.randn(
        pool_size,
        case.batch_size,
        case.sequence_length,
        1,
        case.index_dim,
        generator=generator,
        dtype=torch.float32,
    ).mul_(0.5).to("cuda", torch.float16).contiguous()
    return q, k


def copy_input(
    q_buffer: torch.Tensor,
    k_buffer: torch.Tensor,
    q_pool: torch.Tensor,
    k_pool: torch.Tensor,
    slot: int,
) -> None:
    q_buffer.copy_(q_pool[slot])
    k_buffer.copy_(k_pool[slot])


def capture_graph(
    name: str,
    body: Callable[[], None],
    *,
    logical_calls: int,
    warmup_body: Callable[[], None],
    warmup: int,
) -> GraphRunner:
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(warmup):
            warmup_body()
    torch.cuda.current_stream().wait_stream(side_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    torch.cuda.synchronize()
    return GraphRunner(name, graph, logical_calls)


def validate_state(
    state: JointState,
    q: torch.Tensor,
    k: torch.Tensor,
) -> dict[str, object]:
    reference = causal_index_blockmax(q, k, block_size=state.case.block_size).float()
    torch.testing.assert_close(
        state.midx, reference, rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL
    )
    assert not torch.isnan(state.midx).any(), "Midx 出现 NaN 或输出未被完整覆盖"
    expected_ids, expected_count = select_topk_blocks(
        state.midx, block_size=state.case.block_size, k=state.case.k_sel
    )
    assert torch.equal(state.ids, expected_ids)
    assert torch.equal(state.count, expected_count)
    finite = torch.isfinite(state.midx) & torch.isfinite(reference)
    max_abs = (
        float((state.midx - reference).abs()[finite].max().item())
        if finite.any()
        else 0.0
    )
    return {
        "passed": True,
        "max_finite_abs_error": max_abs,
        "selection_mismatch_rows": 0,
        "midx_finite_sum": float(state.midx[torch.isfinite(state.midx)].sum().item()),
        "ids_sum": int(state.ids.sum().item()),
        "count_sum": int(state.count.sum().item()),
    }


def event_total_us(fn: Callable[[], None]) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0)


def host_total_us(fn: Callable[[], None]) -> float:
    start = time.perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1000.0


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "p10": percentile(values, 0.10),
        "median": statistics.median(values),
        "p90": percentile(values, 0.90),
    }


def prepare_case(
    case: BenchCase,
    *,
    pool_size: int,
    graph200_calls: int,
    capture_warmup_single: int,
    capture_warmup_200: int,
) -> tuple[list[MeasureUnit], dict[str, object]]:
    q_static, k_static = make_inputs(case)
    q_pool, k_pool = make_input_pool(case, pool_size)
    assert not torch.equal(q_pool[0], q_pool[1])
    assert not torch.equal(k_pool[0], k_pool[1])

    static_states = {
        bk: make_joint_state(case, bk, q_static, k_static) for bk in BLOCK_KS
    }
    updated_states: dict[int, JointState] = {}
    for bk in BLOCK_KS:
        q_buffer = torch.empty_like(q_static)
        k_buffer = torch.empty_like(k_static)
        copy_input(q_buffer, k_buffer, q_pool, k_pool, 0)
        updated_states[bk] = make_joint_state(case, bk, q_buffer, k_buffer)
    copy_q_buffer = torch.empty_like(q_static)
    copy_k_buffer = torch.empty_like(k_static)

    # 所有 Kernel 在 Graph 捕获和正式计时前完成 JIT 与普通路径 correctness。
    correctness: dict[str, object] = {
        "static": {},
        "updated_spot_checks": {},
        "graphs": {},
        "input_semantics": {},
    }
    for bk, state in static_states.items():
        state.launch()
        torch.cuda.synchronize()
        correctness["static"][str(bk)] = validate_state(
            state, q_static, k_static
        )

    spot_slots = (0, pool_size // 2, pool_size - 1)
    signatures: list[tuple[float, int, int]] = []
    for slot in spot_slots:
        slot_result: dict[str, object] = {}
        for bk, state in updated_states.items():
            copy_input(state.q, state.k, q_pool, k_pool, slot)
            state.launch()
            torch.cuda.synchronize()
            checked = validate_state(state, q_pool[slot], k_pool[slot])
            slot_result[str(bk)] = checked
            if bk == 128:
                signatures.append(
                    (
                        float(checked["midx_finite_sum"]),
                        int(checked["ids_sum"]),
                        int(checked["count_sum"]),
                    )
                )
        correctness["updated_spot_checks"][str(slot)] = slot_result
    assert len(set(signatures)) == len(signatures), "抽查输入未产生不同结果"
    correctness["input_semantics"] = {
        "pool_size": pool_size,
        "spot_slots": list(spot_slots),
        "spot_signatures_distinct": True,
        "graph200_static_shared_input": True,
        "graph200_updated_distinct_slots": graph200_calls,
        "graph200_updated_copy_is_inside_graph": True,
    }

    graph1_static: dict[int, GraphRunner] = {}
    graph200_static: dict[int, GraphRunner] = {}
    graph1_updated: dict[int, GraphRunner] = {}
    graph200_updated: dict[int, GraphRunner] = {}

    for bk in BLOCK_KS:
        static_state = static_states[bk]
        updated_state = updated_states[bk]

        graph1_static[bk] = capture_graph(
            f"graph1_static_bk{bk}",
            static_state.launch,
            logical_calls=1,
            warmup_body=static_state.launch,
            warmup=capture_warmup_single,
        )

        def static_200_body(state: JointState = static_state) -> None:
            for _ in range(graph200_calls):
                state.launch()

        graph200_static[bk] = capture_graph(
            f"graph200_static_bk{bk}",
            static_200_body,
            logical_calls=graph200_calls,
            warmup_body=static_200_body,
            warmup=capture_warmup_200,
        )

        graph1_updated[bk] = capture_graph(
            f"graph1_updated_bk{bk}",
            updated_state.launch,
            logical_calls=1,
            warmup_body=updated_state.launch,
            warmup=capture_warmup_single,
        )

        def updated_200_body(state: JointState = updated_state) -> None:
            for slot in range(graph200_calls):
                copy_input(state.q, state.k, q_pool, k_pool, slot)
                state.launch()

        graph200_updated[bk] = capture_graph(
            f"graph200_updated_bk{bk}",
            updated_200_body,
            logical_calls=graph200_calls,
            warmup_body=updated_200_body,
            warmup=capture_warmup_200,
        )

    def copy_200_body() -> None:
        for slot in range(graph200_calls):
            copy_input(copy_q_buffer, copy_k_buffer, q_pool, k_pool, slot)

    graph200_copy = capture_graph(
        "graph200_copy_only",
        copy_200_body,
        logical_calls=graph200_calls,
        warmup_body=copy_200_body,
        warmup=capture_warmup_200,
    )

    # Graph replay 前写 Sentinel，验证输出来自 replay 而不是捕获前遗留值。
    for bk in BLOCK_KS:
        state = static_states[bk]
        state.fill_sentinel()
        graph1_static[bk].replay()
        torch.cuda.synchronize()
        correctness["graphs"][f"single_static_bk{bk}"] = validate_state(
            state, q_static, k_static
        )

        state.fill_sentinel()
        graph200_static[bk].replay()
        torch.cuda.synchronize()
        correctness["graphs"][f"graph200_static_bk{bk}"] = validate_state(
            state, q_static, k_static
        )

        updated = updated_states[bk]
        slot = spot_slots[1]
        copy_input(updated.q, updated.k, q_pool, k_pool, slot)
        torch.cuda.synchronize()
        updated.fill_sentinel()
        graph1_updated[bk].replay()
        torch.cuda.synchronize()
        correctness["graphs"][f"single_updated_bk{bk}"] = validate_state(
            updated, q_pool[slot], k_pool[slot]
        )

        updated.fill_sentinel()
        graph200_updated[bk].replay()
        torch.cuda.synchronize()
        correctness["graphs"][f"graph200_updated_bk{bk}"] = validate_state(
            updated, q_pool[graph200_calls - 1], k_pool[graph200_calls - 1]
        )

    units: list[MeasureUnit] = []

    def add_unit(
        strategy: str,
        mode: str,
        bk: int | None,
        window: str,
        timer: str,
        logical_calls: int,
        includes_update: bool,
        timed_fn: Callable[[int], None],
        prepare_fn: Callable[[int], None] | None = None,
    ) -> None:
        units.append(
            MeasureUnit(
                strategy,
                mode,
                bk,
                window,
                timer,
                logical_calls,
                includes_update,
                timed_fn,
                prepare_fn,
            )
        )

    for bk in BLOCK_KS:
        static_state = static_states[bk]
        updated_state = updated_states[bk]

        def normal_static_single(_: int, state: JointState = static_state) -> None:
            state.launch()

        def normal_static_200(_: int, state: JointState = static_state) -> None:
            for _ in range(graph200_calls):
                state.launch()

        def graph1_static_single(_: int, graph: GraphRunner = graph1_static[bk]) -> None:
            graph.replay()

        def graph1_static_200(_: int, graph: GraphRunner = graph1_static[bk]) -> None:
            for _ in range(graph200_calls):
                graph.replay()

        def graph200_static_once(_: int, graph: GraphRunner = graph200_static[bk]) -> None:
            graph.replay()

        def prepare_updated(token: int, state: JointState = updated_state) -> None:
            slot = token % pool_size
            copy_input(state.q, state.k, q_pool, k_pool, slot)

        def normal_updated_single(_: int, state: JointState = updated_state) -> None:
            state.launch()

        def normal_updated_200(_: int, state: JointState = updated_state) -> None:
            for slot in range(graph200_calls):
                copy_input(state.q, state.k, q_pool, k_pool, slot)
                state.launch()

        def graph1_updated_single(_: int, graph: GraphRunner = graph1_updated[bk]) -> None:
            graph.replay()

        def graph1_updated_200(
            _: int,
            state: JointState = updated_state,
            graph: GraphRunner = graph1_updated[bk],
        ) -> None:
            for slot in range(graph200_calls):
                copy_input(state.q, state.k, q_pool, k_pool, slot)
                graph.replay()

        def graph200_updated_once(_: int, graph: GraphRunner = graph200_updated[bk]) -> None:
            graph.replay()

        definitions = (
            ("static", "normal_joint", "single", 1, False, normal_static_single, None),
            ("static", "normal_joint", "continuous_200", graph200_calls, False, normal_static_200, None),
            ("static", "single_joint_graph", "single", 1, False, graph1_static_single, None),
            ("static", "single_joint_graph", "continuous_200", graph200_calls, False, graph1_static_200, None),
            ("static", "graph_200_joint", "graph_200", graph200_calls, False, graph200_static_once, None),
            ("updated", "normal_joint", "single", 1, False, normal_updated_single, prepare_updated),
            ("updated", "normal_joint", "continuous_200", graph200_calls, True, normal_updated_200, None),
            ("updated", "single_joint_graph", "single", 1, False, graph1_updated_single, prepare_updated),
            ("updated", "single_joint_graph", "continuous_200", graph200_calls, True, graph1_updated_200, None),
            ("updated", "graph_200_joint", "graph_200", graph200_calls, True, graph200_updated_once, None),
        )
        for strategy, mode, window, calls, includes_update, fn, prepare in definitions:
            for timer in ("gpu_event", "host_wall"):
                add_unit(
                    strategy,
                    mode,
                    bk,
                    window,
                    timer,
                    calls,
                    includes_update,
                    fn,
                    prepare,
                )

    def copy_single(token: int) -> None:
        copy_input(
            copy_q_buffer,
            copy_k_buffer,
            q_pool,
            k_pool,
            token % pool_size,
        )

    def copy_continuous(_: int) -> None:
        copy_200_body()

    def copy_graph200(_: int) -> None:
        graph200_copy.replay()

    for mode, window, calls, fn in (
        ("copy_only", "single", 1, copy_single),
        ("copy_only", "continuous_200", graph200_calls, copy_continuous),
        ("copy_only_graph_200", "graph_200", graph200_calls, copy_graph200),
    ):
        for timer in ("gpu_event", "host_wall"):
            add_unit(
                "updated",
                mode,
                None,
                window,
                timer,
                calls,
                True,
                fn,
            )

    return units, correctness


def measure_case(
    case: BenchCase,
    *,
    rounds: int,
    samples: int,
    pool_size: int,
    graph200_calls: int,
    capture_warmup_single: int,
    capture_warmup_200: int,
) -> dict[str, object]:
    print(f"CASE_BEGIN {case.name}", flush=True)
    units, correctness = prepare_case(
        case,
        pool_size=pool_size,
        graph200_calls=graph200_calls,
        capture_warmup_single=capture_warmup_single,
        capture_warmup_200=capture_warmup_200,
    )
    print(
        f"CORRECTNESS {case.name} {json.dumps(correctness, sort_keys=True)}",
        flush=True,
    )

    raw: list[dict[str, object]] = []
    for round_id in range(rounds):
        # Graph/Kernel 均已完成 JIT 和捕获；此处只做一轮状态热身。
        for unit in units:
            if unit.prepare_fn is not None:
                unit.prepare_fn(round_id)
            unit.timed_fn(round_id)
        torch.cuda.synchronize()

        for sample_id in range(samples):
            token = round_id * samples + sample_id
            offset = token % len(units)
            order = units[offset:] + units[:offset]
            for order_position, unit in enumerate(order):
                if unit.prepare_fn is not None:
                    unit.prepare_fn(token)
                    torch.cuda.synchronize()
                if unit.timer == "gpu_event":
                    total_us = event_total_us(lambda u=unit: u.timed_fn(token))
                else:
                    total_us = host_total_us(lambda u=unit: u.timed_fn(token))
                raw.append(
                    {
                        "case": case.name,
                        "round": round_id,
                        "sample": sample_id,
                        "order_position": order_position,
                        "strategy": unit.strategy,
                        "mode": unit.mode,
                        "block_k": unit.block_k,
                        "window": unit.window,
                        "timer": unit.timer,
                        "logical_calls": unit.logical_calls,
                        "includes_input_update": unit.includes_input_update,
                        "input_slot_for_single": token % pool_size
                        if unit.strategy == "updated" and unit.window == "single"
                        else None,
                        "total_us": total_us,
                        "us_per_logical_call": total_us / unit.logical_calls,
                    }
                )
        print(f"ROUND_END case={case.name} round={round_id}", flush=True)

    keys = []
    for unit in units:
        key = (
            unit.strategy,
            unit.mode,
            unit.block_k,
            unit.window,
            unit.timer,
            unit.logical_calls,
            unit.includes_input_update,
        )
        if key not in keys:
            keys.append(key)

    summaries: list[dict[str, object]] = []
    for strategy, mode, bk, window, timer, calls, includes_update in keys:
        matching = [
            row
            for row in raw
            if row["strategy"] == strategy
            and row["mode"] == mode
            and row["block_k"] == bk
            and row["window"] == window
            and row["timer"] == timer
        ]
        for round_value in (*range(rounds), "all"):
            rows = (
                matching
                if round_value == "all"
                else [row for row in matching if row["round"] == round_value]
            )
            total_stats = summarize([float(row["total_us"]) for row in rows])
            per_stats = summarize(
                [float(row["us_per_logical_call"]) for row in rows]
            )
            summaries.append(
                {
                    "case": case.name,
                    "strategy": strategy,
                    "mode": mode,
                    "block_k": bk,
                    "window": window,
                    "timer": timer,
                    "logical_calls": calls,
                    "includes_input_update": includes_update,
                    "round": round_value,
                    "count": total_stats["count"],
                    "p10_total_us": total_stats["p10"],
                    "median_total_us": total_stats["median"],
                    "p90_total_us": total_stats["p90"],
                    "p10_per_call_us": per_stats["p10"],
                    "median_per_call_us": per_stats["median"],
                    "p90_per_call_us": per_stats["p90"],
                }
            )

    print(f"CASE_END {case.name}", flush=True)
    return {
        "case": asdict(case),
        "measurement_contract": {
            "rounds": rounds,
            "samples_per_round": samples,
            "pool_size": pool_size,
            "graph200_calls": graph200_calls,
            "single_updated_copy_timed": False,
            "continuous_updated_copy_timed": True,
            "graph200_static_input_semantics": "200 Joint share one Q/K",
            "graph200_updated_input_semantics": "Graph captures 200 different GPU source slots copied into fixed-address buffers before each Joint",
            "host_wall": "perf_counter around operation plus torch.cuda.synchronize",
            "gpu_event": "CUDA Event elapsed on current stream; normal launch supply gaps may be included",
        },
        "correctness": correctness,
        "raw_samples": raw,
        "summary": summaries,
    }


def write_summary(path: Path, results: list[dict[str, object]]) -> None:
    fields = [
        "case",
        "strategy",
        "mode",
        "block_k",
        "window",
        "timer",
        "logical_calls",
        "includes_input_update",
        "round",
        "count",
        "p10_total_us",
        "median_total_us",
        "p90_total_us",
        "p10_per_call_us",
        "median_per_call_us",
        "p90_per_call_us",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerows(result["summary"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("main", "n2048", "all"), default="all")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--pool-size", type=int, default=POOL_SIZE)
    parser.add_argument("--graph200-calls", type=int, default=POOL_SIZE)
    parser.add_argument("--capture-warmup-single", type=int, default=20)
    parser.add_argument("--capture-warmup-200", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.rounds < 3 or args.samples < 50:
        parser.error("正式证据要求至少 3 轮、每轮 50 个样本")
    if args.pool_size < args.graph200_calls or args.graph200_calls != 200:
        parser.error("本轮正式合同要求至少 200 个输入槽位和 200 个 Graph Joint")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "raw_results.json").exists():
        parser.error("output-dir 已含 raw_results.json，拒绝覆盖旧证据")

    env = environment_snapshot()
    print(f"ENVIRONMENT {json.dumps(env, sort_keys=True)}", flush=True)
    selected = (
        (CASES["main"], CASES["n2048"])
        if args.case == "all"
        else (CASES[args.case],)
    )
    results = [
        measure_case(
            case,
            rounds=args.rounds,
            samples=args.samples,
            pool_size=args.pool_size,
            graph200_calls=args.graph200_calls,
            capture_warmup_single=args.capture_warmup_single,
            capture_warmup_200=args.capture_warmup_200,
        )
        for case in selected
    ]
    payload = {
        "schema_version": 2,
        "environment": env,
        "results": results,
    }
    (args.output_dir / "raw_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "correctness.json").write_text(
        json.dumps(
            {result["case"]["name"]: result["correctness"] for result in results},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    write_summary(args.output_dir / "summary.csv", results)
    print(f"raw_results={args.output_dir / 'raw_results.json'}", flush=True)
    print(f"correctness={args.output_dir / 'correctness.json'}", flush=True)
    print(f"summary={args.output_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
