"""P3-C04 S05: ABBA-matched Dense vs full Joint CUDA Graph benchmark.

Measures amortized GPU time for repeated single-call Graph replays.
NOT an independent-request latency benchmark, production result, or Gate PASS.
Uses learner-owned kernels through the reviewed Stage A host; does not modify them.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_stage_a import (
    CASES,
    capture_graph,
    environment_manifest,
    launch_index,
    launch_selection,
    make_state,
    object_launcher,
    query_gpu_state,
    steady_state_warmup,
    validate_dense_preflight,
    validate_route_and_main,
    write_csv,
    write_json,
)


def measure_repeated_graph(graph, replays: int) -> float:
    """One GPU Event interval around replays; report *amortized* us/call."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / replays)


def run(args: argparse.Namespace) -> None:
    case = CASES["n4096_stage_a"]
    case.validate()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    state = make_state(case, slot=0, device=torch.device("cuda"))
    raw: list[dict[str, object]] = []
    blocks: list[dict[str, object]] = []
    cycles: list[dict[str, object]] = []

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        launch_index(state)
        launch_selection(state)
        torch.cuda.synchronize()
        correctness = {
            "route_main": validate_route_and_main(state),
            "dense": validate_dense_preflight(state),
        }
        write_json(out / "correctness.json", correctness)
        print("paired_correctness_complete=1", flush=True)

        graphs = {
            name: capture_graph(
                name, state, logical_calls=1, capture_warmup=args.capture_warmup
            )
            for name in ("dense", "joint")
        }
        graph_details = {
            name: {
                "node_count": graph.node_count,
                "logical_calls": graph.logical_calls,
                "sentinel_check": "passed",
                "output_reuse": graph.output_reuse,
            }
            for name, graph in graphs.items()
        }
        print("paired_graph_capture_complete=1,graphs=2", flush=True)

        steady_state_warmup(object_launcher("main", state), duration_s=10.0)
        for cycle in range(args.cycles):
            # ABBA / BAAB counterbalance endpoint-vs-middle position effects.
            order = (
                ("dense", "joint", "joint", "dense")
                if cycle % 2 == 0
                else ("joint", "dense", "dense", "joint")
            )
            order_label = "-".join(order)
            # Observe device only once before the cycle; no nvidia-smi in timed blocks.
            device_state = query_gpu_state()
            block_medians: list[float] = []
            for position, name in enumerate(order):
                graph = graphs[name]
                for _ in range(args.block_warmup):
                    graph.replay()
                torch.cuda.synchronize()
                values: list[float] = []
                for sample in range(args.samples_per_block):
                    us = measure_repeated_graph(graph, args.replays_per_sample)
                    values.append(us)
                    raw.append(
                        {
                            "case": "n4096_paired",
                            "cycle": cycle,
                            "position": position,
                            "object": name,
                            "sample": sample,
                            "replays_per_sample": args.replays_per_sample,
                            "amortized_gpu_us": us,
                            "order": order_label,
                            "gpu_state_cycle_start": device_state,
                        }
                    )
                median_us = statistics.median(values)
                block_medians.append(median_us)
                blocks.append(
                    {
                        "cycle": cycle,
                        "position": position,
                        "object": name,
                        "median_amortized_gpu_us": median_us,
                        "sample_count": len(values),
                    }
                )

            # Counterbalanced symmetric order helps limit linear time drift and
            # persistent first/last-position bias between Dense and Joint.
            dense_us = statistics.mean(
                block_medians[i] for i, name in enumerate(order) if name == "dense"
            )
            joint_us = statistics.mean(
                block_medians[i] for i, name in enumerate(order) if name == "joint"
            )
            cycles.append(
                {
                    "cycle": cycle,
                    "order": order_label,
                    "dense_amortized_gpu_us": dense_us,
                    "joint_amortized_gpu_us": joint_us,
                    "dense_over_joint": dense_us / joint_us,
                    "dense_minus_joint_us": dense_us - joint_us,
                    "gpu_state_cycle_start": device_state,
                }
            )
            print(
                f"paired_cycle_complete={cycle + 1}/{args.cycles},"
                f"dense_us={dense_us:.3f},joint_us={joint_us:.3f},"
                f"speedup={dense_us / joint_us:.5f}",
                flush=True,
            )
    speedups = [float(x["dense_over_joint"]) for x in cycles]
    differences = [float(x["dense_minus_joint_us"]) for x in cycles]
    aggregate = {
        "paired_cycle_count": len(cycles),
        "median_dense_over_joint": statistics.median(speedups),
        "min_dense_over_joint": min(speedups),
        "max_dense_over_joint": max(speedups),
        "median_dense_minus_joint_us": statistics.median(differences),
        "all_cycles_joint_faster": all(x > 0 for x in differences),
        "cycle_results": cycles,
        "blocks": blocks,
        "interpretation": (
            "amortized CUDA Graph replay GPU time, hot same inputs; "
            "ABBA matched cycles; NOT standalone request latency, "
            "strict cold-cache evidence, or an automatic performance Gate"
        ),
    }
    csv_rows = [
        {**row, "gpu_state_cycle_start": json.dumps(row["gpu_state_cycle_start"], sort_keys=True)}
        for row in raw
    ]
    write_json(out / "raw_samples.json", raw)
    write_csv(out / "raw_samples.csv", csv_rows)
    write_json(out / "paired_summary.json", aggregate)
    write_csv(
        out / "paired_cycles.csv",
        [
            {**c, "gpu_state_cycle_start": json.dumps(c["gpu_state_cycle_start"], sort_keys=True)}
            for c in cycles
        ],
    )
    manifest = environment_manifest(case, [state])
    manifest.update(
        {
            "case_name": "n4096_paired",
            "status": "EXECUTION_PASS_PERFORMANCE_UNREVIEWED",
            "graph_checks": graph_details,
            "measurement": {
                "design": "alternate Dense-Joint-Joint-Dense and Joint-Dense-Dense-Joint; per-block warmup",
                "comparison": "dense / full index-selection-main joint",
                "mode": "repeated SINGLE-CALL CUDA Graph replay",
                "metric": "amortized GPU Event us per replay",
                "cycles": args.cycles,
                "samples_per_block": args.samples_per_block,
                "replays_per_sample": args.replays_per_sample,
                "block_warmup": args.block_warmup,
                "global_main_prewarm_seconds": 10.0,
                "cache": "hot same-address; no eviction or rotating",
                "host_wall": "not measured",
                "dense_api_allocates_output": True,
                "main_returns_lse": True,
                "note": "No pairwise semantic equivalence: sparse selected support differs from dense",
            },
            "raw_sample_count": len(raw),
        }
    )
    write_json(out / "manifest.json", manifest)
    print(
        f"paired_status=PASS,raw_samples={len(raw)},"
        f"cycles={len(cycles)},median_dense_over_joint={statistics.median(speedups):.5f}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["n4096_paired"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument("--samples-per-block", type=int, default=12)
    parser.add_argument("--replays-per-sample", type=int, default=10)
    parser.add_argument("--capture-warmup", type=int, default=5)
    parser.add_argument("--block-warmup", type=int, default=10)
    args = parser.parse_args()
    for name in ("cycles", "samples_per_block", "replays_per_sample", "capture_warmup", "block_warmup"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >0")
    return args


if __name__ == "__main__":
    run(parse_args())
