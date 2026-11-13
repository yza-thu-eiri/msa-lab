"""P3-C04 S05: one-object-per-process CUDA Graph microbenchmark.

Only the requested object is measured; metadata construction and correctness
checks happen before warmup. Reports HOT repeated-Graph GPU time per replay,
not independently arriving request latency, cold-cache, or a Chapter Gate.
"""
from __future__ import annotations

import argparse
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_stage_a import (
    CASES,
    capture_graph,
    environment_manifest,
    launch_dense,
    launch_index,
    launch_selection,
    make_state,
    query_gpu_state,
    validate_main_spot,
    validate_route_and_main,
    write_csv,
    write_json,
)


def dense_selected_row_spot(state) -> dict[str, object]:
    """N4096 independent causal Dense check on 9 (query, head) rows."""
    assert state.dense_output is not None
    q_ids = (0, state.case.sequence_length // 2, state.case.sequence_length - 1)
    h_ids = (0, state.case.group_size, state.case.num_query_heads - 1)
    actual = state.dense_output.permute(0, 2, 1, 3)
    checked = []
    for qid in q_ids:
        for hid in h_ids:
            kv = hid // state.case.group_size
            q = state.q_main[0, qid, hid].float()
            k = state.k_main[0, : qid + 1, kv].float()
            v = state.v_main[0, : qid + 1, kv].float()
            scores = (k @ q) / math.sqrt(state.case.head_dim)
            expected = torch.softmax(scores, dim=0) @ v
            torch.testing.assert_close(
                actual[0, qid, hid].float(), expected, rtol=0.02, atol=0.02
            )
            checked.append({"query": qid, "head": hid, "hkv": kv})
    return {"mode": "independent_causal_dense_selected_rows", "rows": checked,
            "rtol": 0.02, "atol": 0.02}


def prewarm_graph(graph, seconds: float) -> int:
    """Execute ONLY this object's captured graph for wall-time seconds."""
    deadline = time.perf_counter() + seconds
    launches = 0
    while time.perf_counter() < deadline:
        graph.replay()
        launches += 1
        if launches % 32 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return launches


def gpu_event_sample(graph, repeats: int, start, end) -> float:
    """GPU Event elapsed time divided by number of Graph replays."""
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / repeats)


def run(args: argparse.Namespace) -> None:
    case = CASES["n4096_stage_a"]
    case.validate()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)

    # Each invocation constructs a fresh CUDA context and only one measured object.
    state = make_state(case, slot=0, device=torch.device("cuda"))
    raw = []
    round_summaries = []

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.object == "dense":
            launch_dense(state)
            torch.cuda.synchronize()
            correctness = {"dense": dense_selected_row_spot(state)}
        elif args.object == "main":
            # Only preparation: Index/Selection build canonical selected metadata.
            launch_index(state)
            launch_selection(state)
            torch.cuda.synchronize()
            correctness = {"main": validate_route_and_main(state)}
        else:
            correctness = {"joint": validate_route_and_main(state)}
        write_json(out / "correctness.json", correctness)
        print(f"isolated_correctness_complete=1,object={args.object}", flush=True)

        graph = capture_graph(
            args.object, state, logical_calls=1, capture_warmup=args.capture_warmup
        )
        print(f"isolated_graph_capture_complete=1,object={args.object},"
              f"nodes={graph.node_count}", flush=True)

        launches = prewarm_graph(graph, args.prewarm_seconds)
        warm_state = query_gpu_state()
        print(f"isolated_prewarm_complete=1,object={args.object},"
              f"seconds={args.prewarm_seconds},launches={launches},"
              f"pstate={warm_state.get('pstate')}", flush=True)

        # Allocate timing Events outside all measured windows; no other test
        # object or cache-eviction kernel runs between timed samples.
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for round_id in range(args.rounds):
            device_state = query_gpu_state()  # outside events
            for _ in range(args.round_warmup):
                graph.replay()
            torch.cuda.synchronize()
            values = []
            for sample_id in range(args.samples):
                us = gpu_event_sample(graph, args.replays_per_sample, start, end)
                values.append(us)
                raw.append({
                    "case": "n4096_isolated",
                    "object": args.object,
                    "round": round_id,
                    "sample": sample_id,
                    "replays_per_sample": args.replays_per_sample,
                    "amortized_gpu_us": us,
                    "mode": "single_call_graph_repeated",
                    "cache": "hot_same_addresses",
                    "gpu_state_round_start": device_state,
                })
            round_summaries.append({
                "round": round_id,
                "count": len(values),
                "p10_us": sorted(values)[max(0, math.floor((len(values) - 1) * 0.1))],
                "median_us": statistics.median(values),
                "p90_us": sorted(values)[math.ceil((len(values) - 1) * 0.9)],
                "gpu_state_round_start": device_state,
            })
            print(f"isolated_round_complete={round_id + 1}/{args.rounds},"
                  f"object={args.object},median_us={round_summaries[-1]['median_us']:.3f}",
                  flush=True)

    values = [row["amortized_gpu_us"] for row in raw]
    round_medians = [row["median_us"] for row in round_summaries]
    summary = {
        "object": args.object,
        "median_amortized_gpu_us": statistics.median(values),
        "round_medians_us": round_medians,
        "round_max_over_min": max(round_medians) / min(round_medians),
        "per_round": round_summaries,
        "sample_count": len(raw),
        "note": "single-object process; hot repeated same-address graph; amortized GPU replay time",
    }
    manifest = environment_manifest(case, [state])
    manifest.update({
        "case_name": "n4096_isolated",
        "measured_object": args.object,
        "status": "EXECUTION_PASS_PERFORMANCE_UNREVIEWED",
        "graph": {
            "node_count": graph.node_count,
            "logical_calls": graph.logical_calls,
            "sentinel_check": "passed",
            "output_reuse": graph.output_reuse,
        },
        "measurement": {
            "type": "amortized_gpu_event_per_replay",
            "rounds": args.rounds,
            "samples_per_round": args.samples,
            "replays_per_sample": args.replays_per_sample,
            "prewarm_seconds": args.prewarm_seconds,
            "prewarm_graph_launches": launches,
            "round_warmup": args.round_warmup,
            "cache": "hot_same_addresses",
            "no_eviction_or_rotation": True,
            "single_object_per_process": True,
            "not_single_independent_request_latency": True,
            "not_semantically_identical_dense_sparse_outputs": True,
        },
    })
    csv_rows = [
        {**row, "gpu_state_round_start": str(row["gpu_state_round_start"])}
        for row in raw
    ]
    write_json(out / "raw_samples.json", raw)
    write_csv(out / "raw_samples.csv", csv_rows)
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", manifest)
    print(f"isolated_status=PASS,object={args.object},raw_samples={len(raw)},"
          f"median_us={summary['median_amortized_gpu_us']:.3f}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["n4096_isolated"], required=True)
    parser.add_argument("--object", choices=["main", "dense", "joint"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prewarm-seconds", type=float, default=10.0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--replays-per-sample", type=int, default=10)
    parser.add_argument("--round-warmup", type=int, default=10)
    parser.add_argument("--capture-warmup", type=int, default=5)
    args = parser.parse_args()
    if args.prewarm_seconds <= 0:
        parser.error("--prewarm-seconds must be >0")
    for name in ("rounds", "samples", "replays_per_sample", "round_warmup", "capture_warmup"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be >0")
    return args


if __name__ == "__main__":
    run(parse_args())
