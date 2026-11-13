"""Reusable one-object-per-process S05 benchmark for N/Ksel scaling.

Exactly one measured object per invocation. Preparation, correctness and CUDA
Graph capture occur outside timing. The metric is *amortized hot GPU Event
time per Graph replay*, not independent-request latency or a speedup Gate.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_stage_a import (
    CASES,
    assert_no_nan,
    capture_graph,
    effective_support_statistics,
    environment_manifest,
    launch_dense,
    launch_index,
    launch_joint,
    launch_main,
    launch_selection,
    make_state,
    percentile,
    query_gpu_state,
    validate_main_spot,
    write_csv,
    write_json,
)
from msa_lab.reference.selection import select_topk_blocks


OBJECTS = ("index", "selection", "main", "joint", "dense")
EXPECTED_NODES = {"index": 1, "selection": 1, "main": 1, "joint": 3, "dense": 1}


def spot_rows(case):
    """Include causal start, middle, final row and distinct KV/head groups."""
    return (0, case.sequence_length // 2, case.sequence_length - 1), (0, case.num_kv_heads - 1)


def check_index(state) -> dict[str, object]:
    """Independent bounded reference for selected rows; never forms N-by-N scores."""
    c = state.case
    queries, groups = spot_rows(c)
    checked = []
    assert_no_nan("Midx", state.midx)
    for q in queries:
        for group in groups:
            qvec = state.q_idx[0, q, group].float()
            keys = state.k_idx[0, : q + 1, 0].float()
            scores = (keys @ qvec) / math.sqrt(c.index_dim)
            padded = torch.full(
                (c.num_blocks * c.block_size,), float("-inf"),
                device=scores.device, dtype=torch.float32,
            )
            padded[: q + 1] = scores
            expected = padded.view(c.num_blocks, c.block_size).amax(-1)
            actual = state.midx[0, q, group].float()
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
            checked.append({"query": q, "hkv": group})
    return {
        "mode": "independent_selected_query_rows",
        "rows": checked,
        "no_dense_n_by_n_reference": True,
        "rtol": 0.02, "atol": 0.02,
    }


def check_selection(state) -> dict[str, object]:
    c = state.case
    # Cheap full-tensor contract checks even for N8192, where the expensive
    # frozen full ranking is deliberately replaced by independent row checks.
    ids, counts = state.block_ids, state.valid_count
    slots = torch.arange(c.k_sel, device=ids.device)
    valid = slots[None, None, None, :] < counts[..., None]
    local = (torch.arange(c.sequence_length, device=ids.device)
             // c.block_size)[None, :, None, None]
    if not bool(((counts >= 1) & (counts <= c.k_sel)).all().item()):
        raise AssertionError("Selection valid_count out of bounds")
    valid_ids = (ids >= 0) & (ids <= local) & (ids < c.num_blocks)
    if not bool(torch.where(valid, valid_ids, ids == -1).all().item()):
        raise AssertionError("Selection invalid slot, future block or padding")
    if not bool(((ids == local) & valid).any(dim=-1).all().item()):
        raise AssertionError("Selection omitted mandatory local block")
    if c.k_sel > 1 and not bool(
        torch.where(valid[..., 1:], ids[..., 1:] > ids[..., :-1], True).all().item()
    ):
        raise AssertionError("Selection prefix is not strictly ascending")
    if c.sequence_length <= 4096:
        # Bounded full canonical Reference for smaller configurations.
        ids, counts = select_topk_blocks(
            state.midx, block_size=c.block_size, k=c.k_sel
        )
        if not torch.equal(state.block_ids, ids) or not torch.equal(state.valid_count, counts):
            raise AssertionError("Selection metadata differs from frozen Reference")
        return {"mode": "full_frozen_selection", "rows_checked": c.sequence_length * c.num_kv_heads}
    queries, groups = spot_rows(c)
    checked = []
    for q in queries:
        for group in groups:
            scores = state.midx[0, q, group].clone()
            scores[q // c.block_size] = float("inf")
            winners = torch.argsort(scores, descending=True, stable=True)[: c.k_sel]
            winners = winners[~torch.isneginf(scores[winners])]
            expected = torch.full(
                (c.k_sel,), -1, device=winners.device, dtype=torch.int64
            )
            expected[: winners.numel()] = winners.sort().values
            torch.testing.assert_close(state.block_ids[0, q, group], expected, rtol=0, atol=0)
            if int(state.valid_count[0, q, group].item()) != winners.numel():
                raise AssertionError("Selection valid_count disagrees with independent row check")
            checked.append({"query": q, "hkv": group})
    return {"mode": "independent_selected_rows", "rows": checked}


def check_dense(state) -> dict[str, object]:
    """9 causal GQA rows; Flash-only backend is enforced by the caller."""
    c = state.case
    assert state.dense_output is not None
    actual = state.dense_output.permute(0, 2, 1, 3)
    checked = []
    for q in (0, c.sequence_length // 2, c.sequence_length - 1):
        for h in (0, c.group_size, c.num_query_heads - 1):
            group = h // c.group_size
            qvec = state.q_main[0, q, h].float()
            keys = state.k_main[0, : q + 1, group].float()
            values = state.v_main[0, : q + 1, group].float()
            expected = torch.softmax(keys @ qvec / math.sqrt(c.head_dim), dim=0) @ values
            torch.testing.assert_close(
                actual[0, q, h].float(), expected, rtol=0.02, atol=0.02
            )
            checked.append({"query": q, "hq": h, "hkv": group})
    assert_no_nan("Dense O", actual)
    return {"mode": "independent_causal_selected_rows", "rows": checked,
            "rtol": 0.02, "atol": 0.02}


def prepare_and_check(state, name: str) -> dict[str, object]:
    """Only selected object's Graph is measured, regardless of setup operations."""
    if name == "dense":
        launch_dense(state)
        torch.cuda.synchronize()
        return {"dense": check_dense(state)}
    launch_index(state)
    if name == "index":
        torch.cuda.synchronize()
        return {"index": check_index(state)}
    launch_selection(state)
    if name == "selection":
        torch.cuda.synchronize()
        return {"index": check_index(state), "selection": check_selection(state)}
    if name == "main":
        launch_main(state)
    elif name == "joint":
        # Recompute the actual connected path before Graph capture.
        launch_joint(state)
    else:
        raise ValueError(name)
    torch.cuda.synchronize()
    correctness = {"index": check_index(state), "selection": check_selection(state)}
    assert_no_nan("Sparse Main O", state.output)
    assert_no_nan("Sparse Main LSE", state.lse)
    correctness["main"] = validate_main_spot(state)
    return correctness


def prewarm_graph(graph, duration_s: float) -> int:
    deadline = time.perf_counter() + duration_s
    launches = 0
    while time.perf_counter() < deadline:
        graph.replay()
        launches += 1
        if launches % 32 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    return launches


def gpu_event_sample(graph, repeats: int, start, end) -> float:
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000.0 / repeats)


def run(args: argparse.Namespace) -> None:
    case = replace(
        CASES["n4096_stage_a"],
        name=f"n{args.n}_k{args.k_sel}_isolated",
        sequence_length=args.n,
        k_sel=args.k_sel,
    )
    case.validate()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    state = make_state(case, slot=0, device=torch.device("cuda"))
    raw: list[dict[str, object]] = []
    rounds: list[dict[str, object]] = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        correctness = prepare_and_check(state, args.object)
        if args.object in ("selection", "main", "joint"):
            correctness["effective_support"] = effective_support_statistics(state)
        write_json(out / "correctness.json", correctness)
        print(f"correctness_complete=1,n={args.n},k={args.k_sel},"
              f"object={args.object}", flush=True)

        graph = capture_graph(
            args.object, state, logical_calls=1, capture_warmup=args.capture_warmup
        )
        if graph.node_count != EXPECTED_NODES[args.object]:
            raise AssertionError(
                f"unexpected Graph nodes: {graph.node_count} vs {EXPECTED_NODES[args.object]}"
            )
        print(f"graph_capture_complete=1,object={args.object},nodes={graph.node_count}",
              flush=True)
        manifest = environment_manifest(case, [state])
        manifest.update({
            "mode": "isolated_single_object",
            "object": args.object,
            "graph": {
                "node_count": graph.node_count,
                "logical_calls": graph.logical_calls,
                "sentinel_check": "passed",
                "output_reuse": graph.output_reuse,
            },
            "correctness": "selected rows; full selection reference only for N<=4096",
            "measurement": {
                "smoke_only": args.smoke_only,
                "independent_process": True,
                "cache": "hot_same_addresses",
                "graph": "single_logical_call_repeated",
                "prewarm_seconds": args.prewarm_seconds if not args.smoke_only else 0,
                "rounds": args.rounds if not args.smoke_only else 0,
                "samples_per_round": args.samples if not args.smoke_only else 0,
                "replays_per_sample": args.replays_per_sample,
                "unit": "amortized_gpu_us",
                "not_independent_request_latency": True,
                "not_cold_cache": True,
                "no_automatic_performance_gate": True,
            },
        })
        if args.smoke_only:
            torch.cuda.synchronize()
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            manifest["resource_smoke"] = {
                "gpu_free_bytes_after_capture": free_bytes,
                "gpu_total_bytes": total_bytes,
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            manifest["status"] = "SMOKE_PASS_PERFORMANCE_UNREVIEWED"
            write_json(out / "manifest.json", manifest)
            print(f"isolated_smoke_status=PASS,object={args.object}", flush=True)
            return

        prewarm_launches = prewarm_graph(graph, args.prewarm_seconds)
        state_after_warmup = query_gpu_state()
        print(f"prewarm_complete=1,object={args.object},launches={prewarm_launches}",
              flush=True)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for round_id in range(args.rounds):
            gpu_state = query_gpu_state()
            for _ in range(args.round_warmup):
                graph.replay()
            torch.cuda.synchronize()
            values = []
            for sample_id in range(args.samples):
                us = gpu_event_sample(graph, args.replays_per_sample, start, end)
                raw.append({
                    "n": args.n, "k_sel": args.k_sel,
                    "object": args.object, "round": round_id, "sample": sample_id,
                    "replays_per_sample": args.replays_per_sample,
                    "amortized_gpu_us": us,
                    "gpu_state_round_start": gpu_state,
                })
                values.append(us)
            rounds.append({
                "round": round_id,
                "count": len(values),
                "median_us": statistics.median(values),
                "p10_us": percentile(values, 0.10),
                "p90_us": percentile(values, 0.90),
                "gpu_state_round_start": gpu_state,
            })
            print(f"isolated_round_complete={round_id+1}/{args.rounds},"
                  f"object={args.object},median_us={rounds[-1]['median_us']:.3f}",
                  flush=True)

    medians = [v["median_us"] for v in rounds]
    summary = {
        "n": args.n,
        "k_sel": args.k_sel,
        "object": args.object,
        "effective_support_density": correctness.get("effective_support", {}).get("effective_support_density"),
        "median_amortized_gpu_us": statistics.median(x["amortized_gpu_us"] for x in raw),
        "round_medians_us": medians,
        "round_max_over_min": max(medians) / min(medians),
        "per_round": rounds,
        "sample_count": len(raw),
        "metric": "hot CUDA Graph repeated replay, amortized GPU Event us",
    }
    manifest["status"] = "EXECUTION_PASS_PERFORMANCE_UNREVIEWED"
    manifest["measurement"]["prewarm_launches"] = prewarm_launches
    manifest["measurement"]["gpu_state_post_prewarm"] = state_after_warmup
    write_json(out / "raw_samples.json", raw)
    write_csv(out / "raw_samples.csv", [
        {**x, "gpu_state_round_start": json.dumps(x["gpu_state_round_start"], sort_keys=True)}
        for x in raw
    ])
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", manifest)
    print(f"isolated_status=PASS,object={args.object},samples={len(raw)},"
          f"median_us={summary['median_amortized_gpu_us']:.3f}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--object", choices=OBJECTS, required=True)
    p.add_argument("--n", type=int, choices=(1024, 4096, 8192), default=4096)
    p.add_argument("--k-sel", type=int, choices=(8, 32), default=8)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--prewarm-seconds", type=float, default=10.0)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--replays-per-sample", type=int, default=10)
    p.add_argument("--round-warmup", type=int, default=10)
    p.add_argument("--capture-warmup", type=int, default=5)
    a = p.parse_args()
    if a.prewarm_seconds <= 0:
        p.error("--prewarm-seconds must be positive")
    for name in ("rounds", "samples", "replays_per_sample", "round_warmup", "capture_warmup"):
        if getattr(a, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    return a


if __name__ == "__main__":
    run(parse_args())
