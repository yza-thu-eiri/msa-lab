"""G1+ GPU target。禁止在 G0 import；只复用真实 Harness 与 learner Kernel。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path


def load_profiler_runtime(mode: str):
    """Compile 只需要 JIT；Profiler API binding 仅在 NCU/NSYS 路径加载。"""
    if mode == "compile":
        return None
    if mode not in ("ncu", "nsys"):
        raise ValueError(f"未知 profiler mode: {mode}")
    from cuda.bindings import runtime as cudart
    return cudart


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("compile", "ncu", "nsys"), required=True)
    parser.add_argument("--object", choices=("index", "selection", "main", "joint", "dense"), required=True)
    parser.add_argument("--n", type=int, choices=(1024, 4096, 8192), required=True)
    parser.add_argument("--k-sel", type=int, choices=(8, 32), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trace-replays", type=int, default=3)
    args = parser.parse_args()

    capture_dir = Path(__file__).resolve().parent
    perf_dir = capture_dir.parent
    repo_root = capture_dir.parents[2]
    sys.path[:0] = [str(perf_dir), str(repo_root)]

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from benchmark_isolated import EXPECTED_NODES, prepare_and_check
    from benchmark_stage_a import (
        CASES, capture_graph, environment_manifest, make_state, object_launcher, write_json,
    )
    cudart = load_profiler_runtime(args.mode)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    case = replace(
        CASES["n4096_stage_a"], name=f"b2_n{args.n}_k{args.k_sel}_{args.object}",
        sequence_length=args.n, k_sel=args.k_sel,
    )
    case.validate()
    state = make_state(case, slot=0, device=torch.device("cuda"))
    graph = None
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        correctness = prepare_and_check(state, args.object)
        torch.cuda.synchronize()
        if args.mode == "nsys" or (args.mode == "ncu" and args.object == "joint"):
            graph = capture_graph(args.object, state, logical_calls=1, capture_warmup=5)
            if graph.node_count != EXPECTED_NODES[args.object]:
                raise AssertionError("CUDA Graph node count mismatch")
        if args.mode == "ncu":
            assert cudart is not None
            cudart.cudaProfilerStart()
            (graph.replay if graph is not None else object_launcher(args.object, state))()
            torch.cuda.synchronize()
            cudart.cudaProfilerStop()
        elif args.mode == "nsys":
            assert graph is not None
            assert cudart is not None
            cudart.cudaProfilerStart()
            torch.cuda.nvtx.range_push(f"b2/{args.object}/n{args.n}/k{args.k_sel}")
            for _ in range(args.trace_replays):
                graph.replay()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()

    def tensor_record(name, tensor):
        host = tensor.detach().cpu().contiguous()
        return {
            "name": name, "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype), "sha256": hashlib.sha256(host.numpy().tobytes()).hexdigest(),
        }

    inputs = [
        tensor_record("q_main", state.q_main), tensor_record("k_main", state.k_main),
        tensor_record("v_main", state.v_main), tensor_record("q_idx", state.q_idx),
        tensor_record("k_idx", state.k_idx),
    ]
    metadata_snapshot = None
    if args.object in ("selection", "main", "joint"):
        metadata_snapshot = args.output_dir / "metadata_snapshot.pt"
        torch.save({"block_ids": state.block_ids.cpu(), "valid_count": state.valid_count.cpu()}, metadata_snapshot)
    manifest = environment_manifest(case, [state])
    manifest.update({
        "mode": args.mode, "object": args.object, "correctness": correctness,
        "graph_node_count": None if graph is None else graph.node_count,
        "producer_scope": "outside profiler range",
        "dense_backend_policy": "FLASH_ATTENTION only; fallback is an error",
        "actual_profiler_kernel_identity": "must be read back from report",
        "input_seed": case.seed,
        "input_tensors": inputs,
        "metadata_snapshot": None if metadata_snapshot is None else metadata_snapshot.name,
    })
    write_json(args.output_dir / "correctness.json", correctness)
    write_json(args.output_dir / "runtime_manifest.json", manifest)
    print(json.dumps({"status": "PASS_UNREVIEWED", "mode": args.mode, "object": args.object}))


if __name__ == "__main__":
    main()
