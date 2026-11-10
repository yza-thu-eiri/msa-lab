"""从 S05 raw JSON 与 NCU details 生成可复核的成本账本中间结果。"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def stat(scope: dict, name: str) -> dict[str, float]:
    source = scope[name]
    return {key: float(source[key]) for key in ("median", "p10", "p90")}


def regular_selection_rows(case: dict) -> int:
    """按实际 Program fast-path 条件计算会进入 Midx load 的真实 Query 行数。"""
    n = case["sequence_length"]
    block_size = case["block_size"]
    k_sel = case["k_sel"]
    block_m = case["block_m"]
    rows = 0
    for q0 in range(0, n, block_m):
        q1 = min(q0 + block_m, n)
        max_visible = (q1 - 1) // block_size + 1
        if max_visible > k_sel:
            rows += q1 - q0
    return rows


def parse_metric(text: str, label: str, *, occurrence: int = 0) -> float:
    matches = re.findall(rf"^\s*{re.escape(label)}\s+[^\n]*?([0-9]+(?:\.[0-9]+)?)\s*$", text, re.MULTILINE)
    if len(matches) <= occurrence:
        raise ValueError(f"NCU details 缺少指标：{label}")
    return float(matches[occurrence])


def shared_memory_bytes(text: str) -> float:
    match = re.search(
        r"^\s*Dynamic Shared Memory Per Block\s+(\S+)\s+([0-9]+(?:\.[0-9]+)?)\s*$",
        text,
        re.MULTILINE,
    )
    if not match:
        raise ValueError("NCU details 缺少 Dynamic Shared Memory Per Block")
    unit, value_text = match.groups()
    value = float(value_text)
    if unit == "Kbyte/block":
        return value * 1000.0
    if unit == "byte/block":
        return value
    raise ValueError(f"未知 shared-memory 单位：{unit}")


def parse_ncu(config_dir: Path) -> dict[str, float]:
    text = (config_dir / "details.txt").read_text(encoding="utf-8")
    return {
        "duration_us_replay": parse_metric(text, "Duration"),
        "block_size_threads": parse_metric(text, "Block Size"),
        "grid_size_programs": parse_metric(text, "Grid Size"),
        "registers_per_thread": parse_metric(text, "Registers Per Thread"),
        "dynamic_shared_memory_per_block_bytes": shared_memory_bytes(text),
        "theoretical_occupancy_pct": parse_metric(text, "Theoretical Occupancy"),
        "achieved_occupancy_pct": parse_metric(text, "Achieved Occupancy"),
        "instructions_executed": parse_metric(text, "Instructions Executed"),
        "warp_cycles_per_issued_instruction": parse_metric(text, "Warp Cycles Per Issued Instruction"),
        "stall_short_scoreboard_per_issued": parse_metric(text, "Stall Short Scoreboard"),
        "stall_long_scoreboard_per_issued": parse_metric(text, "Stall Long Scoreboard"),
        "stall_barrier_per_issued": parse_metric(text, "Stall Barrier"),
        "stall_mio_throttle_per_issued": parse_metric(text, "Stall MIO Throttle"),
        "dram_throughput_pct": parse_metric(text, "DRAM Throughput"),
        "l1_tex_throughput_pct": parse_metric(text, "L1/TEX Cache Throughput"),
        "l2_throughput_pct": parse_metric(text, "L2 Cache Throughput"),
        "l2_hit_rate_pct": parse_metric(text, "L2 Hit Rate"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-json", type=Path, required=True)
    parser.add_argument("--ncu-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    result = {"cases": {}, "ncu": {}}
    for raw in json.loads(args.benchmark_json.read_text(encoding="utf-8")):
        case = raw["case"]
        event = raw["kernel_event"]
        host = raw["host_wall"]
        index = float(event["index_bk128"]["median"])
        selection = float(event["selection_w4"]["median"])
        joint = float(event["joint_bk128"]["median"])
        regular_rows = regular_selection_rows(case)
        nb = (case["sequence_length"] + case["block_size"] - 1) // case["block_size"]
        midx_capacity = case["batch_size"] * case["sequence_length"] * case["num_kv_groups"] * nb * 4
        midx_read = case["batch_size"] * regular_rows * case["num_kv_groups"] * nb * 4
        token_elements = case["batch_size"] * case["sequence_length"] * case["num_kv_groups"] * case["sequence_length"]
        metadata_write = (
            case["batch_size"] * case["sequence_length"] * case["num_kv_groups"] * case["k_sel"] * 8
            + case["batch_size"] * case["sequence_length"] * case["num_kv_groups"] * 8
        )
        result["cases"][case["name"]] = {
            "event_us": {
                "index_bk64": stat(event, "index_bk64"),
                "index_bk128": stat(event, "index_bk128"),
                "selection_w4": stat(event, "selection_w4"),
                "selection_w8": stat(event, "selection_w8"),
                "joint_bk64": stat(event, "joint_bk64"),
                "joint_bk128": stat(event, "joint_bk128"),
                "p2_callable_stream": stat(event, "p2_callable_stream"),
            },
            "host_wall_us": {name: stat(host, name) for name in host},
            "cuda_graph_amortized_us": {
                name: stat(raw["cuda_graph_amortized"], name)
                for name in raw["cuda_graph_amortized"]
            },
            "derived": {
                "selection_fraction_of_joint": selection / joint,
                "separate_sum_minus_joint_us": index + selection - joint,
                "index_bk128_speedup_vs_bk64": float(event["index_bk64"]["median"]) / index,
                "selection_w8_over_w4": float(event["selection_w8"]["median"]) / selection,
                "regular_selection_query_rows": regular_rows,
                "midx_capacity_bytes": midx_capacity,
                "midx_logical_write_bytes": midx_capacity,
                "midx_logical_read_bytes_by_s04": midx_read,
                "metadata_logical_write_bytes": metadata_write,
                "full_token_score_fp16_capacity_bytes": token_elements * 2,
                "full_token_score_fp32_capacity_bytes": token_elements * 4,
            },
            "correctness": raw["correctness"],
            "grids": raw["grids"],
        }

    for name in ("index_bk64", "index_bk128", "selection_w4", "selection_w8"):
        result["ncu"][name] = parse_ncu(args.ncu_dir / name)

    args.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
