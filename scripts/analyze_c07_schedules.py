#!/usr/bin/env python3
"""汇总 C07 同步/逐层切换路径在共同 horizon 的质量与累计工作量。"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ANCHOR_STEP = 20_000
COMMON_STEP = 20_100
PREPARED = ROOT / "runs/c07_prepared"
MANIFEST = PREPARED / "sequential_continuation_manifest.json"
WORK = PREPARED / "work_crossover.json"
OUTPUT = PREPARED / "schedule_analysis.json"


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def row_by_step(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(row["global_step"]): row for row in rows}


def eval_at(rows: list[dict[str, Any]], step: int) -> float | None:
    row = row_by_step(rows).get(step)
    if row is None:
        return None
    value = row["extras"].get("eval_loss")
    return None if value is None else float(value)


def paired_summary(
    schedule: list[dict[str, Any]],
    synchronous: list[dict[str, Any]],
    *,
    after_step: int,
) -> dict[str, Any]:
    sync = row_by_step(synchronous)
    pairs = [
        (int(row["global_step"]), float(row["loss"]) - float(sync[int(row["global_step"])]["loss"]))
        for row in schedule
        if int(row["global_step"]) > after_step and int(row["global_step"]) in sync
    ]
    gaps = [gap for _, gap in pairs]
    return {
        "paired_points": len(pairs),
        "mean_gap_vs_synchronous_ss": statistics.mean(gaps) if gaps else None,
        "final_common_gap_vs_synchronous_ss": gaps[-1] if gaps else None,
        "trajectory": [
            {"global_step": step, "loss_gap_vs_synchronous_ss": gap}
            for step, gap in pairs
        ],
    }


def main() -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError("sequential continuation manifest 尚未生成")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError("两条 sequential continuation 尚未全部完成")

    pilot = {
        name: read_rows(ROOT / f"runs/c07_{name}_stage100/metrics.jsonl")
        for name in ("ff", "sf", "fs", "ss")
    }
    work = json.loads(WORK.read_text(encoding="utf-8"))
    n128 = next(row for row in work["records"] if row["sequence_length"] == 128)
    forward_cost = {
        "ff": int(n128["current_experiment_forward_proxy"]["ff"]),
        "sf": int(n128["current_experiment_forward_proxy"]["sf_or_fs"]),
        "fs": int(n128["current_experiment_forward_proxy"]["sf_or_fs"]),
        "ss": int(n128["current_experiment_forward_proxy"]["ss"]),
    }
    main_pairs = {
        "ff": 2 * int(n128["main"]["full_pairs_per_layer"]),
        "sf": int(n128["main"]["full_pairs_per_layer"]) + int(n128["main"]["sparse_pairs_per_layer"]),
        "fs": int(n128["main"]["full_pairs_per_layer"]) + int(n128["main"]["sparse_pairs_per_layer"]),
        "ss": 2 * int(n128["main"]["sparse_pairs_per_layer"]),
    }

    sync_rows = list(pilot["ss"])
    sync_tail_path = ROOT / "runs/c07_ss_tail_stage100/metrics.jsonl"
    if sync_tail_path.exists():
        sync_rows.extend(read_rows(sync_tail_path))
    sync_steps = COMMON_STEP - ANCHOR_STEP
    schedules: dict[str, Any] = {
        "synchronous": {
            "switch_step": ANCHOR_STEP,
            "mode_steps_to_common_horizon": {"ss": sync_steps},
            "common_eval_loss": eval_at(sync_rows, COMMON_STEP),
            "main_pairs_to_common_horizon": sync_steps * main_pairs["ss"],
            "experiment_forward_proxy_to_common_horizon": sync_steps * forward_cost["ss"],
        }
    }

    for record in manifest["records"]:
        source_mode = str(record["source_mode"])
        switch_step = int(record["selection"]["selected_step"])
        continuation_rows = read_rows(ROOT / str(record["run_dir"]) / "metrics.jsonl")
        prefix_rows = [row for row in pilot[source_mode] if int(row["global_step"]) <= switch_step]
        schedule_rows = prefix_rows + continuation_rows
        intermediate_steps = switch_step - ANCHOR_STEP
        continuation_final_step = int(continuation_rows[-1]["global_step"])
        comparison_step = COMMON_STEP if switch_step < COMMON_STEP else continuation_final_step
        ss_steps = comparison_step - switch_step
        common_is_ss = ss_steps > 0
        sync_comparator_steps = comparison_step - ANCHOR_STEP
        schedules[f"{source_mode}_then_ss"] = {
            "switch_step": switch_step,
            "comparison_step": comparison_step,
            "selection": record["selection"],
            "mode_steps_to_comparison_horizon": {source_mode: intermediate_steps, "ss": ss_steps},
            "common_horizon_is_ss": common_is_ss,
            "schedule_eval_loss_at_comparison": eval_at(schedule_rows, comparison_step),
            "synchronous_ss_eval_loss_at_comparison": eval_at(sync_rows, comparison_step),
            "eval_gap_vs_synchronous_ss": (
                None
                if eval_at(schedule_rows, comparison_step) is None or eval_at(sync_rows, comparison_step) is None
                else eval_at(schedule_rows, comparison_step) - eval_at(sync_rows, comparison_step)
            ),
            "main_pairs_to_common_horizon": (
                intermediate_steps * main_pairs[source_mode] + ss_steps * main_pairs["ss"]
            ),
            "experiment_forward_proxy_to_common_horizon": (
                intermediate_steps * forward_cost[source_mode] + ss_steps * forward_cost["ss"]
            ),
            "paired_after_second_switch": paired_summary(
                schedule_rows, sync_rows, after_step=switch_step
            ),
            "synchronous_main_pairs_to_comparison": sync_comparator_steps * main_pairs["ss"],
            "synchronous_forward_proxy_to_comparison": sync_comparator_steps * forward_cost["ss"],
            "continuation_final_step": continuation_final_step,
            "continuation_final_eval_loss_from_training": eval_at(
                continuation_rows, continuation_final_step
            ),
        }

    for values in schedules.values():
        horizon_step = int(values.get("comparison_step", COMMON_STEP))
        ff_baseline_pairs = (horizon_step - ANCHOR_STEP) * main_pairs["ff"]
        ff_baseline_forward = (horizon_step - ANCHOR_STEP) * forward_cost["ff"]
        values["main_pair_ratio_vs_ff"] = values["main_pairs_to_common_horizon"] / ff_baseline_pairs
        values["experiment_forward_ratio_vs_ff"] = (
            values["experiment_forward_proxy_to_common_horizon"] / ff_baseline_forward
        )
        if "synchronous_main_pairs_to_comparison" in values:
            values["main_pair_ratio_vs_same_horizon_synchronous_ss"] = (
                values["main_pairs_to_common_horizon"]
                / values["synchronous_main_pairs_to_comparison"]
            )
            values["forward_proxy_ratio_vs_same_horizon_synchronous_ss"] = (
                values["experiment_forward_proxy_to_common_horizon"]
                / values["synchronous_forward_proxy_to_comparison"]
            )

    result = {
        "anchor_step": ANCHOR_STEP,
        "common_horizon_step": COMMON_STEP,
        "common_horizon_reason": (
            "all non-fallback paths share 100 optimizer steps, identical data cursor, and full held-out evaluation"
        ),
        "schedules": schedules,
        "boundaries": {
            "forward_proxy": "forward-only dot-work proxy; not full training FLOPs",
            "reference_wall_time": "analyzed separately from algorithmic work",
            "fallback": "a switch at step20100 is not SS at the common horizon and requires a longer sync control",
            "convergence": "common-horizon quality is evidence, not by itself a frozen convergence declaration",
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
