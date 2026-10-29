#!/usr/bin/env python3
"""汇总 C07 stage100 四状态轨迹；只读取 metrics，不启动模型或训练。"""

from __future__ import annotations

import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "ff": ROOT / "runs/c07_ff_stage100/metrics.jsonl",
    "sf": ROOT / "runs/c07_sf_stage100/metrics.jsonl",
    "fs": ROOT / "runs/c07_fs_stage100/metrics.jsonl",
    "ss": ROOT / "runs/c07_ss_stage100/metrics.jsonl",
}
WORK = ROOT / "runs/c07_prepared/work_crossover.json"
OUTPUT = ROOT / "runs/c07_prepared/stage100_summary.json"


def read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize_run(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"status": "not_started", "points": 0}
    losses = [float(row["loss"]) for row in rows]
    step_times = [float(row["step_time_ms"]) for row in rows]
    final_extras = rows[-1]["extras"]
    final_step = int(rows[-1]["global_step"])
    return {
        "status": "complete" if final_step == 20_100 else "running_or_partial",
        "points": len(rows),
        "first_step": int(rows[0]["global_step"]),
        "final_step": final_step,
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "mean_loss": statistics.mean(losses),
        "last5_mean_loss": statistics.mean(losses[-5:]),
        "median_reference_step_time_ms": statistics.median(step_times),
        "final_eval_loss": final_extras.get("eval_loss"),
        "final_layer0_routing_kl": final_extras.get("layer_0_routing_kl"),
        "final_layer1_routing_kl": final_extras.get("layer_1_routing_kl"),
    }


def paired_against_ff(
    ff_rows: list[dict[str, object]],
    candidate_rows: list[dict[str, object]],
) -> dict[str, object] | None:
    ff_by_step = {int(row["global_step"]): row for row in ff_rows}
    pairs = [
        (ff_by_step[int(row["global_step"])], row)
        for row in candidate_rows
        if int(row["global_step"]) in ff_by_step
    ]
    if not pairs:
        return None
    gaps = [float(candidate["loss"]) - float(ff["loss"]) for ff, candidate in pairs]
    return {
        "paired_points": len(gaps),
        "first_gap": gaps[0],
        "final_gap": gaps[-1],
        "mean_gap": statistics.mean(gaps),
        "median_gap": statistics.median(gaps),
        "min_gap": min(gaps),
        "max_gap": max(gaps),
        "last5_mean_gap": statistics.mean(gaps[-5:]),
        "positive_gap_points": sum(gap > 0 for gap in gaps),
        "trajectory": [
            {"global_step": int(candidate["global_step"]), "loss_gap_vs_ff": gap}
            for (_, candidate), gap in zip(pairs, gaps)
        ],
    }


def main() -> None:
    rows = {name: read_rows(path) for name, path in RUNS.items()}
    work = json.loads(WORK.read_text(encoding="utf-8"))
    n128 = next(record for record in work["records"] if record["sequence_length"] == 128)
    cost_by_mode = {
        "ff": {
            "main_pair_ratio": 1.0,
            "experiment_forward_ratio": 1.0,
            "deployment_forward_ratio": 1.0,
        },
        "sf": {
            "main_pair_ratio": 0.6744186046511628,
            "experiment_forward_ratio": n128["current_experiment_forward_proxy"]["sf_or_fs_ratio_vs_ff"],
            "deployment_forward_ratio": n128["deployment_forward_proxy"]["sf_or_fs_ratio_vs_ff"],
        },
        "fs": {
            "main_pair_ratio": 0.6744186046511628,
            "experiment_forward_ratio": n128["current_experiment_forward_proxy"]["sf_or_fs_ratio_vs_ff"],
            "deployment_forward_ratio": n128["deployment_forward_proxy"]["sf_or_fs_ratio_vs_ff"],
        },
        "ss": {
            "main_pair_ratio": n128["main"]["sparse_density"],
            "experiment_forward_ratio": n128["current_experiment_forward_proxy"]["ss_ratio_vs_ff"],
            "deployment_forward_ratio": n128["deployment_forward_proxy"]["ss_ratio_vs_ff"],
        },
    }
    result = {
        "runs": {name: summarize_run(run_rows) for name, run_rows in rows.items()},
        "paired_loss_vs_ff": {
            name: paired_against_ff(rows["ff"], rows[name])
            for name in ("sf", "fs", "ss")
        },
        "normalized_forward_cost_at_n128": cost_by_mode,
        "boundaries": {
            "routing_kl": (
                "FULL and SPARSE KL use different support domains; do not rank Router quality across modes."
            ),
            "reference_wall_time": (
                "Transparent Python sparse timing is implementation evidence, not a future-kernel proxy."
            ),
            "compute_proxy": (
                "Forward-only FLOP proxy excludes backward and several non-dot operators."
            ),
            "convergence": (
                "Endpoint proximity is reported but no numeric final-SS convergence threshold is frozen yet."
            ),
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
