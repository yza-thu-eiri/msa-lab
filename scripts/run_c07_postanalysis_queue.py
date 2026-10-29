#!/usr/bin/env python3
"""等待 C07 continuation 完成，补 control tail、endpoint eval 与 population replay。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "runs/c07_prepared"
SEQUENTIAL_STATUS = PREPARED / "sequential_queue_status.json"
MANIFEST = PREPARED / "sequential_continuation_manifest.json"
STATUS = PREPARED / "postanalysis_queue_status.json"
AUDIT_ROOT = ROOT / "runs/c07_population_interaction"
POLL_SECONDS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--population-only",
        action="store_true",
        help="跳过已完成的 tail/eval/schedule，只续跑可恢复的 population audit。",
    )
    return parser.parse_args()


def write_status(state: str, **details: Any) -> None:
    STATUS.write_text(
        json.dumps({"state": state, "updated_at_unix": time.time(), **details}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def sync_tail_complete() -> bool:
    final = ROOT / "runs/c07_ss_tail_stage100/checkpoint_final.pt"
    metrics = ROOT / "runs/c07_ss_tail_stage100/metrics.jsonl"
    if not final.exists() or not metrics.exists():
        return False
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
    return bool(rows) and int(rows[-1]["global_step"]) == 20_200


def sync_tail_process_alive() -> bool:
    result = subprocess.run(
        ["pgrep", "-f", "msa_lab.training.cli --config configs/c07_ss_tail_stage100.json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def ensure_sync_tail() -> None:
    if sync_tail_complete():
        return
    if sync_tail_process_alive():
        write_status("waiting_for_active_sync_ss_control_tail")
        while sync_tail_process_alive() and not sync_tail_complete():
            time.sleep(POLL_SECONDS)
        if sync_tail_complete():
            return
        raise RuntimeError("active sync SS control tail exited without a complete final checkpoint")
    write_status("running_sync_ss_control_tail")
    run([
        str(ROOT / ".venv/bin/python"), "-m", "msa_lab.training.cli",
        "--config", "configs/c07_ss_tail_stage100.json",
    ])
    if not sync_tail_complete():
        raise RuntimeError("sync SS control tail returned without a complete final checkpoint")


def wait_for_sequential_queue() -> dict[str, Any]:
    write_status("waiting_for_sequential_continuations")
    while True:
        if SEQUENTIAL_STATUS.exists():
            status = json.loads(SEQUENTIAL_STATUS.read_text(encoding="utf-8"))
            if status.get("state") == "failed":
                raise RuntimeError(f"sequential queue failed: {status}")
            if status.get("state") == "complete":
                return json.loads(MANIFEST.read_text(encoding="utf-8"))
        time.sleep(POLL_SECONDS)


def evaluate(config: str, checkpoint: str, output: str) -> None:
    run([
        str(ROOT / ".venv/bin/python"), "-m", "msa_lab.training.eval_cli",
        "--config", config, "--checkpoint", checkpoint, "--output", output,
    ])


def audit(label: str, checkpoint: str) -> None:
    output_dir = AUDIT_ROOT / label
    output_dir.mkdir(parents=True, exist_ok=True)
    for batch_index in range(4):
        output = output_dir / f"batch_{batch_index}.json"
        if output.exists():
            existing = json.loads(output.read_text(encoding="utf-8"))
            if "token_outcomes" in existing:
                continue
        write_status("running_population_audit", label=label, batch_index=batch_index)
        run([
            str(ROOT / ".venv/bin/python"), "scripts/audit_c07_layer_interaction.py",
            "--checkpoint", checkpoint,
            "--output", str(output.relative_to(ROOT)),
            "--device", "cuda", "--dtype", "bfloat16",
            "--batch-size", "8", "--batch-index", str(batch_index),
        ])


def main(*, population_only: bool = False) -> None:
    manifest = wait_for_sequential_queue()
    records = {str(record["source_mode"]): record for record in manifest["records"]}
    fs_endpoint_fallback = int(records["fs"]["selection"]["selected_step"]) == 20_100

    if not population_only:
        if fs_endpoint_fallback:
            ensure_sync_tail()

        endpoint_evals = [
            (
                "configs/c07_sf_to_ss_stage100.json",
                "runs/c07_sf_to_ss_stage100/checkpoint_final.pt",
                "runs/c07_prepared/eval_sf_to_ss_final.json",
            ),
            (
                "configs/c07_fs_to_ss_stage100.json",
                "runs/c07_fs_to_ss_stage100/checkpoint_final.pt",
                "runs/c07_prepared/eval_fs_to_ss_final.json",
            ),
        ]
        if fs_endpoint_fallback:
            endpoint_evals.append((
                "configs/c07_ss_tail_stage100.json",
                "runs/c07_ss_tail_stage100/checkpoint_final.pt",
                "runs/c07_prepared/eval_ss_tail_final.json",
            ))
        for config, checkpoint, output in endpoint_evals:
            write_status("running_endpoint_eval", checkpoint=checkpoint)
            evaluate(config, checkpoint, output)

        write_status("running_schedule_summary")
        run([str(ROOT / ".venv/bin/python"), "scripts/analyze_c07_schedules.py"])

    checkpoints = {
        "anchor_20000": "runs/c07_prepared/checkpoint_step_20000_dual_ff.pt",
        "sf_switch": str(records["sf"]["source_checkpoint"]),
        "fs_switch": str(records["fs"]["source_checkpoint"]),
        "sync_ss_20100": "runs/c07_ss_stage100/checkpoint_step_20100.pt",
        "sf_to_ss_20100": "runs/c07_sf_to_ss_stage100/checkpoint_step_20100.pt",
        "fs_to_ss_final": "runs/c07_fs_to_ss_stage100/checkpoint_final.pt",
    }
    if fs_endpoint_fallback:
        checkpoints["sync_ss_20200"] = "runs/c07_ss_tail_stage100/checkpoint_final.pt"
    for label, checkpoint in checkpoints.items():
        audit(label, checkpoint)

    write_status("aggregating_population_audits")
    run([str(ROOT / ".venv/bin/python"), "scripts/aggregate_c07_interaction_audits.py"])
    write_status("complete")


if __name__ == "__main__":
    args = parse_args()
    try:
        main(population_only=args.population_only)
    except Exception as error:
        write_status("failed", error=repr(error))
        raise
