#!/usr/bin/env python3
"""等待 FS pilot 完成，选择粗略 hindsight 稳定点，并串行运行两条 SS continuation。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch

from msa_lab.config import ExperimentConfig, assert_resume_compatible


ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "runs/c07_prepared"
STATUS = PREPARED / "sequential_queue_status.json"
MANIFEST = PREPARED / "sequential_continuation_manifest.json"
PILOT_DIRS = {name: ROOT / f"runs/c07_{name}_stage100" for name in ("ff", "sf", "fs")}
CONTINUATIONS = {
    "sf": ROOT / "runs/c07_sf_to_ss_stage100",
    "fs": ROOT / "runs/c07_fs_to_ss_stage100",
}
EXPECTED_FINAL_STEP = 20_100
POLL_SECONDS = 20
MIN_PERSISTENT_SAMPLES = 3


def write_status(state: str, **details: Any) -> None:
    payload = {"state": state, "updated_at_unix": time.time(), **details}
    STATUS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pilot_complete(run_dir: Path) -> bool:
    final = run_dir / "checkpoint_final.pt"
    rows = read_metrics(run_dir)
    if not final.exists() or not rows or int(rows[-1]["global_step"]) != EXPECTED_FINAL_STEP:
        return False
    payload = torch.load(final, map_location="cpu", weights_only=False, mmap=True)
    return int(payload["trainer_state"]["global_step"]) == EXPECTED_FINAL_STEP


def fs_process_alive() -> bool:
    result = subprocess.run(
        ["pgrep", "-f", "msa_lab.training.cli --config configs/c07_fs_stage100.json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def paired_gaps(candidate: str) -> list[tuple[int, float]]:
    ff_by_step = {
        int(row["global_step"]): float(row["loss"])
        for row in read_metrics(PILOT_DIRS["ff"])
    }
    result = []
    for row in read_metrics(PILOT_DIRS[candidate]):
        step = int(row["global_step"])
        if step in ff_by_step:
            result.append((step, float(row["loss"]) - ff_by_step[step]))
    return result


def select_hindsight_stable(candidate: str) -> dict[str, Any]:
    gaps = paired_gaps(candidate)
    if len(gaps) != 20 or gaps[-1][0] != EXPECTED_FINAL_STEP:
        raise RuntimeError(f"{candidate}: 需要完整的20点 paired pilot，实际为{len(gaps)}点")
    initial_shock = abs(gaps[0][1])
    tolerance = max(initial_shock * 0.5, 0.002)
    for index in range(1, len(gaps) - MIN_PERSISTENT_SAMPLES + 1):
        suffix_max = max(abs(gap) for _, gap in gaps[index:])
        if suffix_max <= tolerance:
            step = gaps[index][0]
            return {
                "selected_step": step,
                "criterion_satisfied": True,
                "initial_gap": gaps[0][1],
                "absolute_tolerance": tolerance,
                "selected_suffix_max_abs_gap": suffix_max,
                "rule": "earliest checkpoint whose remaining pilot abs paired gap stays <= max(half initial shock, 0.002)",
                "persistent_samples": len(gaps) - index,
            }
    return {
        "selected_step": gaps[-1][0],
        "criterion_satisfied": False,
        "initial_gap": gaps[0][1],
        "absolute_tolerance": tolerance,
        "selected_suffix_max_abs_gap": abs(gaps[-1][1]),
        "persistent_samples": 1,
        "rule": "fallback to pilot endpoint because persistent-halving rule with >=3 samples was not satisfied",
    }


def preserved_state_exact(actual: Any, expected: Any) -> bool:
    if isinstance(actual, torch.Tensor):
        return isinstance(expected, torch.Tensor) and torch.equal(actual, expected)
    if isinstance(actual, dict):
        return (
            isinstance(expected, dict)
            and actual.keys() == expected.keys()
            and all(preserved_state_exact(actual[key], expected[key]) for key in actual)
        )
    if isinstance(actual, (list, tuple)):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(preserved_state_exact(x, y) for x, y in zip(actual, expected))
        )
    return actual == expected


def prepare_continuation(source_mode: str, selection: dict[str, Any]) -> dict[str, Any]:
    step = int(selection["selected_step"])
    source = PILOT_DIRS[source_mode] / f"checkpoint_step_{step}.pt"
    output = PREPARED / f"checkpoint_step_{step}_{source_mode}_to_ss.pt"
    config_path = ROOT / f"configs/c07_{source_mode}_to_ss_stage100.json"
    run_dir = CONTINUATIONS[source_mode]
    if not source.exists():
        raise FileNotFoundError(source)
    if output.exists() or config_path.exists() or run_dir.exists():
        raise FileExistsError(f"拒绝覆盖既有 continuation 产物: {source_mode}")

    payload = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    old_config = ExperimentConfig.from_dict(payload["config"])
    checkpoint_config = replace(
        old_config,
        train=replace(old_config.train, main_modes=("sparse", "sparse")),
    )
    checkpoint_config.validate()
    intervention = deepcopy(payload)
    intervention["config"] = checkpoint_config.to_dict()
    intervention["intervention"] = {
        "name": f"c07_{source_mode}_to_ss_hindsight_switch",
        "source_checkpoint": str(source.relative_to(ROOT)),
        "source_checkpoint_sha256": sha256(source),
        "source_global_step": step,
        "changed_contract_fields": {
            "main_modes": [list(old_config.train.main_modes or ()), ["sparse", "sparse"]]
        },
        "selection": selection,
        "preserved_state": [
            "model", "optimizer", "scheduler", "scaler", "trainer_state",
            "rng_state", "data_generator_state",
        ],
    }
    torch.save(intervention, output)

    reloaded = torch.load(output, map_location="cpu", weights_only=False, mmap=True)
    for key in intervention["intervention"]["preserved_state"]:
        if not preserved_state_exact(reloaded[key], payload[key]):
            raise AssertionError(f"{source_mode}: {key} 未 exact 保留")

    run_config = replace(
        checkpoint_config,
        train=replace(
            checkpoint_config.train,
            steps=100,
            run_dir=str(run_dir.relative_to(ROOT)),
            resume_from=str(output.relative_to(ROOT)),
            log_every=5,
            checkpoint_every=5,
            eval_every=100,
            tensorboard=True,
        ),
    )
    run_config.validate()
    assert_resume_compatible(run_config, reloaded["config"])
    run_config.save(config_path)
    return {
        "source_mode": source_mode,
        "selection": selection,
        "source_checkpoint": str(source.relative_to(ROOT)),
        "intervention_checkpoint": str(output.relative_to(ROOT)),
        "intervention_sha256": sha256(output),
        "config": str(config_path.relative_to(ROOT)),
        "run_dir": str(run_dir.relative_to(ROOT)),
        "continuation_steps": 100,
        "preserved_state_exact": True,
    }


def run_training(record: dict[str, Any]) -> None:
    config = str(record["config"])
    write_status("running_continuation", active=config, record=record)
    subprocess.run(
        [str(ROOT / ".venv/bin/python"), "-m", "msa_lab.training.cli", "--config", config],
        cwd=ROOT,
        check=True,
    )
    run_dir = ROOT / str(record["run_dir"])
    if not (run_dir / "checkpoint_final.pt").exists():
        raise RuntimeError(f"continuation 未生成 final checkpoint: {run_dir}")


def main() -> None:
    write_status("waiting_for_fs_pilot", expected_final_step=EXPECTED_FINAL_STEP)
    while not pilot_complete(PILOT_DIRS["fs"]):
        if not fs_process_alive():
            raise RuntimeError("FS pilot 进程已退出，但完整 final checkpoint 尚未生成")
        time.sleep(POLL_SECONDS)

    write_status("preparing_continuations")
    selections = {name: select_hindsight_stable(name) for name in ("sf", "fs")}
    records = [prepare_continuation(name, selections[name]) for name in ("sf", "fs")]
    manifest = {
        "status": "prepared",
        "selection_scope": "hindsight coarse estimate, not globally optimal timing",
        "execution_order": ["sf_to_ss", "fs_to_ss"],
        "records": records,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for record in records:
        run_training(record)
    manifest["status"] = "complete"
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_status("complete", manifest=str(MANIFEST.relative_to(ROOT)))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        write_status("failed", error=repr(error))
        raise
