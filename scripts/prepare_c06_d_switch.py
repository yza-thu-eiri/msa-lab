"""准备 C06-D FULL/SPARSE 分叉，不启动训练。"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from msa_lab.config import ExperimentConfig, assert_resume_compatible


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_20000.pt"
PREPARED_DIR = ROOT / "runs/c06_d_prepared"
SPARSE_CHECKPOINT = PREPARED_DIR / "checkpoint_step_20000_sparse_intervention.pt"
MANIFEST = PREPARED_DIR / "preparation_manifest.json"
FULL_CONFIG = ROOT / "configs/c06_d_layer1_full_control_stage100.json"
SPARSE_CONFIG = ROOT / "configs/c06_d_layer1_sparse_switch_stage100.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_nested_exact(actual: Any, expected: Any, path: str) -> None:
    if isinstance(actual, torch.Tensor):
        if not isinstance(expected, torch.Tensor) or not torch.equal(actual, expected):
            raise AssertionError(f"{path} tensor 不一致")
        return
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{path} dict keys 不一致")
        for key in actual:
            assert_nested_exact(actual[key], expected[key], f"{path}.{key}")
        return
    if isinstance(actual, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError(f"{path} sequence 不一致")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            assert_nested_exact(actual_item, expected_item, f"{path}[{index}]")
        return
    if actual != expected:
        raise AssertionError(f"{path} value 不一致")


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"缺少 source checkpoint: {SOURCE}")

    source_sha256 = file_sha256(SOURCE)
    source = torch.load(SOURCE, map_location="cpu", weights_only=False, mmap=True)
    if source.get("schema_version") != 2:
        raise ValueError("source checkpoint schema 不是 v2")

    source_config = ExperimentConfig.from_dict(source["config"])
    source_step = int(source["trainer_state"]["global_step"])
    if source_step != 20_000:
        raise ValueError(f"C06-D source 必须是 step 20000，实际为 {source_step}")
    if source_config.train.main_mode_policy != "full_only":
        raise ValueError("C06-D source 必须来自 full_only run")

    sparse_train = replace(
        source_config.train,
        main_mode_policy="scheduled",
        warmup_steps=source_step,
    )
    sparse_config_in_checkpoint = replace(source_config, train=sparse_train)

    sparse_payload = dict(source)
    sparse_payload["config"] = sparse_config_in_checkpoint.to_dict()
    sparse_payload["intervention"] = {
        "name": "c06_d_full_to_sparse_policy_switch",
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_checkpoint_sha256": source_sha256,
        "source_global_step": source_step,
        "changed_contract_fields": {
            "main_mode_policy": ["full_only", "scheduled"],
            "warmup_steps": [0, source_step],
        },
        "preserved_state": [
            "model",
            "optimizer",
            "scheduler",
            "scaler",
            "trainer_state",
            "rng_state",
            "data_generator_state",
        ],
        "first_resumed_mode": "sparse",
        "selection_policy": "frozen forced-local Reference",
    }

    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(sparse_payload, SPARSE_CHECKPOINT)
    reloaded = torch.load(
        SPARSE_CHECKPOINT,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    for key in (
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "trainer_state",
        "rng_state",
        "data_generator_state",
    ):
        assert_nested_exact(reloaded[key], source[key], key)

    full_config = ExperimentConfig.load(FULL_CONFIG)
    sparse_config = ExperimentConfig.load(SPARSE_CONFIG)
    assert_resume_compatible(full_config, source["config"])
    assert_resume_compatible(sparse_config, reloaded["config"])
    if full_config.train.run_dir == sparse_config.train.run_dir:
        raise ValueError("FULL/SPARSE run_dir 必须独立")
    if full_config.train.resume_from != str(SOURCE.relative_to(ROOT)):
        raise ValueError("FULL config 没有指向冻结 source")
    if sparse_config.train.resume_from != str(SPARSE_CHECKPOINT.relative_to(ROOT)):
        raise ValueError("SPARSE config 没有指向 intervention checkpoint")

    manifest = {
        "status": "prepared_not_started",
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_checkpoint_sha256": source_sha256,
        "source_global_step": source_step,
        "source_tokens_seen": int(source["trainer_state"]["tokens_seen"]),
        "sparse_intervention_checkpoint": str(SPARSE_CHECKPOINT.relative_to(ROOT)),
        "sparse_intervention_checkpoint_sha256": file_sha256(SPARSE_CHECKPOINT),
        "full_config": str(FULL_CONFIG.relative_to(ROOT)),
        "sparse_config": str(SPARSE_CONFIG.relative_to(ROOT)),
        "formal_runs_started": False,
        "verified": {
            "preserved_training_state_exact": True,
            "full_resume_contract": True,
            "sparse_resume_contract": True,
            "independent_run_dirs": True,
        },
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
