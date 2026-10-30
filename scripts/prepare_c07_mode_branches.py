"""从 C07 双层 FF anchor 生成 FS/SF/SS 显式 mode-intervention checkpoints。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from msa_lab.config import ExperimentConfig, assert_resume_compatible


ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = ROOT / "runs/c07_prepared"
SOURCE = PREPARED_DIR / "checkpoint_step_20000_dual_ff.pt"
MANIFEST = PREPARED_DIR / "mode_branch_manifest.json"
MODES = {
    "fs": ("full", "sparse"),
    "sf": ("sparse", "full"),
    "ss": ("sparse", "sparse"),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nested_exact(actual: Any, expected: Any) -> bool:
    if isinstance(actual, torch.Tensor):
        return isinstance(expected, torch.Tensor) and torch.equal(actual, expected)
    if isinstance(actual, dict):
        return (
            isinstance(expected, dict)
            and actual.keys() == expected.keys()
            and all(nested_exact(actual[key], expected[key]) for key in actual)
        )
    if isinstance(actual, (list, tuple)):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(nested_exact(x, y) for x, y in zip(actual, expected))
        )
    return actual == expected


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"缺少 dual FF anchor: {SOURCE}")
    if MANIFEST.exists():
        raise FileExistsError("C07 mode branch manifest 已存在；拒绝静默覆盖")

    source = torch.load(SOURCE, map_location="cpu", weights_only=False, mmap=True)
    source_config = ExperimentConfig.from_dict(source["config"])
    records: dict[str, Any] = {}
    preserved_keys = (
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "trainer_state",
        "rng_state",
        "data_generator_state",
    )
    for name, modes in MODES.items():
        output = PREPARED_DIR / f"checkpoint_step_20000_dual_{name}.pt"
        if output.exists():
            raise FileExistsError(f"C07 branch checkpoint 已存在: {output}")
        branch_config = replace(
            source_config,
            train=replace(source_config.train, main_modes=modes),
        )
        branch_config.validate()
        payload = deepcopy(source)
        payload["config"] = branch_config.to_dict()
        payload["intervention"] = {
            "name": f"c07_ff_to_{name}_mode_switch",
            "source_checkpoint": str(SOURCE.relative_to(ROOT)),
            "source_checkpoint_sha256": file_sha256(SOURCE),
            "source_global_step": int(source["trainer_state"]["global_step"]),
            "changed_contract_fields": {"main_modes": [["full", "full"], list(modes)]},
            "preserved_state": list(preserved_keys),
        }
        torch.save(payload, output)
        reloaded = torch.load(output, map_location="cpu", weights_only=False, mmap=True)
        for key in preserved_keys:
            if not nested_exact(reloaded[key], source[key]):
                raise AssertionError(f"{name}: {key} 未 exact 保留")
        records[name] = {
            "modes": list(modes),
            "checkpoint": str(output.relative_to(ROOT)),
            "sha256": file_sha256(output),
            "preserved_state_exact": True,
        }

    for name in ("ff", *MODES):
        config_path = ROOT / f"configs/c07_{name}_stage100.json"
        config = ExperimentConfig.load(config_path)
        checkpoint = SOURCE if name == "ff" else ROOT / records[name]["checkpoint"]
        checkpoint_payload = torch.load(
            checkpoint, map_location="cpu", weights_only=False, mmap=True
        )
        assert_resume_compatible(config, checkpoint_payload["config"])

    manifest = {
        "status": "prepared_not_started",
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_sha256": file_sha256(SOURCE),
        "source_global_step": int(source["trainer_state"]["global_step"]),
        "branches": records,
        "configs_verified": True,
        "formal_runs_started": False,
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
