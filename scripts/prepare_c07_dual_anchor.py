"""合并 C06 的两个已训练 Index，生成 C07 双层 FF 共同起点；不启动训练。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from msa_lab.config import ExperimentConfig
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.training.parameter_groups import split_main_index_parameters


ROOT = Path(__file__).resolve().parents[1]
LAYER0_SOURCE = ROOT / "runs/c06_b2_msa_layer0_full_until_stopped/checkpoint_step_20000.pt"
LAYER1_SOURCE = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_20000.pt"
PREPARED_DIR = ROOT / "runs/c07_prepared"
OUTPUT = PREPARED_DIR / "checkpoint_step_20000_dual_ff.pt"
MANIFEST = PREPARED_DIR / "preparation_manifest.json"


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


def parameter_names_by_group(model: torch.nn.Module) -> list[list[str]]:
    main_parameters, index_parameters = split_main_index_parameters(model)  # type: ignore[arg-type]
    names_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    return [
        [names_by_id[id(parameter)] for parameter in main_parameters],
        [names_by_id[id(parameter)] for parameter in index_parameters],
    ]


def migrate_optimizer_state(
    source_state: dict[str, Any],
    source_names: list[list[str]],
    target_names: list[list[str]],
) -> tuple[dict[str, Any], set[str]]:
    if len(source_state["param_groups"]) != 2 or len(target_names) != 2:
        raise ValueError("C07 migration expects main/index optimizer groups")

    old_id_by_name: dict[str, int] = {}
    for group, names in zip(source_state["param_groups"], source_names):
        if len(group["params"]) != len(names):
            raise ValueError("source optimizer parameter order does not match model")
        old_id_by_name.update(zip(names, group["params"]))

    next_id = 0
    target_ids: list[list[int]] = []
    for names in target_names:
        ids = list(range(next_id, next_id + len(names)))
        target_ids.append(ids)
        next_id += len(names)

    migrated_state: dict[int, Any] = {}
    preserved_names: set[str] = set()
    for names, ids in zip(target_names, target_ids):
        for name, target_id in zip(names, ids):
            old_id = old_id_by_name.get(name)
            if old_id is not None and old_id in source_state["state"]:
                migrated_state[target_id] = deepcopy(source_state["state"][old_id])
                preserved_names.add(name)

    migrated_groups = []
    for source_group, ids in zip(source_state["param_groups"], target_ids):
        group = deepcopy(source_group)
        group["params"] = ids
        migrated_groups.append(group)
    return {"state": migrated_state, "param_groups": migrated_groups}, preserved_names


def main() -> None:
    for path in (LAYER0_SOURCE, LAYER1_SOURCE):
        if not path.exists():
            raise FileNotFoundError(f"缺少 C07 source checkpoint: {path}")
    if OUTPUT.exists() or MANIFEST.exists():
        raise FileExistsError("C07 prepared artifact 已存在；拒绝静默覆盖")

    layer0 = torch.load(LAYER0_SOURCE, map_location="cpu", weights_only=False, mmap=True)
    layer1 = torch.load(LAYER1_SOURCE, map_location="cpu", weights_only=False, mmap=True)
    layer0_config = ExperimentConfig.from_dict(layer0["config"])
    layer1_config = ExperimentConfig.from_dict(layer1["config"])
    if layer0["trainer_state"]["global_step"] != layer1["trainer_state"]["global_step"]:
        raise ValueError("两个 Index source 不在同一 global step")
    if layer0_config.model.msa_layer_id != 0 or layer1_config.model.msa_layer_id != 1:
        raise ValueError("C07 source layer ownership 不符合预期")

    dual_model_config = replace(
        layer1_config.model,
        msa_layer_id=None,
        msa_layer_ids=(0, 1),
    )
    dual_train_config = replace(
        layer1_config.train,
        main_mode_policy="fixed_per_layer",
        main_modes=("full", "full"),
    )
    dual_config = replace(
        layer1_config,
        model=dual_model_config,
        train=dual_train_config,
    )
    dual_config.validate()

    source_model = build_model_from_dense_anchor(layer1_config.model, seed=layer1_config.train.seed)
    source_model.load_state_dict(layer1["model"])
    dual_model = build_model_from_dense_anchor(dual_model_config, seed=layer1_config.train.seed)
    dual_state = dual_model.state_dict()
    for name, value in layer1["model"].items():
        dual_state[name] = value
    transplanted_names = {
        "blocks.0.attn.q_idx_proj.weight",
        "blocks.0.attn.k_idx_proj.weight",
    }
    for name in transplanted_names:
        dual_state[name] = layer0["model"][name]
    dual_model.load_state_dict(dual_state)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(7_007)
    input_ids = torch.randint(
        0,
        dual_model_config.vocab_size,
        (2, dual_model_config.max_seq_len),
        generator=generator,
    )
    with torch.no_grad():
        source_logits = source_model(input_ids, main_mode="full").logits
        dual_logits = dual_model(input_ids, main_modes=("full", "full")).logits
    torch.testing.assert_close(dual_logits, source_logits)
    ff_max_abs_diff = float((dual_logits - source_logits).abs().max())

    source_names = parameter_names_by_group(source_model)
    target_names = parameter_names_by_group(dual_model)
    migrated_optimizer, preserved_optimizer_names = migrate_optimizer_state(
        layer1["optimizer"],
        source_names,
        target_names,
    )
    expected_preserved_names = set(source_names[0] + source_names[1])
    if preserved_optimizer_names != expected_preserved_names:
        raise AssertionError("未完整保留 layer1 authority 的 optimizer state")
    if any(name in preserved_optimizer_names for name in transplanted_names):
        raise AssertionError("新增 layer0 Index 不应继承另一条 trajectory 的 Adam state")

    payload = deepcopy(layer1)
    payload["model"] = dual_model.state_dict()
    payload["optimizer"] = migrated_optimizer
    payload["config"] = dual_config.to_dict()
    payload["intervention"] = {
        "name": "c07_dual_msa_anchor",
        "main_and_training_state_authority": str(LAYER1_SOURCE.relative_to(ROOT)),
        "layer0_index_weight_source": str(LAYER0_SOURCE.relative_to(ROOT)),
        "transplanted_model_keys": sorted(transplanted_names),
        "new_optimizer_state": "layer0 Index state intentionally absent",
        "first_execution_modes": ["full", "full"],
    }

    PREPARED_DIR.mkdir(parents=True, exist_ok=False)
    torch.save(payload, OUTPUT)
    reloaded = torch.load(OUTPUT, map_location="cpu", weights_only=False, mmap=True)
    for key in ("scheduler", "scaler", "trainer_state", "rng_state", "data_generator_state"):
        if not nested_exact(reloaded[key], layer1[key]):
            raise AssertionError(f"{key} 未 exact 保留")
    for name, value in layer1["model"].items():
        if name not in transplanted_names and not torch.equal(reloaded["model"][name], value):
            raise AssertionError(f"layer1 authority model tensor 未 exact 保留: {name}")

    manifest = {
        "status": "prepared_not_started",
        "layer1_authority_checkpoint": str(LAYER1_SOURCE.relative_to(ROOT)),
        "layer1_authority_sha256": file_sha256(LAYER1_SOURCE),
        "layer0_index_checkpoint": str(LAYER0_SOURCE.relative_to(ROOT)),
        "layer0_index_sha256": file_sha256(LAYER0_SOURCE),
        "dual_checkpoint": str(OUTPUT.relative_to(ROOT)),
        "dual_checkpoint_sha256": file_sha256(OUTPUT),
        "source_global_step": int(layer1["trainer_state"]["global_step"]),
        "ff_max_abs_logit_diff": ff_max_abs_diff,
        "optimizer_state": {
            "preserved_parameter_count": len(preserved_optimizer_names),
            "layer0_index_state_is_empty": True,
            "group_names": [group["name"] for group in migrated_optimizer["param_groups"]],
        },
        "verified": {
            "ff_logit_parity": True,
            "layer1_model_authority_preserved": True,
            "layer1_optimizer_state_preserved_by_parameter_name": True,
            "scheduler_scaler_trainer_rng_data_preserved_exact": True,
        },
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
