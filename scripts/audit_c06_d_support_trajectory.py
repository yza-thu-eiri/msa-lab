"""在固定 probe 上审计 C06-D checkpoint 序列的 support 切换轨迹。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import torch

from audit_c06_d_switch_checkpoint import (
    DEFAULT_BASELINE,
    autocast_context,
    boundary_summary,
    fp32_index_selection,
    load_model,
    selected_attention,
    tensor_sha256,
)
from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATTERN = re.compile(r"checkpoint_step_(\d+)\.pt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-run-dir", required=True)
    parser.add_argument("--sparse-run-dir", required=True)
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE.relative_to(ROOT)))
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv-output", required=True)
    parser.add_argument("--tensorboard-dir")
    parser.add_argument("--device")
    return parser.parse_args()


def checkpoint_sequence(run_dir: Path) -> list[tuple[int, Path]]:
    result: list[tuple[int, Path]] = []
    for path in run_dir.glob("checkpoint_step_*.pt"):
        match = CHECKPOINT_PATTERN.search(path.name)
        if match is not None:
            result.append((int(match.group(1)), path))
    result.sort()
    if not result:
        raise ValueError(f"没有找到 trajectory checkpoint: {run_dir}")
    return result


def fixed_probe_batch(config: ExperimentConfig) -> tuple[torch.Tensor, torch.Tensor]:
    corpus_path = ROOT / str(config.train.corpus_path)
    text = load_tiny_shakespeare_text(corpus_path)
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text),
        train_fraction=config.train.train_fraction,
    )
    return next(
        iter_validation_batches(
            valid_ids,
            batch_size=config.train.batch_size,
            seq_len=config.train.seq_len,
        )
    )


def probe_support(
    checkpoint: Path,
    input_ids_cpu: torch.Tensor,
    labels_cpu: torch.Tensor,
    device_override: str | None,
) -> tuple[ExperimentConfig, torch.Tensor, dict[str, object]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = ExperimentConfig.from_dict(payload["config"])
    device = torch.device(device_override or config.train.device)
    model = load_model(payload, config, device)
    layer_id = config.model.msa_layer_id
    if layer_id is None:
        raise ValueError("support trajectory 要求一个 MSA layer")
    attention = selected_attention(model, layer_id)
    captured_inputs: list[torch.Tensor] = []

    def capture_input(_module, module_args) -> None:
        captured_inputs.append(module_args[0].detach())

    hook = attention.register_forward_pre_hook(capture_input)
    input_ids = input_ids_cpu.to(device)
    labels = labels_cpu.to(device)
    try:
        with torch.no_grad(), autocast_context(device, config.train.dtype):
            output = model(
                input_ids,
                labels,
                main_mode="sparse",
                return_aux=True,
            )
    finally:
        hook.remove()
    if len(captured_inputs) != 1:
        raise AssertionError("fixed probe 未捕获到唯一 MSA layer input")
    prefix = f"layer_{layer_id}"
    bf16_midx = output.aux[f"{prefix}.midx"]
    block_ids = output.aux[f"{prefix}.block_ids"]
    fp32_midx, fp32_ids = fp32_index_selection(attention, captured_inputs[0])
    active_positions = (
        torch.arange(config.train.seq_len, device=device)
        // config.model.msa_block_size
        + 1
        > config.model.msa_top_k
    )
    active = active_positions[None, :, None].expand(block_ids.shape[:-1])
    precision_changed = (block_ids != fp32_ids).any(dim=-1)
    metrics: dict[str, object] = {
        "global_step": int(payload["trainer_state"]["global_step"]),
        "tokens_seen": int(payload["trainer_state"]["tokens_seen"]),
        "phase": payload["trainer_state"]["phase"],
        "bf16_fp32_support_disagreement_rate": float(
            precision_changed[active].float().mean().cpu()
        ),
        "bf16_boundary_margin": boundary_summary(
            bf16_midx,
            block_size=config.model.msa_block_size,
            top_k=config.model.msa_top_k,
        ),
        "fp32_boundary_margin": boundary_summary(
            fp32_midx,
            block_size=config.model.msa_block_size,
            top_k=config.model.msa_top_k,
        ),
    }
    support = block_ids.detach().cpu()
    del model, payload, output, bf16_midx, fp32_midx, fp32_ids
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return config, support, metrics


def same_support(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.shape != right.shape:
        raise ValueError("support shape 不一致")
    return (left == right).all(dim=-1)


def audit_branch(
    name: str,
    checkpoints: list[tuple[int, Path]],
    baseline_support: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    baseline_config: ExperimentConfig,
    device_override: str | None,
) -> tuple[list[dict[str, object]], dict[str, torch.Tensor]]:
    block_size = baseline_config.model.msa_block_size
    top_k = baseline_config.model.msa_top_k
    sequence_length = baseline_support.shape[1]
    active_positions = torch.arange(sequence_length) // block_size + 1 > top_k
    active = active_positions[None, :, None].expand(baseline_support.shape[:-1])
    active_rows = int(active.sum())
    transition_counts = torch.zeros(baseline_support.shape[:-1], dtype=torch.int32)
    aba_counts = torch.zeros_like(transition_counts)
    baseline_return_counts = torch.zeros_like(transition_counts)
    previous = baseline_support
    previous_previous: torch.Tensor | None = None
    records: list[dict[str, object]] = []

    for expected_step, checkpoint in checkpoints:
        config, current, metrics = probe_support(
            checkpoint,
            input_ids,
            labels,
            device_override,
        )
        if config.model != baseline_config.model:
            raise ValueError(f"{name} checkpoint model config 与 baseline 不一致")
        if metrics["global_step"] != expected_step:
            raise ValueError(f"{checkpoint} 文件名 step 与 trainer_state 不一致")
        changed_from_baseline = ~same_support(current, baseline_support)
        changed_from_previous = ~same_support(current, previous)
        transition_counts += changed_from_previous.to(torch.int32)
        if previous_previous is None:
            aba = torch.zeros_like(changed_from_previous)
        else:
            aba = same_support(current, previous_previous) & changed_from_previous
        returned_to_baseline = same_support(current, baseline_support) & (
            ~same_support(previous, baseline_support)
        )
        aba_counts += aba.to(torch.int32)
        baseline_return_counts += returned_to_baseline.to(torch.int32)
        active_transition_counts = transition_counts[active]
        active_aba_counts = aba_counts[active]
        active_baseline_return_counts = baseline_return_counts[active]
        record = {
            "branch": name,
            **metrics,
            "active_rows": active_rows,
            "support_churn_from_step20000": float(
                changed_from_baseline[active].float().mean()
            ),
            "adjacent_support_churn": float(
                changed_from_previous[active].float().mean()
            ),
            "aba_flip_back_rate": float(aba[active].float().mean()),
            "return_to_baseline_rate": float(
                returned_to_baseline[active].float().mean()
            ),
            "rows_with_2plus_transitions_rate": float(
                (active_transition_counts >= 2).float().mean()
            ),
            "cumulative_rows_with_any_aba_rate": float(
                (active_aba_counts >= 1).float().mean()
            ),
            "cumulative_aba_events_per_row": float(active_aba_counts.float().mean()),
            "cumulative_rows_returned_to_baseline_rate": float(
                (active_baseline_return_counts >= 1).float().mean()
            ),
            "mean_transitions_per_row": float(active_transition_counts.float().mean()),
            "max_transitions_per_row": int(active_transition_counts.max()),
        }
        records.append(record)
        previous_previous = previous
        previous = current
    return records, {
        "transitions": transition_counts[active],
        "aba": aba_counts[active],
        "baseline_returns": baseline_return_counts[active],
    }


def main() -> None:
    args = parse_args()
    full_run_dir = (ROOT / args.full_run_dir).resolve()
    sparse_run_dir = (ROOT / args.sparse_run_dir).resolve()
    baseline = (ROOT / args.baseline).resolve()
    output_path = (ROOT / args.output).resolve()
    csv_path = (ROOT / args.csv_output).resolve()

    baseline_payload = torch.load(baseline, map_location="cpu", weights_only=False, mmap=True)
    baseline_config = ExperimentConfig.from_dict(baseline_payload["config"])
    input_ids, labels = fixed_probe_batch(baseline_config)
    _, baseline_support, baseline_metrics = probe_support(
        baseline,
        input_ids,
        labels,
        args.device,
    )
    full_checkpoints = checkpoint_sequence(full_run_dir)
    sparse_checkpoints = checkpoint_sequence(sparse_run_dir)
    full_steps = [step for step, _ in full_checkpoints]
    sparse_steps = [step for step, _ in sparse_checkpoints]
    if full_steps != sparse_steps:
        raise ValueError("FULL/SPARSE trajectory checkpoint steps 不一致")

    full_records, full_counts = audit_branch(
        "full",
        full_checkpoints,
        baseline_support,
        input_ids,
        labels,
        baseline_config,
        args.device,
    )
    sparse_records, sparse_counts = audit_branch(
        "sparse",
        sparse_checkpoints,
        baseline_support,
        input_ids,
        labels,
        baseline_config,
        args.device,
    )
    result = {
        "baseline_checkpoint": str(baseline.relative_to(ROOT)),
        "baseline_global_step": int(baseline_payload["trainer_state"]["global_step"]),
        "fixed_probe": {
            "input_ids_sha256": tensor_sha256(input_ids),
            "labels_sha256": tensor_sha256(labels),
            "active_rows": int(full_records[0]["active_rows"]),
            "support_definition": "每个 [batch, query, Hkv] row 由 canonical block_ids 表示的选中 block 集合",
        },
        "baseline_precision": baseline_metrics,
        "steps": full_steps,
        "branches": {"full": full_records, "sparse": sparse_records},
        "final_transition_distribution": {
            "full": {
                "mean_transitions_per_row": float(full_counts["transitions"].float().mean()),
                "max_transitions_per_row": int(full_counts["transitions"].max()),
                "rows_with_2plus_transitions_rate": float((full_counts["transitions"] >= 2).float().mean()),
                "rows_with_any_aba_rate": float((full_counts["aba"] >= 1).float().mean()),
                "aba_events_per_row": float(full_counts["aba"].float().mean()),
                "rows_ever_returned_to_baseline_rate": float((full_counts["baseline_returns"] >= 1).float().mean()),
            },
            "sparse": {
                "mean_transitions_per_row": float(sparse_counts["transitions"].float().mean()),
                "max_transitions_per_row": int(sparse_counts["transitions"].max()),
                "rows_with_2plus_transitions_rate": float((sparse_counts["transitions"] >= 2).float().mean()),
                "rows_with_any_aba_rate": float((sparse_counts["aba"] >= 1).float().mean()),
                "aba_events_per_row": float(sparse_counts["aba"].float().mean()),
                "rows_ever_returned_to_baseline_rate": float((sparse_counts["baseline_returns"] >= 1).float().mean()),
            },
        },
        "interpretation_boundary": {
            "endpoint_churn": "相对 step-20k support 是否不同，不等于震荡",
            "adjacent_churn": "相邻 5-step checkpoint 间 support 是否变化",
            "aba_flip_back": "当前 support 等于前前点且不同于前一点，即 A→B→A",
            "transition_count": "每个 fixed-probe row 在全部相邻时间点发生 support 变化的次数",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    flat_records = full_records + sparse_records
    scalar_fields = [
        "branch",
        "global_step",
        "tokens_seen",
        "phase",
        "active_rows",
        "support_churn_from_step20000",
        "adjacent_support_churn",
        "aba_flip_back_rate",
        "return_to_baseline_rate",
        "rows_with_2plus_transitions_rate",
        "cumulative_rows_with_any_aba_rate",
        "cumulative_aba_events_per_row",
        "cumulative_rows_returned_to_baseline_rate",
        "mean_transitions_per_row",
        "max_transitions_per_row",
        "bf16_fp32_support_disagreement_rate",
        "bf16_boundary_margin_p10",
        "fp32_boundary_margin_p10",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_fields)
        writer.writeheader()
        for record in flat_records:
            row = {key: record.get(key) for key in scalar_fields}
            row["bf16_boundary_margin_p10"] = record["bf16_boundary_margin"]["p10"]
            row["fp32_boundary_margin_p10"] = record["fp32_boundary_margin"]["p10"]
            writer.writerow(row)

    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter

        tb_root = (ROOT / args.tensorboard_dir).resolve()
        for name, records in (("full", full_records), ("sparse", sparse_records)):
            writer = SummaryWriter(log_dir=str(tb_root / name))
            for record in records:
                step = int(record["global_step"])
                writer.add_scalar("10_support/churn_from_step20000", record["support_churn_from_step20000"], step)
                writer.add_scalar("10_support/adjacent_churn", record["adjacent_support_churn"], step)
                writer.add_scalar("10_support/aba_flip_back_rate", record["aba_flip_back_rate"], step)
                writer.add_scalar("10_support/return_to_baseline_rate", record["return_to_baseline_rate"], step)
                writer.add_scalar("10_support/rows_with_2plus_transitions", record["rows_with_2plus_transitions_rate"], step)
                writer.add_scalar("10_support/cumulative_rows_with_any_aba", record["cumulative_rows_with_any_aba_rate"], step)
                writer.add_scalar("10_support/cumulative_aba_events_per_row", record["cumulative_aba_events_per_row"], step)
                writer.add_scalar("10_support/cumulative_rows_returned_to_baseline", record["cumulative_rows_returned_to_baseline_rate"], step)
                writer.add_scalar("10_support/mean_transitions_per_row", record["mean_transitions_per_row"], step)
                writer.add_scalar("10_support/bf16_fp32_disagreement", record["bf16_fp32_support_disagreement_rate"], step)
                writer.add_scalar("10_support/bf16_boundary_margin_p10", record["bf16_boundary_margin"]["p10"], step)
            writer.close()

    print(json.dumps({
        "steps": full_steps,
        "full_final": full_records[-1],
        "sparse_final": sparse_records[-1],
        "output": str(output_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
