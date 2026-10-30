#!/usr/bin/env python3
"""导出 layer1-50k 每个 sparse-active token 的 FULL/SPARSE 传播数据。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.reference.routing_diagnostics import routing_attention_mass_rows_gqa


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
CHECKPOINT = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"
CSV_PATH = AUDIT_DIR / "layer1_step50000_token_effects.csv"
SUMMARY_PATH = AUDIT_DIR / "layer1_step50000_token_effects_summary.json"


def autocast_context(device: torch.device, dtype_name: str):
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(dtype_name)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def token_vector_metrics(
    full: torch.Tensor,
    sparse: torch.Tensor,
    active_tokens: torch.Tensor,
) -> dict[str, torch.Tensor]:
    full = full.float()[active_tokens]
    sparse = sparse.float()[active_tokens]
    delta = sparse - full
    full_rms = full.square().mean(dim=-1).sqrt()
    delta_rms = delta.square().mean(dim=-1).sqrt()
    return {
        "full_rms": full_rms,
        "delta_rms": delta_rms,
        "relative_rms": delta_rms / full_rms.clamp_min(1e-12),
    }


def average_ranks(values: np.ndarray) -> np.ndarray:
    """NumPy-only average ranks，供 tie-aware Spearman correlation 使用。"""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)
    start = 0
    while start < values.shape[0]:
        end = start + 1
        while end < values.shape[0] and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def correlation_matrix(
    columns: dict[str, np.ndarray],
    *,
    rank: bool,
) -> dict[str, dict[str, float]]:
    names = tuple(columns)
    matrix_values = [
        average_ranks(columns[name]) if rank else columns[name]
        for name in names
    ]
    matrix = np.corrcoef(np.stack(matrix_values, axis=0))
    return {
        row_name: {
            column_name: float(matrix[row_index, column_index])
            for column_index, column_name in enumerate(names)
        }
        for row_index, row_name in enumerate(names)
    }


def numeric_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p01": float(np.quantile(values, 0.01)),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("token-level 历史审计要求 CUDA")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    layer_id = cfg.model.msa_layer_id
    if layer_id != cfg.model.n_layers - 1:
        raise ValueError("本审计要求 MSA 是最后一个 Transformer block")

    text = load_tiny_shakespeare_text(ROOT / str(cfg.train.corpus_path))
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text),
        train_fraction=cfg.train.train_fraction,
    )
    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    block = model.blocks[layer_id]
    attention = block.attn

    captures: dict[str, torch.Tensor] = {}
    phase = ""

    def save(name: str, value: torch.Tensor) -> None:
        captures[f"{phase}.{name}"] = value.detach()

    handles = [
        attention.q_proj.register_forward_hook(
            lambda _module, _inputs, output: save("q", output)
        ),
        attention.k_proj.register_forward_hook(
            lambda _module, _inputs, output: save("k", output)
        ),
        attention.o_proj.register_forward_hook(
            lambda _module, _inputs, output: save("attention_output", output)
        ),
        block.register_forward_hook(
            lambda _module, _inputs, output: save("block_output", output[0])
        ),
        model.final_norm.register_forward_hook(
            lambda _module, _inputs, output: save("final_norm_output", output)
        ),
    ]

    columns: dict[str, list[torch.Tensor]] = {}

    def append(name: str, value: torch.Tensor) -> None:
        columns.setdefault(name, []).append(value.detach().cpu())

    positions = torch.arange(cfg.train.seq_len, device=device)
    active_position = (
        positions // cfg.model.msa_block_size + 1 > cfg.model.msa_top_k
    )
    first_window = 0

    try:
        with torch.no_grad():
            for input_ids, labels in iter_validation_batches(
                valid_ids,
                batch_size=cfg.train.batch_size,
                seq_len=cfg.train.seq_len,
            ):
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                batch_size, sequence_length = input_ids.shape
                active_tokens = active_position[None, :].expand(batch_size, -1)

                phase = "full"
                with autocast_context(device, cfg.train.dtype):
                    full = model(input_ids, labels, main_mode="full", return_aux=True)
                phase = "sparse"
                with autocast_context(device, cfg.train.dtype):
                    sparse = model(input_ids, labels, main_mode="sparse", return_aux=True)

                prefix = f"layer_{layer_id}"
                full_block_ids = full.aux[f"{prefix}.block_ids"]
                sparse_block_ids = sparse.aux[f"{prefix}.block_ids"]
                if not torch.equal(full_block_ids, sparse_block_ids):
                    raise RuntimeError("FULL diagnostics 与 SPARSE selection 不一致")

                hq = cfg.model.n_q_heads
                hkv = cfg.model.n_kv_heads
                head_dim = cfg.model.d_model // hq
                q = captures["full.q"].view(batch_size, sequence_length, hq, head_dim)
                k = captures["full.k"].view(batch_size, sequence_length, hkv, head_dim)
                coverage, coverage_active = routing_attention_mass_rows_gqa(
                    q,
                    k,
                    full_block_ids,
                    block_size=cfg.model.msa_block_size,
                )
                expected_coverage_active = active_tokens.unsqueeze(-1).expand(-1, -1, hkv)
                if not torch.equal(coverage_active, expected_coverage_active):
                    raise RuntimeError("Coverage 与 token sparse-active mask 不一致")
                mass_loss_by_group = (1.0 - coverage)[active_tokens]

                window_ids = torch.arange(
                    first_window,
                    first_window + batch_size,
                    device=device,
                )[:, None].expand(-1, sequence_length)
                query_positions = positions[None, :].expand(batch_size, -1)
                append("validation_window", window_ids[active_tokens])
                append("query_position", query_positions[active_tokens])
                append(
                    "validation_input_offset",
                    (window_ids * sequence_length + query_positions)[active_tokens],
                )
                append("input_token_id", input_ids[active_tokens])
                append("target_token_id", labels[active_tokens])

                for group in range(hkv):
                    append(
                        f"attention_mass_loss_group_{group}",
                        mass_loss_by_group[:, group],
                    )
                    for slot in range(cfg.model.msa_top_k):
                        append(
                            f"selected_block_group_{group}_slot_{slot}",
                            full_block_ids[active_tokens][:, group, slot],
                        )
                append("attention_mass_loss_mean", mass_loss_by_group.mean(dim=-1))
                append("attention_mass_loss_max", mass_loss_by_group.max(dim=-1).values)

                for node in ("attention_output", "block_output", "final_norm_output"):
                    metrics = token_vector_metrics(
                        captures[f"full.{node}"],
                        captures[f"sparse.{node}"],
                        active_tokens,
                    )
                    for metric_name, value in metrics.items():
                        append(f"{node}_{metric_name}", value)

                full_logits = full.logits.float()
                sparse_logits = sparse.logits.float()
                centered_full = full_logits - full_logits.mean(dim=-1, keepdim=True)
                centered_sparse = sparse_logits - sparse_logits.mean(dim=-1, keepdim=True)
                logit_metrics = token_vector_metrics(
                    centered_full,
                    centered_sparse,
                    active_tokens,
                )
                for metric_name, value in logit_metrics.items():
                    append(f"centered_logits_{metric_name}", value)

                full_log_probability = F.log_softmax(full_logits, dim=-1)
                sparse_log_probability = F.log_softmax(sparse_logits, dim=-1)
                full_probability = full_log_probability.exp()
                output_kl = (
                    full_probability * (full_log_probability - sparse_log_probability)
                ).sum(dim=-1)
                append("output_kl_full_to_sparse", output_kl[active_tokens])

                target = labels.unsqueeze(-1)
                full_true_logp = full_log_probability.gather(-1, target).squeeze(-1)
                sparse_true_logp = sparse_log_probability.gather(-1, target).squeeze(-1)
                target_logit_delta = (
                    sparse_logits.gather(-1, target) - full_logits.gather(-1, target)
                ).squeeze(-1)
                logsumexp_delta = torch.logsumexp(sparse_logits, dim=-1) - torch.logsumexp(
                    full_logits,
                    dim=-1,
                )
                token_ntp_gap = full_true_logp - sparse_true_logp
                append("full_true_token_probability", full_true_logp[active_tokens].exp())
                append("sparse_true_token_probability", sparse_true_logp[active_tokens].exp())
                append(
                    "true_token_probability_delta",
                    (sparse_true_logp.exp() - full_true_logp.exp())[active_tokens],
                )
                append("target_logit_delta", target_logit_delta[active_tokens])
                append("logsumexp_delta", logsumexp_delta[active_tokens])
                append("token_ntp_gap", token_ntp_gap[active_tokens])

                full_top1 = full_logits.argmax(dim=-1)
                sparse_top1 = sparse_logits.argmax(dim=-1)
                full_correct = full_top1 == labels
                sparse_correct = sparse_top1 == labels
                category = torch.full_like(labels, 3)
                category[full_correct & sparse_correct] = 0
                category[full_correct & ~sparse_correct] = 1
                category[~full_correct & sparse_correct] = 2
                append("full_top1_token_id", full_top1[active_tokens])
                append("sparse_top1_token_id", sparse_top1[active_tokens])
                append("top1_changed", (full_top1 != sparse_top1)[active_tokens])
                append("full_correct", full_correct[active_tokens])
                append("sparse_correct", sparse_correct[active_tokens])
                append("outcome_category", category[active_tokens])
                first_window += batch_size
    finally:
        for handle in handles:
            handle.remove()

    arrays = {
        name: torch.cat(parts).numpy()
        for name, parts in columns.items()
    }
    row_count = next(iter(arrays.values())).shape[0]
    if any(values.shape[0] != row_count for values in arrays.values()):
        raise RuntimeError("逐 token 导出列长度不一致")

    fieldnames = tuple(arrays)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        for row in zip(*(arrays[name] for name in fieldnames), strict=True):
            writer.writerow(row)

    summary_metrics = (
        "attention_mass_loss_mean",
        "attention_mass_loss_max",
        "attention_output_delta_rms",
        "attention_output_relative_rms",
        "block_output_delta_rms",
        "block_output_relative_rms",
        "final_norm_output_delta_rms",
        "final_norm_output_relative_rms",
        "centered_logits_delta_rms",
        "centered_logits_relative_rms",
        "output_kl_full_to_sparse",
        "target_logit_delta",
        "logsumexp_delta",
        "true_token_probability_delta",
        "token_ntp_gap",
    )
    correlation_metrics = (
        "attention_mass_loss_mean",
        "attention_output_delta_rms",
        "block_output_delta_rms",
        "centered_logits_delta_rms",
        "output_kl_full_to_sparse",
        "token_ntp_gap",
    )
    correlation_columns = {
        name: arrays[name].astype(np.float64)
        for name in correlation_metrics
    }
    tolerance = 1e-6
    token_gap = arrays["token_ntp_gap"]
    category_names = {
        0: "full_correct_sparse_correct",
        1: "full_correct_sparse_wrong",
        2: "full_wrong_sparse_correct",
        3: "full_wrong_sparse_wrong",
    }
    summary = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "scope": "all sparse-active held-out positions; one CSV row per prediction position",
        "row_count": row_count,
        "category_codes": category_names,
        "metrics": {
            name: numeric_summary(arrays[name].astype(np.float64))
            for name in summary_metrics
        },
        "ntp_gap_sign_counts": {
            "worse_gt_1e-6": int((token_gap > tolerance).sum()),
            "better_lt_minus_1e-6": int((token_gap < -tolerance).sum()),
            "within_1e-6": int((np.abs(token_gap) <= tolerance).sum()),
        },
        "outcome_category_counts": {
            name: int((arrays["outcome_category"] == code).sum())
            for code, name in category_names.items()
        },
        "top1_changed_count": int(arrays["top1_changed"].sum()),
        "pearson_correlation": correlation_matrix(correlation_columns, rank=False),
        "spearman_correlation": correlation_matrix(correlation_columns, rank=True),
        "global_checks": {
            "mean_attention_mass_loss": float(arrays["attention_mass_loss_mean"].mean()),
            "mean_token_ntp_gap": float(token_gap.mean()),
            "ntp_identity_max_abs_error": float(
                np.max(np.abs(token_gap - (arrays["logsumexp_delta"] - arrays["target_logit_delta"])))
            ),
        },
    }
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    writer = SummaryWriter(AUDIT_DIR / "tensorboard" / "layer1_token_effects")
    try:
        step = summary["global_step"]
        for name in summary_metrics:
            writer.add_histogram(f"09_token_histograms/{name}", arrays[name], step)
            for quantile in ("p01", "p10", "p50", "p90", "p99"):
                writer.add_scalar(
                    f"10_token_quantiles/{name}_{quantile}",
                    summary["metrics"][name][quantile],
                    step,
                )
        for name, count in summary["outcome_category_counts"].items():
            writer.add_scalar(f"11_outcome_counts/{name}", count, step)
        writer.flush()
    finally:
        writer.close()

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {CSV_PATH}", flush=True)
    print(f"wrote {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
