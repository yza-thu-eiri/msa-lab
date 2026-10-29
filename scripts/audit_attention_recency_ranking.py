#!/usr/bin/env python3
"""检验 local block 若不强制保留，在 Peak/Total 排名中处于什么位置。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from audit_attention_block_morphology import (
    AUDIT_DIR,
    CHECKPOINT,
    ROOT,
    TOKEN_CSV,
    autocast_context,
    block_sum_and_peak,
    checkpoint_sha256,
    gather_block,
    group_teacher_probability,
)
from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor


OUTPUT_JSON = AUDIT_DIR / "layer1_step50000_attention_recency_ranking.json"
OUTPUT_CSV = AUDIT_DIR / "layer1_step50000_attention_recency_ranking_by_group_row.csv"


def rank_with_stable_block_id_tie_break(
    values: torch.Tensor,
    local_ids: torch.Tensor,
) -> torch.Tensor:
    """返回 local 的 1-based descending rank；同分时较小 block ID 优先。"""
    local_value = gather_block(values, local_ids)
    block_ids = torch.arange(values.shape[-1], device=values.device)
    visible = block_ids[None, None, None, :] <= local_ids.unsqueeze(-1)
    greater = visible & (values > local_value.unsqueeze(-1))
    equal_earlier = (
        visible
        & (values == local_value.unsqueeze(-1))
        & (block_ids[None, None, None, :] < local_ids.unsqueeze(-1))
    )
    return 1 + greater.sum(dim=-1) + equal_earlier.sum(dim=-1)


def scalar_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
    }


def summarize(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    peak_in = arrays["local_in_peak_top2"][mask]
    total_in = arrays["local_in_total_top2"][mask]
    rescue = arrays["peak_misses_total_includes_local"][mask]
    forced_cost = arrays["local_outside_total_top2"][mask]
    return {
        "group_row_count": int(mask.sum()),
        "local_in_peak_top2_rate": float(peak_in.mean()),
        "local_in_total_top2_rate": float(total_in.mean()),
        "peak_misses_total_includes_local_rate": float(rescue.mean()),
        "local_outside_total_top2_rate": float(forced_cost.mean()),
        "peak_in_total_out_rate": float((peak_in & ~total_in).mean()),
        "local_peak_rank": scalar_stats(arrays["local_peak_rank"][mask]),
        "local_total_rank": scalar_stats(arrays["local_total_rank"][mask]),
        "local_to_best_nonlocal_peak_ratio": scalar_stats(
            arrays["local_to_best_nonlocal_peak_ratio"][mask]
        ),
        "local_to_best_nonlocal_total_ratio": scalar_stats(
            arrays["local_to_best_nonlocal_total_ratio"][mask]
        ),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("recency ranking 历史审计要求 CUDA")

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    layer_id = cfg.model.msa_layer_id
    if layer_id is None:
        raise RuntimeError("checkpoint 没有 MSA layer")
    if cfg.model.msa_top_k != 2:
        raise RuntimeError("本审计的 frozen 问题要求 top_k=2")

    text = load_tiny_shakespeare_text(ROOT / str(cfg.train.corpus_path))
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text), train_fraction=cfg.train.train_fraction
    )
    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    attention = model.blocks[layer_id].attn
    captures: dict[str, torch.Tensor] = {}
    handles = [
        attention.q_proj.register_forward_hook(
            lambda _module, _inputs, output: captures.__setitem__("q", output.detach())
        ),
        attention.k_proj.register_forward_hook(
            lambda _module, _inputs, output: captures.__setitem__("k", output.detach())
        ),
    ]
    collected: dict[str, list[torch.Tensor]] = {}

    def append(name: str, value: torch.Tensor) -> None:
        collected.setdefault(name, []).append(value.detach().cpu())

    sequence_length = cfg.train.seq_len
    block_size = cfg.model.msa_block_size
    hq = cfg.model.n_q_heads
    hkv = cfg.model.n_kv_heads
    head_dim = cfg.model.d_model // hq
    positions = torch.arange(sequence_length, device=device)
    local_ids_1d = positions // block_size
    offsets_1d = positions % block_size
    active_position = local_ids_1d + 1 > cfg.model.msa_top_k
    first_window = 0
    probability_sum_max_error = 0.0

    try:
        with torch.no_grad():
            for input_ids, _labels in iter_validation_batches(
                valid_ids,
                batch_size=cfg.train.batch_size,
                seq_len=sequence_length,
            ):
                input_ids = input_ids.to(device)
                batch_size = input_ids.shape[0]
                with autocast_context(device, cfg.train.dtype):
                    model(input_ids, main_mode="full", return_aux=False)

                q = captures["q"].view(batch_size, sequence_length, hq, head_dim)
                k = captures["k"].view(batch_size, sequence_length, hkv, head_dim)
                probability = group_teacher_probability(q, k)
                probability_sum_max_error = max(
                    probability_sum_max_error,
                    (probability.sum(dim=-1) - 1.0).abs().max().item(),
                )
                block_sum, block_peak = block_sum_and_peak(
                    probability, block_size=block_size
                )
                local_ids = local_ids_1d[None, :, None].expand(batch_size, -1, hkv)
                peak_rank = rank_with_stable_block_id_tie_break(block_peak, local_ids)
                total_rank = rank_with_stable_block_id_tie_break(block_sum, local_ids)

                block_ids = torch.arange(block_sum.shape[-1], device=device)
                prior = block_ids[None, None, None, :] < local_ids.unsqueeze(-1)
                best_nonlocal_peak = block_peak.masked_fill(
                    ~prior, float("-inf")
                ).amax(dim=-1)
                best_nonlocal_total = block_sum.masked_fill(
                    ~prior, float("-inf")
                ).amax(dim=-1)
                local_peak = gather_block(block_peak, local_ids)
                local_total = gather_block(block_sum, local_ids)

                peak_in = peak_rank <= cfg.model.msa_top_k
                total_in = total_rank <= cfg.model.msa_top_k
                active = active_position[None, :, None].expand(batch_size, -1, hkv)
                windows = torch.arange(
                    first_window, first_window + batch_size, device=device
                )[:, None, None].expand(-1, sequence_length, hkv)
                query = positions[None, :, None].expand(batch_size, -1, hkv)
                offsets = offsets_1d[None, :, None].expand(batch_size, -1, hkv)
                groups = torch.arange(hkv, device=device)[None, None, :].expand(
                    batch_size, sequence_length, -1
                )

                append("validation_window", windows[active])
                append("query_position", query[active])
                append("block_offset", offsets[active])
                append("kv_group", groups[active])
                append("local_peak_rank", peak_rank[active])
                append("local_total_rank", total_rank[active])
                append("local_in_peak_top2", peak_in[active])
                append("local_in_total_top2", total_in[active])
                append(
                    "peak_misses_total_includes_local",
                    (~peak_in & total_in)[active],
                )
                append("local_outside_total_top2", (~total_in)[active])
                append(
                    "local_to_best_nonlocal_peak_ratio",
                    (local_peak / best_nonlocal_peak)[active],
                )
                append(
                    "local_to_best_nonlocal_total_ratio",
                    (local_total / best_nonlocal_total)[active],
                )
                first_window += batch_size
    finally:
        for handle in handles:
            handle.remove()

    arrays = {name: torch.cat(parts).numpy() for name, parts in collected.items()}
    row_count = arrays["validation_window"].shape[0]
    expected_rows = first_window * int(active_position.sum()) * hkv
    if row_count != expected_rows:
        raise RuntimeError(f"group row 数不符: {row_count} != {expected_rows}")
    if probability_sum_max_error > 5e-6:
        raise RuntimeError("group teacher probability 未归一化")
    if np.any(arrays["local_peak_rank"] < 1) or np.any(
        arrays["local_peak_rank"] > 8
    ):
        raise RuntimeError("local peak rank 越界")
    if np.any(arrays["local_total_rank"] < 1) or np.any(
        arrays["local_total_rank"] > 8
    ):
        raise RuntimeError("local total rank 越界")

    token_windows: list[int] = []
    token_queries: list[int] = []
    with TOKEN_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            token_windows.append(int(row["validation_window"]))
            token_queries.append(int(row["query_position"]))
    if not np.array_equal(np.repeat(token_windows, hkv), arrays["validation_window"]) or not np.array_equal(
        np.repeat(token_queries, hkv), arrays["query_position"]
    ):
        raise RuntimeError("recency audit 与既有 token audit 行身份不一致")

    all_mask = np.ones(row_count, dtype=bool)
    summary = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint_sha256(CHECKPOINT),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "population": {
            "validation_windows": first_window,
            "group_rows": row_count,
            "top_k": cfg.model.msa_top_k,
        },
        "definition": {
            "peak_rank": "local 与所有 causal-visible blocks 按 block 内最大 FULL teacher probability 排名",
            "total_rank": "local 与所有 causal-visible blocks 按 block FULL teacher probability sum 排名",
            "rescue": "local 不在 Peak top-2，但位于 Total top-2",
            "forced_cost": "local 不在 Total top-2；forced-local 仍为它占用一个 slot",
            "tie_break": "同分时较小 block ID 优先，与 stable descending selection 一致",
        },
        "evidence_boundary": [
            "这是 FULL Main probability oracle ranking，不是实际 Index Midx ranking",
            "不计算 retained mass、Coverage、NLL 或 sparse output",
        ],
        "overall": summarize(all_mask, arrays),
        "by_block_offset": {
            str(offset): summarize(arrays["block_offset"] == offset, arrays)
            for offset in range(block_size)
        },
        "checks": {
            "probability_sum_max_abs_error": probability_sum_max_error,
            "row_count_matches_formula": row_count == expected_rows,
            "rank_ranges_valid": True,
            "token_audit_identity_matched": True,
        },
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fieldnames = list(arrays)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(row_count):
            writer.writerow({name: arrays[name][index].item() for name in fieldnames})

    compact = {
        "population": summary["population"],
        "overall": summary["overall"],
        "by_block_offset": {
            offset: {
                key: value
                for key, value in row.items()
                if key.endswith("_rate")
            }
            for offset, row in summary["by_block_offset"].items()
        },
        "checks": summary["checks"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {OUTPUT_JSON}", flush=True)
    print(f"wrote {OUTPUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
