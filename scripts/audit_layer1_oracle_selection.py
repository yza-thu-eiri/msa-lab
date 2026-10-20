#!/usr/bin/env python3
"""审计 layer1-50k Router 与同预算 attention-mass Oracle 的选择重合度。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.reference.routing_diagnostics import routing_attention_mass_rows_gqa
from msa_lab.reference.selection import select_topk_blocks


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
CHECKPOINT = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"
TOKEN_CSV = AUDIT_DIR / "layer1_step50000_token_effects.csv"
OUTPUT_JSON = AUDIT_DIR / "layer1_step50000_oracle_selection.json"
OUTPUT_CSV = AUDIT_DIR / "layer1_step50000_oracle_selection_by_token.csv"


def autocast_context(device: torch.device, dtype_name: str):
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def full_block_mass_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """返回 Full Main 概率按 KV group 与 key block 聚合后的质量。"""
    batch_size, sequence_length, hq, head_dim = q.shape
    hkv = k.shape[2]
    group_size = hq // hkv
    q_grouped = q.float().reshape(
        batch_size, sequence_length, hkv, group_size, head_dim
    )
    logits = torch.einsum("bqhgd,bkhd->bqhgk", q_grouped, k.float()) / head_dim**0.5
    positions = torch.arange(sequence_length, device=q.device)
    causal = positions[None, :] <= positions[:, None]
    logits = logits.masked_fill(~causal[None, :, None, None, :], float("-inf"))
    probability = torch.softmax(logits, dim=-1).mean(dim=3)

    num_blocks = (sequence_length + block_size - 1) // block_size
    block_mass = torch.zeros(
        batch_size,
        sequence_length,
        hkv,
        num_blocks,
        device=q.device,
        dtype=torch.float32,
    )
    for block_id in range(num_blocks):
        start = block_id * block_size
        stop = min(start + block_size, sequence_length)
        block_mass[..., block_id] = probability[..., start:stop].sum(dim=-1)

    visible_blocks = positions // block_size + 1
    block_ids = torch.arange(num_blocks, device=q.device)
    visible = block_ids[None, :] < visible_blocks[:, None]
    return block_mass.masked_fill(~visible[None, :, None, :], float("-inf"))


def stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def summarize(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    count = int(mask.sum())
    if count == 0:
        return {"token_count": 0}
    group_exact = arrays["group_exact_match"][mask]
    token_exact = group_exact.all(axis=-1)
    router_coverage = arrays["router_coverage"][mask]
    oracle_coverage = arrays["oracle_coverage"][mask]
    regret = oracle_coverage - router_coverage
    return {
        "token_count": count,
        "group_row_count": int(group_exact.size),
        "oracle_nonlocal_match_rate": float(group_exact.mean()),
        "both_groups_exact_match_rate": float(token_exact.mean()),
        "mean_total_slot_overlap": float((0.5 + 0.5 * group_exact).mean()),
        "router_coverage": stats(router_coverage.reshape(-1)),
        "oracle_coverage": stats(oracle_coverage.reshape(-1)),
        "coverage_regret": stats(regret.reshape(-1)),
        "coverage_regret_gt_1e-3_rate": float((regret > 1e-3).mean()),
        "coverage_regret_gt_1e-2_rate": float((regret > 1e-2).mean()),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Oracle selection 历史审计要求 CUDA")

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    layer_id = cfg.model.msa_layer_id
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

    positions = torch.arange(cfg.train.seq_len, device=device)
    active_position = positions // cfg.model.msa_block_size + 1 > cfg.model.msa_top_k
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
                with autocast_context(device, cfg.train.dtype):
                    output = model(input_ids, labels, main_mode="full", return_aux=True)

                prefix = f"layer_{layer_id}"
                router_ids = output.aux[f"{prefix}.block_ids"]
                hq = cfg.model.n_q_heads
                hkv = cfg.model.n_kv_heads
                head_dim = cfg.model.d_model // hq
                q = captures["q"].view(batch_size, sequence_length, hq, head_dim)
                k = captures["k"].view(batch_size, sequence_length, hkv, head_dim)
                block_mass = full_block_mass_gqa(
                    q, k, block_size=cfg.model.msa_block_size
                )
                oracle_ids, _ = select_topk_blocks(
                    block_mass,
                    block_size=cfg.model.msa_block_size,
                    k=cfg.model.msa_top_k,
                )
                router_coverage, coverage_active = routing_attention_mass_rows_gqa(
                    q,
                    k,
                    router_ids,
                    block_size=cfg.model.msa_block_size,
                )
                oracle_coverage, oracle_active = routing_attention_mass_rows_gqa(
                    q,
                    k,
                    oracle_ids,
                    block_size=cfg.model.msa_block_size,
                )
                expected_active = active_tokens.unsqueeze(-1).expand(-1, -1, hkv)
                if not torch.equal(coverage_active, expected_active) or not torch.equal(
                    oracle_active, expected_active
                ):
                    raise RuntimeError("sparse-active population 不一致")
                if torch.any(oracle_coverage[coverage_active] + 1e-6 < router_coverage[coverage_active]):
                    raise RuntimeError("Oracle coverage 小于 Router coverage")

                router_active = router_ids[active_tokens]
                oracle_active_ids = oracle_ids[active_tokens]
                group_exact = (router_active == oracle_active_ids).all(dim=-1)
                window_ids = torch.arange(
                    first_window, first_window + batch_size, device=device
                )[:, None].expand(-1, sequence_length)
                query_positions = positions[None, :].expand(batch_size, -1)
                append("validation_window", window_ids[active_tokens])
                append("query_position", query_positions[active_tokens])
                append("router_ids", router_active)
                append("oracle_ids", oracle_active_ids)
                append("group_exact_match", group_exact)
                append("router_coverage", router_coverage[coverage_active].view(-1, hkv))
                append("oracle_coverage", oracle_coverage[oracle_active].view(-1, hkv))
                first_window += batch_size
    finally:
        for handle in handles:
            handle.remove()

    arrays = {name: torch.cat(parts).numpy() for name, parts in collected.items()}
    with TOKEN_CSV.open(newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(source_rows) != arrays["validation_window"].shape[0]:
        raise RuntimeError("Oracle audit 与既有 token audit 行数不一致")
    source_window = np.asarray([int(row["validation_window"]) for row in source_rows])
    source_query = np.asarray([int(row["query_position"]) for row in source_rows])
    if not np.array_equal(source_window, arrays["validation_window"]) or not np.array_equal(
        source_query, arrays["query_position"]
    ):
        raise RuntimeError("Oracle audit 与既有 token audit 行身份不一致")

    outcome = np.asarray([int(row["outcome_category"]) for row in source_rows])
    ntp_gap = np.asarray([float(row["token_ntp_gap"]) for row in source_rows])
    top1_changed = np.asarray([row["top1_changed"].lower() == "true" for row in source_rows])
    masks = {
        "all_sparse_active": np.ones(len(source_rows), dtype=bool),
        "top1_changed": top1_changed,
        "full_correct_sparse_wrong": outcome == 1,
        "full_wrong_sparse_correct": outcome == 2,
        "odd_c_nll_improved": (outcome == 1) & (ntp_gap < -1e-6),
        "odd_d_nll_worsened": (outcome == 2) & (ntp_gap > 1e-6),
    }
    masks["odd_total"] = masks["odd_c_nll_improved"] | masks["odd_d_nll_worsened"]

    summary = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "definition": {
            "oracle": "FULL Main probability mass maximum under same top_k and mandatory-local budget",
            "oracle_nonlocal_match_rate": "top_k=2 时，去掉双方必选 local block 后，Router 非 local block 与 Oracle 是否相同",
            "mean_total_slot_overlap": "两项 block support 的交集比例；因 local 必选，该值天然至少为 0.5",
        },
        "config": {
            "block_size": cfg.model.msa_block_size,
            "top_k": cfg.model.msa_top_k,
            "hkv": cfg.model.n_kv_heads,
        },
        "cohorts": {name: summarize(mask, arrays) for name, mask in masks.items()},
        "checks": {
            "oracle_coverage_ge_router": bool(
                np.all(arrays["oracle_coverage"] + 1e-6 >= arrays["router_coverage"])
            ),
            "odd_c_count": int(masks["odd_c_nll_improved"].sum()),
            "odd_d_count": int(masks["odd_d_nll_worsened"].sum()),
        },
    }
    OUTPUT_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fieldnames = [
        "validation_window",
        "query_position",
        "outcome_category",
        "token_ntp_gap",
        "top1_changed",
    ]
    for group in range(cfg.model.n_kv_heads):
        fieldnames.extend(
            [
                f"router_blocks_group_{group}",
                f"oracle_blocks_group_{group}",
                f"oracle_match_group_{group}",
                f"router_coverage_group_{group}",
                f"oracle_coverage_group_{group}",
                f"coverage_regret_group_{group}",
            ]
        )
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, source in enumerate(source_rows):
            row: dict[str, Any] = {
                "validation_window": int(arrays["validation_window"][index]),
                "query_position": int(arrays["query_position"][index]),
                "outcome_category": int(outcome[index]),
                "token_ntp_gap": float(ntp_gap[index]),
                "top1_changed": bool(top1_changed[index]),
            }
            for group in range(cfg.model.n_kv_heads):
                router_blocks = arrays["router_ids"][index, group].tolist()
                oracle_blocks = arrays["oracle_ids"][index, group].tolist()
                router_cov = float(arrays["router_coverage"][index, group])
                oracle_cov = float(arrays["oracle_coverage"][index, group])
                row.update(
                    {
                        f"router_blocks_group_{group}": "|".join(map(str, router_blocks)),
                        f"oracle_blocks_group_{group}": "|".join(map(str, oracle_blocks)),
                        f"oracle_match_group_{group}": bool(
                            arrays["group_exact_match"][index, group]
                        ),
                        f"router_coverage_group_{group}": router_cov,
                        f"oracle_coverage_group_{group}": oracle_cov,
                        f"coverage_regret_group_{group}": oracle_cov - router_cov,
                    }
                )
            writer.writerow(row)

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {OUTPUT_JSON}", flush=True)
    print(f"wrote {OUTPUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
