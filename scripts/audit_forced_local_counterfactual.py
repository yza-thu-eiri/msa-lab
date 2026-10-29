#!/usr/bin/env python3
"""配对比较 forced-local 与 unforced Index-BlockMax top-2。

固定 layer1 step-50k、held-out inputs、模型参数、Main Q/K/V 与 Index score。
唯一干预是 support policy。所有 advantage 指标均以正数表示 forced-local 更好：

* coverage advantage = forced - unforced；
* error / NLL advantage = unforced - forced。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from audit_attention_block_morphology import (
    AUDIT_DIR,
    CHECKPOINT,
    ROOT,
    TOKEN_CSV,
    autocast_context,
    checkpoint_sha256,
)
from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.reference.masked_dense import masked_dense_gqa
from msa_lab.reference.routing_diagnostics import routing_attention_mass_rows_gqa


DEFAULT_STEM = "layer1_step50000_forced_local_counterfactual"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output-stem", default=DEFAULT_STEM)
    parser.add_argument(
        "--sparse-backend",
        choices=("masked-dense", "gathered"),
        default="masked-dense",
        help="离线 counterfactual 默认使用已冻结 masked-dense 语义 Oracle；gathered 用于窄 parity smoke。",
    )
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches 必须为正整数")
    if Path(args.output_stem).name != args.output_stem:
        parser.error("--output-stem 只能是文件名")
    return args


def select_unforced_topk(midx: torch.Tensor, *, k: int) -> torch.Tensor:
    """从 causal BlockMax 构造不含 local override 的 canonical metadata。"""
    ranked_values, ranked_ids = torch.sort(
        midx,
        dim=-1,
        descending=True,
        stable=True,
    )
    top_values = ranked_values[..., :k]
    top_ids = ranked_ids[..., :k]
    invalid = torch.isneginf(top_values)
    sentinel = midx.shape[-1]
    canonical = top_ids.masked_fill(invalid, sentinel).sort(dim=-1).values
    return canonical.masked_fill(canonical == sentinel, -1)


def forward_with_policy(
    model,
    input_ids: torch.Tensor,
    *,
    layer_id: int,
    main_mode: str,
    fixed_block_ids: torch.Tensor | None = None,
    return_aux: bool = False,
    sparse_backend: str = "masked-dense",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """返回 logits、目标层 attention output、目标 block output 与 aux。"""
    positions = torch.arange(input_ids.shape[1], device=input_ids.device)
    x = model.token_embedding(input_ids) + model.position_embedding(positions)[None]
    target_attention_output: torch.Tensor | None = None
    target_block_output: torch.Tensor | None = None
    target_aux: dict[str, torch.Tensor] = {}

    for index, block in enumerate(model.blocks):
        x_attn = block.ln1(x)
        if index == layer_id:
            if main_mode == "sparse" and sparse_backend == "masked-dense":
                if fixed_block_ids is None:
                    raise RuntimeError("masked-dense counterfactual 要求 fixed support")
                attention = block.attn
                batch_size, sequence_length, _ = x_attn.shape
                q = attention.q_proj(x_attn).view(
                    batch_size,
                    sequence_length,
                    attention.n_q_heads,
                    attention.head_dim,
                )
                k = attention.k_proj(x_attn).view(
                    batch_size,
                    sequence_length,
                    attention.n_kv_heads,
                    attention.head_dim,
                )
                v = attention.v_proj(x_attn).view(
                    batch_size,
                    sequence_length,
                    attention.n_kv_heads,
                    attention.head_dim,
                )
                main_result = masked_dense_gqa(
                    q,
                    k,
                    v,
                    fixed_block_ids,
                    block_size=attention.block_size,
                )
                main_output = main_result.output.flatten(start_dim=2, end_dim=3)
                attn_out = attention.o_proj(main_output)
                target_aux = {}
            else:
                attn_out, target_aux = block.attn(
                    x_attn,
                    main_mode=main_mode,
                    fixed_block_ids=fixed_block_ids,
                    return_aux=return_aux,
                )
            target_attention_output = attn_out
        else:
            attn_out, _ = block.attn(x_attn, return_aux=False)
        x = x + attn_out
        x = x + block.ffn(block.ln2(x))
        if index == layer_id:
            target_block_output = x

    if target_attention_output is None or target_block_output is None:
        raise RuntimeError("没有捕获到目标 MSA layer")
    logits = model.lm_head(model.final_norm(x))
    return logits, target_attention_output, target_block_output, target_aux


def quantile_stats(values: np.ndarray) -> dict[str, float]:
    quantiles = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "mean": float(values.mean()),
        "p10": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p90": float(quantiles[4]),
    }


def advantage_stats(values: np.ndarray) -> dict[str, Any]:
    tolerance = 1e-12
    result: dict[str, Any] = quantile_stats(values)
    result.update(
        {
            "forced_win_rate": float((values > tolerance).mean()),
            "unforced_win_rate": float((values < -tolerance).mean()),
            "tie_rate": float((np.abs(values) <= tolerance).mean()),
        }
    )
    return result


def summarize_group(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    changed = arrays["support_changed"][mask]
    changed_mask = mask & arrays["support_changed"]
    result: dict[str, Any] = {
        "group_row_count": int(mask.sum()),
        "changed_group_rows": int(changed.sum()),
        "changed_group_rate": float(changed.mean()),
        "forced_coverage_mean": float(arrays["forced_coverage"][mask].mean()),
        "unforced_coverage_mean": float(arrays["unforced_coverage"][mask].mean()),
        "coverage_advantage_all_rows": quantile_stats(
            arrays["coverage_advantage"][mask]
        ),
    }
    result["coverage_advantage_changed_rows"] = (
        advantage_stats(arrays["coverage_advantage"][changed_mask])
        if changed_mask.any()
        else None
    )
    return result


def summarize_token(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    affected = arrays["support_affected"][mask]
    affected_mask = mask & arrays["support_affected"]
    result: dict[str, Any] = {
        "token_count": int(mask.sum()),
        "affected_tokens": int(affected.sum()),
        "affected_token_rate": float(affected.mean()),
    }
    for name in (
        "attention_error_advantage",
        "block_error_advantage",
        "nll_advantage",
    ):
        result[f"{name}_all_tokens"] = advantage_stats(arrays[name][mask])
        result[f"{name}_affected_tokens"] = (
            advantage_stats(arrays[name][affected_mask])
            if affected_mask.any()
            else None
        )
    return result


def global_relative_rms(
    full_square: np.ndarray,
    delta_square: np.ndarray,
    mask: np.ndarray,
) -> float:
    return float(np.sqrt(delta_square[mask].sum() / full_square[mask].sum()))


def write_csv(
    path: Path,
    fieldnames: list[str],
    arrays: dict[str, np.ndarray],
    *,
    mask: np.ndarray,
) -> None:
    indices = np.flatnonzero(mask)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in indices:
            row: dict[str, Any] = {}
            for name in fieldnames:
                value = arrays[name][index]
                if name in {"forced_blocks", "unforced_blocks"}:
                    row[name] = "|".join(str(int(item)) for item in value)
                else:
                    row[name] = value.item()
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("forced-local counterfactual 要求 CUDA")

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    layer_id = cfg.model.msa_layer_id
    if layer_id != cfg.model.n_layers - 1:
        raise RuntimeError("本审计要求 MSA 是最后一个 Transformer block")
    if cfg.model.msa_top_k != 2:
        raise RuntimeError("本审计冻结为 top_k=2")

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
    group_parts: dict[str, list[torch.Tensor]] = {}
    token_parts: dict[str, list[torch.Tensor]] = {}

    def append(target: dict[str, list[torch.Tensor]], name: str, value: torch.Tensor) -> None:
        target.setdefault(name, []).append(value.detach().cpu())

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
    batches_processed = 0
    unchanged_attention_exact = True
    unchanged_block_exact = True
    unchanged_logits_exact = True

    try:
        with torch.no_grad():
            for batch_index, (input_ids, labels) in enumerate(
                iter_validation_batches(
                    valid_ids,
                    batch_size=cfg.train.batch_size,
                    seq_len=sequence_length,
                )
            ):
                if args.max_batches is not None and batch_index >= args.max_batches:
                    break
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                batch_size = input_ids.shape[0]

                with autocast_context(device, cfg.train.dtype):
                    full_logits, full_attention, full_block, aux = forward_with_policy(
                        model,
                        input_ids,
                        layer_id=layer_id,
                        main_mode="full",
                        return_aux=True,
                    )
                q = captures["q"].view(batch_size, sequence_length, hq, head_dim).clone()
                k = captures["k"].view(batch_size, sequence_length, hkv, head_dim).clone()
                prefix = f"layer_{layer_id}"
                forced_ids = aux[f"{prefix}.block_ids"]
                midx = aux[f"{prefix}.midx"]
                unforced_ids = select_unforced_topk(midx, k=cfg.model.msa_top_k)

                with autocast_context(device, cfg.train.dtype):
                    forced_logits, forced_attention, forced_block, _ = forward_with_policy(
                        model,
                        input_ids,
                        layer_id=layer_id,
                        main_mode="sparse",
                        fixed_block_ids=forced_ids,
                        sparse_backend=args.sparse_backend,
                    )
                    unforced_logits, unforced_attention, unforced_block, _ = forward_with_policy(
                        model,
                        input_ids,
                        layer_id=layer_id,
                        main_mode="sparse",
                        fixed_block_ids=unforced_ids,
                        sparse_backend=args.sparse_backend,
                    )

                forced_coverage, forced_active = routing_attention_mass_rows_gqa(
                    q,
                    k,
                    forced_ids,
                    block_size=block_size,
                )
                unforced_coverage, unforced_active = routing_attention_mass_rows_gqa(
                    q,
                    k,
                    unforced_ids,
                    block_size=block_size,
                )
                expected_group_active = active_position[None, :, None].expand(
                    batch_size, -1, hkv
                )
                if not torch.equal(forced_active, expected_group_active) or not torch.equal(
                    unforced_active, expected_group_active
                ):
                    raise RuntimeError("Coverage sparse-active population 不一致")

                group_changed = (forced_ids != unforced_ids).any(dim=-1)
                token_affected = group_changed.any(dim=-1)
                local_ids = local_ids_1d[None, :, None].expand(batch_size, -1, hkv)
                forced_has_local = (forced_ids == local_ids.unsqueeze(-1)).any(dim=-1)
                unforced_has_local = (unforced_ids == local_ids.unsqueeze(-1)).any(dim=-1)
                if not torch.all(forced_has_local):
                    raise RuntimeError("forced support 丢失 local")
                if not torch.equal(group_changed, ~unforced_has_local):
                    raise RuntimeError("support change 不等于 unforced 丢失 local")

                unchanged = ~token_affected
                unchanged_attention_exact &= torch.equal(
                    forced_attention[unchanged], unforced_attention[unchanged]
                )
                unchanged_block_exact &= torch.equal(
                    forced_block[unchanged], unforced_block[unchanged]
                )
                unchanged_logits_exact &= torch.equal(
                    forced_logits[unchanged], unforced_logits[unchanged]
                )

                full_attention_f = full_attention.float()
                forced_attention_f = forced_attention.float()
                unforced_attention_f = unforced_attention.float()
                full_block_f = full_block.float()
                forced_block_f = forced_block.float()
                unforced_block_f = unforced_block.float()

                attention_full_square = full_attention_f.square().sum(dim=-1)
                forced_attention_delta_square = (
                    forced_attention_f - full_attention_f
                ).square().sum(dim=-1)
                unforced_attention_delta_square = (
                    unforced_attention_f - full_attention_f
                ).square().sum(dim=-1)
                attention_denominator = attention_full_square.clamp_min(1e-20)
                forced_attention_error = torch.sqrt(
                    forced_attention_delta_square / attention_denominator
                )
                unforced_attention_error = torch.sqrt(
                    unforced_attention_delta_square / attention_denominator
                )

                block_full_square = full_block_f.square().sum(dim=-1)
                forced_block_delta_square = (
                    forced_block_f - full_block_f
                ).square().sum(dim=-1)
                unforced_block_delta_square = (
                    unforced_block_f - full_block_f
                ).square().sum(dim=-1)
                block_denominator = block_full_square.clamp_min(1e-20)
                forced_block_error = torch.sqrt(
                    forced_block_delta_square / block_denominator
                )
                unforced_block_error = torch.sqrt(
                    unforced_block_delta_square / block_denominator
                )

                full_nll = F.cross_entropy(
                    full_logits.float().reshape(-1, full_logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="none",
                ).view(batch_size, sequence_length)
                forced_nll = F.cross_entropy(
                    forced_logits.float().reshape(-1, forced_logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="none",
                ).view(batch_size, sequence_length)
                unforced_nll = F.cross_entropy(
                    unforced_logits.float().reshape(-1, unforced_logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="none",
                ).view(batch_size, sequence_length)

                group_active = expected_group_active
                token_active = active_position[None, :].expand(batch_size, -1)
                windows_group = torch.arange(
                    first_window, first_window + batch_size, device=device
                )[:, None, None].expand(-1, sequence_length, hkv)
                windows_token = windows_group[..., 0]
                query_group = positions[None, :, None].expand(batch_size, -1, hkv)
                query_token = query_group[..., 0]
                offset_group = offsets_1d[None, :, None].expand(batch_size, -1, hkv)
                offset_token = offset_group[..., 0]
                groups = torch.arange(hkv, device=device)[None, None, :].expand(
                    batch_size, sequence_length, -1
                )

                append(group_parts, "validation_window", windows_group[group_active])
                append(group_parts, "query_position", query_group[group_active])
                append(group_parts, "block_offset", offset_group[group_active])
                append(group_parts, "kv_group", groups[group_active])
                append(group_parts, "support_changed", group_changed[group_active])
                append(group_parts, "forced_blocks", forced_ids[group_active])
                append(group_parts, "unforced_blocks", unforced_ids[group_active])
                append(group_parts, "forced_coverage", forced_coverage[group_active])
                append(group_parts, "unforced_coverage", unforced_coverage[group_active])
                append(
                    group_parts,
                    "coverage_advantage",
                    (forced_coverage - unforced_coverage)[group_active],
                )

                append(token_parts, "validation_window", windows_token[token_active])
                append(token_parts, "query_position", query_token[token_active])
                append(token_parts, "block_offset", offset_token[token_active])
                append(
                    token_parts,
                    "affected_group_count",
                    group_changed.sum(dim=-1)[token_active],
                )
                append(token_parts, "support_affected", token_affected[token_active])
                append(token_parts, "attention_full_square", attention_full_square[token_active])
                append(
                    token_parts,
                    "forced_attention_delta_square",
                    forced_attention_delta_square[token_active],
                )
                append(
                    token_parts,
                    "unforced_attention_delta_square",
                    unforced_attention_delta_square[token_active],
                )
                append(
                    token_parts,
                    "forced_attention_relative_error",
                    forced_attention_error[token_active],
                )
                append(
                    token_parts,
                    "unforced_attention_relative_error",
                    unforced_attention_error[token_active],
                )
                append(
                    token_parts,
                    "attention_error_advantage",
                    (unforced_attention_error - forced_attention_error)[token_active],
                )
                append(token_parts, "block_full_square", block_full_square[token_active])
                append(
                    token_parts,
                    "forced_block_delta_square",
                    forced_block_delta_square[token_active],
                )
                append(
                    token_parts,
                    "unforced_block_delta_square",
                    unforced_block_delta_square[token_active],
                )
                append(
                    token_parts,
                    "forced_block_relative_error",
                    forced_block_error[token_active],
                )
                append(
                    token_parts,
                    "unforced_block_relative_error",
                    unforced_block_error[token_active],
                )
                append(
                    token_parts,
                    "block_error_advantage",
                    (unforced_block_error - forced_block_error)[token_active],
                )
                append(token_parts, "full_nll", full_nll[token_active])
                append(token_parts, "forced_nll", forced_nll[token_active])
                append(token_parts, "unforced_nll", unforced_nll[token_active])
                append(
                    token_parts,
                    "forced_ntp_gap",
                    (forced_nll - full_nll)[token_active],
                )
                append(
                    token_parts,
                    "unforced_ntp_gap",
                    (unforced_nll - full_nll)[token_active],
                )
                append(
                    token_parts,
                    "nll_advantage",
                    (unforced_nll - forced_nll)[token_active],
                )

                first_window += batch_size
                batches_processed += 1
                print(
                    f"processed batch {batches_processed}: windows={first_window}",
                    flush=True,
                )
    finally:
        for handle in handles:
            handle.remove()

    group_arrays = {name: torch.cat(parts).numpy() for name, parts in group_parts.items()}
    token_arrays = {name: torch.cat(parts).numpy() for name, parts in token_parts.items()}
    expected_token_rows = first_window * int(active_position.sum())
    expected_group_rows = expected_token_rows * hkv
    if token_arrays["validation_window"].shape[0] != expected_token_rows:
        raise RuntimeError("token row count 不符")
    if group_arrays["validation_window"].shape[0] != expected_group_rows:
        raise RuntimeError("group row count 不符")
    if not (unchanged_attention_exact and unchanged_block_exact and unchanged_logits_exact):
        raise RuntimeError("support 未变化 token 的 forced/unforced 输出不 exact equal")

    identity_check: dict[str, Any] = {"performed": False}
    if args.max_batches is None:
        source_windows: list[int] = []
        source_queries: list[int] = []
        with TOKEN_CSV.open(newline="") as handle:
            for row in csv.DictReader(handle):
                source_windows.append(int(row["validation_window"]))
                source_queries.append(int(row["query_position"]))
        if not np.array_equal(source_windows, token_arrays["validation_window"]) or not np.array_equal(
            source_queries, token_arrays["query_position"]
        ):
            raise RuntimeError("counterfactual 与既有 token audit 行身份不一致")
        identity_check = {
            "performed": True,
            "source_token_rows": len(source_windows),
            "matched": True,
        }

    all_group = np.ones(expected_group_rows, dtype=bool)
    all_token = np.ones(expected_token_rows, dtype=bool)
    affected_token = token_arrays["support_affected"]
    system = {
        "forced_coverage": float(group_arrays["forced_coverage"].mean()),
        "unforced_coverage": float(group_arrays["unforced_coverage"].mean()),
        "coverage_advantage": float(group_arrays["coverage_advantage"].mean()),
        "forced_attention_output_relative_rms": global_relative_rms(
            token_arrays["attention_full_square"],
            token_arrays["forced_attention_delta_square"],
            all_token,
        ),
        "unforced_attention_output_relative_rms": global_relative_rms(
            token_arrays["attention_full_square"],
            token_arrays["unforced_attention_delta_square"],
            all_token,
        ),
        "forced_block_output_relative_rms": global_relative_rms(
            token_arrays["block_full_square"],
            token_arrays["forced_block_delta_square"],
            all_token,
        ),
        "unforced_block_output_relative_rms": global_relative_rms(
            token_arrays["block_full_square"],
            token_arrays["unforced_block_delta_square"],
            all_token,
        ),
        "full_nll": float(token_arrays["full_nll"].mean()),
        "forced_nll": float(token_arrays["forced_nll"].mean()),
        "unforced_nll": float(token_arrays["unforced_nll"].mean()),
        "nll_advantage": float(token_arrays["nll_advantage"].mean()),
    }
    system["attention_error_advantage"] = (
        system["unforced_attention_output_relative_rms"]
        - system["forced_attention_output_relative_rms"]
    )
    system["block_error_advantage"] = (
        system["unforced_block_output_relative_rms"]
        - system["forced_block_output_relative_rms"]
    )

    result = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint_sha256(CHECKPOINT),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "sparse_execution_backend": args.sparse_backend,
        "population": {
            "validation_batches": batches_processed,
            "validation_windows": first_window,
            "sparse_active_group_rows": expected_group_rows,
            "sparse_active_tokens": expected_token_rows,
            "full_held_out_scan": args.max_batches is None,
        },
        "arms": {
            "full": "all causal keys",
            "forced": "current Index BlockMax with mandatory local plus best nonlocal",
            "unforced": "same Index BlockMax top-2 without local score override",
        },
        "sign_convention": {
            "coverage_advantage": "forced coverage - unforced coverage",
            "attention_error_advantage": "unforced relative error - forced relative error",
            "block_error_advantage": "unforced relative error - forced relative error",
            "nll_advantage": "unforced NLL - forced NLL",
            "positive": "forced-local 更好",
        },
        "system_all_sparse_active": system,
        "group_rows": summarize_group(all_group, group_arrays),
        "tokens": summarize_token(all_token, token_arrays),
        "affected_tokens": summarize_token(affected_token, token_arrays),
        "by_block_offset": {
            str(offset): {
                "group_rows": summarize_group(
                    group_arrays["block_offset"] == offset,
                    group_arrays,
                ),
                "tokens": summarize_token(
                    token_arrays["block_offset"] == offset,
                    token_arrays,
                ),
            }
            for offset in range(block_size)
        },
        "checks": {
            "row_count_matches_formula": True,
            "forced_always_contains_local": True,
            "support_change_iff_unforced_omits_local": True,
            "unchanged_attention_exact": unchanged_attention_exact,
            "unchanged_block_exact": unchanged_block_exact,
            "unchanged_logits_exact": unchanged_logits_exact,
            "token_audit_identity": identity_check,
        },
        "evidence_boundary": [
            "固定 checkpoint no-grad replay，不是训练结果",
            "主干预使用实际 Index Midx；不等于 FULL-teacher Peak Oracle",
            "layer1 是最后一个 Transformer block，因此 NTP 不含后续 attention 跨 token 传播",
        ],
        "row_exports": {
            "group_csv": "只导出 support_changed=True 的 group rows",
            "token_csv": "只导出 support_affected=True 的 tokens",
            "summary": "完整 population 聚合与分 offset 统计保存在本 JSON",
        },
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = AUDIT_DIR / f"{args.output_stem}.json"
    group_csv_path = AUDIT_DIR / f"{args.output_stem}_changed_group_rows.csv"
    token_csv_path = AUDIT_DIR / f"{args.output_stem}_affected_tokens.csv"
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    group_fields = [
        "validation_window",
        "query_position",
        "block_offset",
        "kv_group",
        "support_changed",
        "forced_blocks",
        "unforced_blocks",
        "forced_coverage",
        "unforced_coverage",
        "coverage_advantage",
    ]
    token_fields = [
        "validation_window",
        "query_position",
        "block_offset",
        "affected_group_count",
        "support_affected",
        "forced_attention_relative_error",
        "unforced_attention_relative_error",
        "attention_error_advantage",
        "forced_block_relative_error",
        "unforced_block_relative_error",
        "block_error_advantage",
        "full_nll",
        "forced_nll",
        "unforced_nll",
        "forced_ntp_gap",
        "unforced_ntp_gap",
        "nll_advantage",
    ]
    write_csv(
        group_csv_path,
        group_fields,
        group_arrays,
        mask=group_arrays["support_changed"],
    )
    write_csv(
        token_csv_path,
        token_fields,
        token_arrays,
        mask=token_arrays["support_affected"],
    )

    compact = {
        "population": result["population"],
        "system_all_sparse_active": system,
        "group_rows": result["group_rows"],
        "affected_tokens": result["affected_tokens"],
        "checks": result["checks"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {group_csv_path}", flush=True)
    print(f"wrote {token_csv_path}", flush=True)


if __name__ == "__main__":
    main()
