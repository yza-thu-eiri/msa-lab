#!/usr/bin/env python3
"""审计 FULL Main attention 在 block 内是尖锐还是弥散。

本脚本只回答 attention morphology 问题，不读取 Index score，不计算 Coverage/NLL，
也不比较 FULL/SPARSE 输出。统计对象是 GQA group teacher：每个 Q head 先独立
softmax，再对共享同一个 KV head 的 Q heads 求平均。
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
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


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
CHECKPOINT = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"
TOKEN_CSV = AUDIT_DIR / "layer1_step50000_token_effects.csv"
DEFAULT_STEM = "layer1_step50000_attention_block_morphology"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="仅处理前 N 个 held-out batch；用于 smoke，不设则跑完整 scan。",
    )
    parser.add_argument(
        "--output-stem",
        default=DEFAULT_STEM,
        help="输出文件名 stem，文件写入固定历史审计目录。",
    )
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches 必须为正整数")
    if Path(args.output_stem).name != args.output_stem:
        parser.error("--output-stem 只能是文件名，不能包含目录")
    return args


def autocast_context(device: torch.device, dtype_name: str):
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def checkpoint_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_teacher_probability(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """由 Main Q/K 返回 causal FULL group teacher probability [B,Q,Hkv,K]。"""
    batch_size, sequence_length, hq, head_dim = q.shape
    hkv = k.shape[2]
    if hq % hkv != 0:
        raise ValueError("Hq 必须能被 Hkv 整除")
    group_size = hq // hkv
    q_grouped = q.float().reshape(
        batch_size, sequence_length, hkv, group_size, head_dim
    )
    logits = torch.einsum("bqhgd,bkhd->bqhgk", q_grouped, k.float()) / head_dim**0.5
    positions = torch.arange(sequence_length, device=q.device)
    causal = positions[None, :] <= positions[:, None]
    logits = logits.masked_fill(~causal[None, :, None, None, :], float("-inf"))
    return torch.softmax(logits, dim=-1).mean(dim=3)


def block_sum_and_peak(
    probability: torch.Tensor,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回每个 key block 的 probability sum 与 token peak。"""
    sequence_length = probability.shape[-1]
    num_blocks = (sequence_length + block_size - 1) // block_size
    block_sum = []
    block_peak = []
    for block_id in range(num_blocks):
        start = block_id * block_size
        stop = min(start + block_size, sequence_length)
        block_probability = probability[..., start:stop]
        block_sum.append(block_probability.sum(dim=-1))
        block_peak.append(block_probability.amax(dim=-1))
    return torch.stack(block_sum, dim=-1), torch.stack(block_peak, dim=-1)


def gather_block(values: torch.Tensor, block_ids: torch.Tensor) -> torch.Tensor:
    """从 [B,Q,Hkv,Nb] 按 [B,Q,Hkv] block id 取值。"""
    return torch.gather(values, dim=-1, index=block_ids.unsqueeze(-1)).squeeze(-1)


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


def summarize(mask: np.ndarray, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    metrics = [
        "local_neff",
        "local_neff_fraction",
        "peak_nonlocal_neff",
        "peak_nonlocal_neff_fraction",
        "total_nonlocal_neff",
        "total_nonlocal_neff_fraction",
    ]
    return {
        "group_row_count": int(mask.sum()),
        "peak_total_nonlocal_block_match_rate": float(
            arrays["peak_total_nonlocal_block_match"][mask].mean()
        ),
        "metrics": {name: quantile_stats(arrays[name][mask]) for name in metrics},
    }


def write_rows(path: Path, arrays: dict[str, np.ndarray]) -> None:
    fieldnames = [
        "validation_window",
        "query_position",
        "query_block",
        "block_offset",
        "kv_group",
        "local_visible_tokens",
        "local_neff",
        "local_neff_fraction",
        "peak_nonlocal_block",
        "peak_nonlocal_neff",
        "peak_nonlocal_neff_fraction",
        "total_nonlocal_block",
        "total_nonlocal_neff",
        "total_nonlocal_neff_fraction",
        "peak_total_nonlocal_block_match",
    ]
    row_count = arrays["validation_window"].shape[0]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(row_count):
            writer.writerow({name: arrays[name][index].item() for name in fieldnames})


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("attention morphology 历史审计要求 CUDA")

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    layer_id = cfg.model.msa_layer_id
    if layer_id is None:
        raise RuntimeError("checkpoint 没有 MSA layer")
    if cfg.train.seq_len % cfg.model.msa_block_size != 0:
        raise RuntimeError("本审计要求 seq_len 能被 block_size 整除")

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
    query_blocks = positions // block_size
    block_offsets = positions % block_size
    active_position = query_blocks + 1 > cfg.model.msa_top_k
    probability_sum_max_error = 0.0
    first_window = 0
    batches_processed = 0

    try:
        with torch.no_grad():
            for batch_index, (input_ids, _labels) in enumerate(
                iter_validation_batches(
                    valid_ids,
                    batch_size=cfg.train.batch_size,
                    seq_len=sequence_length,
                )
            ):
                if args.max_batches is not None and batch_index >= args.max_batches:
                    break
                input_ids = input_ids.to(device)
                batch_size = input_ids.shape[0]
                with autocast_context(device, cfg.train.dtype):
                    model(input_ids, main_mode="full", return_aux=False)

                q = captures["q"].view(batch_size, sequence_length, hq, head_dim)
                k = captures["k"].view(batch_size, sequence_length, hkv, head_dim)
                probability = group_teacher_probability(q, k)
                sum_error = (probability.sum(dim=-1) - 1.0).abs().max().item()
                probability_sum_max_error = max(probability_sum_max_error, sum_error)
                if sum_error > 5e-6:
                    raise RuntimeError(f"group teacher probability 未归一化: {sum_error}")

                block_sum, block_peak = block_sum_and_peak(
                    probability, block_size=block_size
                )
                batch_query_blocks = query_blocks[None, :, None].expand(
                    batch_size, -1, hkv
                )
                local_sum = gather_block(block_sum, batch_query_blocks)
                local_peak = gather_block(block_peak, batch_query_blocks)
                local_neff = local_sum / local_peak
                local_visible = (block_offsets + 1)[None, :, None].expand(
                    batch_size, -1, hkv
                )

                num_blocks = block_sum.shape[-1]
                key_blocks = torch.arange(num_blocks, device=device)
                prior_block = key_blocks[None, None, None, :] < batch_query_blocks.unsqueeze(-1)
                peak_nonlocal_block = block_peak.masked_fill(
                    ~prior_block, float("-inf")
                ).argmax(dim=-1)
                total_nonlocal_block = block_sum.masked_fill(
                    ~prior_block, float("-inf")
                ).argmax(dim=-1)
                peak_nonlocal_neff = gather_block(
                    block_sum, peak_nonlocal_block
                ) / gather_block(block_peak, peak_nonlocal_block)
                total_nonlocal_neff = gather_block(
                    block_sum, total_nonlocal_block
                ) / gather_block(block_peak, total_nonlocal_block)

                active = active_position[None, :, None].expand(batch_size, -1, hkv)
                windows = torch.arange(
                    first_window, first_window + batch_size, device=device
                )[:, None, None].expand(-1, sequence_length, hkv)
                query = positions[None, :, None].expand(batch_size, -1, hkv)
                groups = torch.arange(hkv, device=device)[None, None, :].expand(
                    batch_size, sequence_length, -1
                )
                q_blocks = batch_query_blocks
                offsets = block_offsets[None, :, None].expand(batch_size, -1, hkv)

                append("validation_window", windows[active])
                append("query_position", query[active])
                append("query_block", q_blocks[active])
                append("block_offset", offsets[active])
                append("kv_group", groups[active])
                append("local_visible_tokens", local_visible[active])
                append("local_neff", local_neff[active])
                append(
                    "local_neff_fraction",
                    local_neff[active] / local_visible[active],
                )
                append("peak_nonlocal_block", peak_nonlocal_block[active])
                append("peak_nonlocal_neff", peak_nonlocal_neff[active])
                append(
                    "peak_nonlocal_neff_fraction",
                    peak_nonlocal_neff[active] / block_size,
                )
                append("total_nonlocal_block", total_nonlocal_block[active])
                append("total_nonlocal_neff", total_nonlocal_neff[active])
                append(
                    "total_nonlocal_neff_fraction",
                    total_nonlocal_neff[active] / block_size,
                )
                append(
                    "peak_total_nonlocal_block_match",
                    (peak_nonlocal_block[active] == total_nonlocal_block[active]),
                )
                first_window += batch_size
                batches_processed += 1
    finally:
        for handle in handles:
            handle.remove()

    arrays = {name: torch.cat(parts).numpy() for name, parts in collected.items()}
    row_count = arrays["validation_window"].shape[0]
    expected_group_rows = first_window * int(active_position.sum()) * hkv
    if row_count != expected_group_rows:
        raise RuntimeError(f"group row 数不符: {row_count} != {expected_group_rows}")
    if np.isnan(np.column_stack([arrays["local_neff"], arrays["peak_nonlocal_neff"], arrays["total_nonlocal_neff"]])).any():
        raise RuntimeError("N_eff 含 NaN")
    if np.any(arrays["peak_nonlocal_block"] >= arrays["query_block"]) or np.any(
        arrays["total_nonlocal_block"] >= arrays["query_block"]
    ):
        raise RuntimeError("nonlocal block 选择越过 query block")

    tolerance = 2e-5
    if np.any(arrays["local_neff"] < 1.0 - tolerance) or np.any(
        arrays["local_neff"] > arrays["local_visible_tokens"] + tolerance
    ):
        raise RuntimeError("local N_eff 超出 [1, visible_tokens]")
    for name in ("peak_nonlocal_neff", "total_nonlocal_neff"):
        if np.any(arrays[name] < 1.0 - tolerance) or np.any(
            arrays[name] > block_size + tolerance
        ):
            raise RuntimeError(f"{name} 超出 [1, block_size]")

    identity_check = {"performed": False}
    if args.max_batches is None:
        token_windows: list[int] = []
        token_queries: list[int] = []
        with TOKEN_CSV.open(newline="") as handle:
            for row in csv.DictReader(handle):
                token_windows.append(int(row["validation_window"]))
                token_queries.append(int(row["query_position"]))
        expected_windows = np.repeat(np.asarray(token_windows), hkv)
        expected_queries = np.repeat(np.asarray(token_queries), hkv)
        if not np.array_equal(expected_windows, arrays["validation_window"]) or not np.array_equal(
            expected_queries, arrays["query_position"]
        ):
            raise RuntimeError("morphology audit 与既有 token audit 行身份不一致")
        identity_check = {
            "performed": True,
            "source_token_rows": len(token_windows),
            "matched": True,
        }

    all_mask = np.ones(row_count, dtype=bool)
    by_offset = {
        str(offset): summarize(arrays["block_offset"] == offset, arrays)
        for offset in range(block_size)
    }
    summary = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": checkpoint_sha256(CHECKPOINT),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "population": {
            "validation_batches": batches_processed,
            "validation_windows": first_window,
            "sparse_active_query_positions_per_window": int(active_position.sum()),
            "kv_groups": hkv,
            "group_rows": row_count,
            "full_held_out_scan": args.max_batches is None,
        },
        "config": {
            "sequence_length": sequence_length,
            "block_size": block_size,
            "top_k": cfg.model.msa_top_k,
            "q_heads": hq,
            "kv_heads": hkv,
            "group_size": hq // hkv,
        },
        "definition": {
            "teacher": "每个 Q head 独立 softmax，再在共享 KV head 的 Q-head group 内平均 probability",
            "neff": "block probability sum / block 内最大 token probability",
            "neff_fraction": "N_eff / 当前 block 的可见 token 数；越接近 1 越弥散，越接近下界越尖锐",
            "local": "query 所在 block 的 causal-visible prefix",
            "peak_nonlocal": "先按 block 内最大 token probability 选择历史 block",
            "total_nonlocal": "先按 block probability sum 选择历史 block",
        },
        "evidence_boundary": [
            "不读取 Index score",
            "不计算 Coverage、NLL 或 FULL/SPARSE 差异",
            "group teacher 的弥散可能来自单 head 内弥散，也可能来自 group 内 Q heads 峰值不一致",
        ],
        "overall": summarize(all_mask, arrays),
        "by_block_offset": by_offset,
        "checks": {
            "probability_sum_max_abs_error": probability_sum_max_error,
            "row_count_matches_formula": row_count == expected_group_rows,
            "neff_ranges_valid": True,
            "nonlocal_ids_are_prior_blocks": True,
            "token_audit_identity": identity_check,
        },
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = AUDIT_DIR / f"{args.output_stem}.json"
    csv_path = AUDIT_DIR / f"{args.output_stem}_by_group_row.csv"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_rows(csv_path, arrays)

    print(
        json.dumps(
            {
                "population": summary["population"],
                "overall": summary["overall"],
                "checks": summary["checks"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
