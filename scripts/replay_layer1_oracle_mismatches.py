#!/usr/bin/env python3
"""只重放 58 个异常翻转中 Router support 不等于 mass-Oracle 的 token。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from audit_layer1_oracle_selection import autocast_context, full_block_mass_gqa
from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.reference.selection import select_topk_blocks


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
CHECKPOINT = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"
SELECTION_CSV = AUDIT_DIR / "layer1_step50000_oracle_selection_by_token.csv"
OUTPUT_JSON = AUDIT_DIR / "layer1_step50000_oracle_mismatch_replay.json"
OUTPUT_CSV = AUDIT_DIR / "layer1_step50000_oracle_mismatch_replay.csv"


def forward_with_fixed_support(
    model,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    layer_id: int,
    block_ids: torch.Tensor,
):
    positions = torch.arange(input_ids.shape[1], device=input_ids.device)
    x = model.token_embedding(input_ids) + model.position_embedding(positions)[None]
    for index, block in enumerate(model.blocks):
        x_attn = block.ln1(x)
        if index == layer_id:
            attn_out, _ = block.attn(
                x_attn,
                main_mode="sparse",
                fixed_block_ids=block_ids,
                return_aux=False,
            )
        else:
            attn_out, _ = block.attn(x_attn, return_aux=False)
        x = x + attn_out
        x = x + block.ffn(block.ln2(x))
    logits = model.lm_head(model.final_norm(x))
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
    return logits, loss


def arm(logits: torch.Tensor, target_id: int) -> dict[str, Any]:
    logits = logits.float()
    logp = F.log_softmax(logits, dim=-1)
    top1_id = int(logits.argmax().item())
    return {
        "top1_token_id": top1_id,
        "target_probability": float(logp[target_id].exp().item()),
        "target_nll": float(-logp[target_id].item()),
        "correct": top1_id == target_id,
    }


def main() -> None:
    selected: dict[tuple[int, int], dict[str, Any]] = {}
    with SELECTION_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            outcome = int(row["outcome_category"])
            ntp_gap = float(row["token_ntp_gap"])
            odd = (outcome == 1 and ntp_gap < -1e-6) or (
                outcome == 2 and ntp_gap > 1e-6
            )
            mismatch = row["oracle_match_group_0"] == "False" or row[
                "oracle_match_group_1"
            ] == "False"
            if odd and mismatch:
                key = (int(row["validation_window"]), int(row["query_position"]))
                selected[key] = row
    if len(selected) != 16:
        raise RuntimeError(f"预期 16 个 Oracle-mismatch odd token，实际 {len(selected)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Oracle mismatch replay 要求 CUDA")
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

    records: list[dict[str, Any]] = []
    first_window = 0
    try:
        with torch.no_grad():
            for input_ids, labels in iter_validation_batches(
                valid_ids,
                batch_size=cfg.train.batch_size,
                seq_len=cfg.train.seq_len,
            ):
                batch_size = input_ids.shape[0]
                local_rows = [
                    index
                    for index in range(batch_size)
                    if any(window == first_window + index for window, _query in selected)
                ]
                if not local_rows:
                    first_window += batch_size
                    continue
                input_ids = input_ids[local_rows].to(device)
                labels = labels[local_rows].to(device)
                global_windows = [first_window + index for index in local_rows]

                with autocast_context(device, cfg.train.dtype):
                    full = model(input_ids, labels, main_mode="full", return_aux=True)
                hq = cfg.model.n_q_heads
                hkv = cfg.model.n_kv_heads
                head_dim = cfg.model.d_model // hq
                q = captures["q"].view(len(local_rows), cfg.train.seq_len, hq, head_dim)
                k = captures["k"].view(len(local_rows), cfg.train.seq_len, hkv, head_dim)
                block_mass = full_block_mass_gqa(
                    q, k, block_size=cfg.model.msa_block_size
                )
                oracle_ids, _ = select_topk_blocks(
                    block_mass,
                    block_size=cfg.model.msa_block_size,
                    k=cfg.model.msa_top_k,
                )
                router_ids = full.aux[f"layer_{layer_id}.block_ids"]
                with autocast_context(device, cfg.train.dtype):
                    router = model(input_ids, labels, main_mode="sparse", return_aux=False)
                    oracle_logits, _ = forward_with_fixed_support(
                        model,
                        input_ids,
                        labels,
                        layer_id=layer_id,
                        block_ids=oracle_ids,
                    )

                for local_index, window in enumerate(global_windows):
                    queries = [query for candidate, query in selected if candidate == window]
                    for query in queries:
                        target_id = int(labels[local_index, query].item())
                        source = selected[(window, query)]
                        full_arm = arm(full.logits[local_index, query], target_id)
                        router_arm = arm(router.logits[local_index, query], target_id)
                        oracle_arm = arm(oracle_logits[local_index, query], target_id)
                        if full_arm["correct"] == router_arm["correct"]:
                            raise RuntimeError("odd token 的 FULL/Router correctness 未复现")
                        records.append(
                            {
                                "validation_window": window,
                                "query_position": query,
                                "outcome_category": int(source["outcome_category"]),
                                "target_token_id": target_id,
                                "target_char": tokenizer.id_to_char[target_id],
                                "router_blocks": router_ids[local_index, query].cpu().tolist(),
                                "oracle_blocks": oracle_ids[local_index, query].cpu().tolist(),
                                "full": full_arm,
                                "router": router_arm,
                                "oracle": oracle_arm,
                                "router_ntp_gap": router_arm["target_nll"]
                                - full_arm["target_nll"],
                                "oracle_ntp_gap": oracle_arm["target_nll"]
                                - full_arm["target_nll"],
                                "oracle_matches_full_top1": oracle_arm["top1_token_id"]
                                == full_arm["top1_token_id"],
                                "oracle_matches_router_top1": oracle_arm["top1_token_id"]
                                == router_arm["top1_token_id"],
                            }
                        )
                first_window += batch_size
    finally:
        for handle in handles:
            handle.remove()

    records.sort(key=lambda record: (record["validation_window"], record["query_position"]))
    if len(records) != len(selected):
        raise RuntimeError(f"只重放到 {len(records)}/{len(selected)} 个目标 token")

    def cohort(outcome: int | None) -> dict[str, Any]:
        members = [
            record
            for record in records
            if outcome is None or record["outcome_category"] == outcome
        ]
        router_gap = torch.tensor([record["router_ntp_gap"] for record in members])
        oracle_gap = torch.tensor([record["oracle_ntp_gap"] for record in members])
        return {
            "count": len(members),
            "oracle_matches_full_top1_count": sum(
                record["oracle_matches_full_top1"] for record in members
            ),
            "oracle_matches_router_top1_count": sum(
                record["oracle_matches_router_top1"] for record in members
            ),
            "oracle_correct_count": sum(record["oracle"]["correct"] for record in members),
            "router_ntp_gap_mean": float(router_gap.mean().item()),
            "oracle_ntp_gap_mean": float(oracle_gap.mean().item()),
            "oracle_minus_router_ntp_gap_mean": float((oracle_gap - router_gap).mean().item()),
        }

    result = {
        "scope": "only odd C/D tokens whose Router support differs from mass-Oracle",
        "excluded_identity_support_odd_tokens": 42,
        "summary": {
            "all_mismatches": cohort(None),
            "odd_c_nll_improved": cohort(1),
            "odd_d_nll_worsened": cohort(2),
        },
        "records": records,
    }
    OUTPUT_JSON.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fields = [
        "validation_window",
        "query_position",
        "outcome_category",
        "target_char",
        "router_ntp_gap",
        "oracle_ntp_gap",
        "full_top1",
        "router_top1",
        "oracle_top1",
        "oracle_correct",
        "oracle_matches_full_top1",
        "oracle_matches_router_top1",
        "router_blocks",
        "oracle_blocks",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "validation_window": record["validation_window"],
                    "query_position": record["query_position"],
                    "outcome_category": record["outcome_category"],
                    "target_char": record["target_char"],
                    "router_ntp_gap": record["router_ntp_gap"],
                    "oracle_ntp_gap": record["oracle_ntp_gap"],
                    "full_top1": record["full"]["top1_token_id"],
                    "router_top1": record["router"]["top1_token_id"],
                    "oracle_top1": record["oracle"]["top1_token_id"],
                    "oracle_correct": record["oracle"]["correct"],
                    "oracle_matches_full_top1": record["oracle_matches_full_top1"],
                    "oracle_matches_router_top1": record["oracle_matches_router_top1"],
                    "router_blocks": json.dumps(record["router_blocks"]),
                    "oracle_blocks": json.dumps(record["oracle_blocks"]),
                }
            )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {OUTPUT_JSON}", flush=True)
    print(f"wrote {OUTPUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
