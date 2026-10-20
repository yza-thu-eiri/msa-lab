#!/usr/bin/env python3
"""回放 layer1-50k 中 correctness 与 NTP-gap 方向冲突的 token。"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs" / "c06_c_historical_paired_audit"
CHECKPOINT = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"
SOURCE_CSV = AUDIT_DIR / "layer1_step50000_token_effects.csv"
OUTPUT_JSON = AUDIT_DIR / "layer1_step50000_odd_flip_replay.json"
OUTPUT_CSV = AUDIT_DIR / "layer1_step50000_odd_flip_replay.csv"
OUTPUT_MD = AUDIT_DIR / "layer1_step50000_odd_flip_casebook.md"
TOP_K = 5
CONTROL_COUNT = 8


def autocast_context(device: torch.device, dtype_name: str):
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def display_char(char: str) -> str:
    return {"\n": "\\n", "\t": "\\t", " ": "␠"}.get(char, char)


def load_selected_rows() -> list[dict[str, Any]]:
    with SOURCE_CSV.open(newline="") as handle:
        source = list(csv.DictReader(handle))
    for index, row in enumerate(source):
        row["source_row"] = index
        row["token_ntp_gap_float"] = float(row["token_ntp_gap"])
        row["outcome_category_int"] = int(row["outcome_category"])

    odd_c = [
        row
        for row in source
        if row["outcome_category_int"] == 1 and row["token_ntp_gap_float"] < -1e-6
    ]
    odd_d = [
        row
        for row in source
        if row["outcome_category_int"] == 2 and row["token_ntp_gap_float"] > 1e-6
    ]
    if len(odd_c) != 30 or len(odd_d) != 28:
        raise RuntimeError(f"异常翻转计数改变：odd C={len(odd_c)}, odd D={len(odd_d)}")

    def controls(category: int) -> list[dict[str, Any]]:
        candidates = [row for row in source if row["outcome_category_int"] == category]
        median = float(np.median([row["token_ntp_gap_float"] for row in candidates]))
        return sorted(
            candidates,
            key=lambda row: (abs(row["token_ntp_gap_float"] - median), row["source_row"]),
        )[:CONTROL_COUNT]

    selected: dict[int, dict[str, Any]] = {}
    for label, rows in (
        ("odd_c_nll_improved", odd_c),
        ("odd_d_nll_worsened", odd_d),
        ("control_c_median_gap", controls(1)),
        ("control_d_median_gap", controls(2)),
    ):
        for row in rows:
            item = selected.setdefault(row["source_row"], dict(row))
            item.setdefault("selection_labels", []).append(label)
    return [selected[index] for index in sorted(selected)]


def arm_record(
    logits: torch.Tensor,
    target_id: int,
    tokenizer: CharTokenizer,
) -> dict[str, Any]:
    logits = logits.float()
    log_probability = F.log_softmax(logits, dim=-1)
    probability = log_probability.exp()
    target_logit = logits[target_id]
    target_probability = probability[target_id]
    other_logits = logits.clone()
    other_logits[target_id] = -torch.inf
    competitor_id = int(other_logits.argmax().item())
    top_probability, top_ids = torch.topk(probability, k=TOP_K)
    target_rank = int((logits > target_logit).sum().item()) + 1
    competitor_probability = probability[competitor_id]
    return {
        "target_logit": float(target_logit.item()),
        "target_probability": float(target_probability.item()),
        "target_rank": target_rank,
        "top1_token_id": int(logits.argmax().item()),
        "top1_char": display_char(tokenizer.id_to_char[int(logits.argmax().item())]),
        "competitor_token_id": competitor_id,
        "competitor_char": display_char(tokenizer.id_to_char[competitor_id]),
        "competitor_logit": float(logits[competitor_id].item()),
        "competitor_probability": float(competitor_probability.item()),
        "target_margin": float((target_logit - logits[competitor_id]).item()),
        "residual_probability_mass": float(
            (1.0 - target_probability - competitor_probability).item()
        ),
        "entropy": float((-(probability * log_probability).sum()).item()),
        "top_candidates": [
            {
                "token_id": int(token_id.item()),
                "char": display_char(tokenizer.id_to_char[int(token_id.item())]),
                "logit": float(logits[int(token_id.item())].item()),
                "probability": float(token_probability.item()),
            }
            for token_probability, token_id in zip(top_probability, top_ids, strict=True)
        ],
    }


def summarize(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    members = [record for record in records if label in record["selection_labels"]]

    def values(path: tuple[str, ...]) -> np.ndarray:
        result = []
        for record in members:
            value: Any = record
            for key in path:
                value = value[key]
            result.append(float(value))
        return np.asarray(result, dtype=np.float64)

    def stats(array: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(array.mean()),
            "p10": float(np.quantile(array, 0.10)),
            "p50": float(np.quantile(array, 0.50)),
            "p90": float(np.quantile(array, 0.90)),
        }

    full_target = values(("full", "target_probability"))
    sparse_target = values(("sparse", "target_probability"))
    full_competitor = values(("full", "competitor_probability"))
    sparse_competitor = values(("sparse", "competitor_probability"))
    full_residual = values(("full", "residual_probability_mass"))
    sparse_residual = values(("sparse", "residual_probability_mass"))
    full_margin = values(("full", "target_margin"))
    sparse_margin = values(("sparse", "target_margin"))
    full_entropy = values(("full", "entropy"))
    sparse_entropy = values(("sparse", "entropy"))
    return {
        "count": len(members),
        "target_probability": {
            "full": stats(full_target),
            "sparse": stats(sparse_target),
            "delta": stats(sparse_target - full_target),
        },
        "highest_non_target_probability": {
            "full": stats(full_competitor),
            "sparse": stats(sparse_competitor),
            "delta": stats(sparse_competitor - full_competitor),
        },
        "residual_probability_mass": {
            "full": stats(full_residual),
            "sparse": stats(sparse_residual),
            "delta": stats(sparse_residual - full_residual),
        },
        "target_margin": {
            "full": stats(full_margin),
            "sparse": stats(sparse_margin),
            "delta": stats(sparse_margin - full_margin),
        },
        "entropy": {
            "full": stats(full_entropy),
            "sparse": stats(sparse_entropy),
            "delta": stats(sparse_entropy - full_entropy),
        },
        "same_highest_non_target_fraction": float(
            np.mean(
                [
                    record["full"]["competitor_token_id"]
                    == record["sparse"]["competitor_token_id"]
                    for record in members
                ]
            )
        ),
    }


def write_flat_csv(records: list[dict[str, Any]]) -> None:
    fields = [
        "source_row",
        "selection_labels",
        "validation_window",
        "query_position",
        "validation_input_offset",
        "context_tail",
        "target_char",
        "token_ntp_gap",
        "attention_mass_loss_mean",
        "full_top1_char",
        "sparse_top1_char",
        "full_target_probability",
        "sparse_target_probability",
        "full_competitor_char",
        "sparse_competitor_char",
        "full_competitor_probability",
        "sparse_competitor_probability",
        "full_target_margin",
        "sparse_target_margin",
        "full_residual_probability_mass",
        "sparse_residual_probability_mass",
        "full_entropy",
        "sparse_entropy",
    ]
    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "source_row": record["source_row"],
                    "selection_labels": ";".join(record["selection_labels"]),
                    "validation_window": record["validation_window"],
                    "query_position": record["query_position"],
                    "validation_input_offset": record["validation_input_offset"],
                    "context_tail": record["context_tail"].replace("\n", "\\n"),
                    "target_char": record["target_char"],
                    "token_ntp_gap": record["token_ntp_gap"],
                    "attention_mass_loss_mean": record["attention_mass_loss_mean"],
                    "full_top1_char": record["full"]["top1_char"],
                    "sparse_top1_char": record["sparse"]["top1_char"],
                    "full_target_probability": record["full"]["target_probability"],
                    "sparse_target_probability": record["sparse"]["target_probability"],
                    "full_competitor_char": record["full"]["competitor_char"],
                    "sparse_competitor_char": record["sparse"]["competitor_char"],
                    "full_competitor_probability": record["full"]["competitor_probability"],
                    "sparse_competitor_probability": record["sparse"]["competitor_probability"],
                    "full_target_margin": record["full"]["target_margin"],
                    "sparse_target_margin": record["sparse"]["target_margin"],
                    "full_residual_probability_mass": record["full"]["residual_probability_mass"],
                    "sparse_residual_probability_mass": record["sparse"]["residual_probability_mass"],
                    "full_entropy": record["full"]["entropy"],
                    "sparse_entropy": record["sparse"]["entropy"],
                }
            )


def write_casebook(records: list[dict[str, Any]], summaries: dict[str, Any]) -> None:
    lines = [
        "# Layer1-50k odd correctness/NTP flips",
        "",
        "本文件由固定 checkpoint 与预声明成员规则生成；上下文尾部最长 64 个字符。",
        "",
        "## Aggregate summary",
        "",
        "| group | N | target p full→sparse (mean) | max-other p full→sparse | margin full→sparse | residual mass full→sparse | entropy full→sparse |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, summary in summaries.items():
        lines.append(
            "| {label} | {count} | {tf:.4f}→{ts:.4f} | {cf:.4f}→{cs:.4f} | "
            "{mf:+.4f}→{ms:+.4f} | {rf:.4f}→{rs:.4f} | {ef:.4f}→{es:.4f} |".format(
                label=label,
                count=summary["count"],
                tf=summary["target_probability"]["full"]["mean"],
                ts=summary["target_probability"]["sparse"]["mean"],
                cf=summary["highest_non_target_probability"]["full"]["mean"],
                cs=summary["highest_non_target_probability"]["sparse"]["mean"],
                mf=summary["target_margin"]["full"]["mean"],
                ms=summary["target_margin"]["sparse"]["mean"],
                rf=summary["residual_probability_mass"]["full"]["mean"],
                rs=summary["residual_probability_mass"]["sparse"]["mean"],
                ef=summary["entropy"]["full"]["mean"],
                es=summary["entropy"]["sparse"]["mean"],
            )
        )

    for label in ("odd_c_nll_improved", "odd_d_nll_worsened"):
        lines.extend(
            [
                "",
                f"## {label}",
                "",
                "| row | context tail -> target | FULL top1 / target p / margin | SPARSE top1 / target p / margin | NTP gap |",
                "|---:|---|---|---|---:|",
            ]
        )
        members = [record for record in records if label in record["selection_labels"]]
        members.sort(key=lambda record: abs(float(record["token_ntp_gap"])), reverse=True)
        for record in members:
            context = record["context_tail"].replace("\n", "↵").replace("|", "\\|")
            lines.append(
                "| {row} | `{context}` -> `{target}` | `{ftop}` / {fp:.4f} / {fm:+.4f} | "
                "`{stop}` / {sp:.4f} / {sm:+.4f} | {gap:+.4f} |".format(
                    row=record["source_row"],
                    context=context,
                    target=record["target_char"],
                    ftop=record["full"]["top1_char"],
                    fp=record["full"]["target_probability"],
                    fm=record["full"]["target_margin"],
                    stop=record["sparse"]["top1_char"],
                    sp=record["sparse"]["target_probability"],
                    sm=record["sparse"]["target_margin"],
                    gap=float(record["token_ntp_gap"]),
                )
            )
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    selected = load_selected_rows()
    by_window: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_window[int(row["validation_window"])].append(row)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("odd-flip replay 要求 CUDA")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    text = load_tiny_shakespeare_text(ROOT / str(cfg.train.corpus_path))
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(tokenizer.encode(text), train_fraction=cfg.train.train_fraction)
    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)

    replayed: list[dict[str, Any]] = []
    first_window = 0
    with torch.no_grad():
        for input_ids, labels in iter_validation_batches(
            valid_ids,
            batch_size=cfg.train.batch_size,
            seq_len=cfg.train.seq_len,
        ):
            current_windows = set(range(first_window, first_window + input_ids.shape[0]))
            wanted_windows = current_windows.intersection(by_window)
            if wanted_windows:
                input_device = input_ids.to(device)
                labels_device = labels.to(device)
                with autocast_context(device, cfg.train.dtype):
                    full = model(input_device, labels_device, main_mode="full", return_aux=True)
                    sparse = model(input_device, labels_device, main_mode="sparse", return_aux=True)
                for window in sorted(wanted_windows):
                    local_batch = window - first_window
                    for source in by_window[window]:
                        query = int(source["query_position"])
                        target_id = int(source["target_token_id"])
                        if int(labels[local_batch, query]) != target_id:
                            raise RuntimeError("source CSV 与 validation target 不一致")
                        offset = int(source["validation_input_offset"])
                        context_start = max(0, offset - 63)
                        context = tokenizer.decode(valid_ids[context_start : offset + 1])
                        record = {
                            key: source[key]
                            for key in (
                                "source_row",
                                "selection_labels",
                                "validation_window",
                                "query_position",
                                "validation_input_offset",
                                "attention_mass_loss_group_0",
                                "attention_mass_loss_group_1",
                                "attention_mass_loss_mean",
                                "selected_block_group_0_slot_0",
                                "selected_block_group_0_slot_1",
                                "selected_block_group_1_slot_0",
                                "selected_block_group_1_slot_1",
                                "centered_logits_delta_rms",
                                "output_kl_full_to_sparse",
                                "token_ntp_gap",
                            )
                        }
                        record.update(
                            {
                                "context_tail": context,
                                "input_char": display_char(tokenizer.id_to_char[int(input_ids[local_batch, query])]),
                                "target_token_id": target_id,
                                "target_char": display_char(tokenizer.id_to_char[target_id]),
                                "full": arm_record(full.logits[local_batch, query], target_id, tokenizer),
                                "sparse": arm_record(sparse.logits[local_batch, query], target_id, tokenizer),
                            }
                        )
                        replay_gap = -np.log(record["sparse"]["target_probability"]) + np.log(
                            record["full"]["target_probability"]
                        )
                        if abs(replay_gap - float(source["token_ntp_gap"])) > 1e-4:
                            raise RuntimeError("replay NTP gap 与 source CSV 不一致")
                        replayed.append(record)
            first_window += input_ids.shape[0]

    if len(replayed) != len(selected):
        raise RuntimeError(f"未完整回放选择集：{len(replayed)} != {len(selected)}")
    replayed.sort(key=lambda record: int(record["source_row"]))
    labels = (
        "odd_c_nll_improved",
        "odd_d_nll_worsened",
        "control_c_median_gap",
        "control_d_median_gap",
    )
    summaries = {label: summarize(replayed, label) for label in labels}

    odd_c = [record for record in replayed if "odd_c_nll_improved" in record["selection_labels"]]
    odd_d = [record for record in replayed if "odd_d_nll_worsened" in record["selection_labels"]]
    odd_c_full_margin = np.asarray([record["full"]["target_margin"] for record in odd_c])
    odd_c_sparse_margin = np.asarray([record["sparse"]["target_margin"] for record in odd_c])
    odd_d_full_margin = np.asarray([record["full"]["target_margin"] for record in odd_d])
    odd_d_sparse_margin = np.asarray([record["sparse"]["target_margin"] for record in odd_d])
    checks = {
        "odd_c_all_target_probability_increased": all(
            record["sparse"]["target_probability"] > record["full"]["target_probability"]
            for record in odd_c
        ),
        "odd_c_all_margin_nonnegative_to_nonpositive": bool(
            np.all(odd_c_full_margin >= 0) and np.all(odd_c_sparse_margin <= 0)
        ),
        "odd_c_strict_positive_to_negative_count": int(
            ((odd_c_full_margin > 0) & (odd_c_sparse_margin < 0)).sum()
        ),
        "odd_c_full_zero_margin_count": int((odd_c_full_margin == 0).sum()),
        "odd_c_sparse_zero_margin_count": int((odd_c_sparse_margin == 0).sum()),
        "odd_d_all_target_probability_decreased": all(
            record["sparse"]["target_probability"] < record["full"]["target_probability"]
            for record in odd_d
        ),
        "odd_d_all_margin_nonpositive_to_nonnegative": bool(
            np.all(odd_d_full_margin <= 0) and np.all(odd_d_sparse_margin >= 0)
        ),
        "odd_d_strict_negative_to_positive_count": int(
            ((odd_d_full_margin < 0) & (odd_d_sparse_margin > 0)).sum()
        ),
        "odd_d_full_zero_margin_count": int((odd_d_full_margin == 0).sum()),
        "odd_d_sparse_zero_margin_count": int((odd_d_sparse_margin == 0).sum()),
    }
    boolean_checks = [value for value in checks.values() if isinstance(value, bool)]
    if not all(boolean_checks):
        raise RuntimeError(f"异常翻转机制 invariant 未满足：{checks}")

    output = {
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "selection_contract": {
            "odd_c_nll_improved": "outcome 1 and token_ntp_gap < -1e-6; all rows",
            "odd_d_nll_worsened": "outcome 2 and token_ntp_gap > +1e-6; all rows",
            "controls": f"{CONTROL_COUNT} rows nearest each C/D signed-gap median; source-row tie break",
        },
        "checks": checks,
        "summaries": summaries,
        "records": replayed,
    }
    OUTPUT_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_flat_csv(replayed)
    write_casebook(replayed, summaries)
    print(json.dumps({"checks": checks, "summaries": summaries}, indent=2), flush=True)
    print(f"wrote {OUTPUT_JSON}", flush=True)
    print(f"wrote {OUTPUT_CSV}", flush=True)
    print(f"wrote {OUTPUT_MD}", flush=True)


if __name__ == "__main__":
    main()
