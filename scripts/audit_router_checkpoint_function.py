#!/usr/bin/env python3
"""重放同一 fixed batch，审计 Router checkpoint 的参数到函数变化链。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    load_tiny_shakespeare_text,
    sample_next_token_batch,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/c06_b25_fixed_batch_index_1x_until_stopped.json"
RUN = ROOT / "runs/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal"
CHECKPOINTS = [
    ("source", ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_20000.pt"),
    ("5k", RUN / "checkpoint_step_5000.pt"),
    ("20k", RUN / "checkpoint_step_20000.pt"),
    ("50k", RUN / "checkpoint_step_50000.pt"),
    ("100k", RUN / "checkpoint_step_100000.pt"),
    ("final", RUN / "checkpoint_final.pt"),
]
OUTPUT = RUN / "fixed_batch_function_audit.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def rms(value: torch.Tensor) -> float:
    return value.float().square().mean().sqrt().item()


def quantiles(value: torch.Tensor) -> dict[str, float]:
    value = value.float().flatten()
    return {
        "mean": value.mean().item(),
        "p50": torch.quantile(value, 0.50).item(),
        "p90": torch.quantile(value, 0.90).item(),
        "p99": torch.quantile(value, 0.99).item(),
        "max": value.max().item(),
    }


def signed_delta_summary(value: torch.Tensor) -> dict[str, float]:
    value = value.float().flatten()
    return {
        "mean": value.mean().item(),
        "mean_abs": value.abs().mean().item(),
        "p01": torch.quantile(value, 0.01).item(),
        "p10": torch.quantile(value, 0.10).item(),
        "p50": torch.quantile(value, 0.50).item(),
        "p90": torch.quantile(value, 0.90).item(),
        "p99": torch.quantile(value, 0.99).item(),
    }


def masked_center(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    count = support.sum(dim=-1, keepdim=True)
    row_mean = logits.masked_fill(~support, 0).sum(dim=-1, keepdim=True) / count
    return (logits - row_mean).masked_fill(~support, 0)


def masked_rms(value: torch.Tensor, support: torch.Tensor) -> float:
    selected = value.masked_select(support)
    return selected.float().square().mean().sqrt().item()


def relative_delta(current: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm((current - reference).float())
    denominator = torch.linalg.vector_norm(reference.float())
    return (numerator / denominator).item()


def main() -> None:
    cfg = ExperimentConfig.load(CONFIG)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("本审计要求 CUDA，以复现训练时的 bf16 projection 路径")
    for _, path in CHECKPOINTS:
        if not path.is_file():
            raise FileNotFoundError(path)

    text = load_tiny_shakespeare_text(ROOT / cfg.train.corpus_path)
    tokenizer = CharTokenizer.from_text(text)
    train_ids, _ = split_train_valid(
        tokenizer.encode(text),
        train_fraction=cfg.train.train_fraction,
    )
    generator = torch.Generator(device="cpu").manual_seed(cfg.train.seed + 1)
    input_ids, labels = sample_next_token_batch(
        train_ids,
        batch_size=cfg.train.batch_size,
        seq_len=cfg.train.seq_len,
        generator=generator,
    )
    batch_hashes = {
        "input_ids_sha256": tensor_sha256(input_ids),
        "labels_sha256": tensor_sha256(labels),
    }
    input_ids = input_ids.to(device)
    labels = labels.to(device)

    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).to(device).eval()
    attention = model.blocks[cfg.model.msa_layer_id].attn
    captures: dict[str, torch.Tensor] = {}
    handles = []
    for name in ("q_proj", "k_proj", "q_idx_proj", "k_idx_proj"):
        module = getattr(attention, name)

        def capture(_module: Any, _inputs: Any, output: torch.Tensor, *, key: str = name) -> None:
            captures[key] = output.detach().float().cpu()

        handles.append(module.register_forward_hook(capture))

    batch_size, sequence_length = input_ids.shape
    hq = cfg.model.n_q_heads
    hkv = cfg.model.n_kv_heads
    group_size = hq // hkv
    head_dim = cfg.model.d_model // hq
    didx = cfg.model.msa_index_dim
    causal = torch.arange(sequence_length)[:, None] >= torch.arange(sequence_length)[None, :]
    index_support = causal[None, :, None, :].expand(batch_size, -1, hkv, -1)
    main_support = index_support.unsqueeze(-2)
    choice_rows = torch.arange(sequence_length) > 0

    records: list[dict[str, Any]] = []
    source_m: torch.Tensor | None = None
    source_teacher: torch.Tensor | None = None
    previous: dict[str, torch.Tensor] | None = None

    for label, path in CHECKPOINTS:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"], strict=True)
        captures.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(
                input_ids,
                labels,
                main_mode="full",
                compute_routing_kl=True,
            )

        q = captures["q_proj"].view(batch_size, sequence_length, hq, head_dim)
        k = captures["k_proj"].view(batch_size, sequence_length, hkv, head_dim)
        qi = captures["q_idx_proj"].view(batch_size, sequence_length, hkv, didx)
        ki = captures["k_idx_proj"].view(batch_size, sequence_length, 1, didx)

        q_grouped = q.view(batch_size, sequence_length, hkv, group_size, head_dim)
        main_logits = torch.einsum("bnhgd,bmhd->bnhgm", q_grouped, k) / math.sqrt(head_dim)
        main_prob = torch.softmax(main_logits.masked_fill(~main_support, float("-inf")), dim=-1)
        teacher = main_prob.mean(dim=-2)

        index_logits = torch.einsum("bnhd,bmd->bnhm", qi, ki.squeeze(2)) / math.sqrt(didx)
        student = torch.softmax(index_logits.masked_fill(~index_support, float("-inf")), dim=-1)
        centered_logits = masked_center(index_logits, index_support)
        row_kl = (
            teacher
            * (teacher.clamp_min(1e-30).log() - student.clamp_min(1e-30).log())
        ).sum(dim=-1)
        choice_row_kl = row_kl[:, choice_rows, :]

        q_weight = payload["model"][f"blocks.{cfg.model.msa_layer_id}.attn.q_idx_proj.weight"].float()
        k_weight = payload["model"][f"blocks.{cfg.model.msa_layer_id}.attn.k_idx_proj.weight"].float()
        q_weight = q_weight.view(hkv, didx, cfg.model.d_model)
        effective_m = torch.stack([q_weight[h].T @ k_weight for h in range(hkv)])
        if source_m is None:
            source_m = effective_m.clone()
        if source_teacher is None:
            source_teacher = teacher.clone()
        teacher_max_delta = (teacher - source_teacher).abs().max().item()

        teacher_top1 = teacher[:, choice_rows, :].argmax(dim=-1)
        student_top1 = student[:, choice_rows, :].argmax(dim=-1)
        record: dict[str, Any] = {
            "label": label,
            "checkpoint": str(path.relative_to(ROOT)),
            "checkpoint_sha256": file_sha256(path),
            "global_step": int(payload["trainer_state"]["global_step"]),
            "logged_routing_kl_replay": float(output.aux[f"layer_{cfg.model.msa_layer_id}.routing_kl"]),
            "recomputed_routing_kl_all_rows": row_kl.mean().item(),
            "row_kl_choice_rows": quantiles(choice_row_kl),
            "teacher_top1_match_fraction_choice_rows": (teacher_top1 == student_top1).float().mean().item(),
            "teacher_max_abs_delta_from_source": teacher_max_delta,
            "q_projection_rms": rms(qi),
            "k_projection_rms": rms(ki),
            "centered_logit_rms": masked_rms(centered_logits, index_support),
            "effective_m_norm_per_group": [
                torch.linalg.vector_norm(effective_m[h]).item() for h in range(hkv)
            ],
            "effective_m_relative_delta_from_source_per_group": [
                relative_delta(effective_m[h], source_m[h]) for h in range(hkv)
            ],
        }

        if previous is not None:
            logit_delta = centered_logits - previous["centered_logits"]
            midpoint = 0.5 * (student + previous["student"])
            js_row = 0.5 * (
                student
                * (student.clamp_min(1e-30).log() - midpoint.clamp_min(1e-30).log())
                + previous["student"]
                * (previous["student"].clamp_min(1e-30).log() - midpoint.clamp_min(1e-30).log())
            ).sum(dim=-1)
            row_delta = choice_row_kl - previous["choice_row_kl"]
            epsilon = 1e-7
            previous_top1 = previous["student"][:, choice_rows, :].argmax(dim=-1)
            record["from_previous"] = {
                "effective_m_relative_delta_per_group": [
                    relative_delta(effective_m[h], previous["effective_m"][h])
                    for h in range(hkv)
                ],
                "centered_logit_delta_rms": masked_rms(logit_delta, index_support),
                "centered_logit_delta_over_previous_rms": (
                    masked_rms(logit_delta, index_support)
                    / masked_rms(previous["centered_logits"], index_support)
                ),
                "student_js_mean_choice_rows": js_row[:, choice_rows, :].mean().item(),
                "row_kl_delta": signed_delta_summary(row_delta),
                "row_kl_improved_fraction": (row_delta < -epsilon).float().mean().item(),
                "row_kl_worsened_fraction": (row_delta > epsilon).float().mean().item(),
                "row_kl_stable_fraction": (row_delta.abs() <= epsilon).float().mean().item(),
                "student_top1_changed_fraction_choice_rows": (
                    student_top1 != previous_top1
                ).float().mean().item(),
            }

        previous = {
            "effective_m": effective_m,
            "centered_logits": centered_logits,
            "student": student,
            "choice_row_kl": choice_row_kl,
        }
        records.append(record)

    for handle in handles:
        handle.remove()

    result = {
        "scope": "same reconstructed fixed training batch; choice-row summaries exclude query position 0",
        "device": str(device),
        "projection_autocast_dtype": "bfloat16",
        "config": str(CONFIG.relative_to(ROOT)),
        "batch": batch_hashes,
        "records": records,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
