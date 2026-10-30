#!/usr/bin/env python3
"""在历史 checkpoint 上配对重放 FULL / ROUTER-SPARSE 的功能指标。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
CHECKPOINTS = (
    (0, 20_000, ROOT / "runs/c06_b2_msa_layer0_full_until_stopped/checkpoint_step_20000.pt"),
    (0, 50_000, ROOT / "runs/c06_b2_msa_layer0_full_until_stopped/checkpoint_step_50000.pt"),
    (1, 20_000, ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_20000.pt"),
    (1, 50_000, ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"),
)


def autocast_context(device: torch.device, dtype_name: str):
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(dtype_name)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def audit_checkpoint(
    checkpoint_path: Path,
    *,
    expected_layer: int,
    valid_ids: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    if cfg.model.msa_layer_id != expected_layer:
        raise ValueError("checkpoint 的 MSA layer 与审计表不一致")

    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    attention = model.blocks[expected_layer].attn

    captures: dict[str, torch.Tensor] = {}
    phase = ""

    def capture_projection(
        _module: Any,
        _inputs: Any,
        output: torch.Tensor,
        *,
        name: str,
    ) -> None:
        captures[f"{phase}.{name}"] = output.detach()

    handles = [
        attention.q_proj.register_forward_hook(
            lambda module, inputs, output: capture_projection(
                module, inputs, output, name="q"
            )
        ),
        attention.k_proj.register_forward_hook(
            lambda module, inputs, output: capture_projection(
                module, inputs, output, name="k"
            )
        ),
        attention.o_proj.register_forward_hook(
            lambda module, inputs, output: capture_projection(
                module, inputs, output, name="attention_output"
            )
        ),
    ]

    total_tokens = 0
    full_loss_sum = 0.0
    sparse_loss_sum = 0.0
    active_tokens = 0
    active_full_loss_sum = 0.0
    active_sparse_loss_sum = 0.0
    routing_rows = 0
    routing_kl_sum = 0.0
    coverage_sum = 0.0
    mass_loss_sum = 0.0
    output_delta_square_sum = 0.0
    output_full_square_sum = 0.0

    positions = torch.arange(cfg.train.seq_len, device=device)
    active_position = (
        positions // cfg.model.msa_block_size + 1 > cfg.model.msa_top_k
    )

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

                phase = "full"
                with autocast_context(device, cfg.train.dtype):
                    full = model(
                        input_ids,
                        labels,
                        main_mode="full",
                        compute_routing_kl=True,
                        return_aux=True,
                    )

                phase = "sparse"
                with autocast_context(device, cfg.train.dtype):
                    sparse = model(
                        input_ids,
                        labels,
                        main_mode="sparse",
                        return_aux=True,
                    )

                prefix = f"layer_{expected_layer}"
                full_block_ids = full.aux[f"{prefix}.block_ids"]
                sparse_block_ids = sparse.aux[f"{prefix}.block_ids"]
                if not torch.equal(full_block_ids, sparse_block_ids):
                    raise RuntimeError("FULL diagnostics 与 SPARSE 产生了不同 Router selection")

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
                selected_coverage = coverage[coverage_active]
                coverage_sum += selected_coverage.sum().item()
                mass_loss_sum += (1.0 - selected_coverage).sum().item()
                routing_rows += selected_coverage.numel()

                routing_kl = full.aux[f"{prefix}.routing_kl"]
                all_routing_rows = batch_size * sequence_length * hkv
                routing_kl_sum += routing_kl.float().item() * all_routing_rows

                full_token_loss = F.cross_entropy(
                    full.logits.float().reshape(-1, full.logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="none",
                ).view(batch_size, sequence_length)
                sparse_token_loss = F.cross_entropy(
                    sparse.logits.float().reshape(-1, sparse.logits.shape[-1]),
                    labels.reshape(-1),
                    reduction="none",
                ).view(batch_size, sequence_length)
                token_count = labels.numel()
                total_tokens += token_count
                full_loss_sum += full_token_loss.sum().item()
                sparse_loss_sum += sparse_token_loss.sum().item()

                active_token_mask = active_position[None, :].expand(batch_size, -1)
                active_tokens += active_token_mask.sum().item()
                active_full_loss_sum += full_token_loss[active_token_mask].sum().item()
                active_sparse_loss_sum += sparse_token_loss[active_token_mask].sum().item()

                full_attention_output = captures["full.attention_output"].float()
                sparse_attention_output = captures["sparse.attention_output"].float()
                active_output_mask = active_token_mask.unsqueeze(-1)
                output_delta_square_sum += (
                    (sparse_attention_output - full_attention_output)
                    .square()
                    .masked_select(active_output_mask)
                    .sum()
                    .item()
                )
                output_full_square_sum += (
                    full_attention_output.square()
                    .masked_select(active_output_mask)
                    .sum()
                    .item()
                )
    finally:
        for handle in handles:
            handle.remove()

    full_validation_loss = full_loss_sum / total_tokens
    sparse_validation_loss = sparse_loss_sum / total_tokens
    active_full_loss = active_full_loss_sum / active_tokens
    active_sparse_loss = active_sparse_loss_sum / active_tokens
    return {
        "layer": expected_layer,
        "global_step": int(payload["trainer_state"]["global_step"]),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "eval_tokens": total_tokens,
        "sparse_active_tokens": active_tokens,
        "sparse_active_routing_rows": routing_rows,
        "routing_kl": routing_kl_sum / (
            (total_tokens // cfg.train.seq_len) * cfg.train.seq_len * hkv
        ),
        "router_coverage": coverage_sum / routing_rows,
        "attention_mass_loss": mass_loss_sum / routing_rows,
        "attention_output_relative_rms": (
            output_delta_square_sum / output_full_square_sum
        ) ** 0.5,
        "full_validation_loss": full_validation_loss,
        "router_sparse_validation_loss": sparse_validation_loss,
        "ntp_loss_gap": sparse_validation_loss - full_validation_loss,
        "sparse_active_full_loss": active_full_loss,
        "sparse_active_router_sparse_loss": active_sparse_loss,
        "sparse_active_ntp_loss_gap": active_sparse_loss - active_full_loss,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("历史审计要求 CUDA，以复现训练时的 bf16 execution path")
    for _, _, checkpoint in CHECKPOINTS:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    first_payload = torch.load(CHECKPOINTS[0][2], map_location="cpu", weights_only=False)
    first_cfg = ExperimentConfig.from_dict(first_payload["config"])
    corpus_path = ROOT / str(first_cfg.train.corpus_path)
    text = load_tiny_shakespeare_text(corpus_path)
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text),
        train_fraction=first_cfg.train.train_fraction,
    )

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    writers = {
        layer: SummaryWriter(AUDIT_DIR / "tensorboard" / f"layer{layer}")
        for layer in (0, 1)
    }
    try:
        for layer, expected_step, checkpoint in CHECKPOINTS:
            print(f"auditing layer={layer} step={expected_step}: {checkpoint}", flush=True)
            record = audit_checkpoint(
                checkpoint,
                expected_layer=layer,
                valid_ids=valid_ids,
                device=device,
            )
            if record["global_step"] != expected_step:
                raise RuntimeError("checkpoint step 与审计表不一致")
            records.append(record)
            writer = writers[layer]
            writer.add_scalar("01_distribution/routing_kl", record["routing_kl"], expected_step)
            writer.add_scalar("02_selection/router_coverage", record["router_coverage"], expected_step)
            writer.add_scalar(
                "02_selection/attention_mass_loss",
                record["attention_mass_loss"],
                expected_step,
            )
            writer.add_scalar(
                "03_layer_output/relative_rms",
                record["attention_output_relative_rms"],
                expected_step,
            )
            for name in (
                "full_validation_loss",
                "router_sparse_validation_loss",
                "ntp_loss_gap",
                "sparse_active_ntp_loss_gap",
            ):
                writer.add_scalar(f"04_ntp/{name}", record[name], expected_step)
            writer.flush()
            print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
    finally:
        for writer in writers.values():
            writer.close()

    result = {
        "scope": "paired no-grad FULL vs ROUTER-SPARSE on deterministic held-out scan",
        "device": str(device),
        "records": sorted(records, key=lambda item: (item["global_step"], item["layer"])),
    }
    output_path = AUDIT_DIR / "historical_paired_metrics.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
