#!/usr/bin/env python3
"""审计固定 layer-1 checkpoint 中 FULL/SPARSE 扰动的逐节点传播。"""

from __future__ import annotations

import json
import math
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


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "runs/c06_c_historical_paired_audit"
CHECKPOINTS = (
    (20_000, ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_20000.pt"),
    (50_000, ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_50000.pt"),
)
NODE_NAMES = (
    "block_input",
    "ln1_output",
    "attention_output",
    "post_attention_residual",
    "ln2_output",
    "ffn_output",
    "block_output",
    "final_norm_output",
    "centered_logits",
)


def write_tensorboard(records: list[dict[str, Any]]) -> None:
    writer = SummaryWriter(AUDIT_DIR / "tensorboard" / "layer1_propagation")
    try:
        for record in records:
            step = record["global_step"]
            for name, stats in record["nodes"].items():
                writer.add_scalar(
                    f"05_propagation_relative_rms/{name}",
                    stats["relative_rms"],
                    step,
                )
                writer.add_scalar(
                    f"06_propagation_delta_rms/{name}",
                    stats["delta_rms"],
                    step,
                )
            for name, value in record["ffn_response"].items():
                writer.add_scalar(f"07_ffn_response/{name}", value, step)
            for name, value in record["model_output"].items():
                writer.add_scalar(f"08_model_output/{name}", value, step)
        writer.flush()
    finally:
        writer.close()


def autocast_context(device: torch.device, dtype_name: str):
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(dtype_name)
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def empty_pair_stats() -> dict[str, float]:
    return {
        "full_square_sum": 0.0,
        "sparse_square_sum": 0.0,
        "delta_square_sum": 0.0,
        "full_sparse_dot_sum": 0.0,
        "elements": 0.0,
    }


def update_pair_stats(
    stats: dict[str, float],
    full: torch.Tensor,
    sparse: torch.Tensor,
    active_tokens: torch.Tensor,
) -> None:
    mask = active_tokens.unsqueeze(-1).expand_as(full)
    full_selected = full.float()[mask]
    sparse_selected = sparse.float()[mask]
    delta = sparse_selected - full_selected
    stats["full_square_sum"] += full_selected.square().sum().item()
    stats["sparse_square_sum"] += sparse_selected.square().sum().item()
    stats["delta_square_sum"] += delta.square().sum().item()
    stats["full_sparse_dot_sum"] += (full_selected * sparse_selected).sum().item()
    stats["elements"] += full_selected.numel()


def finalize_pair_stats(stats: dict[str, float]) -> dict[str, float]:
    full_square = stats["full_square_sum"]
    sparse_square = stats["sparse_square_sum"]
    delta_square = stats["delta_square_sum"]
    elements = stats["elements"]
    return {
        "full_rms": math.sqrt(full_square / elements),
        "sparse_rms": math.sqrt(sparse_square / elements),
        "delta_rms": math.sqrt(delta_square / elements),
        "relative_rms": math.sqrt(delta_square / full_square),
        "full_sparse_cosine": stats["full_sparse_dot_sum"]
        / math.sqrt(full_square * sparse_square),
    }


def audit_checkpoint(
    checkpoint_path: Path,
    *,
    valid_ids: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    layer_id = cfg.model.msa_layer_id
    if layer_id != cfg.model.n_layers - 1:
        raise ValueError("本审计只处理作为最后一个 Transformer block 的单个 MSA layer")

    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    block = model.blocks[layer_id]
    attention = block.attn

    captures: dict[str, torch.Tensor] = {}
    phase = ""

    def save(name: str, value: torch.Tensor) -> None:
        captures[f"{phase}.{name}"] = value.detach()

    handles = [
        block.register_forward_pre_hook(
            lambda _module, inputs: save("block_input", inputs[0])
        ),
        block.ln1.register_forward_hook(
            lambda _module, _inputs, output: save("ln1_output", output)
        ),
        attention.o_proj.register_forward_hook(
            lambda _module, _inputs, output: save("attention_output", output)
        ),
        block.ln2.register_forward_pre_hook(
            lambda _module, inputs: save("post_attention_residual", inputs[0])
        ),
        block.ln2.register_forward_hook(
            lambda _module, _inputs, output: save("ln2_output", output)
        ),
        block.ffn.register_forward_hook(
            lambda _module, _inputs, output: save("ffn_output", output)
        ),
        block.register_forward_hook(
            lambda _module, _inputs, output: save("block_output", output[0])
        ),
        model.final_norm.register_forward_hook(
            lambda _module, _inputs, output: save("final_norm_output", output)
        ),
    ]

    node_stats = {name: empty_pair_stats() for name in NODE_NAMES}
    ffn_delta_dot = 0.0
    residual_delta_square = 0.0
    ffn_delta_square = 0.0
    block_delta_square = 0.0
    active_token_count = 0
    output_kl_sum = 0.0
    output_top1_match = 0
    true_log_probability_delta_sum = 0.0
    full_nll_sum = 0.0
    sparse_nll_sum = 0.0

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
                active_tokens = active_position[None, :].expand(batch_size, -1)

                phase = "full"
                with autocast_context(device, cfg.train.dtype):
                    full = model(input_ids, labels, main_mode="full", return_aux=True)

                phase = "sparse"
                with autocast_context(device, cfg.train.dtype):
                    sparse = model(input_ids, labels, main_mode="sparse", return_aux=True)

                prefix = f"layer_{layer_id}"
                if not torch.equal(
                    full.aux[f"{prefix}.block_ids"],
                    sparse.aux[f"{prefix}.block_ids"],
                ):
                    raise RuntimeError("FULL diagnostics 与 SPARSE selection 不一致")

                centered_full_logits = full.logits.float() - full.logits.float().mean(
                    dim=-1,
                    keepdim=True,
                )
                centered_sparse_logits = sparse.logits.float() - sparse.logits.float().mean(
                    dim=-1,
                    keepdim=True,
                )
                captures["full.centered_logits"] = centered_full_logits
                captures["sparse.centered_logits"] = centered_sparse_logits

                for name in NODE_NAMES:
                    update_pair_stats(
                        node_stats[name],
                        captures[f"full.{name}"],
                        captures[f"sparse.{name}"],
                        active_tokens,
                    )

                residual_delta = (
                    captures["sparse.post_attention_residual"].float()
                    - captures["full.post_attention_residual"].float()
                )[active_tokens]
                ffn_delta = (
                    captures["sparse.ffn_output"].float()
                    - captures["full.ffn_output"].float()
                )[active_tokens]
                block_delta = (
                    captures["sparse.block_output"].float()
                    - captures["full.block_output"].float()
                )[active_tokens]
                ffn_delta_dot += (residual_delta * ffn_delta).sum().item()
                residual_delta_square += residual_delta.square().sum().item()
                ffn_delta_square += ffn_delta.square().sum().item()
                block_delta_square += block_delta.square().sum().item()

                full_log_probability = F.log_softmax(full.logits.float(), dim=-1)
                sparse_log_probability = F.log_softmax(sparse.logits.float(), dim=-1)
                full_probability = full_log_probability.exp()
                output_kl = (
                    full_probability * (full_log_probability - sparse_log_probability)
                ).sum(dim=-1)
                output_kl_sum += output_kl[active_tokens].sum().item()
                output_top1_match += (
                    full.logits.argmax(dim=-1)[active_tokens]
                    == sparse.logits.argmax(dim=-1)[active_tokens]
                ).sum().item()

                true_full_log_probability = full_log_probability.gather(
                    dim=-1,
                    index=labels.unsqueeze(-1),
                ).squeeze(-1)
                true_sparse_log_probability = sparse_log_probability.gather(
                    dim=-1,
                    index=labels.unsqueeze(-1),
                ).squeeze(-1)
                true_log_probability_delta_sum += (
                    true_sparse_log_probability[active_tokens]
                    - true_full_log_probability[active_tokens]
                ).sum().item()
                full_nll_sum += (-true_full_log_probability[active_tokens]).sum().item()
                sparse_nll_sum += (-true_sparse_log_probability[active_tokens]).sum().item()
                active_token_count += active_tokens.sum().item()
    finally:
        for handle in handles:
            handle.remove()

    nodes = {name: finalize_pair_stats(node_stats[name]) for name in NODE_NAMES}
    if nodes["block_input"]["delta_rms"] != 0.0:
        raise RuntimeError("MSA block 输入在 FULL/SPARSE paired forward 中不一致")
    if nodes["ln1_output"]["delta_rms"] != 0.0:
        raise RuntimeError("attention 前 LN1 输出在 FULL/SPARSE paired forward 中不一致")

    ffn_cosine = ffn_delta_dot / math.sqrt(
        residual_delta_square * ffn_delta_square
    )
    result = {
        "layer": layer_id,
        "global_step": int(payload["trainer_state"]["global_step"]),
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "scope": "sparse-active held-out positions only",
        "active_tokens": active_token_count,
        "nodes": nodes,
        "ffn_response": {
            "residual_delta_rms": math.sqrt(
                residual_delta_square / (active_token_count * cfg.model.d_model)
            ),
            "ffn_delta_rms": math.sqrt(
                ffn_delta_square / (active_token_count * cfg.model.d_model)
            ),
            "delta_cosine": ffn_cosine,
            "ffn_delta_over_residual_delta": math.sqrt(
                ffn_delta_square / residual_delta_square
            ),
            "block_delta_over_residual_delta": math.sqrt(
                block_delta_square / residual_delta_square
            ),
        },
        "model_output": {
            "full_to_sparse_kl": output_kl_sum / active_token_count,
            "top1_agreement": output_top1_match / active_token_count,
            "mean_true_token_log_probability_delta": (
                true_log_probability_delta_sum / active_token_count
            ),
            "full_ntp_loss": full_nll_sum / active_token_count,
            "sparse_ntp_loss": sparse_nll_sum / active_token_count,
            "ntp_loss_gap": (sparse_nll_sum - full_nll_sum) / active_token_count,
        },
    }
    return result


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("历史传播审计要求 CUDA，以复现训练时的 bf16 execution path")
    for _, checkpoint in CHECKPOINTS:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    payload = torch.load(CHECKPOINTS[0][1], map_location="cpu", weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    text = load_tiny_shakespeare_text(ROOT / str(cfg.train.corpus_path))
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text),
        train_fraction=cfg.train.train_fraction,
    )

    records = []
    for expected_step, checkpoint in CHECKPOINTS:
        print(f"auditing layer1 propagation at step {expected_step}", flush=True)
        record = audit_checkpoint(checkpoint, valid_ids=valid_ids, device=device)
        if record["global_step"] != expected_step:
            raise RuntimeError("checkpoint step 与审计表不一致")
        records.append(record)
        print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)

    result = {
        "scope": "fixed layer1 parameters; paired FULL vs ROUTER-SPARSE propagation",
        "device": str(device),
        "records": records,
    }
    write_tensorboard(records)
    output_path = AUDIT_DIR / "layer1_single_layer_propagation.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
