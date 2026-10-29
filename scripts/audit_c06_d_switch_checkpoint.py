"""在 review checkpoint 上重放 FULL/SPARSE，并审计 Router top-k 数值边界。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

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
from msa_lab.model.msa_attention import CausalMSAAttention
from msa_lab.reference.index_blockmax import causal_index_blockmax
from msa_lab.reference.selection import select_topk_blocks


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "runs/c06_b2_msa_layer1_full_until_stopped/checkpoint_step_20000.pt"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().to(device="cpu").contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def autocast_context(device: torch.device, dtype_name: str):
    if dtype_name == "float32":
        return nullcontext()
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
    return torch.autocast(device_type=device.type, dtype=dtype)


def load_model(
    payload: dict,
    config: ExperimentConfig,
    device: torch.device,
) -> torch.nn.Module:
    model = build_model_from_dense_anchor(config.model, seed=config.train.seed).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def selected_attention(model: torch.nn.Module, layer_id: int) -> CausalMSAAttention:
    attention = model.blocks[layer_id].attn
    if not isinstance(attention, CausalMSAAttention):
        raise TypeError("配置中的 msa_layer_id 没有对应 CausalMSAAttention")
    return attention


def fp32_index_selection(
    attention: CausalMSAAttention,
    x_attn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, sequence_length, _ = x_attn.shape
    q_idx = F.linear(
        x_attn.detach().float(),
        attention.q_idx_proj.weight.detach().float(),
    ).view(batch_size, sequence_length, attention.n_kv_heads, attention.index_dim)
    k_idx = F.linear(
        x_attn.detach().float(),
        attention.k_idx_proj.weight.detach().float(),
    ).unsqueeze(2)
    midx = causal_index_blockmax(
        q_idx=q_idx,
        k_idx=k_idx,
        block_size=attention.block_size,
    )
    block_ids, _ = select_topk_blocks(
        midx=midx,
        block_size=attention.block_size,
        k=attention.top_k,
    )
    return midx, block_ids


def boundary_summary(
    midx: torch.Tensor,
    *,
    block_size: int,
    top_k: int,
) -> dict[str, float]:
    _, sequence_length, _, num_blocks = midx.shape
    if top_k < 2:
        raise ValueError("forced-local boundary audit 要求 top_k >= 2")
    positions = torch.arange(sequence_length, device=midx.device)
    local_ids = positions // block_size
    block_ids = torch.arange(num_blocks, device=midx.device)
    nonlocal_scores = midx.float().clone()
    visible = block_ids[None, :] <= local_ids[:, None]
    local = block_ids[None, :] == local_ids[:, None]
    keep = (visible & ~local)[None, :, None, :]
    nonlocal_scores = nonlocal_scores.masked_fill(~keep, float("-inf"))
    ranked = torch.sort(nonlocal_scores, dim=-1, descending=True, stable=True).values
    selected_nonlocal = top_k - 1
    selected_score = ranked[..., selected_nonlocal - 1]
    first_excluded_score = ranked[..., selected_nonlocal]
    visible_blocks = local_ids + 1
    sparse_active = (visible_blocks > top_k)[None, :, None].expand_as(selected_score)
    margin = (selected_score - first_excluded_score)[sparse_active]
    margin = margin[torch.isfinite(margin)]
    if margin.numel() == 0:
        raise ValueError("fixed probe 没有可用的 sparse-active boundary rows")
    return {
        "rows": float(margin.numel()),
        "mean": float(margin.mean().cpu()),
        "p01": float(torch.quantile(margin, 0.01).cpu()),
        "p10": float(torch.quantile(margin, 0.10).cpu()),
        "median": float(torch.quantile(margin, 0.50).cpu()),
        "p90": float(torch.quantile(margin, 0.90).cpu()),
        "exact_zero_rate": float((margin == 0).float().mean().cpu()),
        "le_1e_3_rate": float((margin <= 1e-3).float().mean().cpu()),
        "le_1e_2_rate": float((margin <= 1e-2).float().mean().cpu()),
    }


def support_change_rate(
    current: torch.Tensor,
    reference: torch.Tensor,
    *,
    block_size: int,
    top_k: int,
) -> float:
    if current.shape != reference.shape:
        raise ValueError("current/reference block_ids shape 不一致")
    sequence_length = current.shape[1]
    visible_blocks = torch.arange(sequence_length, device=current.device) // block_size + 1
    active = (visible_blocks > top_k)[None, :, None].expand(current.shape[:-1])
    changed = (current != reference).any(dim=-1)
    return float(changed[active].float().mean().cpu())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE.relative_to(ROOT)))
    parser.add_argument("--output", required=True)
    parser.add_argument("--tensorboard-dir")
    parser.add_argument("--device")
    parser.add_argument("--max-batches", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = (ROOT / args.checkpoint).resolve()
    baseline = (ROOT / args.baseline).resolve()
    output_path = (ROOT / args.output).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = ExperimentConfig.from_dict(payload["config"])
    device = torch.device(args.device or config.train.device)
    model = load_model(payload, config, device)
    baseline_payload = torch.load(baseline, map_location="cpu", weights_only=False, mmap=True)
    baseline_config = ExperimentConfig.from_dict(baseline_payload["config"])
    baseline_model = load_model(baseline_payload, baseline_config, device)
    if baseline_config.model != config.model:
        raise ValueError("baseline/current model config 不一致")
    layer_id = config.model.msa_layer_id
    if layer_id is None:
        raise ValueError("C06-D audit 要求一个 MSA layer")

    corpus_path = ROOT / str(config.train.corpus_path)
    text = load_tiny_shakespeare_text(corpus_path)
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text),
        train_fraction=config.train.train_fraction,
    )

    total_tokens = 0
    full_loss_sum = 0.0
    sparse_loss_sum = 0.0
    routing_rows = 0
    full_kl_sum = 0.0
    selected_kl_sum = 0.0
    processed_batches = 0
    fixed_probe: dict[str, object] | None = None

    attention = selected_attention(model, layer_id)
    captured_inputs: list[torch.Tensor] = []

    def capture_input(_module, module_args) -> None:
        captured_inputs.append(module_args[0].detach())

    hook = attention.register_forward_pre_hook(capture_input)
    try:
        with torch.no_grad():
            for batch_index, (input_ids, labels) in enumerate(
                iter_validation_batches(
                    valid_ids,
                    batch_size=config.train.batch_size,
                    seq_len=config.train.seq_len,
                )
            ):
                if args.max_batches is not None and batch_index >= args.max_batches:
                    break
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                captured_inputs.clear()
                with autocast_context(device, config.train.dtype):
                    full = model(
                        input_ids,
                        labels,
                        main_mode="full",
                        compute_routing_kl=True,
                        return_aux=True,
                    )
                    sparse = model(
                        input_ids,
                        labels,
                        main_mode="sparse",
                        compute_routing_kl=True,
                        return_aux=True,
                    )
                if full.loss is None or sparse.loss is None:
                    raise RuntimeError("paired audit forward 没有返回 loss")
                prefix = f"layer_{layer_id}"
                if not torch.equal(full.aux[f"{prefix}.block_ids"], sparse.aux[f"{prefix}.block_ids"]):
                    raise AssertionError("FULL diagnostics 与 SPARSE 使用的 dynamic selection 不一致")
                token_count = labels.numel()
                row_count = input_ids.shape[0] * input_ids.shape[1] * config.model.n_kv_heads
                processed_batches += 1
                total_tokens += token_count
                routing_rows += row_count
                full_loss_sum += float(full.loss.cpu()) * token_count
                sparse_loss_sum += float(sparse.loss.cpu()) * token_count
                full_kl_sum += float(full.aux[f"{prefix}.routing_kl"].cpu()) * row_count
                selected_kl_sum += float(sparse.aux[f"{prefix}.routing_kl"].cpu()) * row_count

                if fixed_probe is None:
                    if len(captured_inputs) != 2:
                        raise AssertionError("未捕获到 FULL/SPARSE 两次 MSA layer input")
                    actual_midx = sparse.aux[f"{prefix}.midx"]
                    actual_ids = sparse.aux[f"{prefix}.block_ids"]
                    fp32_midx, fp32_ids = fp32_index_selection(attention, captured_inputs[-1])

                    baseline_attention = selected_attention(baseline_model, layer_id)
                    with autocast_context(device, baseline_config.train.dtype):
                        baseline_output = baseline_model(
                            input_ids,
                            labels,
                            main_mode="sparse",
                            return_aux=True,
                        )
                    baseline_ids = baseline_output.aux[f"{prefix}.block_ids"]
                    active_positions = (
                        torch.arange(config.train.seq_len, device=device)
                        // config.model.msa_block_size
                        + 1
                        > config.model.msa_top_k
                    )
                    active = active_positions[None, :, None].expand(actual_ids.shape[:-1])
                    precision_changed = (actual_ids != fp32_ids).any(dim=-1)
                    fixed_probe = {
                        "input_ids_sha256": tensor_sha256(input_ids),
                        "labels_sha256": tensor_sha256(labels),
                        "group_rows": float(active.sum().cpu()),
                        "support_churn_from_step20000": support_change_rate(
                            actual_ids,
                            baseline_ids,
                            block_size=config.model.msa_block_size,
                            top_k=config.model.msa_top_k,
                        ),
                        "bf16_fp32_support_disagreement_rate": float(
                            precision_changed[active].float().mean().cpu()
                        ),
                        "bf16_boundary_margin": boundary_summary(
                            actual_midx,
                            block_size=config.model.msa_block_size,
                            top_k=config.model.msa_top_k,
                        ),
                        "fp32_boundary_margin": boundary_summary(
                            fp32_midx,
                            block_size=config.model.msa_block_size,
                            top_k=config.model.msa_top_k,
                        ),
                    }
    finally:
        hook.remove()

    if total_tokens == 0 or fixed_probe is None:
        raise ValueError("没有完成任何 held-out batch")
    full_loss = full_loss_sum / total_tokens
    sparse_loss = sparse_loss_sum / total_tokens
    result = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": file_sha256(checkpoint),
        "baseline_checkpoint": str(baseline.relative_to(ROOT)),
        "baseline_checkpoint_sha256": file_sha256(baseline),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "baseline_global_step": int(baseline_payload["trainer_state"]["global_step"]),
        "evaluation": {
            "batches": processed_batches,
            "tokens": total_tokens,
            "routing_rows": routing_rows,
            "full_ntp_loss": full_loss,
            "sparse_ntp_loss": sparse_loss,
            "sparse_minus_full_ntp_loss": sparse_loss - full_loss,
            "full_support_routing_kl": full_kl_sum / routing_rows,
            "selected_support_routing_kl": selected_kl_sum / routing_rows,
        },
        "fixed_probe": fixed_probe,
        "interpretation_boundary": {
            "support_churn": "相对 step-20k baseline 的参数/输入函数变化，不自动等于震荡",
            "bf16_fp32_disagreement": "同权重同输入的 selection 数值敏感性",
            "boundary_margin": "排除 forced local 后，第 k-1 与第 k 个 nonlocal 候选的 Midx 差",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str((ROOT / args.tensorboard_dir).resolve()))
        step = result["global_step"]
        evaluation = result["evaluation"]
        probe = result["fixed_probe"]
        writer.add_scalar("08_switch/full_ntp_loss", evaluation["full_ntp_loss"], step)
        writer.add_scalar("08_switch/sparse_ntp_loss", evaluation["sparse_ntp_loss"], step)
        writer.add_scalar("08_switch/sparse_minus_full_ntp", evaluation["sparse_minus_full_ntp_loss"], step)
        writer.add_scalar("08_switch/full_support_kl", evaluation["full_support_routing_kl"], step)
        writer.add_scalar("08_switch/selected_support_kl", evaluation["selected_support_routing_kl"], step)
        writer.add_scalar("09_support/churn_from_step20000", probe["support_churn_from_step20000"], step)
        writer.add_scalar("09_support/bf16_fp32_disagreement", probe["bf16_fp32_support_disagreement_rate"], step)
        writer.add_scalar("09_support/bf16_boundary_margin_p10", probe["bf16_boundary_margin"]["p10"], step)
        writer.add_scalar("09_support/fp32_boundary_margin_p10", probe["fp32_boundary_margin"]["p10"], step)
        writer.close()

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
