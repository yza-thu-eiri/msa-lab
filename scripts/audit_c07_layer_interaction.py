#!/usr/bin/env python3
"""在固定 held-out probe 上分解 layer0 切换对 layer1 的传播、路由与功能影响。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from msa_lab.config import ExperimentConfig
from msa_lab.contracts.support import block_ids_to_group_mask
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer,
    iter_validation_batches,
    load_tiny_shakespeare_text,
    split_train_valid,
)
from msa_lab.model.initialization import build_model_from_dense_anchor
from msa_lab.model.msa_attention import CausalMSAAttention
from msa_lab.reference.routing_diagnostics import routing_attention_mass_rows_gqa


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "runs/c07_prepared/checkpoint_step_20000_dual_ff.pt"
DEFAULT_OUTPUT = ROOT / "runs/c07_prepared/layer_interaction_probe.json"
MODES = {
    "ff": ("full", "full"),
    "sf": ("sparse", "full"),
    "fs": ("full", "sparse"),
    "ss": ("sparse", "sparse"),
}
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT.relative_to(ROOT)))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT.relative_to(ROOT)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batch-index", type=int, default=0)
    return parser.parse_args()


def autocast_context(device: torch.device, dtype_name: str):
    if dtype_name == "float32":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def pair_stats(reference: torch.Tensor, changed: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    expanded_mask = mask.unsqueeze(-1).expand_as(reference)
    reference_values = reference.float()[expanded_mask]
    changed_values = changed.float()[expanded_mask]
    delta = changed_values - reference_values
    reference_square = float(reference_values.square().sum())
    changed_square = float(changed_values.square().sum())
    delta_square = float(delta.square().sum())
    elements = delta.numel()
    denominator = math.sqrt(reference_square * changed_square)
    return {
        "reference_rms": math.sqrt(reference_square / elements),
        "changed_rms": math.sqrt(changed_square / elements),
        "delta_rms": math.sqrt(delta_square / elements),
        "relative_rms": math.sqrt(delta_square / max(reference_square, 1e-30)),
        "cosine": float((reference_values * changed_values).sum()) / max(denominator, 1e-30),
    }


def interaction_stats(
    ff: torch.Tensor,
    sf: torch.Tensor,
    fs: torch.Tensor,
    ss: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    interaction = ss.float() - sf.float() - fs.float() + ff.float()
    zeros = torch.zeros_like(interaction)
    stats = pair_stats(zeros, interaction, mask)
    return {
        "interaction_rms": stats["delta_rms"],
        "interaction_over_ff_rms": stats["delta_rms"]
        / max(pair_stats(zeros, ff.float(), mask)["delta_rms"], 1e-30),
    }


def delta_cosine(
    left_reference: torch.Tensor,
    left_changed: torch.Tensor,
    right_reference: torch.Tensor,
    right_changed: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    expanded_mask = mask.unsqueeze(-1).expand_as(left_reference)
    left_delta = (left_changed.float() - left_reference.float())[expanded_mask]
    right_delta = (right_changed.float() - right_reference.float())[expanded_mask]
    denominator = float(left_delta.norm() * right_delta.norm())
    return float((left_delta * right_delta).sum()) / max(denominator, 1e-30)


def boundary_margins(midx: torch.Tensor, *, block_size: int, top_k: int) -> torch.Tensor:
    _, sequence_length, _, num_blocks = midx.shape
    if top_k < 2:
        raise ValueError("forced-local boundary margin requires top_k >= 2")
    positions = torch.arange(sequence_length, device=midx.device)
    local_ids = positions // block_size
    block_ids = torch.arange(num_blocks, device=midx.device)
    visible_nonlocal = (
        (block_ids[None, :] <= local_ids[:, None])
        & (block_ids[None, :] != local_ids[:, None])
    )
    scores = midx.float().masked_fill(
        ~visible_nonlocal[None, :, None, :],
        float("-inf"),
    )
    ranked = torch.sort(scores, dim=-1, descending=True, stable=True).values
    selected_nonlocal = top_k - 1
    margin = ranked[..., selected_nonlocal - 1] - ranked[..., selected_nonlocal]
    active = (local_ids + 1 > top_k)[None, :, None].expand_as(margin)
    margin = margin[active]
    return margin[torch.isfinite(margin)]


def summarize_values(values: torch.Tensor) -> dict[str, float]:
    values = values.float()
    return {
        "count": float(values.numel()),
        "mean": float(values.mean()),
        "p10": float(torch.quantile(values, 0.10)),
        "median": float(torch.quantile(values, 0.50)),
        "p90": float(torch.quantile(values, 0.90)),
        "le_1e_3_rate": float((values <= 1e-3).float().mean()),
        "le_1e_2_rate": float((values <= 1e-2).float().mean()),
    }


def token_outcome_stats(
    outputs: dict[str, object],
    labels: torch.Tensor,
    active_tokens: torch.Tensor,
) -> dict[str, object]:
    """汇总 sparse-active token 的 NLL、top-1 正确率与相对 FF 的迁移。"""
    predictions: dict[str, torch.Tensor] = {}
    correctness: dict[str, torch.Tensor] = {}
    states: dict[str, object] = {}
    for name, output in outputs.items():
        logits = output.logits.float()  # type: ignore[attr-defined]
        prediction = logits.argmax(dim=-1)
        correct = prediction.eq(labels)
        token_nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="none",
        ).view_as(labels)
        predictions[name] = prediction
        correctness[name] = correct
        states[name] = {
            "active_tokens": int(active_tokens.sum()),
            "accuracy": float(correct[active_tokens].float().mean()),
            "mean_nll": float(token_nll[active_tokens].mean()),
        }

    transitions: dict[str, object] = {}
    ff_prediction = predictions["ff"]
    ff_correct = correctness["ff"]
    for name in ("sf", "fs", "ss"):
        changed = predictions[name].ne(ff_prediction) & active_tokens
        correct_to_wrong = ff_correct & ~correctness[name] & active_tokens
        wrong_to_correct = ~ff_correct & correctness[name] & active_tokens
        active_count = int(active_tokens.sum())
        transitions[f"ff_to_{name}"] = {
            "top1_changed": int(changed.sum()),
            "top1_changed_rate": float(changed.sum()) / active_count,
            "correct_to_wrong": int(correct_to_wrong.sum()),
            "correct_to_wrong_rate": float(correct_to_wrong.sum()) / active_count,
            "wrong_to_correct": int(wrong_to_correct.sum()),
            "wrong_to_correct_rate": float(wrong_to_correct.sum()) / active_count,
            "net_correct_delta": int(wrong_to_correct.sum() - correct_to_wrong.sum()),
        }
    return {
        "scope": "sparse-active prediction positions only",
        "states": states,
        "transitions_from_ff": transitions,
    }


def logical_main_work(
    outputs: dict[str, object],
    config: ExperimentConfig,
    *,
    batch_size: int,
) -> dict[str, object]:
    """只计 Main QK/AV 逻辑工作；不把 projection、Router 或 shared model 混入。"""
    sequence_length = config.train.seq_len
    group_size = config.model.n_q_heads // config.model.n_kv_heads
    head_dim = config.model.d_model // config.model.n_q_heads
    full_pairs_per_layer = (
        batch_size
        * config.model.n_q_heads
        * sequence_length
        * (sequence_length + 1)
        // 2
    )
    full_two_layer_pairs = config.model.n_layers * full_pairs_per_layer
    paths: dict[str, object] = {}
    for path_name, modes in MODES.items():
        output = outputs[path_name]
        layer_records = []
        total_pairs = 0
        for layer_id, mode in enumerate(modes):
            block_ids = output.aux[f"layer_{layer_id}.block_ids"]  # type: ignore[attr-defined]
            support = block_ids_to_group_mask(
                block_ids,
                seq_len=sequence_length,
                block_size=config.model.msa_block_size,
            )
            selected_pairs = int(support.sum()) * group_size
            executed_pairs = full_pairs_per_layer if mode == "full" else selected_pairs
            total_pairs += executed_pairs
            layer_records.append(
                {
                    "layer": layer_id,
                    "mode": mode,
                    "full_pairs": full_pairs_per_layer,
                    "selected_pairs_if_sparse": selected_pairs,
                    "selected_density": selected_pairs / full_pairs_per_layer,
                    "executed_main_pairs": executed_pairs,
                }
            )
        paths[path_name] = {
            "layers": layer_records,
            "executed_main_pairs": total_pairs,
            "main_pair_ratio_vs_ff": total_pairs / full_two_layer_pairs,
            "qk_plus_av_pair_visits": 2 * total_pairs,
            "qk_plus_av_dot_flops": 4 * head_dim * total_pairs,
        }
    router_logical_causal_pairs_per_layer = (
        batch_size
        * config.model.n_kv_heads
        * sequence_length
        * (sequence_length + 1)
        // 2
    )
    router_reference_materialized_pairs_per_layer = (
        batch_size * config.model.n_kv_heads * sequence_length**2
    )
    return {
        "unit": "query-head × key-token pair",
        "main_scope": "QK and AV only; projections, softmax, Router, FFN and LM head excluded",
        "full_pairs_per_layer": full_pairs_per_layer,
        "paths": paths,
        "router_boundary": {
            "logical_causal_index_pairs_per_layer": router_logical_causal_pairs_per_layer,
            "current_reference_materialized_index_pairs_per_layer": (
                router_reference_materialized_pairs_per_layer
            ),
            "note": "Router uses didx rather than Main head_dim and is not included in main ratios.",
        },
    }


def main() -> None:
    args = parse_args()
    checkpoint = (ROOT / args.checkpoint).resolve()
    output_path = (ROOT / args.output).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = ExperimentConfig.from_dict(payload["config"])
    if config.model.resolved_msa_layer_ids() != (0, 1) or config.model.n_layers != 2:
        raise ValueError("C07 interaction audit requires exactly two MSA layers")

    device = torch.device(args.device)
    model = build_model_from_dense_anchor(config.model, seed=config.train.seed).to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    layer1 = model.blocks[1]
    attention = layer1.attn
    if not isinstance(attention, CausalMSAAttention):
        raise RuntimeError("layer1 is not CausalMSAAttention")

    text = load_tiny_shakespeare_text(ROOT / str(config.train.corpus_path))
    tokenizer = CharTokenizer.from_text(text)
    _, valid_ids = split_train_valid(
        tokenizer.encode(text),
        train_fraction=config.train.train_fraction,
    )
    validation_batches = iter_validation_batches(
        valid_ids,
        batch_size=args.batch_size,
        seq_len=config.train.seq_len,
    )
    for _ in range(args.batch_index):
        next(validation_batches)
    input_ids, labels = next(validation_batches)
    input_ids = input_ids.to(device)
    labels = labels.to(device)

    captures: dict[str, dict[str, torch.Tensor]] = {name: {} for name in MODES}
    phase = ""

    def save(name: str, value: torch.Tensor) -> None:
        captures[phase][name] = value.detach()

    handles = [
        layer1.register_forward_pre_hook(lambda _module, inputs: save("block_input", inputs[0])),
        layer1.ln1.register_forward_hook(lambda _module, _inputs, value: save("ln1_output", value)),
        attention.q_proj.register_forward_hook(lambda _module, _inputs, value: save("q", value)),
        attention.k_proj.register_forward_hook(lambda _module, _inputs, value: save("k", value)),
        attention.o_proj.register_forward_hook(
            lambda _module, _inputs, value: save("attention_output", value)
        ),
        layer1.ln2.register_forward_pre_hook(
            lambda _module, inputs: save("post_attention_residual", inputs[0])
        ),
        layer1.ln2.register_forward_hook(
            lambda _module, _inputs, value: save("ln2_output", value)
        ),
        layer1.ffn.register_forward_hook(lambda _module, _inputs, value: save("ffn_output", value)),
        layer1.register_forward_hook(lambda _module, _inputs, value: save("block_output", value[0])),
        model.final_norm.register_forward_hook(
            lambda _module, _inputs, value: save("final_norm_output", value)
        ),
    ]

    outputs = {}
    try:
        with torch.no_grad():
            for phase_name, modes in MODES.items():
                phase = phase_name
                with autocast_context(device, args.dtype):
                    result = model(
                        input_ids,
                        labels,
                        main_modes=modes,
                        return_aux=True,
                    )
                centered = result.logits.float() - result.logits.float().mean(dim=-1, keepdim=True)
                captures[phase_name]["centered_logits"] = centered
                outputs[phase_name] = result
    finally:
        for handle in handles:
            handle.remove()

    positions = torch.arange(config.train.seq_len, device=device)
    active_positions = positions // config.model.msa_block_size + 1 > config.model.msa_top_k
    active_tokens = active_positions[None, :].expand(args.batch_size, -1)
    active_rows = active_tokens[:, :, None].expand(-1, -1, config.model.n_kv_heads)

    comparisons = {
        "upstream_effect_ff_to_sf": ("ff", "sf"),
        "layer1_local_on_full_input_ff_to_fs": ("ff", "fs"),
        "layer1_local_on_shifted_input_sf_to_ss": ("sf", "ss"),
        "total_effect_ff_to_ss": ("ff", "ss"),
    }
    nodes = {
        comparison: {
            node: pair_stats(captures[left][node], captures[right][node], active_tokens)
            for node in NODE_NAMES
        }
        for comparison, (left, right) in comparisons.items()
    }
    if nodes["layer1_local_on_full_input_ff_to_fs"]["block_input"]["delta_rms"] != 0.0:
        raise AssertionError("FF/FS must share the same layer1 input")
    if nodes["layer1_local_on_shifted_input_sf_to_ss"]["block_input"]["delta_rms"] != 0.0:
        raise AssertionError("SF/SS must share the same layer1 input")

    prefix = "layer_1"
    block_ids = {
        name: outputs[name].aux[f"{prefix}.block_ids"] for name in MODES
    }
    if not torch.equal(block_ids["ff"], block_ids["fs"]):
        raise AssertionError("same layer1 input produced different FF/FS diagnostic support")
    if not torch.equal(block_ids["sf"], block_ids["ss"]):
        raise AssertionError("same layer1 input produced different SF/SS diagnostic support")

    support_ff = block_ids_to_group_mask(
        block_ids["ff"], seq_len=config.train.seq_len, block_size=config.model.msa_block_size
    )
    support_sf = block_ids_to_group_mask(
        block_ids["sf"], seq_len=config.train.seq_len, block_size=config.model.msa_block_size
    )
    intersection = (support_ff & support_sf).sum(dim=-1).float()
    union = (support_ff | support_sf).sum(dim=-1).float()
    support_changed = (block_ids["ff"] != block_ids["sf"]).any(dim=-1)

    coverage = {}
    for name in ("ff", "sf"):
        q = captures[name]["q"].view(
            args.batch_size,
            config.train.seq_len,
            config.model.n_q_heads,
            config.model.d_model // config.model.n_q_heads,
        )
        k = captures[name]["k"].view(
            args.batch_size,
            config.train.seq_len,
            config.model.n_kv_heads,
            config.model.d_model // config.model.n_q_heads,
        )
        coverage_rows, sparse_active = routing_attention_mass_rows_gqa(
            q, k, block_ids[name], block_size=config.model.msa_block_size
        )
        coverage[name] = float(coverage_rows[sparse_active].mean())

    losses = {name: float(output.loss) for name, output in outputs.items()}
    loss_interaction = losses["ss"] - losses["sf"] - losses["fs"] + losses["ff"]
    tensor_interaction = {
        node: interaction_stats(
            captures["ff"][node],
            captures["sf"][node],
            captures["fs"][node],
            captures["ss"][node],
            active_tokens,
        )
        for node in ("attention_output", "block_output", "centered_logits")
    }

    upstream_input_delta = nodes["upstream_effect_ff_to_sf"]["block_input"]["delta_rms"]
    propagation_gain = {
        node: nodes["upstream_effect_ff_to_sf"][node]["delta_rms"]
        / max(upstream_input_delta, 1e-30)
        for node in NODE_NAMES[1:]
    }
    residual_geometry = {
        "post_attention_delta_input_vs_attention_cosine": delta_cosine(
            captures["ff"]["block_input"],
            captures["sf"]["block_input"],
            captures["ff"]["attention_output"],
            captures["sf"]["attention_output"],
            active_tokens,
        ),
        "block_delta_post_attention_vs_ffn_cosine": delta_cosine(
            captures["ff"]["post_attention_residual"],
            captures["sf"]["post_attention_residual"],
            captures["ff"]["ffn_output"],
            captures["sf"]["ffn_output"],
            active_tokens,
        ),
    }
    result = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "global_step": int(payload["trainer_state"]["global_step"]),
        "probe": {
            "split": "held-out first sequential batch",
            "batch_size": args.batch_size,
            "batch_index": args.batch_index,
            "sequence_length": config.train.seq_len,
            "active_tokens": int(active_tokens.sum()),
            "device": str(device),
            "dtype": args.dtype,
        },
        "losses": {**losses, "interaction_ss_minus_sf_minus_fs_plus_ff": loss_interaction},
        "token_outcomes": token_outcome_stats(outputs, labels, active_tokens),
        "nodes": nodes,
        "upstream_propagation_gain_over_layer1_input_delta": propagation_gain,
        "upstream_residual_geometry": residual_geometry,
        "layer1_support_under_upstream_switch": {
            "changed_row_rate": float(support_changed[active_rows].float().mean()),
            "mean_token_jaccard": float((intersection / union.clamp_min(1))[active_rows].mean()),
            "ff_coverage": coverage["ff"],
            "sf_coverage": coverage["sf"],
            "coverage_delta": coverage["sf"] - coverage["ff"],
            "ff_boundary_margin": summarize_values(
                boundary_margins(
                    outputs["ff"].aux[f"{prefix}.midx"],
                    block_size=config.model.msa_block_size,
                    top_k=config.model.msa_top_k,
                )
            ),
            "sf_boundary_margin": summarize_values(
                boundary_margins(
                    outputs["sf"].aux[f"{prefix}.midx"],
                    block_size=config.model.msa_block_size,
                    top_k=config.model.msa_top_k,
                )
            ),
        },
        "four_state_non_additivity": tensor_interaction,
        "algorithmic_work": logical_main_work(
            outputs,
            config,
            batch_size=args.batch_size,
        ),
        "interpretation_boundary": (
            "FF→SF keeps layer1 Main FULL, so its node deltas isolate propagated input effects. "
            "Layer1 support is diagnostic in SF and does not control that FULL output."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
