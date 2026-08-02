from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AttentionGradients:
    """Gradients of the fixed-selection gathered sparse GQA Reference."""

    dq: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor


def gathered_sparse_gqa_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    grad_output: torch.Tensor,
    grad_lse: torch.Tensor | None = None,
    *,
    block_size: int,
) -> AttentionGradients:
    """Manually differentiate the Phase-1 gathered sparse GQA Reference.

    Expected inputs:
        q: ``[B, N, Hq, D]``
        k: ``[B, N, Hkv, D]``
        v: ``[B, N, Hkv, D]``
        block_ids: ``[B, N, Hkv, Ksel]``
        grad_output: ``[B, N, Hq, D]``
        grad_lse: optional ``[B, N, Hq]``

    Expected outputs:
        dq: same shape, dtype, and device as ``q``
        dk: same shape, dtype, and device as ``k``
        dv: same shape, dtype, and device as ``v``

    Chapter contract:
        - selection metadata is fixed and non-differentiable;
        - consume the exact effective support defined by C01;
        - preserve the GQA grouping ``Hq = Hkv * G``;
        - replay only the selected-token forward state needed by backward;
        - accumulate shared-K/V gradients across query heads in one KV group;
        - scatter-add selected-token gradients back to original token positions;
        - do not call ``torch.autograd.grad`` or ``Tensor.backward`` here;
        - do not implement a custom ``torch.autograd.Function`` or GPU kernel.

    Learner checkpoints:
        C04-A: validate the public contract and reconstruct selected forward state.
        C04-B: backpropagate through output aggregation.
        C04-C: backpropagate through softmax and the optional LSE path.
        C04-D: backpropagate through scaled Q/K scores.
        C04-E: scatter-add K/V gradients and restore model-facing layouts.

    This file is deliberately only a scaffold. Derive and implement each
    checkpoint during the local coding exercise.
    """
    raise NotImplementedError(
        "P1-C04 learner task: implement fixed-selection gathered sparse GQA backward"
    )
