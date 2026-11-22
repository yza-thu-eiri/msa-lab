from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AttentionGradients:
    """Model-facing gradients for Q, K, and V."""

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
    """Return manual gradients for fixed-selection gathered sparse GQA.

    Inputs:
        q: [B, N, Hq, D]
        k, v: [B, N, Hkv, D]
        block_ids: [B, N, Hkv, Ksel]
        grad_output: [B, N, Hq, D]
        grad_lse: optional [B, N, Hq]

    Output:
        dq has q's shape, dtype, and device.
        dk has k's shape, dtype, and device.
        dv has v's shape, dtype, and device.

    Selection metadata is fixed and non-differentiable in this chapter.
    """
    raise NotImplementedError("P1-C04: implement the manual backward Reference")
