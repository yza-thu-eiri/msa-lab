from __future__ import annotations

import torch

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import block_ids_to_group_mask


def gathered_sparse_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """Phase-1 gathered sparse GQA Reference for causal self-attention.

    Expected inputs:
        q: ``[B, N, Hq, D]``
        k: ``[B, N, Hkv, D]``
        v: ``[B, N, Hkv, D]``
        block_ids: ``[B, N, Hkv, Ksel]``

    Expected outputs:
        output: ``[B, N, Hq, D]``
        lse: ``[B, N, Hq]`` using natural logarithms

    This transparent Reference must compute attention only over effective
    selected-token support. Python loops and small intermediate tensors are
    allowed. Do not call ``masked_dense_gqa`` as the implementation path.
    """
    # TODO(C03-A): validate the Q/K/V contract and derive B, N, Hq, Hkv, G, D.
    # TODO(C03-A): materialize C01 effective support [B, N, Hkv, N].
    # TODO(C03-A): derive the explicit grouped-Q view [B, N, Hkv, G, D].

    # TODO(C03-B): allocate model-facing output/LSE storage.
    # TODO(C03-B): for each [b, query, Hkv] row, extract canonical ascending
    #               effective token indices [M] without repairing metadata.
    # TODO(C03-B): gather selected K/V rows [M, D].

    # TODO(C03-C): compute selected-token scores [G, M] with 1/sqrt(D) scale.
    # TODO(C03-C): compute key-axis probabilities and natural-log LSE [G].
    # TODO(C03-C): aggregate selected V into group output [G, D].

    # TODO(C03-D): write each group result into model-facing Hq order.
    # TODO(C03-E): preserve ordinary PyTorch autograd and property equivalence.

    raise NotImplementedError("P1-C03: gathered_sparse_gqa is not implemented")
