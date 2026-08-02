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
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and isinstance(block_ids, torch.Tensor)
    ):
        raise ValueError("Q/K/V/block_ids must be torch.Tensor objects")

    if not (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and block_ids.ndim == 4
    ):
        raise ValueError("Q/K/V/block_ids rank error")
    
    Bq, Nq, Hq, Dq = q.shape
    Bk, Nk, Hkv_k, Dk = k.shape
    Bv, Nv, Hkv_v, Dv = v.shape
    Bb, Nb, Hkv_meta, Ksel = block_ids.shape

    if not [Bk, Nk, Hkv_k, Dk] == [Bv, Nv, Hkv_v, Dv]:
        raise ValueError("KV shape unequal")

    if not [Bq, Nq, Dq] == [Bk, Nk, Dk]:
        raise ValueError("Q/K shape unequal in B, N, D ")

    if Dq <= 0:
        raise ValueError("Q/K/V head dimension must be positive")

    if not [Bk, Nk, Hkv_k] == [Bb, Nb, Hkv_meta]:
        raise ValueError("block_ids shape unequal in B, N, H ")

    if (Hkv_k > 0 and Hq > 0 and Hq % Hkv_k == 0):
        G = Hq // Hkv_k
    else:
        raise ValueError("GQA dimension invalid")

    if not (
        q.is_floating_point()
        and k.is_floating_point()
        and v.is_floating_point()
        and q.dtype == k.dtype == v.dtype
    ):
        raise ValueError("Q/K/V datatype unenqual")

    if not q.device == k.device == v.device:
        raise ValueError("Q/K/V device unenqual")

    if block_ids.device != q.device:
        raise ValueError("block_ids must be on the same device as Q/K/V")

    if not block_size > 0:
        raise ValueError("block size !> 0")

    # [B, Nq, Hkv, Nk]
    support = block_ids_to_group_mask(
        block_ids=block_ids,
        seq_len=Nq,
        block_size=block_size,
    )

    # [B, N, Hkv, G, Dq]
    q_grouped = q.reshape(Bq, Nq, Hkv_k, G, Dq)

    # TODO(C03-B): allocate model-facing output/LSE storage.
    output = q_grouped.new_empty((Bq, Nq, Hkv_k, G, Dq))
    lse = q.new_empty((Bq, Nq, Hkv_k, G))

    # TODO(C03-B): for each [b, query, Hkv] row, extract canonical ascending
    #               effective token indices [M] without repairing metadata.
    for b in range(Bq):
        for query in range(Nq):
            for hkv in range(Hkv_k):
                # [B, Nq, Hkv, Nk] -> [M]
                support_row = support[b, query, hkv, :]
                kv_valid_ids = torch.where(support_row == True)[0]

                # TODO(C03-B): gather selected K/V rows [M, D].
                # [B, N, Hkv, Dkv] -> [M, D]
                k_selected = k[b, kv_valid_ids, hkv, :]
                v_selected = v[b, kv_valid_ids, hkv, :]

                # TODO(C03-C): compute selected-token scores [G, M] with 1/sqrt(D) scale.
                # [B, N, Hkv, G, Dq]； -> [G, Dq]
                q_group = q_grouped[b, query, hkv, :,  :]
                # [G, Dq] @ [Dk, M] -> [G, M]
                score_selected = q_group @ k_selected.transpose(-2, -1)
                score_selected = score_selected / (Dq ** 0.5)

                # TODO(C03-C): compute key-axis probabilities and natural-log LSE [G].
                # [G, M]
                prob_selected = torch.softmax(score_selected, dim=-1)
                # [G]
                lse_selected = torch.logsumexp(score_selected, dim=-1)

                # TODO(C03-C): aggregate selected V into group output [G, D].
                # [G, M] @ [M, D] => [G, D]
                output_selected = prob_selected @ v_selected

                # TODO(C03-D): write each group result into model-facing Hq order.
                # output:B, N, Hkv, G, Dq
                # lse: Bq, Nq, Hkv, G
                output[b, query, hkv, :, :] = output_selected
                lse[b, query, hkv, :] = lse_selected
                
    output = output.flatten(2, 3)
    lse = lse.flatten(2, 3)
    # TODO(C03-E): preserve ordinary PyTorch autograd and property equivalence.

    return AttentionOutput(output=output, lse=lse)
