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
    # Codex refinement (C03 closure): make the completed public contract and
    # tensor-axis checks read as stable Reference code rather than task TODOs.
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
        raise ValueError("Q/K/V/block_ids must be rank-4 tensors")

    Bq, Nq, Hq, Dq = q.shape
    Bk, Nk, Hkv_k, Dk = k.shape
    Bv, Nv, Hkv_v, Dv = v.shape
    Bb, Nb, Hkv_meta, _ = block_ids.shape

    if (Bk, Nk, Hkv_k, Dk) != (Bv, Nv, Hkv_v, Dv):
        raise ValueError("K and V must have the same shape")

    if (Bq, Nq, Dq) != (Bk, Nk, Dk):
        raise ValueError("Q/K/V must agree in batch, sequence, and head dimension")

    if Dq <= 0:
        raise ValueError("Q/K/V head dimension must be positive")

    if (Bk, Nk, Hkv_k) != (Bb, Nb, Hkv_meta):
        raise ValueError("block_ids must align with Q/K/V in B, N, and Hkv")

    if Hkv_k <= 0 or Hq <= 0 or Hq % Hkv_k != 0:
        raise ValueError("Hq must be positive and divisible by positive Hkv")
    G = Hq // Hkv_k

    if not all(tensor.is_floating_point() for tensor in (q, k, v)):
        raise ValueError("Q/K/V must have floating-point dtypes")

    if not q.dtype == k.dtype == v.dtype:
        raise ValueError("Q/K/V must have the same dtype")

    if not q.device == k.device == v.device:
        raise ValueError("Q/K/V must be on the same device")

    if block_ids.device != q.device:
        raise ValueError("block_ids must be on the same device as Q/K/V")

    if block_size <= 0:
        raise ValueError("block_size must be positive")

    # C01 remains authoritative for raw metadata and effective causal support.
    # support: [B, Nq, Hkv, Nk]
    support = block_ids_to_group_mask(
        block_ids=block_ids,
        seq_len=Nq,
        block_size=block_size,
    )

    # Model-facing head h = hkv * G + g becomes explicit [Hkv, G] axes.
    # q_grouped: [B, N, Hkv, G, Dq]
    q_grouped = q.reshape(Bq, Nq, Hkv_k, G, Dq)

    # Codex refinement (C03 closure): name internal grouped storage separately
    # from the model-facing tensors restored after all rows are written.
    grouped_output = q_grouped.new_empty((Bq, Nq, Hkv_k, G, Dq))
    grouped_lse = q.new_empty((Bq, Nq, Hkv_k, G))

    # Compute one logically ragged [b, query, Hkv] row at a time.
    for b in range(Bq):
        for query in range(Nq):
            for hkv in range(Hkv_k):
                # Codex refinement (C03 closure): consume the boolean support
                # directly and name the resulting canonical indices explicitly.
                support_row = support[b, query, hkv, :]
                selected_indices = torch.where(support_row)[0]  # [M]

                # Gather only effective selected-token K/V rows: [M, D].
                k_selected = k[b, selected_indices, hkv, :]
                v_selected = v[b, selected_indices, hkv, :]

                # Compute selected-token attention for this Q group.
                q_group = q_grouped[b, query, hkv, :, :]  # [G, Dq]
                # [G, Dq] @ [Dk, M] -> [G, M]
                score_selected = q_group @ k_selected.transpose(-2, -1)
                score_selected = score_selected / (Dq ** 0.5)

                # Normalize and reduce only along the selected-key axis M.
                prob_selected = torch.softmax(score_selected, dim=-1)
                lse_selected = torch.logsumexp(score_selected, dim=-1)

                # [G, M] @ [M, D] => [G, D]
                output_selected = prob_selected @ v_selected

                grouped_output[b, query, hkv, :, :] = output_selected
                grouped_lse[b, query, hkv, :] = lse_selected

    # Restore contiguous model-facing Hq order while preserving autograd.
    output = grouped_output.flatten(2, 3)
    lse = grouped_lse.flatten(2, 3)

    return AttentionOutput(output=output, lse=lse)
