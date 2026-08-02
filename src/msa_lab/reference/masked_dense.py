from __future__ import annotations

import math

import torch

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import block_ids_to_group_mask


def masked_dense_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """Phase-1 masked-dense semantic Oracle for causal self-attention.

    Expected inputs:
        q: ``[B, N, Hq, D]``
        k: ``[B, N, Hkv, D]``
        v: ``[B, N, Hkv, D]``
        block_ids: ``[B, N, Hkv, Ksel]``

    Expected outputs:
        output: ``[B, N, Hq, D]``
        lse: ``[B, N, Hq]`` using natural logarithms

    This Oracle deliberately keeps the original Hkv groups explicit instead
    of expanding K/V with repeat_interleave.
    """
    # TODO(C02-A): validate shapes/device/dtype and derive B, N, Hq, Hkv, G, D.
    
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
    
    # Codex edit (C02-A readability): name each head axis by its semantic role.
    Bq, Nq, Hq, Dq = q.shape
    Bk, Nk, Hkv_k, Dk = k.shape
    Bv, Nv, Hkv_v, Dv = v.shape
    Bb, Nb, Hkv_meta, Ksel = block_ids.shape

    if not [Bk, Nk, Hkv_k, Dk] == [Bv, Nv, Hkv_v, Dv]:
        raise ValueError("KV shape unequal")

    if not [Bq, Nq, Dq] == [Bk, Nk, Dk]:
        raise ValueError("Q/K shape unequal in B, N, D ")

    # Codex edit (C02-B safety): scaled dot-product attention requires D > 0.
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

    # Codex edit (C02-C device contract): support is built on block_ids.device.
    if block_ids.device != q.device:
        raise ValueError("block_ids must be on the same device as Q/K/V")

    if not block_size > 0:
        raise ValueError("block size !> 0")

    
    # TODO(C02-A): reshape Q to [B, N, Hkv, G, D].
    q_grouped = q.reshape(Bq, Nq, Hkv_k, G, Dq)


    # TODO(C02-B): compute full scaled scores [B, Hkv, G, Nq, Nk].

    # Codex edit (C02-B readability): preserve source layouts and name score views.
    # B, Nq, Hkv, G, D -> B, Hkv, G, Nq, D
    q_for_scores = q_grouped.permute(0, 2, 3, 1, 4)
    # B, Nk, Hkv, D -> B, Hkv, 1, D, Nk
    k_for_scores = k.permute(0, 2, 3, 1).unsqueeze(2)

    # (B, Hkv, G) [Nq, D] @ [D, Nk] -> (B, Hkv, G) [Nq, Nk]
    scores = q_for_scores @ k_for_scores
    scores = scores / math.sqrt(Dq)

    # TODO(C02-C): materialize/align support mask and fill invalid scores -inf.
    # Codex edit (C02-C readability): distinguish query and key token axes.
    # mask: B, Nq, Hkv, Nk
    mask_for_scores = block_ids_to_group_mask(
        block_ids=block_ids,
        seq_len=Nq,
        block_size=block_size,
    )
    # B, Nq, Hkv, Nk -> B, Hkv, Nq, Nk
    mask_for_scores = mask_for_scores.permute(0, 2, 1, 3)
    # B, Hkv, Nq, Nk -> B, Hkv, 1, Nq, Nk
    mask_for_scores = mask_for_scores.unsqueeze(2)

    # masked fill 只对true的位置生效，因此要 ~ 
    masked_scores = scores.masked_fill(
        mask=~mask_for_scores,
        value=-torch.inf,
    )


    # TODO(C02-D): compute probabilities, natural-log LSE, and P @ V.
    # B, Hkv, G, Nq, Nk -> B, Hkv, G, Nq, Nk(row-wise)
    grouped_prob = torch.softmax(masked_scores, dim=-1)
    # B, Hkv, G, Nq, Nk -> B, Hkv, G, Nq
    grouped_LSE = torch.logsumexp(masked_scores, dim=-1)
    # Bv, Nv, Hkv_v, Dv -> Bv, Hkv_v, Nv, Dv -> Bv, Hkv_v, 1, Nv, Dv
    grouped_v = v.permute(0, 2, 1, 3).unsqueeze(2)
    # [B, Hkv, G, Nq, Nk] @ Bv, Hkv_v, 1, Nv, Dv -> B, Hkv, G, Nq, Dv
    grouped_output = grouped_prob @ grouped_v


    # TODO(C02-E): restore output [B,N,Hq,D] and LSE [B,N,Hq].
    # B, Hkv, G, Nq, Dv -> B, Nq, Hkv, G, Dv -> B, Nq, Hq, Dv
    output = grouped_output.permute(0, 3, 1, 2, 4).flatten(2, 3)
    # B, Hkv, G, Nq -> B, Nq, Hkv, G -> B, Nq, Hq
    LSE = grouped_LSE.permute(0, 3, 1, 2).flatten(2, 3)


    return AttentionOutput(output=output, lse=LSE,)
