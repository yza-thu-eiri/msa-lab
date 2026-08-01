from __future__ import annotations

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
    try:
        Bq, Nq, Hq, Dq = q.shape
        Bk, Nk, Hk, Dk = k.shape
        Bv, Nv, Hv, Dv = v.shape
        Bb, Nb, Hb, Ksel = block_ids.shape
    except:
        raise ValueError("Q/K/V/block_ids rank error")


    if not [Bk, Nk, Hk, Dk] == [Bv, Nv, Hv, Dv]:
        raise ValueError("KV shape unequal")

    if not [Bq, Nq, Dq] == [Bk, Nk, Dk]:
        raise ValueError("Q/K shape unequal in B, N, D ")

    if not [Bk, Nk, Hk] == [Bb, Nb, Hb]:
        raise ValueError("block_ids shape unequal in B, N, H ")

    if (Hk > 0 and Hq % Hk == 0):
        G = Hq // Hk
    else:
        raise ValueError("GQA dimension invalid")

    if not q.type == k.type == v.type == torch.tensor:
        raise ValueError("Q/K/V not tensor")

    if not q.dtype == k.dtype == v.dtype:
        raise ValueError("Q/K/V datatype unenqual")

    if not q.device == k.device == v.device:
        raise ValueError("Q/K/V device unenqual")

    if not block_size > 0:
        raise ValueError("block size !> 0")
    # TODO(C02-A): reshape Q to [B, N, Hkv, G, D].



    # TODO(C02-B): compute full scaled scores [B, Hkv, G, Nq, Nk].



    # TODO(C02-C): materialize/align support mask and fill invalid scores -inf.



    # TODO(C02-D): compute probabilities, natural-log LSE, and P @ V.



    # TODO(C02-E): restore output [B,N,Hq,D] and LSE [B,N,Hq].



    raise NotImplementedError("P1-C02: masked_dense_gqa is not implemented")
