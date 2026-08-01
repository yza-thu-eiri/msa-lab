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
    named_tensors = {
        "q": q,
        "k": k,
        "v": v,
        "block_ids": block_ids,
    }
    for name, tensor in named_tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must be rank-4, but got shape {tuple(tensor.shape)}"
            )

    if block_size <= 0:
        raise ValueError(f"block_size must be positive, but got {block_size}")

    B, N, Hq, D = q.shape
    Bk, Nk, Hkv, Dk = k.shape

    if k.shape != v.shape:
        raise ValueError(
            "K and V must have identical [B, N, Hkv, D] shapes, "
            f"but got {tuple(k.shape)} and {tuple(v.shape)}"
        )

    if (B, N, D) != (Bk, Nk, Dk):
        raise ValueError(
            "Q and K must match in batch, sequence, and head dimension, "
            f"but got Q {tuple(q.shape)} and K {tuple(k.shape)}"
        )

    if block_ids.shape[:3] != (B, N, Hkv):
        raise ValueError(
            "block_ids must align with [B, N, Hkv], "
            f"but got {tuple(block_ids.shape)} for Q {tuple(q.shape)} "
            f"and K {tuple(k.shape)}"
        )

    if Hkv <= 0 or Hq % Hkv != 0:
        raise ValueError(
            f"GQA query-head count Hq={Hq} must be divisible by Hkv={Hkv}"
        )
    G = Hq // Hkv

    if not (q.is_floating_point() and k.is_floating_point() and v.is_floating_point()):
        raise ValueError("Q/K/V must use floating-point dtypes")

    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            "Q/K/V must share one dtype, "
            f"but got {q.dtype}, {k.dtype}, and {v.dtype}"
        )

    if not (q.device == k.device == v.device):
        raise ValueError(
            "Q/K/V must share one device, "
            f"but got {q.device}, {k.device}, and {v.device}"
        )

    # TODO(C02-A): reshape Q to [B, N, Hkv, G, D].
    q_grouped = q.reshape(B, N, Hkv, G, D)

    # Keep the grouped view named and explicit for the C02-A debugger checkpoint.
    _ = q_grouped

    # TODO(C02-B): compute full scaled scores [B, Hkv, G, Nq, Nk].

    # TODO(C02-C): materialize/align support mask and fill invalid scores -inf.

    # TODO(C02-D): compute probabilities, natural-log LSE, and P @ V.

    # TODO(C02-E): restore output [B,N,Hq,D] and LSE [B,N,Hq].

    raise NotImplementedError("P1-C02: masked_dense_gqa is not implemented")
