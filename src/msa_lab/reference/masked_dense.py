from __future__ import annotations

import torch

from msa_lab.backends.base import AttentionOutput


def masked_dense_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """Return the exact fixed-selection causal GQA attention result.

    Inputs:
        q: [B, N, Hq, D]
        k, v: [B, N, Hkv, D]
        block_ids: [B, N, Hkv, Ksel]

    Output:
        output: [B, N, Hq, D]
        lse: [B, N, Hq], using the natural logarithm.

    Query heads in one KV group share K/V and selected support, while each
    query head retains its own attention distribution, output, and LSE.
    """
    raise NotImplementedError("P1-C02: implement the masked-dense semantic Oracle")
