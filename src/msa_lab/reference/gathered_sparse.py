from __future__ import annotations

import torch

from msa_lab.backends.base import AttentionOutput


def gathered_sparse_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """Return the fixed-selection causal GQA result using selected K/V rows.

    Inputs:
        q: [B, N, Hq, D]
        k, v: [B, N, Hkv, D]
        block_ids: [B, N, Hkv, Ksel]

    Output:
        output: [B, N, Hq, D]
        lse: [B, N, Hq], using the natural logarithm.

    The result must match the masked-dense semantic contract while accessing
    only K/V positions in each row's effective selected-token support.
    """
    raise NotImplementedError("P1-C03: implement the gathered sparse Reference")
