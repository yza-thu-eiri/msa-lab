from __future__ import annotations

import torch

from msa_lab.reference.gathered_sparse import gathered_sparse_gqa


def test_debug_one_ragged_support_row() -> None:
    """Single breakpoint driver for C03 support extraction and gathered K/V."""
    torch.manual_seed(301)
    q = torch.randn(1, 6, 4, 3)
    k = torch.randn(1, 6, 2, 3)
    v = torch.randn(1, 6, 2, 3)

    block_ids = torch.full((1, 6, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 4:, 1, 0] = 2

    result = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)

    assert result.output.shape == q.shape
    assert result.lse is not None
    assert result.lse.shape == q.shape[:3]
