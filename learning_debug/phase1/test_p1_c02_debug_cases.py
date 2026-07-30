from __future__ import annotations

import pytest
import torch

from msa_lab.reference.masked_dense import masked_dense_gqa


def _all_blocks_selected(
    *,
    batch: int,
    seq_len: int,
    hkv: int,
    block_size: int,
) -> torch.Tensor:
    n_blocks = (seq_len + block_size - 1) // block_size
    ids = torch.arange(n_blocks, dtype=torch.int64)
    return ids.view(1, 1, 1, n_blocks).expand(batch, seq_len, hkv, n_blocks).clone()


def test_debug_grouped_score_layout() -> None:
    """Breakpoint driver for Q grouping, score axes, and layout restoration."""
    torch.manual_seed(101)
    q = torch.randn(2, 5, 6, 4)
    k = torch.randn(2, 5, 2, 4)
    v = torch.randn(2, 5, 2, 4)
    block_ids = _all_blocks_selected(batch=2, seq_len=5, hkv=2, block_size=2)

    result = masked_dense_gqa(q, k, v, block_ids, block_size=2)

    assert result.output.shape == (2, 5, 6, 4)
    assert result.lse is not None
    assert result.lse.shape == (2, 5, 6)


def test_debug_asymmetric_group_support() -> None:
    """Breakpoint driver for mask permutation and within-group broadcasting."""
    torch.manual_seed(102)
    q = torch.randn(1, 6, 4, 3)
    k = torch.randn(1, 6, 2, 3)
    v = torch.randn(1, 6, 2, 3)

    block_ids = torch.full((1, 6, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 4:, 1, 0] = 2

    result = masked_dense_gqa(q, k, v, block_ids, block_size=2)

    assert result.output.shape == q.shape
    assert result.lse is not None
    assert result.lse.shape == q.shape[:3]


def test_debug_invalid_gqa_ratio() -> None:
    """Breakpoint driver for the first C02 input-contract failure."""
    q = torch.randn(1, 4, 3, 2)
    k = torch.randn(1, 4, 2, 2)
    v = torch.randn(1, 4, 2, 2)
    block_ids = _all_blocks_selected(batch=1, seq_len=4, hkv=2, block_size=2)

    with pytest.raises(ValueError, match="divis|head|GQA"):
        masked_dense_gqa(q, k, v, block_ids, block_size=2)
