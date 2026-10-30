from __future__ import annotations

import torch

from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.gathered_sparse_backward import gathered_sparse_gqa_backward


def test_debug_one_gradient_row() -> None:
    """Breakpoint driver for one `[b, query, hkv]` C04 row."""
    torch.manual_seed(404)
    q = torch.randn(1, 4, 4, 3, dtype=torch.float64)
    k = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    v = torch.randn(1, 4, 2, 3, dtype=torch.float64)

    block_ids = torch.full((1, 4, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 2, :, 1] = 2
    block_ids[0, 3, :, 1] = 3

    grad_output = torch.randn_like(q)
    grad_lse = torch.randn(q.shape[:3], dtype=q.dtype)

    # Useful forward breakpoint state for row [b=0, query=2, hkv=0]:
    # Q group [G,D], selected K/V [M,D], scores/P [G,M], O grad [G,D].
    forward = gathered_sparse_gqa(q, k, v, block_ids, block_size=1)
    assert forward.output.shape == q.shape
    assert forward.lse is not None and forward.lse.shape == q.shape[:3]

    gradients = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=1,
    )

    assert gradients.dq.shape == q.shape
    assert gradients.dk.shape == k.shape
    assert gradients.dv.shape == v.shape


def test_debug_one_token_support_boundary() -> None:
    """Breakpoint driver for the M=1 output-only gradient boundary."""
    torch.manual_seed(405)
    q = torch.randn(1, 3, 4, 2, dtype=torch.float64)
    k = torch.randn(1, 3, 2, 2, dtype=torch.float64)
    v = torch.randn(1, 3, 2, 2, dtype=torch.float64)
    block_ids = torch.zeros((1, 3, 2, 1), dtype=torch.int64)
    grad_output = torch.randn_like(q)

    gradients = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        None,
        block_size=1,
    )

    torch.testing.assert_close(gradients.dq, torch.zeros_like(q), rtol=0, atol=0)
    torch.testing.assert_close(gradients.dk, torch.zeros_like(k), rtol=0, atol=0)
