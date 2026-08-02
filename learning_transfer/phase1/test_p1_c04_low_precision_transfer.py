from __future__ import annotations

import pytest
import torch

from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.gathered_sparse_backward import (
    AttentionGradients,
    gathered_sparse_gqa_backward,
)


def _float32_autograd_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    grad_output: torch.Tensor,
    grad_lse: torch.Tensor,
) -> AttentionGradients:
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)

    result = gathered_sparse_gqa(q_ref, k_ref, v_ref, block_ids, block_size=1)
    assert result.lse is not None
    loss = (result.output * grad_output.float()).sum()
    loss = loss + (result.lse * grad_lse.float()).sum()
    dq, dk, dv = torch.autograd.grad(loss, (q_ref, k_ref, v_ref))
    return AttentionGradients(dq=dq, dk=dk, dv=dv)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transfer check")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_gradients_are_finite_and_track_float32(dtype: torch.dtype) -> None:
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support bfloat16")

    torch.manual_seed(406)
    device = torch.device("cuda")
    q = torch.randn(1, 4, 4, 8, device=device, dtype=dtype)
    k = torch.randn(1, 4, 2, 8, device=device, dtype=dtype)
    v = torch.randn(1, 4, 2, 8, device=device, dtype=dtype)

    block_ids = torch.full((1, 4, 2, 2), -1, device=device, dtype=torch.int64)
    block_ids[..., 0] = 0
    for query in range(1, 4):
        block_ids[0, query, :, 1] = query

    grad_output = torch.randn_like(q)
    grad_lse = torch.randn(q.shape[:3], device=device, dtype=dtype)

    actual = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=1,
    )
    expected = _float32_autograd_oracle(
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
    )

    for gradient in (actual.dq, actual.dk, actual.dv):
        assert torch.isfinite(gradient).all()

    if dtype is torch.float16:
        rtol, atol = 3e-2, 3e-2
    else:
        rtol, atol = 8e-2, 8e-2

    torch.testing.assert_close(actual.dq.float(), expected.dq, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.dk.float(), expected.dk, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.dv.float(), expected.dv, rtol=rtol, atol=atol)
