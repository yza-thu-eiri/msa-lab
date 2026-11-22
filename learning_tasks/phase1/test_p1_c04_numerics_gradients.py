from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.gathered_sparse_backward import (
    AttentionGradients,
    gathered_sparse_gqa_backward,
)
from msa_lab.reference.masked_dense import masked_dense_gqa


ForwardFn = Callable[..., object]


def _inputs(*, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(401)
    q = torch.randn(1, 4, 4, 3, dtype=dtype)
    k = torch.randn(1, 4, 2, 3, dtype=dtype)
    v = torch.randn(1, 4, 2, 3, dtype=dtype)

    # block_size=1: token 0 is always visible; later rows also select themselves.
    block_ids = torch.full((1, 4, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    for query in range(1, 4):
        block_ids[0, query, :, 1] = query

    grad_output = torch.randn_like(q)
    grad_lse = torch.randn(q.shape[:3], dtype=dtype)
    return q, k, v, block_ids, grad_output, grad_lse


def _autograd_oracle(
    forward: ForwardFn,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    grad_output: torch.Tensor,
    grad_lse: torch.Tensor | None,
    *,
    block_size: int,
) -> AttentionGradients:
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)

    result = forward(q_ref, k_ref, v_ref, block_ids, block_size=block_size)
    loss = (result.output * grad_output).sum()
    if grad_lse is not None:
        assert result.lse is not None
        loss = loss + (result.lse * grad_lse).sum()

    dq, dk, dv = torch.autograd.grad(loss, (q_ref, k_ref, v_ref))
    return AttentionGradients(dq=dq, dk=dk, dv=dv)


def _assert_gradients_close(
    actual: AttentionGradients,
    expected: AttentionGradients,
    *,
    rtol: float,
    atol: float,
) -> None:
    torch.testing.assert_close(actual.dq, expected.dq, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.dk, expected.dk, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual.dv, expected.dv, rtol=rtol, atol=atol)


def test_float64_output_only_matches_gathered_autograd() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float64)

    actual = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        None,
        block_size=1,
    )
    expected = _autograd_oracle(
        gathered_sparse_gqa,
        q,
        k,
        v,
        block_ids,
        grad_output,
        None,
        block_size=1,
    )

    _assert_gradients_close(actual, expected, rtol=1e-9, atol=1e-10)


def test_float64_output_and_lse_match_gathered_autograd() -> None:
    q, k, v, block_ids, grad_output, grad_lse = _inputs(dtype=torch.float64)

    actual = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=1,
    )
    expected = _autograd_oracle(
        gathered_sparse_gqa,
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=1,
    )

    _assert_gradients_close(actual, expected, rtol=1e-9, atol=1e-10)


def test_float32_matches_masked_dense_semantic_oracle() -> None:
    q, k, v, block_ids, grad_output, grad_lse = _inputs(dtype=torch.float32)

    actual = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=1,
    )
    expected = _autograd_oracle(
        masked_dense_gqa,
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=1,
    )

    _assert_gradients_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_support_external_kv_gradients_are_exact_zero() -> None:
    torch.manual_seed(402)
    q = torch.randn(1, 4, 4, 3, dtype=torch.float64)
    k = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    v = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    grad_output = torch.randn_like(q)
    grad_lse = torch.randn(q.shape[:3], dtype=q.dtype)

    gradients = gathered_sparse_gqa_backward(
        q,
        k,
        v,
        block_ids,
        grad_output,
        grad_lse,
        block_size=2,
    )

    # Only block 0 is selected, so original token positions 2 and 3 are absent
    # from every effective support row.
    torch.testing.assert_close(gradients.dk[:, 2:], torch.zeros_like(gradients.dk[:, 2:]), rtol=0, atol=0)
    torch.testing.assert_close(gradients.dv[:, 2:], torch.zeros_like(gradients.dv[:, 2:]), rtol=0, atol=0)


def test_one_token_support_output_only_has_zero_qk_gradients() -> None:
    torch.manual_seed(403)
    q = torch.randn(1, 4, 4, 3, dtype=torch.float64)
    k = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    v = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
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
    assert torch.count_nonzero(gradients.dv).item() > 0


def test_reject_grad_output_shape_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)

    with pytest.raises(ValueError, match="grad_output|shape"):
        gathered_sparse_gqa_backward(
            q,
            k,
            v,
            block_ids,
            grad_output[..., :-1],
            None,
            block_size=1,
        )


def test_reject_grad_lse_contract_mismatch() -> None:
    q, k, v, block_ids, grad_output, grad_lse = _inputs(dtype=torch.float32)

    with pytest.raises(ValueError, match="grad_lse|shape|dtype|device"):
        gathered_sparse_gqa_backward(
            q,
            k,
            v,
            block_ids,
            grad_output,
            grad_lse[..., :-1],
            block_size=1,
        )

def _batched_asymmetric_inputs(*, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(411)
    q = torch.randn(2, 5, 4, 3, dtype=dtype)
    k = torch.randn(2, 5, 2, 3, dtype=dtype)
    v = torch.randn(2, 5, 2, 3, dtype=dtype)
    # N=5, block_size=2: block 2 is the one-token final partial block.
    block_ids = torch.full((2, 5, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 4, 0] = torch.tensor([0, 2])
    block_ids[0, 4, 1] = torch.tensor([1, 2])
    block_ids[1, 3, 0] = torch.tensor([0, 1])
    block_ids[1, 3, 1] = torch.tensor([0, 2])  # future-only block 2 at q=3
    grad_output = torch.randn_like(q)
    grad_lse = torch.randn(q.shape[:3], dtype=dtype)
    return q, k, v, block_ids, grad_output, grad_lse


def test_float64_batch_group_partial_block_matches_both_forward_oracles() -> None:
    q, k, v, block_ids, grad_output, grad_lse = _batched_asymmetric_inputs(dtype=torch.float64)
    actual = gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output, grad_lse, block_size=2)
    expected_gathered = _autograd_oracle(gathered_sparse_gqa, q, k, v, block_ids, grad_output, grad_lse, block_size=2)
    expected_dense = _autograd_oracle(masked_dense_gqa, q, k, v, block_ids, grad_output, grad_lse, block_size=2)
    _assert_gradients_close(actual, expected_gathered, rtol=1e-9, atol=1e-10)
    _assert_gradients_close(actual, expected_dense, rtol=1e-9, atol=1e-10)


def test_one_token_support_lse_gradient_matches_closed_form() -> None:
    torch.manual_seed(412)
    q = torch.randn(1, 3, 4, 2, dtype=torch.float64)
    k = torch.randn(1, 3, 2, 2, dtype=torch.float64)
    v = torch.randn(1, 3, 2, 2, dtype=torch.float64)
    block_ids = torch.zeros((1, 3, 2, 1), dtype=torch.int64)
    grad_output = torch.zeros_like(q)
    grad_lse = torch.randn((1, 3, 4), dtype=torch.float64)
    actual = gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output, grad_lse, block_size=1)

    expected_dq = torch.zeros_like(q)
    expected_dk = torch.zeros_like(k)
    group_size = q.shape[2] // k.shape[2]
    scale = q.shape[-1] ** -0.5
    for query in range(q.shape[1]):
        for head in range(q.shape[2]):
            group = head // group_size
            upstream = grad_lse[0, query, head]
            expected_dq[0, query, head] = upstream * k[0, 0, group] * scale
            expected_dk[0, 0, group] += upstream * q[0, query, head] * scale
    torch.testing.assert_close(actual.dq, expected_dq, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(actual.dk, expected_dk, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(actual.dv, torch.zeros_like(v), rtol=0, atol=0)


def test_manual_backward_runs_without_autograd(monkeypatch: pytest.MonkeyPatch) -> None:
    q, k, v, block_ids, grad_output, grad_lse = _inputs(dtype=torch.float64)
    def reject_autograd(*args, **kwargs):
        raise AssertionError("manual backward must not invoke autograd")
    monkeypatch.setattr(torch.autograd, "grad", reject_autograd)
    monkeypatch.setattr(torch.autograd, "backward", reject_autograd)
    monkeypatch.setattr(torch.Tensor, "backward", reject_autograd)
    with torch.inference_mode():
        gradients = gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output, grad_lse, block_size=1)
    for gradient in (gradients.dq, gradients.dk, gradients.dv):
        assert torch.isfinite(gradient).all()


def test_reject_zero_head_dimension() -> None:
    q = torch.empty((1, 4, 4, 0), dtype=torch.float32)
    k = torch.empty((1, 4, 2, 0), dtype=torch.float32)
    v = torch.empty((1, 4, 2, 0), dtype=torch.float32)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    with pytest.raises(ValueError, match="head|dimension|positive|D"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, torch.empty_like(q), None, block_size=1)


def test_reject_grad_output_dtype_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="grad_output|dtype|type"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output.double(), None, block_size=1)


def test_reject_grad_lse_dtype_mismatch() -> None:
    q, k, v, block_ids, grad_output, grad_lse = _inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="grad_lse|dtype|type"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output, grad_lse.double(), block_size=1)

def test_reject_grad_output_device_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    wrong_device_grad = torch.empty(grad_output.shape, dtype=grad_output.dtype, device="meta")

    with pytest.raises(ValueError, match="grad_output|device"):
        gathered_sparse_gqa_backward(
            q,
            k,
            v,
            block_ids,
            wrong_device_grad,
            None,
            block_size=1,
        )


def test_reject_grad_lse_device_mismatch() -> None:
    q, k, v, block_ids, grad_output, grad_lse = _inputs(dtype=torch.float32)
    wrong_device_grad = torch.empty(grad_lse.shape, dtype=grad_lse.dtype, device="meta")

    with pytest.raises(ValueError, match="grad_lse|device"):
        gathered_sparse_gqa_backward(
            q,
            k,
            v,
            block_ids,
            grad_output,
            wrong_device_grad,
            block_size=1,
        )

def test_reject_nonfloating_qkv() -> None:
    q = torch.ones((1, 4, 4, 3), dtype=torch.int64)
    k = torch.ones((1, 4, 2, 3), dtype=torch.int64)
    v = torch.ones((1, 4, 2, 3), dtype=torch.int64)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    with pytest.raises(ValueError, match="dtype|floating|float|type"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, q.clone(), None, block_size=1)


def test_reject_qkv_dtype_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="dtype|type"):
        gathered_sparse_gqa_backward(q, k.double(), v, block_ids, grad_output, None, block_size=1)


def test_reject_nondivisible_gqa_heads() -> None:
    q = torch.randn(1, 4, 3, 2)
    k = torch.randn(1, 4, 2, 2)
    v = torch.randn(1, 4, 2, 2)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    with pytest.raises(ValueError, match="divis|head|GQA"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, torch.randn_like(q), None, block_size=1)


def test_reject_kv_shape_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="shape|dimension|size"):
        gathered_sparse_gqa_backward(q, k, v[..., :-1], block_ids, grad_output, None, block_size=1)


def test_reject_qkv_device_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    k_meta = torch.empty(k.shape, dtype=k.dtype, device="meta")
    with pytest.raises(ValueError, match="device"):
        gathered_sparse_gqa_backward(q, k_meta, v, block_ids, grad_output, None, block_size=1)


def test_reject_block_metadata_device_mismatch() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    block_ids_meta = torch.empty(block_ids.shape, dtype=block_ids.dtype, device="meta")
    with pytest.raises(ValueError, match="device"):
        gathered_sparse_gqa_backward(q, k, v, block_ids_meta, grad_output, None, block_size=1)


def test_reject_invalid_block_metadata_through_c01_contract() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    invalid = block_ids.clone()
    invalid[..., 1] = invalid[..., 0]
    with pytest.raises(ValueError, match="duplicate"):
        gathered_sparse_gqa_backward(q, k, v, invalid, grad_output, None, block_size=1)


def test_reject_empty_effective_support_through_c01_contract() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    empty = block_ids.clone()
    empty[0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="empty|support"):
        gathered_sparse_gqa_backward(q, k, v, empty, grad_output, None, block_size=1)


def test_reject_nonpositive_block_size() -> None:
    q, k, v, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="block|positive"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output, None, block_size=0)

def test_reject_qkv_rank_mismatch() -> None:
    q, k, v, block_ids, _, _ = _inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="rank|shape|4D|dimension"):
        gathered_sparse_gqa_backward(q.squeeze(0), k, v, block_ids, q, None, block_size=1)


@pytest.mark.parametrize(
    "kv_shape",
    [(2, 4, 2, 3), (1, 3, 2, 3)],
    ids=["batch", "sequence"],
)
def test_reject_qkv_batch_or_sequence_mismatch(kv_shape: tuple[int, ...]) -> None:
    q, _, _, block_ids, grad_output, _ = _inputs(dtype=torch.float32)
    k = torch.randn(kv_shape)
    v = torch.randn(kv_shape)
    with pytest.raises(ValueError, match="shape|batch|sequence|dimension|size"):
        gathered_sparse_gqa_backward(q, k, v, block_ids, grad_output, None, block_size=1)
