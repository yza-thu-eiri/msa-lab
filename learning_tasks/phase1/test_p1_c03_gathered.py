from __future__ import annotations

import math

import pytest
import torch

import msa_lab.reference.gathered_sparse as gathered_sparse_module
import msa_lab.reference.masked_dense as masked_dense_module
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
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


def _valid_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn(1, 5, 4, 3)
    k = torch.randn(1, 5, 2, 3)
    v = torch.randn(1, 5, 2, 3)
    block_ids = _all_blocks_selected(batch=1, seq_len=5, hkv=2, block_size=2)
    return q, k, v, block_ids


def _assert_same(actual, expected, *, rtol: float = 1e-5, atol: float = 1e-6) -> None:
    torch.testing.assert_close(actual.output, expected.output, rtol=rtol, atol=atol)
    assert actual.lse is not None and expected.lse is not None
    torch.testing.assert_close(actual.lse, expected.lse, rtol=rtol, atol=atol)


def test_all_visible_matches_masked_dense() -> None:
    torch.manual_seed(31)
    q, k, v, block_ids = _valid_inputs()

    actual = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)
    expected = masked_dense_gqa(q, k, v, block_ids, block_size=2)

    _assert_same(actual, expected)


def test_asymmetric_sparse_support_matches_masked_dense() -> None:
    torch.manual_seed(32)
    q = torch.randn(1, 6, 4, 3, dtype=torch.float64)
    k = torch.randn(1, 6, 2, 3, dtype=torch.float64)
    v = torch.randn(1, 6, 2, 3, dtype=torch.float64)

    block_ids = torch.full((1, 6, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 4:, 1, 0] = 2

    actual = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)
    expected = masked_dense_gqa(q, k, v, block_ids, block_size=2)

    _assert_same(actual, expected, rtol=1e-10, atol=1e-10)


def test_block_size_one_matches_masked_dense() -> None:
    torch.manual_seed(33)
    q = torch.randn(1, 4, 4, 2, dtype=torch.float64)
    k = torch.randn(1, 4, 2, 2, dtype=torch.float64)
    v = torch.randn(1, 4, 2, 2, dtype=torch.float64)

    block_ids = torch.full((1, 4, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 1, 0] = torch.tensor([0, 1])
    block_ids[0, 2, 0] = torch.tensor([0, 2])
    block_ids[0, 3, 0] = torch.tensor([0, 3])
    block_ids[0, 1, 1, 0] = 1
    block_ids[0, 2, 1, 0] = 1
    block_ids[0, 3, 1, 0] = 2

    actual = gathered_sparse_gqa(q, k, v, block_ids, block_size=1)
    expected = masked_dense_gqa(q, k, v, block_ids, block_size=1)

    _assert_same(actual, expected, rtol=1e-10, atol=1e-10)


def test_unselected_kv_perturbation_is_invariant() -> None:
    torch.manual_seed(34)
    q = torch.randn(1, 5, 4, 3)
    k = torch.randn(1, 5, 2, 3)
    v = torch.randn(1, 5, 2, 3)
    block_ids = torch.zeros((1, 5, 2, 1), dtype=torch.int64)

    base = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)

    k_changed = k.clone()
    v_changed = v.clone()
    k_changed[:, 2:] += 1000
    v_changed[:, 2:] -= 1000
    changed = gathered_sparse_gqa(q, k_changed, v_changed, block_ids, block_size=2)

    _assert_same(changed, base, rtol=0, atol=0)


def test_selection_order_and_future_only_block_are_noops() -> None:
    torch.manual_seed(35)
    q = torch.randn(1, 6, 4, 3)
    k = torch.randn(1, 6, 2, 3)
    v = torch.randn(1, 6, 2, 3)

    a = torch.zeros((1, 6, 2, 3), dtype=torch.int64)
    a[..., 1:] = -1
    b = a.clone()

    a[0, 3, :, :] = torch.tensor([0, 1, -1])
    b[0, 3, :, :] = torch.tensor([1, 0, 2])

    out_a = gathered_sparse_gqa(q, k, v, a, block_size=2)
    out_b = gathered_sparse_gqa(q, k, v, b, block_size=2)

    torch.testing.assert_close(out_a.output[:, 3], out_b.output[:, 3], rtol=1e-6, atol=1e-6)
    assert out_a.lse is not None and out_b.lse is not None
    torch.testing.assert_close(out_a.lse[:, 3], out_b.lse[:, 3], rtol=1e-6, atol=1e-6)


def test_one_token_support_returns_selected_value_and_exact_lse() -> None:
    torch.manual_seed(36)
    q = torch.randn(1, 4, 4, 3, dtype=torch.float64)
    k = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    v = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)

    result = gathered_sparse_gqa(q, k, v, block_ids, block_size=1)
    assert result.lse is not None

    group_size = q.shape[2] // k.shape[2]
    for head in range(q.shape[2]):
        group = head // group_size
        expected_v = v[0, 0, group].expand(q.shape[1], -1)
        torch.testing.assert_close(result.output[0, :, head], expected_v, rtol=0, atol=0)

        expected_lse = (q[0, :, head] * k[0, 0, group]).sum(dim=-1) / math.sqrt(q.shape[-1])
        torch.testing.assert_close(result.lse[0, :, head], expected_lse, rtol=1e-10, atol=1e-10)


def test_reject_rank_mismatch() -> None:
    q, k, v, block_ids = _valid_inputs()
    with pytest.raises(ValueError, match="rank|shape|4D|dimension"):
        gathered_sparse_gqa(q.squeeze(0), k, v, block_ids, block_size=2)


def test_reject_nondivisible_gqa_heads() -> None:
    q = torch.randn(1, 4, 3, 2)
    k = torch.randn(1, 4, 2, 2)
    v = torch.randn(1, 4, 2, 2)
    block_ids = _all_blocks_selected(batch=1, seq_len=4, hkv=2, block_size=2)

    with pytest.raises(ValueError, match="divis|head|GQA"):
        gathered_sparse_gqa(q, k, v, block_ids, block_size=2)


def test_reject_qkv_dtype_mismatch() -> None:
    q, k, v, block_ids = _valid_inputs()
    with pytest.raises(ValueError, match="dtype|type"):
        gathered_sparse_gqa(q, k.double(), v, block_ids, block_size=2)


def test_reject_invalid_raw_metadata() -> None:
    q, k, v, block_ids = _valid_inputs()
    duplicate = block_ids.clone()
    duplicate[..., 1] = duplicate[..., 0]

    with pytest.raises(ValueError, match="duplicate"):
        gathered_sparse_gqa(q, k, v, duplicate, block_size=2)


def test_reject_empty_effective_support() -> None:
    q = torch.randn(1, 4, 4, 2)
    k = torch.randn(1, 4, 2, 2)
    v = torch.randn(1, 4, 2, 2)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    block_ids[0, 0, 0, 0] = 1

    with pytest.raises(ValueError, match="empty|support"):
        gathered_sparse_gqa(q, k, v, block_ids, block_size=2)

def test_batch_and_group_asymmetric_support_matches_masked_dense() -> None:
    torch.manual_seed(321)
    q = torch.randn(2, 5, 4, 3, dtype=torch.float64)
    k = torch.randn(2, 5, 2, 3, dtype=torch.float64)
    v = torch.randn(2, 5, 2, 3, dtype=torch.float64)
    block_ids = torch.full((2, 5, 2, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0
    block_ids[0, 4, 0] = torch.tensor([0, 2])
    block_ids[0, 4, 1] = torch.tensor([1, 2])
    block_ids[1, 3, 0] = torch.tensor([0, 1])
    block_ids[1, 3, 1] = torch.tensor([0, 2])

    actual = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)
    expected = masked_dense_gqa(q, k, v, block_ids, block_size=2)
    _assert_same(actual, expected, rtol=1e-10, atol=1e-10)


def test_unsupported_nan_poisoning_does_not_contaminate_result() -> None:
    torch.manual_seed(322)
    q = torch.randn(1, 4, 4, 3, dtype=torch.float64)
    k = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    v = torch.randn(1, 4, 2, 3, dtype=torch.float64)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    # Tripwire for common dense 0*NaN paths, not formal proof of no memory access.
    k[:, 2:] = float("nan")
    v[:, 2:] = float("nan")
    result = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)
    assert torch.isfinite(result.output).all()
    assert result.lse is not None and torch.isfinite(result.lse).all()


@pytest.mark.parametrize("target", ["output", "lse"])
def test_output_and_lse_paths_remain_differentiable(target: str) -> None:
    torch.manual_seed(323)
    q = torch.randn(1, 4, 4, 3, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 4, 2, 3, dtype=torch.float64, requires_grad=True)
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    result = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)

    if target == "output":
        gradients = torch.autograd.grad(result.output, (q, k, v), torch.randn_like(result.output), allow_unused=True)
        assert all(gradient is not None for gradient in gradients)
        for gradient in gradients:
            assert torch.isfinite(gradient).all()
    else:
        assert result.lse is not None
        dq, dk, dv = torch.autograd.grad(result.lse, (q, k, v), torch.randn_like(result.lse), allow_unused=True)
        assert dq is not None and dk is not None
        assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
        if dv is not None:
            torch.testing.assert_close(dv, torch.zeros_like(dv), rtol=0, atol=0)


def test_reject_zero_head_dimension() -> None:
    q = torch.empty((1, 4, 4, 0))
    k = torch.empty((1, 4, 2, 0))
    v = torch.empty((1, 4, 2, 0))
    block_ids = torch.zeros((1, 4, 2, 1), dtype=torch.int64)
    with pytest.raises(ValueError, match="head|dimension|positive|D"):
        gathered_sparse_gqa(q, k, v, block_ids, block_size=1)

def test_gathered_reference_does_not_delegate_to_masked_dense(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_dense_delegate(*args, **kwargs):
        raise AssertionError("gathered Reference must not delegate to masked_dense_gqa")

    # Cover both a module-qualified call and a function imported into the
    # gathered module's globals. The NaN-poison test separately catches the
    # common copied-dense P@V path.
    monkeypatch.setattr(masked_dense_module, "masked_dense_gqa", reject_dense_delegate)
    monkeypatch.setattr(gathered_sparse_module, "masked_dense_gqa", reject_dense_delegate, raising=False)

    q, k, v, block_ids = _valid_inputs()
    result = gathered_sparse_gqa(q, k, v, block_ids, block_size=2)
    assert torch.isfinite(result.output).all()
    assert result.lse is not None and torch.isfinite(result.lse).all()


def test_reject_nonfloating_qkv() -> None:
    q = torch.ones((1, 5, 4, 3), dtype=torch.int64)
    k = torch.ones((1, 5, 2, 3), dtype=torch.int64)
    v = torch.ones((1, 5, 2, 3), dtype=torch.int64)
    block_ids = _all_blocks_selected(batch=1, seq_len=5, hkv=2, block_size=2)
    with pytest.raises(ValueError, match="dtype|floating|float|type"):
        gathered_sparse_gqa(q, k, v, block_ids, block_size=2)


def test_reject_kv_shape_mismatch() -> None:
    q, k, v, block_ids = _valid_inputs()
    with pytest.raises(ValueError, match="shape|dimension|size"):
        gathered_sparse_gqa(q, k, v[..., :-1], block_ids, block_size=2)


def test_reject_qkv_device_mismatch() -> None:
    q, k, v, block_ids = _valid_inputs()
    k_meta = torch.empty(k.shape, dtype=k.dtype, device="meta")
    with pytest.raises(ValueError, match="device"):
        gathered_sparse_gqa(q, k_meta, v, block_ids, block_size=2)


def test_reject_block_metadata_device_mismatch() -> None:
    q, k, v, block_ids = _valid_inputs()
    block_ids_meta = torch.empty(block_ids.shape, dtype=block_ids.dtype, device="meta")
    with pytest.raises(ValueError, match="device"):
        gathered_sparse_gqa(q, k, v, block_ids_meta, block_size=2)


def test_reject_nonpositive_block_size() -> None:
    q, k, v, block_ids = _valid_inputs()
    with pytest.raises(ValueError, match="block|positive"):
        gathered_sparse_gqa(q, k, v, block_ids, block_size=0)

@pytest.mark.parametrize(
    "metadata_shape",
    [
        (2, 5, 2, 1),  # batch mismatch
        (1, 4, 2, 1),  # query/sequence mismatch
        (1, 5, 1, 1),  # KV-group mismatch
    ],
    ids=["batch", "sequence", "kv-group"],
)
def test_reject_block_metadata_alignment_mismatch(metadata_shape: tuple[int, ...]) -> None:
    q, k, v, _ = _valid_inputs()
    wrong_shape = torch.zeros(metadata_shape, dtype=torch.int64)
    with pytest.raises(ValueError, match="block|metadata|group|Hkv|shape|batch|query"):
        gathered_sparse_gqa(q, k, v, wrong_shape, block_size=2)


@pytest.mark.parametrize(
    "kv_shape",
    [(2, 5, 2, 3), (1, 4, 2, 3)],
    ids=["batch", "sequence"],
)
def test_reject_qkv_batch_or_sequence_mismatch(kv_shape: tuple[int, ...]) -> None:
    q, _, _, block_ids = _valid_inputs()
    k = torch.randn(kv_shape)
    v = torch.randn(kv_shape)
    with pytest.raises(ValueError, match="shape|batch|sequence|dimension|size"):
        gathered_sparse_gqa(q, k, v, block_ids, block_size=2)
