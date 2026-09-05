from __future__ import annotations

import math

import pytest
import torch

from msa_lab.reference.index_blockmax import causal_index_blockmax


# Read-only acceptance contract for P2-C01.
#
# This file is intentionally prepared before the learner-owned source exists.
# Do not use its detailed expected values as an answer sheet during the first
# implementation attempt. The root pytest configuration only discovers tests/;
# run this file explicitly after P2-C01 is activated and its scaffold exists.


def test_exact_didx1_scores_and_causal_blockmax() -> None:
    # B=1, N=4, Hkv=1, didx=1, Bk=2.
    # q is always 1 and K token values are 1,2,3,4.
    # At each query, a block may only use keys k <= q.
    q_idx = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_idx = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64).view(
        1, 4, 1, 1
    )

    got = causal_index_blockmax(q_idx, k_idx, block_size=2)

    neg_inf = float("-inf")
    expected = torch.tensor(
        [
            [
                [[1.0, neg_inf]],
                [[2.0, neg_inf]],
                [[2.0, 3.0]],
                [[2.0, 4.0]],
            ]
        ],
        dtype=torch.float64,
    )

    assert got.shape == (1, 4, 1, 2)
    torch.testing.assert_close(got, expected)


def test_scaled_dot_product_divides_by_sqrt_didx() -> None:
    q_idx = torch.tensor([[[[2.0, 0.0]]]], dtype=torch.float64)
    k_idx = torch.tensor([[[[2.0, 0.0]]]], dtype=torch.float64)

    got = causal_index_blockmax(q_idx, k_idx, block_size=1)

    expected = 4.0 / math.sqrt(2.0)
    torch.testing.assert_close(got[0, 0, 0, 0], torch.tensor(expected, dtype=torch.float64))


def test_current_partial_block_ignores_future_token_until_visible() -> None:
    # block 1 contains tokens 2,3.  Token 3 has the largest score but is future
    # for q=2, so q=2 must use token 2 only.  At q=3 it becomes visible.
    q_idx = torch.ones((1, 4, 1, 1), dtype=torch.float64)
    k_idx = torch.tensor([1.0, 2.0, 3.0, 100.0], dtype=torch.float64).view(
        1, 4, 1, 1
    )

    got = causal_index_blockmax(q_idx, k_idx, block_size=2)

    assert got[0, 2, 0, 1].item() == pytest.approx(3.0)
    assert got[0, 3, 0, 1].item() == pytest.approx(100.0)


def test_future_only_block_is_negative_infinity() -> None:
    q_idx = torch.ones((1, 4, 1, 1), dtype=torch.float32)
    k_idx = torch.ones((1, 4, 1, 1), dtype=torch.float32)

    got = causal_index_blockmax(q_idx, k_idx, block_size=2)

    # At q=0, block 1 contains only keys 2,3, both in the future.
    assert torch.isneginf(got[0, 0, 0, 1])


def test_two_query_groups_score_the_same_shared_kidx_differently() -> None:
    q_idx = torch.zeros((1, 2, 2, 2), dtype=torch.float64)
    q_idx[0, 1, 0] = torch.tensor([1.0, 0.0], dtype=torch.float64)
    q_idx[0, 1, 1] = torch.tensor([0.0, 1.0], dtype=torch.float64)

    # Kidx has exactly one shared group axis.
    k_idx = torch.zeros((1, 2, 1, 2), dtype=torch.float64)
    k_idx[0, 1, 0] = torch.tensor([2.0, 5.0], dtype=torch.float64)

    got = causal_index_blockmax(q_idx, k_idx, block_size=1)

    scale = math.sqrt(2.0)
    assert got[0, 1, 0, 1].item() == pytest.approx(2.0 / scale)
    assert got[0, 1, 1, 1].item() == pytest.approx(5.0 / scale)


def test_final_partial_block_is_clipped_to_sequence_length() -> None:
    # N=5, Bk=2 -> blocks [0,1], [2,3], [4].
    q_idx = torch.ones((1, 5, 1, 1), dtype=torch.float64)
    k_idx = torch.tensor([1.0, 2.0, 3.0, 4.0, 9.0], dtype=torch.float64).view(
        1, 5, 1, 1
    )

    got = causal_index_blockmax(q_idx, k_idx, block_size=2)

    assert got.shape == (1, 5, 1, 3)
    assert got[0, 4, 0, 2].item() == pytest.approx(9.0)


def test_output_preserves_input_dtype_and_device() -> None:
    q_idx = torch.ones((2, 3, 2, 4), dtype=torch.float64)
    k_idx = torch.ones((2, 3, 1, 4), dtype=torch.float64)

    got = causal_index_blockmax(q_idx, k_idx, block_size=2)

    assert got.dtype == q_idx.dtype
    assert got.device == q_idx.device
    assert got.shape == (2, 3, 2, 2)


@pytest.mark.parametrize(
    ("q_idx", "k_idx", "block_size", "match"),
    [
        pytest.param(
            torch.ones((1, 2, 3), dtype=torch.float32),
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            1,
            "rank|shape",
            id="q-rank",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            torch.ones((1, 3, 1, 3), dtype=torch.float32),
            1,
            "sequence|shape|N",
            id="sequence-mismatch",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            torch.ones((2, 2, 1, 3), dtype=torch.float32),
            1,
            "batch|shape|B",
            id="batch-mismatch",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            torch.ones((1, 2, 2, 3), dtype=torch.float32),
            1,
            "shared|group|shape|Kidx",
            id="k-group-axis-not-singleton",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            torch.ones((1, 2, 1, 4), dtype=torch.float32),
            1,
            "didx|dimension|shape",
            id="didx-mismatch",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            torch.ones((1, 2, 1, 3), dtype=torch.float64),
            1,
            "dtype",
            id="dtype-mismatch",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.int64),
            torch.ones((1, 2, 1, 3), dtype=torch.int64),
            1,
            "float|dtype",
            id="non-floating",
        ),
        pytest.param(
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            torch.ones((1, 2, 1, 3), dtype=torch.float32),
            0,
            "block_size|positive",
            id="nonpositive-block-size",
        ),
    ],
)
def test_reject_invalid_public_contract(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    block_size: int,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        causal_index_blockmax(q_idx, k_idx, block_size=block_size)
