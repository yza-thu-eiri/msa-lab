from __future__ import annotations

import math

import pytest
import torch

from msa_lab.reference.index_blockmax import causal_index_blockmax


# Debugger-driving P2-C01 fixtures.
#
# These are intentionally small enough to inspect every score/axis while stepping
# through the learner-owned Reference.  They are not substitutes for the formal
# read-only acceptance contract in learning_tasks/phase2/.


def test_debug_exact_token_score_and_partial_current_block() -> None:
    """Primary first-breakpoint case: scaling -> causal visibility -> BlockMax."""
    # B=1, N=4, Hkv=1, didx=2, block_size=2.
    q_idx = torch.tensor(
        [
            [
                [[1.0, 0.0]],
                [[1.0, 0.0]],
                [[1.0, 0.0]],
                [[1.0, 0.0]],
            ]
        ],
        dtype=torch.float64,
    )
    k_idx = torch.tensor(
        [
            [
                [[1.0, 0.0]],
                [[2.0, 0.0]],
                [[3.0, 0.0]],
                [[100.0, 0.0]],
            ]
        ],
        dtype=torch.float64,
    )

    # Suggested breakpoints inside causal_index_blockmax:
    # 1. after validating shapes/dtype/device;
    # 2. after [B,N,Hkv,N] token scores exist;
    # 3. after future tokens have been replaced by -inf;
    # 4. while reducing the key axis into blocks.
    block_scores = causal_index_blockmax(q_idx, k_idx, block_size=2)

    scale = math.sqrt(2.0)
    assert block_scores.shape == (1, 4, 1, 2)
    assert block_scores[0, 2, 0, 0].item() == pytest.approx(2.0 / scale)
    # q=2 sees key 2 but not the much stronger future key 3.
    assert block_scores[0, 2, 0, 1].item() == pytest.approx(3.0 / scale)
    # q=3 finally sees key 3.
    assert block_scores[0, 3, 0, 1].item() == pytest.approx(100.0 / scale)


def test_debug_two_groups_share_kidx_but_keep_independent_q_scores() -> None:
    """Inspect the singleton Kidx group axis and Hkv-specific query scores."""
    q_idx = torch.zeros((1, 3, 2, 2), dtype=torch.float64)
    q_idx[:, :, 0, 0] = 1.0  # group 0 reads the first K component
    q_idx[:, :, 1, 1] = 1.0  # group 1 reads the second K component

    k_idx = torch.tensor(
        [
            [
                [[1.0, 10.0]],
                [[2.0, 20.0]],
                [[3.0, 30.0]],
            ]
        ],
        dtype=torch.float64,
    )

    block_scores = causal_index_blockmax(q_idx, k_idx, block_size=1)

    scale = math.sqrt(2.0)
    assert block_scores[0, 2, 0, 2].item() == pytest.approx(3.0 / scale)
    assert block_scores[0, 2, 1, 2].item() == pytest.approx(30.0 / scale)


def test_debug_future_only_and_partial_final_block_in_same_matrix() -> None:
    """Inspect -inf future blocks plus N % block_size != 0 clipping."""
    # N=5, Bk=2 -> block 0=[0,1], block 1=[2,3], block 2=[4].
    q_idx = torch.ones((1, 5, 1, 1), dtype=torch.float32)
    k_idx = torch.tensor([1.0, 2.0, 3.0, 4.0, 9.0], dtype=torch.float32).view(
        1, 5, 1, 1
    )

    block_scores = causal_index_blockmax(q_idx, k_idx, block_size=2)

    assert torch.isneginf(block_scores[0, 0, 0, 1])
    assert torch.isneginf(block_scores[0, 0, 0, 2])
    assert block_scores[0, 4, 0, 2].item() == pytest.approx(9.0)
