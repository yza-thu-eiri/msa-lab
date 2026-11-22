from __future__ import annotations

import pytest
import torch

from msa_lab.contracts.support import (
    block_ids_to_group_mask,
    validate_fixed_block_ids,
)


# These are debugger-driving diagnostic cases, not replacements for the formal
# read-only acceptance tests in learning_tasks/phase1/.
#
# The main matrix is deliberately not tiny.  It combines multiple batches,
# queries, GQA groups, selected-block counts, tail padding, block orderings,
# future-only blocks, and the final partial block in one reproducible input.


def _mixed_valid_block_ids() -> tuple[torch.Tensor, int, int]:
    """Build a valid [B=2, N=11, Hkv=3, Ksel=4] diagnostic matrix."""
    seq_len = 11
    block_size = 4

    # n_blocks = 3:
    #   block 0 -> tokens 0,1,2,3
    #   block 1 -> tokens 4,5,6,7
    #   block 2 -> tokens 8,9,10 (partial final block)
    block_ids = torch.full((2, seq_len, 3, 4), -1, dtype=torch.int64)

    # Safe default for every [b,q,g] row: block 0 followed by tail padding.
    # This guarantees non-empty causal support even for q=0.
    block_ids[..., 0] = 0

    # Batch 0: different query positions and different GQA groups.
    block_ids[0, 5, 0] = torch.tensor([1, 2, -1, -1])
    block_ids[0, 9, 1] = torch.tensor([2, 0, -1, -1])  # deliberately unsorted
    block_ids[0, 10, 2] = torch.tensor([2, 1, 0, -1])

    # Batch 1: future-only selected blocks coexist with useful support.
    block_ids[1, 3, 0] = torch.tensor([0, 2, -1, -1])
    block_ids[1, 7, 1] = torch.tensor([1, 0, -1, -1])  # reversed order
    block_ids[1, 10, 2] = torch.tensor([2, -1, -1, -1])

    return block_ids, seq_len, block_size


def _visible_keys(mask: torch.Tensor, b: int, q: int, g: int) -> list[int]:
    return torch.where(mask[b, q, g])[0].tolist()


def test_debug_mixed_support_matrix() -> None:
    """Primary breakpoint case for the complete block-to-causal-mask flow."""
    block_ids, seq_len, block_size = _mixed_valid_block_ids()

    # Breakpoint option 1: enter and step through raw metadata validation.
    validate_fixed_block_ids(
        block_ids,
        seq_len=seq_len,
        block_size=block_size,
    )

    # Breakpoint option 2: enter the real implementation in support.py.
    mask = block_ids_to_group_mask(
        block_ids,
        seq_len=seq_len,
        block_size=block_size,
    )

    assert mask.shape == (2, 11, 3, 11)
    assert mask.dtype == torch.bool

    # block 1 -> 4..7, block 2 -> 8..10; q=5 keeps only 4,5.
    assert _visible_keys(mask, 0, 5, 0) == [4, 5]

    # Unsorted [2,0] must preserve mathematical support, not storage order.
    assert _visible_keys(mask, 0, 9, 1) == [0, 1, 2, 3, 8, 9]

    # Three selected blocks cover the entire sequence at the final query.
    assert _visible_keys(mask, 0, 10, 2) == list(range(11))

    # Future-only block 2 is a semantic no-op for q=3 because block 0 exists.
    assert _visible_keys(mask, 1, 3, 0) == [0, 1, 2, 3]

    # Reversed block order still produces sorted mathematical token support.
    assert _visible_keys(mask, 1, 7, 1) == list(range(8))

    # Final partial block contains only tokens 8,9,10.
    assert _visible_keys(mask, 1, 10, 2) == [8, 9, 10]

    # A default row verifies that untouched rows remain independent.
    assert _visible_keys(mask, 1, 6, 2) == [0, 1, 2, 3]


def test_debug_block_order_invariance_over_full_matrix() -> None:
    """Expose accidental dependence on Ksel storage order."""
    seq_len = 11
    block_size = 4

    a = torch.full((2, seq_len, 2, 3), -1, dtype=torch.int64)
    b = torch.full_like(a, -1)
    a[..., 0] = 0
    a[..., 1] = 1
    b[..., 0] = 1
    b[..., 1] = 0

    mask_a = block_ids_to_group_mask(a, seq_len=seq_len, block_size=block_size)
    mask_b = block_ids_to_group_mask(b, seq_len=seq_len, block_size=block_size)

    assert torch.equal(mask_a, mask_b)


def test_debug_all_future_row_is_found_across_batch_and_group_axes() -> None:
    """Expose incorrect empty-support reductions over B, N, or Hkv axes."""
    seq_len = 11
    block_size = 4
    block_ids = torch.full((2, seq_len, 3, 2), -1, dtype=torch.int64)
    block_ids[..., 0] = 0

    # Only this one row is semantically empty: q=1 selects block 2 -> 8,9,10.
    block_ids[1, 1, 2] = torch.tensor([2, -1])

    with pytest.raises(ValueError, match="empty|support"):
        block_ids_to_group_mask(
            block_ids,
            seq_len=seq_len,
            block_size=block_size,
        )


@pytest.mark.parametrize(
    ("bad_row", "match"),
    [
        pytest.param(torch.tensor([0, -1, 1, -1]), "padding", id="padding-in-middle"),
        pytest.param(torch.tensor([0, 2, 0, -1]), "duplicate", id="duplicate"),
        pytest.param(torch.tensor([0, 3, -1, -1]), "range", id="out-of-range"),
        pytest.param(torch.tensor([-1, -1, -1, -1]), "empty|selection|support", id="empty-row"),
    ],
)
def test_debug_validator_finds_one_bad_row_inside_large_matrix(
    bad_row: torch.Tensor,
    match: str,
) -> None:
    """Debug validator behavior without reducing the input to a one-row toy."""
    block_ids, seq_len, block_size = _mixed_valid_block_ids()
    block_ids[1, 6, 2] = bad_row

    with pytest.raises(ValueError, match=match):
        validate_fixed_block_ids(
            block_ids,
            seq_len=seq_len,
            block_size=block_size,
        )
