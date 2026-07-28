from __future__ import annotations

import torch


def validate_fixed_block_ids(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> None:
    """Validate Phase-1 fixed-selection metadata.

    Args:
        block_ids: Integer tensor shaped ``[B, N, Hkv, Ksel]``. Valid block
            IDs may appear in any order. ``-1`` is reserved for tail padding.
        seq_len: Causal self-attention sequence length. Phase 1 requires the
            query dimension of ``block_ids`` to equal this value.
        block_size: Number of key tokens in each zero-based key block.

    This function must reject malformed metadata instead of silently sorting,
    deduplicating, clipping, or inserting a local block.
    """
    # TODO(C01-A): implement the strict input contract described in
    # docs/learning/P1_C01_SUPPORT_TASK.md.
    raise NotImplementedError("P1-C01: validate_fixed_block_ids is not implemented")


def block_ids_to_group_mask(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    """Materialize the exact causal token support for each query/KV group.

    Returns:
        Boolean tensor shaped ``[B, N, Hkv, N]`` where ``True`` means that the
        key token belongs to a selected block and is causally visible.

    The result expresses mathematical support only. It does not define the
    storage order that a later gathered Reference will use.
    """
    # TODO(C01-B): validate raw block IDs, expand blocks to key-token support.
    # TODO(C01-C): intersect with k <= q and reject empty effective support.
    raise NotImplementedError("P1-C01: block_ids_to_group_mask is not implemented")
