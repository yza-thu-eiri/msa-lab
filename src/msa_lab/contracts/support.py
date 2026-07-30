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
    
    if block_ids.ndim != 4:
        raise ValueError(
            f"block_ids must be rank-4 [B, N, Hkv, Ksel], "
            f"but got shape {tuple(block_ids.shape)}"
        )

    integer_dtypes = {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    if block_ids.dtype not in integer_dtypes:
        raise ValueError(
            f"block_ids must have an integer dtype, "
            f"but got {block_ids.dtype}"
    )

    if seq_len <= 0:
        raise ValueError(
            f"seq_len must be positive, but got {seq_len}"
        )

    if block_size <= 0:
        raise ValueError(
            f"block_size must be positive, but got {block_size}"
        )

    if block_ids.shape[1] != seq_len:
        raise ValueError(
            f"block_ids query dimension must equal seq_len, "
            f"but got query dimension {block_ids.shape[1]} "
            f"and seq_len {seq_len}"
        )

    n_blocks = (seq_len + block_size - 1) // block_size

    if torch.any(block_ids < -1):
        raise ValueError("negative block id or invalid padding")

    if torch.any(block_ids >= n_blocks):
        raise ValueError("block id out of range")

    rows = block_ids.reshape(-1, block_ids.shape[-1])
    for row in rows:
        seen_padding = False
        for val in row:
            if val == -1:
                seen_padding = True
            elif seen_padding:
                raise ValueError("padding must be at tail")

        valid_ids = row[row >= 0]
        if valid_ids.numel() < 1:
            raise ValueError("empty selection")

        if valid_ids.numel() != valid_ids.unique().numel():
            raise ValueError("duplicate block ids") 



def block_ids_to_group_mask(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    """Materialize the exact causal token support for each query/KV group.
    Inputs: 
        block_ids:
            B: batches
            N: query tokens
            Hkv: Groups
            Ksel: selected blocks
        seq_len: total token counts = N in block ids. Current input query len
        block_size: tokens per block

    Returns:
        Boolean tensor shaped ``[B, N, Hkv, N]`` where ``True`` means that the
        key token belongs to a selected block and is causally visible.

    The result expresses mathematical support only. It does not define the
    storage order that a later gathered Reference will use.
    """
    # TODO(C01-B): validate raw block IDs, expand blocks to key-token support.
    mask = torch.zeros(
        block_ids.shape[0],
        block_ids.shape[1],
        block_ids.shape[2],
        block_ids.shape[1],
        dtype = torch.bool,
        device= block_ids.device
    )

    # [B, N, Hkv, Ksel] = [B, N, Hkv, Ksel] * C
    token_ids = block_ids * block_size 

    # [B, N, Hkv, Ksel, block_size] = [B, N, Hkv, Ksel, 1] + [block_size]
    token_ids = token_ids[:, None] + torch.arange(block_size)

    # [B, N, Hkv, Ksel*block_size]
    token_ids.flatten(-2)

    # [N] -> [1, N, 1, 1]
    query_idx = torch.arange(seq_len)
    query_idx[None, :, None, None]

    # [B, N, Hkv, Ksel*block_size]
    visible = token_ids < query_idx

    # B, N, Hkv, Ksel*block_size] -> [B, N, Hkv, N]
    mask.scatter(
        dim=-1,
        index=visible,
        value=True
    )


    # TODO(C01-C): intersect with k <= q and reject empty effective support.
    raise NotImplementedError("P1-C01: block_ids_to_group_mask is not implemented")
