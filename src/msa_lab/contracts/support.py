from __future__ import annotations

import torch


def validate_fixed_block_ids(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> None:
    """Validate fixed block metadata with shape [B, N, Hkv, Ksel].

    Valid IDs select zero-based key blocks. The value -1 is reserved for
    tail padding. Malformed metadata must be rejected, not repaired.
    """
    raise NotImplementedError("P1-C01: implement the raw metadata contract")


def block_ids_to_group_mask(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    """Return bool support [B, N, Hkv, N].

    Entry [b, q, hkv, k] is true exactly when key token k belongs to a
    selected block for that row and is causally visible to query q.
    Every returned row must have non-empty effective support.
    """
    raise NotImplementedError("P1-C01: implement effective causal support")
