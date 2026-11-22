from __future__ import annotations

import pytest
import torch

from msa_lab.contracts.support import block_ids_to_group_mask


def _valid_ids(*, device: torch.device | str = "cpu") -> torch.Tensor:
    block_ids = torch.zeros((1, 4, 1, 2), dtype=torch.int64, device=device)
    block_ids[..., 1] = -1
    return block_ids


def test_accepts_noncontiguous_metadata_view() -> None:
    # Production adapters may hand a Reference a view rather than a fresh contiguous tensor.
    storage = torch.zeros((1, 4, 1, 4), dtype=torch.int64)
    storage[..., 2] = -1
    block_ids = storage[..., ::2]

    assert not block_ids.is_contiguous()
    mask = block_ids_to_group_mask(block_ids, seq_len=4, block_size=2)

    assert mask.shape == (1, 4, 1, 4)
    assert mask.dtype == torch.bool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transfer check")
def test_preserves_cuda_device_for_all_temporaries_and_output() -> None:
    device = torch.device("cuda")
    block_ids = _valid_ids(device=device)

    mask = block_ids_to_group_mask(block_ids, seq_len=4, block_size=2)

    assert mask.device == device
    assert mask.dtype == torch.bool
