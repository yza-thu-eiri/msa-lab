from __future__ import annotations

from collections.abc import Sequence

import torch


def probe(
    name: str,
    tensor: torch.Tensor,
    *,
    expected_shape: Sequence[int] | None = None,
    max_values: int = 32,
) -> torch.Tensor:
    """Print one Tensor checkpoint without changing the Tensor.

    This helper is intentionally lightweight and learning-oriented.  It reports
    shape, dtype, device and a small value sample.  Shape mismatches are printed
    rather than raised so the debugger can continue to the next line when that
    is still possible.
    """
    actual_shape = tuple(tensor.shape)

    print("\n" + "=" * 72)
    print(name)
    print(f"shape : {actual_shape}")
    if expected_shape is not None:
        expected = tuple(expected_shape)
        status = "OK" if actual_shape == expected else "MISMATCH"
        print(f"expect: {expected}  [{status}]")
    print(f"dtype : {tensor.dtype}")
    print(f"device: {tensor.device}")
    print(f"numel : {tensor.numel()}")

    if tensor.numel() == 0:
        print("values: <empty>")
        return tensor

    flat = tensor.detach().reshape(-1)
    sample = flat[:max_values].cpu()
    print(f"values: {sample}")
    if tensor.dtype == torch.bool:
        print(f"true  : {int(tensor.sum().item())}")
    elif tensor.is_floating_point() or tensor.is_complex():
        print(f"min/max: {tensor.min().item()} / {tensor.max().item()}")
    else:
        print(f"min/max: {int(tensor.min().item())} / {int(tensor.max().item())}")

    return tensor
