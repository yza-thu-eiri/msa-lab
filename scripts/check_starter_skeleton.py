from __future__ import annotations

import torch

from msa_lab.contracts.support import validate_fixed_block_ids


def main() -> None:
    block_ids = torch.zeros((1, 1, 1, 1), dtype=torch.int64)
    try:
        validate_fixed_block_ids(block_ids, seq_len=1, block_size=1)
    except NotImplementedError as exc:
        print(f"Expected C01 skeleton reached: {exc}")
        return
    raise SystemExit("C01 skeleton check failed: NotImplementedError was not raised")


if __name__ == "__main__":
    main()
