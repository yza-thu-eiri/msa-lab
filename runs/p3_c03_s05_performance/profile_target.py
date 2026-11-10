"""让 Nsight Compute 捕获一个已经预热的 S03 或 S04 launch。"""

from __future__ import annotations

import argparse

import torch

from benchmark import (
    CASES,
    allocate_metadata,
    allocate_midx,
    launch_index,
    launch_selection,
    make_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=("index", "selection"), required=True)
    parser.add_argument("--block-k", type=int, choices=(64, 128), default=128)
    parser.add_argument("--selection-warps", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()

    case = CASES["main"]
    q, k = make_inputs(case)
    midx = allocate_midx(case)
    ids, count = allocate_metadata(case)

    # Selection 的输入先由 S03 产生；这次 launch 不在 NCU 的目标匹配名内。
    launch_index(case, q, k, midx, block_k=args.block_k)
    torch.cuda.synchronize()

    if args.kernel == "index":
        target = lambda: launch_index(case, q, k, midx, block_k=args.block_k)
    else:
        target = lambda: launch_selection(
            case, midx, ids, count, num_warps=args.selection_warps
        )

    print(
        f"profile_target={args.kernel}, block_k={args.block_k}, "
        f"selection_warps={args.selection_warps}",
        flush=True,
    )
    print("target_launch_1=warmup", flush=True)
    target()
    torch.cuda.synchronize()
    print("target_launch_2=profile", flush=True)
    target()
    torch.cuda.synchronize()
    print(f"midx_finite_or_neginf={bool((torch.isfinite(midx) | torch.isneginf(midx)).all())}")


if __name__ == "__main__":
    main()
