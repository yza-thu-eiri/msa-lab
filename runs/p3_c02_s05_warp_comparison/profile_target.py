"""P3-C02 S05：供 Nsight Compute 捕获单个 Dense FA2 Kernel Launch。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from warp_comparison_experiment import (
    GRID,
    allocate_outputs,
    launch,
    load_s04_kernel,
    make_inputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-warps", type=int, choices=(4, 8), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    kernel = load_s04_kernel(repo_root)
    q, k, v = make_inputs()
    o, lse = allocate_outputs()

    print(f"profile_num_warps={args.num_warps}", flush=True)
    print(f"profile_grid={GRID}", flush=True)
    print("launch_1=warmup_skipped_by_ncu", flush=True)
    launch(kernel, q, k, v, o, lse, args.num_warps)
    torch.cuda.synchronize()

    print("launch_2=profile_target", flush=True)
    launch(kernel, q, k, v, o, lse, args.num_warps)
    torch.cuda.synchronize()

    print(f"o_sample={o[0, :4]}")
    print(f"lse_sample={lse[:4]}")
    print(f"outputs_finite={bool(torch.isfinite(o).all() and torch.isfinite(lse).all())}")


if __name__ == "__main__":
    main()
