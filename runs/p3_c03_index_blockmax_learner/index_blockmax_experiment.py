"""P3-C03 S02：单一 learner-owned Index BlockMax Kernel 与 Host。

本文件当前只提供可读的接口、fixture、P2-C01 Oracle 对照和 raw-run 入口。
Q/K 地址、Score、causal mask、BlockMax reduction 与写回故意保留为 TODO；
learner 完成这些 TODO 前，Kernel 会在编译期明确停止，避免把未初始化 Midx
误当成正确输出。
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from msa_lab.reference.index_blockmax import causal_index_blockmax
from msa_lab.reference.selection import select_topk_blocks


DEFAULT_RTOL = 2.0e-2
DEFAULT_ATOL = 2.0e-2


@dataclass(frozen=True)
class ExperimentCase:
    """同一个 Kernel 的一组输入几何，不代表另一套实现。"""

    name: str
    batch_size: int
    sequence_length: int
    num_kv_groups: int
    index_dim: int
    block_size: int
    k_sel: int
    seed: int
    block_m: int = 16
    num_warps: int = 4

    @property
    def num_blocks(self) -> int:
        return triton.cdiv(self.sequence_length, self.block_size)

    @property
    def block_d(self) -> int:
        # tl.arange 的编译期范围使用 2 的幂；无效特征列以后由 learner mask。
        return max(16, triton.next_power_of_2(self.index_dim))

    @property
    def block_k(self) -> int:
        # 数学 block_size 可以小于物理 dot tile；多出的 key 槽位必须 mask。
        return max(16, triton.next_power_of_2(self.block_size))


CASES = {
    "main": ExperimentCase(
        name="main",
        batch_size=1,
        sequence_length=1024,
        num_kv_groups=4,
        index_dim=32,
        block_size=64,
        k_sel=8,
        seed=20261105,
    ),
    "early_future_partial": ExperimentCase(
        name="early_future_partial",
        batch_size=1,
        sequence_length=9,
        num_kv_groups=4,
        index_dim=32,
        block_size=4,
        k_sel=3,
        seed=20261106,
    ),
    "query_tail_last_block": ExperimentCase(
        name="query_tail_last_block",
        batch_size=1,
        sequence_length=130,
        num_kv_groups=4,
        index_dim=32,
        block_size=64,
        k_sel=3,
        seed=20261107,
    ),
}


@triton.jit
def index_blockmax_kernel(
    q_idx_ptr,
    k_idx_ptr,
    midx_ptr,
    sequence_length,
    num_kv_groups,
    index_dim,
    block_size,
    scale,
    stride_qb,
    stride_qn,
    stride_qg,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kg,
    stride_kd,
    stride_mb,
    stride_mn,
    stride_mg,
    stride_mblock,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """生成 `Midx[B,N,Hkv,Nb]` 的一个独占 Tile。

    Grid：`(ceil(N/BLOCK_M), Nb, B*Hkv)`。

    一个 Program 独占：
    - 连续 `BLOCK_M` 个 query；
    - 一个完整的数学 Key Block；
    - 一个 `(batch, kv_group)`；
    - 因而独占 `BLOCK_M` 个合法 Midx 输出位置。

    目标局部 Tensor：
    `Q[BLOCK_M,BLOCK_D] @ K^T[BLOCK_D,BLOCK_K]`
    `-> Score[BLOCK_M,BLOCK_K] -> max(axis=1) -> [BLOCK_M]`。

    `BLOCK_D/BLOCK_K` 是物理编译期 tile；`index_dim/block_size` 是数学
    范围。物理 padding 槽位不得参与点积或 max。future-only Program 可以
    跳过 QK，但所有合法 Midx 位置仍必须写 `-inf`。
    """

    query_tile_id = tl.program_id(axis=0)
    key_block_id = tl.program_id(axis=1)
    batch_group_id = tl.program_id(axis=2)
    batch_id = batch_group_id // num_kv_groups
    group_id = batch_group_id % num_kv_groups

    # TODO(learner 1)：构造 query/key/feature 下标与 mask，并使用传入 stride
    # 形成 Q[BLOCK_M,BLOCK_D]、K^T[BLOCK_D,BLOCK_K] 的地址。
    # Kidx 的 group 轴固定读取语义位置 0；不要用 group_id 索引 Kidx。

    # TODO(learner 2)：加载 FP16 Q/K，特征 padding 以 0 填充，计算
    # tl.dot(Q, K^T) * scale。不要把完整 Token Score 写回 HBM。

    # TODO(learner 3)：同时施加 sequence tail、数学 Key Block 边界、
    # causal k<=q 与 Query tail mask。future-only 行的候选值必须为 -inf。

    # TODO(learner 4)：只沿当前数学 Key Block 的 key 轴做 max reduction，
    # 得到每个 query 的独立 BlockMax；不能跨 key_block_id 混合归约。

    # TODO(learner 5)：按 [batch, query, group, key_block] stride 写回 FP32
    # Midx。只 mask 非法 Query tail；合法 future-only 输出也必须写 -inf。

    # 保证未完成核心实现时不会静默产生未初始化输出。完成 TODO 后删除此行。
    tl.static_assert(False, "请先完成 learner-owned Index BlockMax TODO")

    # 这些标量先显式保留，方便 learner 从既定 ownership 继续写地址公式。
    _ = query_tile_id
    _ = key_block_id
    _ = batch_id
    _ = group_id


def make_inputs(case: ExperimentCase) -> tuple[torch.Tensor, torch.Tensor]:
    """用固定 CPU seed 生成输入，再转成 contiguous CUDA FP16 Tensor。"""

    generator = torch.Generator(device="cpu").manual_seed(case.seed)
    q_cpu = torch.randn(
        (
            case.batch_size,
            case.sequence_length,
            case.num_kv_groups,
            case.index_dim,
        ),
        generator=generator,
        dtype=torch.float32,
    ) * 0.5
    k_cpu = torch.randn(
        (case.batch_size, case.sequence_length, 1, case.index_dim),
        generator=generator,
        dtype=torch.float32,
    ) * 0.5
    return (
        q_cpu.to(device="cuda", dtype=torch.float16).contiguous(),
        k_cpu.to(device="cuda", dtype=torch.float16).contiguous(),
    )


def triton_index_blockmax(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    *,
    block_size: int,
    block_m: int = 16,
    num_warps: int = 4,
) -> torch.Tensor:
    """S03 的稳定 Host 接口；S04 可直接把返回的 Midx 交给 Selection。"""

    batch_size, sequence_length, num_kv_groups, index_dim = q_idx.shape
    num_blocks = triton.cdiv(sequence_length, block_size)
    block_d = max(16, triton.next_power_of_2(index_dim))
    block_k = max(16, triton.next_power_of_2(block_size))

    # 先填 NaN，使漏写合法位置在 Host 对照中可见；正确 Kernel 必须全覆盖。
    midx = torch.full(
        (batch_size, sequence_length, num_kv_groups, num_blocks),
        float("nan"),
        device=q_idx.device,
        dtype=torch.float32,
    )
    grid = (
        triton.cdiv(sequence_length, block_m),
        num_blocks,
        batch_size * num_kv_groups,
    )
    index_blockmax_kernel[grid](
        q_idx,
        k_idx,
        midx,
        sequence_length,
        num_kv_groups,
        index_dim,
        block_size,
        1.0 / math.sqrt(index_dim),
        *q_idx.stride(),
        *k_idx.stride(),
        *midx.stride(),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return midx


def select_with_p2_reference(
    midx: torch.Tensor,
    case: ExperimentCase,
) -> tuple[torch.Tensor, torch.Tensor]:
    """S04 预留消费者接口；S02/S03 不据此宣称 Selection 已验收。"""

    return select_topk_blocks(
        midx,
        block_size=case.block_size,
        k=case.k_sel,
    )


def _sample_query_positions(case: ExperimentCase) -> list[int]:
    positions = {
        0,
        min(case.block_size, case.sequence_length - 1),
        case.sequence_length - 1,
    }
    return sorted(positions)


def _print_case_summary(
    case: ExperimentCase,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    actual: torch.Tensor,
    reference: torch.Tensor,
) -> None:
    print(f"\ncase={case.name}")
    print(
        "geometry="
        f"B={case.batch_size},N={case.sequence_length},"
        f"Hkv={case.num_kv_groups},didx={case.index_dim},"
        f"block_size={case.block_size},Nb={case.num_blocks},k_sel={case.k_sel}"
    )
    print(
        f"launch=grid=({triton.cdiv(case.sequence_length, case.block_m)},"
        f"{case.num_blocks},{case.batch_size * case.num_kv_groups}),"
        f" BLOCK_M={case.block_m},BLOCK_D={case.block_d},"
        f"BLOCK_K={case.block_k},num_warps={case.num_warps}"
    )
    print(f"q_shape={tuple(q_idx.shape)}, q_stride={q_idx.stride()}, q_dtype={q_idx.dtype}")
    print(f"k_shape={tuple(k_idx.shape)}, k_stride={k_idx.stride()}, k_dtype={k_idx.dtype}")
    print(
        f"midx_shape={tuple(actual.shape)}, midx_stride={actual.stride()}, "
        f"actual_dtype={actual.dtype}, reference_dtype={reference.dtype}"
    )

    reference_fp32 = reference.float()
    close = torch.isclose(
        actual,
        reference_fp32,
        rtol=DEFAULT_RTOL,
        atol=DEFAULT_ATOL,
    )
    mismatch = ~close
    mismatch_count = int(mismatch.sum().item())
    finite_pair = torch.isfinite(actual) & torch.isfinite(reference_fp32)
    finite_error = (actual - reference_fp32).abs()[finite_pair]
    max_abs_error = float(finite_error.max().item()) if finite_error.numel() else 0.0

    print(f"mismatch_count={mismatch_count}, max_finite_abs_error={max_abs_error:.8f}")
    for query_position in _sample_query_positions(case):
        print(
            f"sample[b=0,q={query_position},g=0] "
            f"actual={actual[0, query_position, 0].tolist()} "
            f"reference={reference_fp32[0, query_position, 0].tolist()}"
        )

    if mismatch_count:
        first_flat = int(mismatch.flatten().nonzero()[0].item())
        first_index = tuple(
            int(value.item())
            for value in torch.unravel_index(
                torch.tensor(first_flat, device=actual.device),
                actual.shape,
            )
        )
        print(
            f"first_mismatch_index={first_index}, "
            f"actual={actual[first_index].item()}, "
            f"reference={reference_fp32[first_index].item()}"
        )


def run_case(case: ExperimentCase) -> None:
    """运行一个输入几何并以冻结 P2-C01 Reference 做 differential check。"""

    q_idx, k_idx = make_inputs(case)
    actual = triton_index_blockmax(
        q_idx,
        k_idx,
        block_size=case.block_size,
        block_m=case.block_m,
        num_warps=case.num_warps,
    )
    reference = causal_index_blockmax(
        q_idx,
        k_idx,
        block_size=case.block_size,
    )
    _print_case_summary(case, q_idx, k_idx, actual, reference)
    torch.testing.assert_close(
        actual,
        reference.float(),
        rtol=DEFAULT_RTOL,
        atol=DEFAULT_ATOL,
    )
    assert not torch.isnan(actual).any(), "合法 Midx 位置仍有 NaN，说明存在漏写"
    print(f"case_passed={case.name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行单一 Triton Index BlockMax Kernel 的主场景或边界输入。"
    )
    parser.add_argument(
        "--case",
        choices=(*CASES.keys(), "all"),
        default="all",
        help="先用 early_future_partial 做最窄检查，再运行 all。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_cases = CASES.values() if args.case == "all" else (CASES[args.case],)
    for case in selected_cases:
        run_case(case)
    print("all_requested_cases_passed=True")


if __name__ == "__main__":
    main()
