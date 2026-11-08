"""P3-C03：learner-owned Index BlockMax Kernel、Host 与 P2-C01 对照。"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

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
    block_k: int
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

CASES = {
    "main": ExperimentCase(
        name="main",
        batch_size=1,
        sequence_length=1024,
        num_kv_groups=4,
        index_dim=32,
        block_size=64,
        block_k=128,
        k_sel=8,
        seed=20261105,
    ),
    "early_future_partial": ExperimentCase(
        name="early_future_partial",
        batch_size=1,
        sequence_length=9,
        num_kv_groups=4,
        index_dim=30,
        block_size=4,
        block_k=16,
        k_sel=3,
        seed=20261106,
    ),
    "query_tail_last_block": ExperimentCase(
        name="query_tail_last_block",
        batch_size=2,
        sequence_length=130,
        num_kv_groups=4,
        index_dim=32,
        block_size=64,
        block_k=128,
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
    block_size: tl.constexpr,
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
    """计算 Index Query/Key 的 causal BlockMax，并将结果写入 Midx。

    数学功能：
    `Qidx[b,q,g,:]` 与 `Kidx[b,k,0,:]` 沿 Index 特征轴做点积并乘
    `scale`。对每个 Query、每个 group、每个数学 Key Block，只保留满足
    `k <= q` 的 Key score 最大值；该 Block 完全位于未来时写 `-inf`。
    Kernel 不返回完整 Token Score，也不执行后续 top-k Selection。

    Tensor 轴：
    - `B`：batch size，一次输入中的序列数量。
    - `N`：sequence length，同时是 Query token 和 Key token 的数量。
    - `Hkv`：Index/KV group 数；每个 group 有独立 Qidx，所有 group 共享 Kidx。
    - `didx`：一条 Qidx/Kidx 向量包含的 Index 特征数量，也是 QK 点积维度。
    - `Nb`：数学 Key Block 数，等于 `ceil_div(N, block_size)`。

    设备内存参数：
    - `q_idx_ptr`：FP16 Qidx 的首地址，逻辑 shape 为 `[B,N,Hkv,didx]`。
    - `k_idx_ptr`：FP16 Kidx 的首地址，逻辑 shape 为 `[B,N,1,didx]`；
      长度为 1 的 group 轴表示所有 Q group 读取同一组 Kidx。
    - `midx_ptr`：Host 已分配的 FP32 Midx 首地址，逻辑 shape 为
      `[B,N,Hkv,Nb]`；本 Kernel 的结果写入这里。

    标量参数：
    - `sequence_length`：实际 `N`。
    - `num_kv_groups`：实际 `Hkv`。
    - `index_dim`：实际 `didx`。
    - `block_size`：一个数学 Key Block 包含的连续 Key token 数量。
    - `scale`：QK score 的缩放系数，Host 当前传入 `1/sqrt(didx)`。

    Qidx 元素 stride：
    - `stride_qb`：Qidx 的 batch 轴前进一步跨过的元素数。
    - `stride_qn`：Qidx 的 Query token 轴前进一步跨过的元素数。
    - `stride_qg`：Qidx 的 group 轴前进一步跨过的元素数。
    - `stride_qd`：Qidx 的 Index 特征轴前进一步跨过的元素数。

    Kidx 元素 stride：
    - `stride_kb`：Kidx 的 batch 轴前进一步跨过的元素数。
    - `stride_kn`：Kidx 的 Key token 轴前进一步跨过的元素数。
    - `stride_kg`：Kidx 的 singleton group 轴前进一步跨过的元素数。
    - `stride_kd`：Kidx 的 Index 特征轴前进一步跨过的元素数。

    Midx 元素 stride：
    - `stride_mb`：Midx 的 batch 轴前进一步跨过的元素数。
    - `stride_mn`：Midx 的 Query token 轴前进一步跨过的元素数。
    - `stride_mg`：Midx 的 group 轴前进一步跨过的元素数。
    - `stride_mblock`：Midx 的 Key Block 轴前进一步跨过的元素数。

    编译期 Tile 参数：
    - `BLOCK_M`：一个 Program 同时处理的 Query token 数量。
    - `BLOCK_D`：物理 Index 特征 Tile 宽度；有效范围由 `index_dim` 限定。
    - `BLOCK_K`：一个 Program 加载的 Key Tile 宽度；只决定本次取数范围。

    输出：
    无 Python 返回值。结果写入 Host 分配的 `Midx[B,N,Hkv,Nb]`。
    """

    query_tile_id = tl.program_id(axis=0)
    key_tile_id = tl.program_id(axis=1)
    batch_group_id = tl.program_id(axis=2)

    batch_id = batch_group_id // num_kv_groups

    q_group_id = batch_group_id % num_kv_groups
    k_group_id = 0

    blocks_per_tile: tl.constexpr = BLOCK_K // block_size
    # 计算/加载出当前tile对应读取的qidx
    query_offsets = query_tile_id * BLOCK_M + tl.arange(0, BLOCK_M)                             # [BLOCK_M, ]
    didx_offsets = tl.arange(0, BLOCK_D)                                                        # [BLOCK_D, ]

    qidx_offsets = (                                                                            # [BLOCK_M, BLOCK_D]
        query_offsets[:, None] * stride_qn  
        + didx_offsets[None, :] * stride_qd 
        + batch_id * stride_qb  
        + q_group_id * stride_qg    
    )   

    qidx_safe_mask = (                                                                          # [BLOCK_M, BLOCK_D]
        (query_offsets[:, None] < sequence_length)  
        & (didx_offsets[None, :] < index_dim)   
    )   

    qidx_value = tl.load(                                                                       # fp16, [BLOCK_M, BLOCK_D]
        pointer=q_idx_ptr+qidx_offsets, 
        mask=qidx_safe_mask,    
        other=0.0   
    )   

    # 计算/加载出当前tile对应读取的kidx 
    key_offsets = key_tile_id * BLOCK_K + tl.arange(0, BLOCK_K)                                 # [BLOCK_K, ]

    kt_idx_offsets = (                                                                          # [BLOCK_D, BLOCK_K]
        key_offsets[None, :] * stride_kn    
        + didx_offsets[:, None] * stride_kd 
        + batch_id * stride_kb  
        + k_group_id * stride_kg    
    )   

    kt_idx_safe_mask = (                                                                        # [BLOCK_D, BLOCK_K]
        (key_offsets[None, :] < sequence_length)    
        & (didx_offsets[:, None] < index_dim)   
    )   

    kt_idx_value = tl.load(                                                                     # fp16, [BLOCK_D, BLOCK_K]
        pointer=k_idx_ptr+kt_idx_offsets,   
        mask=kt_idx_safe_mask,  
        other=0.0   
    )   

    # 计算tile score    
    score = tl.dot(                                                                             # fp32, [BLOCK_M, BLOCK_K]
        qidx_value, 
        kt_idx_value    
    ) * scale   

    # 计算当前tile的因果mask    
    casual_mask = query_offsets[:, None] >= key_offsets[None, :]                                # [BLOCK_M, BLOCK_K]

    safe_score = tl.where(                                                                      # fp32, [BLOCK_M, BLOCK_K]
        condition=casual_mask,  
        x=score,
        y=float("-inf")
    )

    # 计算出block的max
    safe_score_reshaped = tl.reshape(safe_score, (BLOCK_M, BLOCK_K // block_size, block_size))  # fp32, [BLOCK_M, BLOCK_K // block_size, block_size]
    Midx_tile = tl.max(safe_score_reshaped, axis = 2)                                           # fp32, [BLOCK_M, BLOCK_K // block_size]

    # 当前 Key Tile 内的各列对应连续的全局数学 Block。
    block_offsets = key_tile_id * blocks_per_tile + tl.arange(0, blocks_per_tile)               # [blocks_per_tile]
    num_blocks = tl.cdiv(sequence_length, block_size)

    # 行对应 Query，列对应数学 Block；batch 和 group 在当前 Program 内固定。
    midx_offsets = (                                                                            # [BLOCK_M, blocks_per_tile]
        batch_id * stride_mb
        + query_offsets[:, None] * stride_mn
        + q_group_id * stride_mg
        + block_offsets[None, :] * stride_mblock
    )
    midx_store_mask = (                                                                         # [BLOCK_M, blocks_per_tile]
        (query_offsets[:, None] < sequence_length)
        & (block_offsets[None, :] < num_blocks)
    )

    # 按坐标判断是否写回；合法的 future-only 结果 -inf 也必须写入。
    tl.store(                                                                                   # [BLOCK_M, blocks_per_tile]
        pointer=midx_ptr + midx_offsets, 
        value=Midx_tile, 
        mask=midx_store_mask
    )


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
    block_k: int,
    block_m: int = 16,
    num_warps: int = 4,
) -> torch.Tensor:
    """S03 的稳定 Host 接口；S04 可直接把返回的 Midx 交给 Selection。"""

    if block_size <= 0:
        raise ValueError("block_size 必须大于 0")
    if block_k < block_size:
        raise ValueError("block_k 必须大于或等于 block_size")
    if block_k % block_size != 0:
        raise ValueError("block_k 必须能被 block_size 整除")
    if block_size & (block_size - 1):
        raise ValueError("block_size 必须是 2 的幂")
    if block_k & (block_k - 1):
        raise ValueError("block_k 必须是 2 的幂")

    batch_size, sequence_length, num_kv_groups, index_dim = q_idx.shape
    num_blocks = triton.cdiv(sequence_length, block_size)
    block_d = max(16, triton.next_power_of_2(index_dim))
    num_key_tiles = triton.cdiv(sequence_length, block_k)

    # 先填 NaN，使漏写合法位置在 Host 对照中可见；正确 Kernel 必须全覆盖。
    midx = torch.full(
        (batch_size, sequence_length, num_kv_groups, num_blocks),
        float("nan"),
        device=q_idx.device,
        dtype=torch.float32,
    )
    grid = (
        triton.cdiv(sequence_length, block_m),
        num_key_tiles,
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
        f"{triton.cdiv(case.sequence_length, case.block_k)},"
        f"{case.batch_size * case.num_kv_groups}),"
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
        block_k=case.block_k,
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
    parser.add_argument(
        "--block-k",
        type=int,
        default=None,
        help="覆盖所选输入的 Key Tile 宽度；默认使用各 case 的配置。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_cases = CASES.values() if args.case == "all" else (CASES[args.case],)
    for case in selected_cases:
        if args.block_k is not None:
            case = replace(case, block_k=args.block_k)
        run_case(case)
    print("all_requested_cases_passed=True")


if __name__ == "__main__":
    main()
