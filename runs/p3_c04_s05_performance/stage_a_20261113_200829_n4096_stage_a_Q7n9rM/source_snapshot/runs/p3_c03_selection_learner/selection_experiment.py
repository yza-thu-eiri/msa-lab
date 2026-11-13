"""P3-C03 S04：单一 learner-owned Selection Kernel 与冻结 P2 对照。"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl

from msa_lab.reference.selection import select_topk_blocks


# learner 完成核心计算并通过代码检查后再打开；--help 不触发 CUDA。
KERNEL_READY = True  # 仅开放正确性测试，尚未宣称通过 GPU 验收
UNWRITTEN = -777


@dataclass(frozen=True)
class SelectionCase:
    """同一实现的输入配置；fixture 分数不依赖待测 Selection。"""

    batch_size: int
    sequence_length: int
    num_kv_groups: int
    block_size: int
    k_sel: int
    pattern: str = "random"
    block_m: int = 16

    @property
    def num_blocks(self) -> int:
        return triton.cdiv(self.sequence_length, self.block_size)


CASES = {
    "main": SelectionCase(1, 1024, 4, 64, 8),
    "fast_only": SelectionCase(1, 9, 2, 4, 3),
    # 专门覆盖跨数学 Block 的 Query Tile；Nb 和 k_sel 非 2 的幂。
    "tail": SelectionCase(2, 53, 3, 10, 3),
    "tie": SelectionCase(1, 29, 2, 4, 3, "tie"),
    "small_margin": SelectionCase(1, 29, 2, 4, 3, "small_margin"),
}


@triton.jit
def selection_kernel(
    midx_ptr, block_ids_ptr, valid_count_ptr,
    sequence_length, num_kv_groups, num_blocks,
    block_size: tl.constexpr, k_sel: tl.constexpr,
    stride_mb, stride_mq, stride_mg, stride_mnb,
    stride_ib, stride_iq, stride_ig, stride_ik,
    stride_vb, stride_vq, stride_vg,
    BLOCK_M: tl.constexpr, BLOCK_NB: tl.constexpr, BLOCK_SEL: tl.constexpr,
):
    """每个 Program 固定 batch/group，拥有连续的最多 BLOCK_M 条 Query。

    输入 Midx [B,N,Hkv,Nb]；输出 IDs [B,N,Hkv,k_sel]、count [B,N,Hkv]。
    stride 单位均为元素。BLOCK_NB/BLOCK_SEL 分别覆盖 Nb/k_sel 的物理宽度。
    BLOCK_SEL 只用于 canonical 临时 Tile，不能扩张实际 k_sel 预算。
    """

    """
    Axis Contract
    -------------
    Q = Query axis           : BLOCK_M
    K = Candidate Block axis : BLOCK_NB
    S = Selection Slot axis  : BLOCK_SEL

    输入:  Midx         [B, N, Hkv, Nb]
    输出:  block_ids    [B, N, Hkv, k_sel]
           valid_count  [B, N, Hkv]

    Program Ownership
    -----------------
    每个 Program 固定 (batch, kv_group)，
    负责最多 BLOCK_M 个连续 Query。

    内部存在两个二维空间：
      [Q, K] : Midx 分数、Top-k 工作矩阵
      [Q, S] : Selection 结果

    注意：
      K 表示候选 Block，S 表示输出位置。
      不能混淆二者。
    """

    # =================================================
    # M1. Program 坐标与三种轴
    # =================================================

    tile_id = tl.program_id(0)
    batch_group_id = tl.program_id(1)

    batch_id = batch_group_id // num_kv_groups
    group_id = batch_group_id % num_kv_groups

    # [Q]
    # 沿 Query 轴变化
    # 值 = 全局 Query Token ID
    query_ids = (
        tile_id * BLOCK_M
        + tl.arange(0, BLOCK_M)
    )

    # [K]
    # 沿候选 Block 轴变化
    # 值 = Midx 每列对应的 Block ID
    candidate_block_ids = tl.arange(0, BLOCK_NB)

    # [S]
    # 沿 Selection Slot 轴变化
    # 值 = 输出数组的槽位编号
    slot_ids = tl.arange(0, BLOCK_SEL)

    # =================================================
    # M2. Query 轴上的属性
    # =================================================

    # [Q]
    # 每个 Query 所在的 Local Block ID
    # 注意：值是 Block ID，但它沿 Q 轴变化！
    local_block_ids = query_ids // block_size

    # [Q]
    # 每个 Query 可以看到多少个 Block
    visible_block_counts = tl.minimum(
        local_block_ids + 1,
        num_blocks,
    )

    # [Q] -> Scalar
    # 当前 Program 中所有 Query 都必须满足快速条件
    use_fast_path = (
        tl.max(visible_block_counts, axis=0) <= k_sel
    )

    if use_fast_path:

        # =============================================
        # M3. 快速路径：[Q] + [S] -> [Q,S]
        # =============================================

        # [Q,1] 与 [1,S] 比较
        #
        # 对每个 Query q、每个 Slot s：
        # 判断这个 Slot 是否对应一个可见 Block
        #
        # [Q,S]
        valid_slots = (
            slot_ids[None, :]
            < visible_block_counts[:, None]
        )

        # [Q,S]
        # 快速路径中，Slot ID 恰好等于 Block ID
        # 有效槽位填 Block ID，否则填 -1
        selected_ids = tl.where(
            valid_slots,
            slot_ids[None, :],
            -1,
        )

        # [Q]
        # 直接选择全部可见 Block
        counts = visible_block_counts

    else:

        # =============================================
        # M4-A. 读取输入：[Q] + [K] -> [Q,K]
        # =============================================

        # [Q,1] + [1,K] -> [Q,K]
        #
        # 地址对应：
        # Midx[batch_id, query_ids[q],
        #      group_id, candidate_block_ids[k]]
        midx_offsets = (
            batch_id * stride_mb
            + query_ids[:, None] * stride_mq
            + group_id * stride_mg
            + candidate_block_ids[None, :] * stride_mnb
        )

        # [Q,K]
        # 有效 Query 与有效候选 Block 的交集
        midx_mask = (
            (query_ids[:, None] < sequence_length)
            & (candidate_block_ids[None, :] < num_blocks)
        )

        # [Q,K]
        # 每个 Query 对每个候选 Block 的分数
        midx = tl.load(
            midx_ptr + midx_offsets,
            mask=midx_mask,
            other=float("-inf"),
        )

        # =============================================
        # M4-B. Local 强制入选：[Q] + [K] -> [Q,K]
        # =============================================

        # [Q,1] 与 [1,K] 比较
        #
        # 对每个 (q,k)：
        # 当前候选 Block k 是否就是 Query q 的 Local？
        #
        # [Q,K]
        local_mask = (
            candidate_block_ids[None, :]
            == local_block_ids[:, None]
        )

        # [Q,K]
        # Local 列的分数改为 +inf
        # 其他候选 Block 保留原始 Midx 分数
        work_scores = tl.where(
            local_mask,
            float("inf"),
            midx,
        )

        # =============================================
        # M5. Top-k + Canonicalization
        # =============================================
        selected_ids = tl.full(
            (BLOCK_M, BLOCK_SEL),
            num_blocks,
            tl.int32,
        )


        for slot in range(k_sel):
            # TODO 1:
            # work_scores [Q,K]
            # 沿 K 轴 ArgMax -> winner_block_ids [Q]
            winner_block_ids = tl.argmax(
                work_scores,
                axis=1,
                tie_break_left=True
            )

            # [Q] 当前轮是否仍有可见候选；只有可见 Block 才有效。
            # 对齐与否都正确：一个 Program 内不同 Query 可以有不同 count。
            winner_valid = slot < visible_block_counts

            # [Q] 无效 Winner 暂记为 Nb 哨兵（合法 Block ID 范围是 0..Nb-1）。
            # 排序后 Nb 会落到尾部，再统一转成 -1。
            recorded_ids = tl.where(
                winner_valid,
                winner_block_ids,
                num_blocks,
            )

            # [Q] + [S] -> [Q,S]：记录本轮对应的 Selection Slot。
            selected_ids = tl.where(
                slot_ids[None, :] == slot,
                recorded_ids[:, None],
                selected_ids,
            )

            # TODO 3:
            # 排除已选 Block，继续选择
            work_scores = tl.where(
                candidate_block_ids[None, :] == winner_block_ids[:, None],
                float("-inf"),
                work_scores
            )

        # [Q,S] 沿 S 轴按 Block ID 升序排序：Nb 哨兵自然排在合法 ID 后面
        selected_ids = tl.sort(
            selected_ids,
            dim=1,
            descending = False
        )

        selected_ids = tl.where(
            selected_ids == num_blocks,
            -1,
            selected_ids,
        )

        # [Q] 每行有效选块数量：可见块少于预算时，仍允许选不满。
        counts = tl.minimum(visible_block_counts, k_sel)

    # =================================================
    # M6. 统一写回
    # =================================================

    # TODO:
    # selected_ids [Q,S] -> block_ids_ptr
    # counts       [Q]   -> valid_count_ptr
    #
    # 写回时处理：
    # Query Tail: query_ids < sequence_length
    # Slot Tail : slot_ids < k_sel
    # ---------------------------------------------
    # M6-A. block_ids 写回 [Q,S]
    # ---------------------------------------------

    # [Q,1] + [1,S] -> [Q,S]
    # 对应全局 block_ids[b, q, g, s]
    ids_offsets = (
        batch_id * stride_ib
        + query_ids[:, None] * stride_iq
        + group_id * stride_ig
        + slot_ids[None, :] * stride_ik
    )

    # [Q,S]
    # 只写入真实 Query 和实际 k_sel 个 Slot
    ids_mask = (
        (query_ids[:, None] < sequence_length)
        & (slot_ids[None, :] < k_sel)
    )

    # [Q,S] -> Global Memory
    tl.store(
        block_ids_ptr + ids_offsets,
        selected_ids,
        mask=ids_mask,
    )


    # ---------------------------------------------
    # M6-B. valid_count 写回 [Q]
    # ---------------------------------------------

    # [Q]
    # 对应全局 valid_count[b, q, g]
    count_offsets = (
        batch_id * stride_vb
        + query_ids * stride_vq
        + group_id * stride_vg
    )

    # [Q]
    count_mask = query_ids < sequence_length

    # [Q] -> Global Memory
    tl.store(
        valid_count_ptr + count_offsets,
        counts,
        mask=count_mask,
    )

def triton_select_blocks(
    midx: torch.Tensor, *, block_size: int, k_sel: int,
    block_m: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host 使用二维 Grid：(ceil(N/BLOCK_M), B*Hkv)，负责分配和启动。"""
    if not KERNEL_READY:
        raise RuntimeError("S04 Kernel 尚未完成：先完成 learner TODO 并检查，再打开 KERNEL_READY")
    batch_size, sequence_length, groups, num_blocks = midx.shape
    if block_size <= 0 or num_blocks != triton.cdiv(sequence_length, block_size):
        raise ValueError("block_size 必须为正，且 Nb 必须等于 ceil(N/block_size)")
    if not 1 <= k_sel <= num_blocks:
        raise ValueError("k_sel 必须满足 1 <= k_sel <= Nb")
    if block_m <= 0 or block_m & (block_m - 1):
        raise ValueError("BLOCK_M 必须是正的 2 的幂")
    # 可见的漏写标记；正确结果只能包含 -1 或合法 ID，count 不能为负。
    ids = torch.full(
        (batch_size, sequence_length, groups, k_sel), UNWRITTEN,
        dtype=torch.int64, device=midx.device,
    )
    count = torch.full(
        (batch_size, sequence_length, groups), UNWRITTEN,
        dtype=torch.int64, device=midx.device,
    )
    # 第 0 轴沿整条序列划分 Query Tile；第 1 轴合并 batch/group。
    grid = (triton.cdiv(sequence_length, block_m), batch_size * groups)
    selection_kernel[grid](
        midx, ids, count, sequence_length, groups, num_blocks, block_size, k_sel,
        *midx.stride(), *ids.stride(), *count.stride(),
        BLOCK_M=block_m, BLOCK_NB=triton.next_power_of_2(num_blocks),
        BLOCK_SEL=triton.next_power_of_2(k_sel), num_warps=4,
    )
    return ids, count


def make_midx(case: SelectionCase) -> torch.Tensor:
    """在 CPU 构造 causal fixture，之后才复制到 CUDA；可见分数始终有限。"""
    shape = (case.batch_size, case.sequence_length, case.num_kv_groups, case.num_blocks)
    generator = torch.Generator(device="cpu").manual_seed(20261108)
    midx = torch.randn(shape, generator=generator, dtype=torch.float32)
    if case.pattern == "tie":
        midx.fill_(0.0)
    elif case.pattern == "small_margin":
        # FP32 可分辨的相邻差值；保留 dtype，不用容差比较离散输出。
        midx[:] = torch.arange(case.num_blocks, dtype=torch.float32) * (2.0 ** -20)
    query = torch.arange(case.sequence_length)
    local = query // case.block_size
    midx.masked_fill_(torch.arange(case.num_blocks)[None, None, None, :] > local[None, :, None, None], -float("inf"))
    # Local 原分数刻意最低，以便检测是否真的强制入选。
    midx.scatter_(-1, local[None, :, None, None].expand(*shape[:-1], 1), -100.0)
    return midx.to("cuda")


def make_index_midx(case: SelectionCase) -> torch.Tensor:
    """可选全链路入口：直接复用只读 S03 Host，不复制或修改 Kernel。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p3_c03_index_blockmax_learner"))
    from index_blockmax_experiment import ExperimentCase, make_inputs, triton_index_blockmax

    index_case = ExperimentCase(
        "s04_index", case.batch_size, case.sequence_length, case.num_kv_groups,
        32, case.block_size, max(16, case.block_size), case.k_sel, 20261108,
    )
    q_idx, k_idx = make_inputs(index_case)
    return triton_index_blockmax(
        q_idx, k_idx, block_size=case.block_size, block_k=index_case.block_k,
    )


def run_case(name: str, *, source: str) -> None:
    """两条 Selection 路径读取同一份 Midx，Metadata 必须精确相等。"""
    case = CASES[name]
    midx = make_midx(case) if source == "fixture" else make_index_midx(case)
    before = midx.clone()
    print(f"case={name}, source={source}, config={case}", flush=True)
    print(f"Midx shape={tuple(midx.shape)}, stride={midx.stride()}, dtype={midx.dtype}")
    print(f"grid={(triton.cdiv(case.sequence_length, case.block_m), case.batch_size * case.num_kv_groups)}, BLOCK_M={case.block_m}, BLOCK_NB={triton.next_power_of_2(case.num_blocks)}, BLOCK_SEL={triton.next_power_of_2(case.k_sel)}")
    expected_ids, expected_count = select_topk_blocks(midx, block_size=case.block_size, k=case.k_sel)
    ids, count = triton_select_blocks(midx, block_size=case.block_size, k_sel=case.k_sel, block_m=case.block_m)
    torch.cuda.synchronize()
    # 小 case 打印所有行；主场景保留跨路径边界及末行。
    queries = range(case.sequence_length) if name != "main" else sorted({0, case.block_size - 1, case.block_size, case.k_sel * case.block_size, case.sequence_length - 1})
    for q in queries:
        print(f"row[b=0,q={q},g=0] Midx={midx[0,q,0].tolist()} IDs={ids[0,q,0].tolist()} count={count[0,q,0].item()} Oracle_IDs={expected_ids[0,q,0].tolist()} Oracle_count={expected_count[0,q,0].item()}")
    mismatch = (ids != expected_ids).any(-1) | (count != expected_count)
    print(f"mismatch_rows={mismatch.sum().item()}")
    if mismatch.any():
        b, q, g = mismatch.nonzero()[0].tolist()
        print(f"first_mismatch={(b,q,g)}, Midx={midx[b,q,g].tolist()}, IDs={ids[b,q,g].tolist()}, count={count[b,q,g].item()}, Oracle_IDs={expected_ids[b,q,g].tolist()}, Oracle_count={expected_count[b,q,g].item()}")
    assert torch.equal(midx, before), "Selection 修改了输入 Midx"
    assert torch.equal(ids, expected_ids), "block_ids 与冻结 Oracle 不一致"
    assert torch.equal(count, expected_count), "valid_count 与冻结 Oracle 不一致"
    print(f"case_passed={name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="S04 Selection 单一实验；未完成 Kernel 时显式停止。")
    parser.add_argument("--case", choices=(*CASES, "all"), default="fast_only")
    parser.add_argument("--source", choices=("fixture", "index"), default="fixture",
                        help="index 复用 S03；只支持 main/fast_only（其余专用于 Selection 边界）。")
    args = parser.parse_args()
    if not KERNEL_READY:
        parser.error("S04 learner Kernel 尚未实现；本轮仅完成脚手架，不启动 CUDA")
    if args.source == "index" and args.case not in ("main", "fast_only"):
        parser.error("S03 对接只使用 main/fast_only，避免混入未支持的 block_size 或丢失 tie fixture")
    print(f"torch={torch.__version__}, triton={triton.__version__}, device={torch.cuda.get_device_name()}")
    for name in CASES if args.case == "all" else (args.case,):
        run_case(name, source=args.source)


if __name__ == "__main__":
    main()