"""P3-C04 S03：Fixed-Support Sparse Main 的机械实验脚手架。

本文件只准备 Host、固定 Fixture、冻结 Oracle、误差报告和 Triton Kernel 入口。
Program ID 映射、Gather、Mask、QK、Online Softmax、PV 与输出写回由 learner 完成。
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import validate_fixed_block_ids
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.masked_dense import masked_dense_gqa


# learner 已完成首版 Kernel 核心；Host 现在允许进入 Triton launch。
KERNEL_READY = True

# 这些是 S02 确认的首轮候选，不是编译或性能结论。
BLOCK_M = 16
BLOCK_N = 16
BLOCK_D = 64
NUM_WARPS = 4

O_RTOL = 2.0e-2
O_ATOL = 2.0e-2
LSE_RTOL = 2.0e-2
LSE_ATOL = 2.0e-2
ORACLE_RTOL = 1.0e-5
ORACLE_ATOL = 1.0e-6
FIXTURE_SEED = 20261112


@dataclass(frozen=True)
class FixtureConfig:
    """Host Fixture 的逻辑 shape 与固定 Selection 配置。"""

    name: str
    batch_size: int
    sequence_length: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    k_sel: int
    seed: int

    @property
    def group_size(self) -> int:
        return self.num_query_heads // self.num_kv_heads

    @property
    def sample_queries(self) -> tuple[int, ...]:
        candidates = (
            0,
            self.block_size - 1,
            self.block_size,
            2 * self.block_size - 1,
            2 * self.block_size,
            2 * self.block_size + 1,
            self.sequence_length - 2,
            self.sequence_length - 1,
        )
        return tuple(sorted({query for query in candidates if 0 <= query < self.sequence_length}))


FIXTURE_CONFIGS = {
    "n34": FixtureConfig(
        name="n34",
        batch_size=1,
        sequence_length=34,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        k_sel=2,
        seed=FIXTURE_SEED,
    ),
    "n256": FixtureConfig(
        name="n256",
        batch_size=1,
        sequence_length=256,
        num_query_heads=32,
        num_kv_heads=4,
        head_dim=64,
        block_size=16,
        k_sel=2,
        seed=FIXTURE_SEED + 1,
    ),
}


@dataclass(frozen=True)
class SparseMainFixture:
    """一组固定支持集输入；所有 Tensor 已放到同一 CUDA device。"""

    config: FixtureConfig
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    block_ids: torch.Tensor
    valid_count: torch.Tensor

    @property
    def block_size(self) -> int:
        return self.config.block_size


@triton.jit
def sparse_main_forward_kernel(
    q_ptr, k_ptr, v_ptr,
    block_ids_ptr, valid_count_ptr,
    o_ptr, lse_ptr,
    batch_size, 
    sequence_length,
    num_query_heads,
    num_kv_heads,
    head_dim,
    k_sel,
    block_size,
    scale, 
    # Q: [B, N, Hq, D]
    q_stride_b, q_stride_t, q_stride_h, q_stride_d,
    # K: [B, N, Hkv, D]
    k_stride_b, k_stride_t, k_stride_h, k_stride_d,
    # V: [B, N, Hkv, D]
    v_stride_b, v_stride_t, v_stride_h, v_stride_d,
    # block_ids: [B, N, Hkv, Ksel]
    blk_stride_b, blk_stride_t, blk_stride_h, blk_stride_s,
    # valid_count: [B, N, Hkv]
    count_stride_b, count_stride_t, count_stride_h,
    # O: [B, N, Hq, D]
    o_stride_b, o_stride_t, o_stride_h, o_stride_d,
    # LSE: [B, N, Hq]
    lse_stride_b, lse_stride_t, lse_stride_h,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """一个 Program/CTA 拥有一个 ``(b, q, hkv)`` row 的 Sparse Main。

    指针合同：
    - Q ``[B,N,Hq,D]``、K/V ``[B,N,Hkv,D]``，均为 FP16；
    - block_ids ``[B,N,Hkv,Ksel]``、valid_count ``[B,N,Hkv]``，均为 int64；
    - O ``[B,N,Hq,D]`` 为 FP16，LSE ``[B,N,Hq]`` 为 FP32；
    - 所有 stride 的单位都是元素，不是 byte。

    ``BLOCK_M/BLOCK_N/BLOCK_D`` 只是首轮候选计算 Tile。实际 Triton layout、
    MMA 指令、资源和性能均须等 learner 完成后通过编译与原始证据核对。
    """

    # ============================================================
    # A. CTA Ownership & Q Preparation
    # ============================================================

    # TODO 1: Program ID -> (b_id, qtoken_id, hkv_id)
    # 每个 CTA 固定一个 Query Token 和一个 KV Head
    program_id = tl.program_id(axis=0)
    b_id = program_id // (sequence_length * num_kv_heads)
    qtoken_id = program_id // num_kv_heads % sequence_length
    hkv_id = program_id % num_kv_heads

    num_heads_per_group = num_query_heads // num_kv_heads


    # TODO 2: GQA Query Head Mapping
    # m_slots: [BLOCK_M]   Tile 内的 Query Head 行位置
    # hq_valid: [BLOCK_M] 当前 CTA 的真实 Query Head

    m_slots = tl.arange(0, BLOCK_M)
    hq_ids = hkv_id * num_heads_per_group + m_slots
    hq_valid = m_slots < num_heads_per_group

    # TODO 3: Q Tile Load
    # d_slots: [BLOCK_D]   Head Feature 轴
    # q_mask:  [BLOCK_M, BLOCK_D]
    # q_tile:  [BLOCK_M, BLOCK_D]

    d_slots = tl.arange(0, BLOCK_D)
    d_ids = d_slots
    d_valid = d_ids < head_dim
    q_offs = b_id * q_stride_b + qtoken_id * q_stride_t + hq_ids[:, None] * q_stride_h + d_ids[None, :] * q_stride_d
    q_load_mask = hq_valid[:, None] & d_valid[None, :]
    q_value = tl.load(
        pointer = q_ptr + q_offs,
        mask = q_load_mask,
        other = 0.0
    )

    # ============================================================
    # B. Selection Setup
    # ============================================================

    # TODO 4: Valid Count Load
    # count: scalar
    # 读取 valid_count[b_id, qtoken_id, hkv_id]
    # 因为是跟着qtoken走的，且GQA模式下我们令每个group共享一个路由结果，所以是这样的
    valid_count_offs = b_id * count_stride_b + qtoken_id * count_stride_t + hkv_id * count_stride_h
    valid_count_value = tl.load(
        pointer=valid_count_ptr + valid_count_offs,
    )

    # TODO 5: Online Softmax Initialization
    # m:   [BLOCK_M]
    # l:   [BLOCK_M]
    # acc: [BLOCK_M, BLOCK_D]

    m_old = tl.full(
        shape=[BLOCK_M,],
        value=float("-inf"),
        dtype=tl.float32
    )

    l_old = tl.full(
        shape=[BLOCK_M,],
        value=0.0,
        dtype=tl.float32
    )

    acc_old = tl.full(
        shape=[BLOCK_M, BLOCK_D],
        value=0.0,
        dtype=tl.float32
    )

    # n_slots:      [BLOCK_N] 当前 Key Tile 的局部列位置
    n_slots = tl.arange(0, BLOCK_N)

    # ============================================================
    # C. Selected Block Loop
    # ============================================================

    for s_id in range(0, valid_count_value):

        # TODO 6: Selected Block ID Load
        # s_id:  scalar 当前 Selection Slot 编号
        # ids_offs: scalar block_ids Tensor 中当前 Slot 的元素偏移
        # blk_id:   scalar 当前 Slot 记录的实际 Key Block ID ([B, N, Hkv, Ksel])
        blk_ids_offs = b_id * blk_stride_b + qtoken_id * blk_stride_t + hkv_id * blk_stride_h + s_id * blk_stride_s
        blk_id = tl.load(
            pointer=block_ids_ptr + blk_ids_offs,
        )

        # TODO 7: Key Token Mapping
        # ktoken_ids:   [BLOCK_N] 当前 Key Tile 对应的全局 Key Token 编号
        # ktoken_valid: [BLOCK_N] 当前 Key Token 是否属于有效 Attention 范围
        ktoken_ids = n_slots + BLOCK_N * blk_id
        ktoken_valid = (ktoken_ids < sequence_length) & (ktoken_ids <= qtoken_id)

        # TODO 8: K/V Tile Load
        # k_offs:       [BLOCK_N, BLOCK_D] K Tensor 的元素偏移
        # v_offs:       [BLOCK_N, BLOCK_D] V Tensor 的元素偏移
        # kv_load_mask: [BLOCK_N, BLOCK_D] K/V 加载位置的有效性
        # k_tile:       [BLOCK_N, BLOCK_D] 当前选中 Block 的 K 数据
        # v_tile:       [BLOCK_N, BLOCK_D] 当前选中 Block 的 V 数据
        k_offs = b_id * k_stride_b + hkv_id * k_stride_h + d_ids[None, :] * k_stride_d + ktoken_ids[:, None] * k_stride_t
        v_offs = b_id * v_stride_b + hkv_id * v_stride_h + d_ids[None, :] * v_stride_d + ktoken_ids[:, None] * v_stride_t
        kv_load_mask = (d_ids[None, :] < head_dim) & (ktoken_valid[:, None])
        k_value = tl.load(
            pointer=k_ptr+k_offs,
            mask=kv_load_mask,
            other=0.0
        )
        v_value = tl.load(
            pointer=v_ptr+v_offs,
            mask=kv_load_mask,
            other=0.0
        )
    
        # TODO 9: QK & Score Mask
        # scores:     [BLOCK_M, BLOCK_N] 当前 Block 的 Attention Scores
        # score_mask: [BLOCK_M, BLOCK_N] 哪些 Score 可以参与 Softmax，
        scores_unsafe = scale * tl.dot(
            q_value,
            tl.trans(k_value)
        )

        # 之前pad的0不能直接进入计算，e^0=1还是会稀释注意力
        score_mask = hq_valid[:, None] & ktoken_valid[None, :]
        scores_safe = tl.where(
            score_mask,
            scores_unsafe,
            float("-inf")
        )

        # TODO 10: Online Softmax & PV
        # m_new:   [BLOCK_M] 当前 Block 每个 Query Head 的最大 Score
        # alpha:   [BLOCK_M] 历史 Softmax 状态的缩放系数
        # p_tile:  [BLOCK_M, BLOCK_N] 当前 Block 的未归一化指数权重
        # block_l: [BLOCK_M] 当前 Block 每个 Head 的指数权重和
        # pv_tile: [BLOCK_M, BLOCK_D] 当前 Block 的加权 Value 向量

        m_new = tl.maximum(tl.max(scores_safe, axis=1), m_old)

        # 当前case下存在query head全部是invalid（-inf）场景，所以要把-inf再次处理一遍
        m_safe = tl.where(
            m_new == float("-inf"),
            0,
            m_new
        )
        alpha = tl.exp(m_old - m_safe)
        p_value = tl.exp(scores_safe - m_safe[:, None])
        l_new = tl.sum(p_value, axis=1)

        # 计算中用的都是fp32，V是load得到的是fp16，不能直接换
        p_fp16 = p_value.to(tl.float16)
        pv_value = tl.dot(p_fp16, v_value)

        # 跨 Block 更新的状态：
        # m:       [BLOCK_M] 历史最大 Score
        # l:       [BLOCK_M] 历史指数权重和
        # acc:     [BLOCK_M, BLOCK_D] 历史未归一化加权 Value 累积
        m_old = m_new
        l_old = alpha * l_old + l_new
        acc_old = alpha[:, None] * acc_old + pv_value


    # ============================================================
    # D. Final Output
    # ============================================================

    # TODO 11: Normalize & Store
    # o_tile:         [BLOCK_M, BLOCK_D] 最终归一化的 Attention 输出
    # lse_tile:       [BLOCK_M] 最终每个 Query Head 的 LogSumExp
    # o_offs:         [BLOCK_M, BLOCK_D] O Tensor 的元素偏移
    # lse_offs:       [BLOCK_M] LSE Tensor 的元素偏移
    # o_store_mask:   [BLOCK_M, BLOCK_D] O 写回位置的有效性
    # lse_store_mask: [BLOCK_M] LSE 写回位置的有效性


    # 除法的时候要小心！因为存在这个歌query全部无效的场景，l=0，直接NAN
    l_safe = tl.where(
        l_old == 0.0,
        1, 
        l_old
    )
    o_value = acc_old / l_safe[:, None]

    # 
    lse_value = m_old + tl.log(l_old)
    o_offs = b_id * o_stride_b + qtoken_id * o_stride_t + hq_ids[:, None] * o_stride_h + d_ids[None, :] * o_stride_d
    lse_offs = b_id * lse_stride_b + qtoken_id * lse_stride_t + hq_ids * lse_stride_h

    o_store_mask = hq_valid[:, None] & d_valid[None, :]
    lse_store_mask = hq_valid

    tl.store(
        pointer=o_ptr+o_offs,
        value=o_value,
        mask=o_store_mask
    )

    tl.store(
        pointer=lse_ptr+lse_offs,
        value=lse_value,
        mask=lse_store_mask
    )


def _raise_unless(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_sparse_main_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    valid_count: torch.Tensor,
    *,
    block_size: int,
) -> None:
    """检查 S03 Host 的窄合同，不扩展到任意 dtype/layout。"""

    tensors = (q, k, v, block_ids, valid_count)
    _raise_unless(all(isinstance(tensor, torch.Tensor) for tensor in tensors), "所有输入必须是 Tensor")
    _raise_unless(q.ndim == k.ndim == v.ndim == block_ids.ndim == 4, "Q/K/V/block_ids 必须是 rank-4")
    _raise_unless(valid_count.ndim == 3, "valid_count 必须是 rank-3 [B,N,Hkv]")

    batch_size, sequence_length, num_query_heads, head_dim = q.shape
    _raise_unless(k.shape == v.shape, "K/V shape 必须相同")
    _raise_unless(k.shape[:2] == (batch_size, sequence_length), "Q/K/V 的 B、N 必须一致")
    _raise_unless(k.shape[-1] == head_dim, "Q/K/V 的 head dimension 必须一致")
    num_kv_heads = k.shape[2]
    _raise_unless(num_query_heads > 0 and num_kv_heads > 0, "Hq/Hkv 必须为正")
    _raise_unless(num_query_heads % num_kv_heads == 0, "Hq 必须能被 Hkv 整除")
    _raise_unless(block_size > 0, "block_size 必须为正")
    _raise_unless(
        block_size == BLOCK_N,
        f"当前 Sparse Main 要求数学 block_size == BLOCK_N ({BLOCK_N})",
    )

    _raise_unless(q.dtype == k.dtype == v.dtype == torch.float16, "S03 仅接受 FP16 Q/K/V")
    _raise_unless(block_ids.dtype == valid_count.dtype == torch.int64, "metadata 必须是 int64")
    _raise_unless(q.is_cuda and k.is_cuda and v.is_cuda, "S03 仅接受 CUDA Q/K/V")
    _raise_unless(all(tensor.device == q.device for tensor in tensors), "所有输入必须在同一 device")
    _raise_unless(all(tensor.is_contiguous() for tensor in tensors), "S03 输入必须 contiguous")

    _raise_unless(
        block_ids.shape[:3] == (batch_size, sequence_length, num_kv_heads),
        "block_ids 的 B/N/Hkv 必须与 Q/K/V 对齐",
    )
    _raise_unless(
        valid_count.shape == (batch_size, sequence_length, num_kv_heads),
        "valid_count shape 必须是 [B,N,Hkv]",
    )
    k_sel = block_ids.shape[-1]
    _raise_unless(k_sel > 0, "Ksel 必须为正")
    _raise_unless(
        bool(torch.all((valid_count >= 1) & (valid_count <= k_sel)).item()),
        "每行 valid_count 必须满足 1 <= count <= Ksel",
    )

    # 冻结合同检查 ID 范围、-1 尾部、非空与去重；这里不修改 metadata。
    validate_fixed_block_ids(block_ids, seq_len=sequence_length, block_size=block_size)

    slot_ids = torch.arange(k_sel, device=q.device)
    expected_prefix = slot_ids < valid_count[..., None]
    _raise_unless(
        torch.equal(block_ids >= 0, expected_prefix),
        "valid_count 必须与 block_ids 的非负有效前缀完全一致",
    )
    if k_sel > 1:
        pair_is_valid = slot_ids[:-1] + 1 < valid_count[..., None]
        pair_is_increasing = block_ids[..., :-1] < block_ids[..., 1:]
        _raise_unless(
            not bool(torch.any(pair_is_valid & ~pair_is_increasing).item()),
            "有效 block_ids 必须严格升序",
        )

    local_block = (
        torch.arange(sequence_length, device=q.device)[None, :, None, None]
        // block_size
    )
    has_local = ((block_ids == local_block) & expected_prefix).any(dim=-1)
    _raise_unless(bool(torch.all(has_local).item()), "每个 metadata row 必须包含 local block")


def sparse_main_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    valid_count: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """分配 O/LSE 并启动 learner-owned Sparse Main Kernel。"""

    validate_sparse_main_inputs(
        q,
        k,
        v,
        block_ids,
        valid_count,
        block_size=block_size,
    )
    if not KERNEL_READY:
        raise RuntimeError(
            "Sparse Main Kernel 核心尚未完成：请先实现所有 LEARNER TODO，再将 KERNEL_READY 改为 True。"
        )

    batch_size, sequence_length, num_query_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    k_sel = block_ids.shape[-1]
    output = torch.full_like(q, float("nan"))
    lse = torch.full(
        (batch_size, sequence_length, num_query_heads),
        float("nan"),
        dtype=torch.float32,
        device=q.device,
    )

    # 与 Kernel 中已实现的 program_id 展开一致：
    # 每个 (b, qtoken, hkv) row 由一个 Program/CTA 拥有。
    grid = (batch_size * sequence_length * num_kv_heads,)
    sparse_main_forward_kernel[grid](
        q,
        k,
        v,
        block_ids,
        valid_count,
        output,
        lse,
        batch_size,
        sequence_length,
        num_query_heads,
        num_kv_heads,
        head_dim,
        k_sel,
        block_size,
        1.0 / math.sqrt(head_dim),
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *block_ids.stride(),
        *valid_count.stride(),
        *output.stride(),
        *lse.stride(),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    return AttentionOutput(output=output, lse=lse)


def make_canonical_metadata(config: FixtureConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """在 CPU 构造有效前缀、升序、无重复且包含 local block 的 metadata。"""

    if config.k_sel != 2:
        raise ValueError("当前两套 S03 Fixture 都要求 Ksel=2")

    block_ids = torch.full(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.k_sel,
        ),
        -1,
        dtype=torch.int64,
    )
    valid_count = torch.empty(
        (config.batch_size, config.sequence_length, config.num_kv_heads),
        dtype=torch.int64,
    )

    for batch in range(config.batch_size):
        for query in range(config.sequence_length):
            local_block = query // config.block_size
            for hkv in range(config.num_kv_heads):
                if config.name == "n34":
                    # 保留原 N=34 correctness Fixture 的逐行 metadata。
                    if query < 16:
                        row = (0, -1)
                        count = 1
                    elif query < 32:
                        row = (0, 1)
                        count = 2
                    elif query == 32:
                        row = (0, 2)
                        count = 2
                    else:
                        row = (1, 2)
                        count = 2
                elif local_block == 0:
                    row = (0, -1)
                    count = 1
                else:
                    # remote_block 始终小于 local_block，因此 row 已严格升序；
                    # 同时让 support 随 query、KV group（以及未来 B>1 时的 batch）变化。
                    remote_block = (query + hkv + batch) % local_block
                    row = (remote_block, local_block)
                    count = 2

                block_ids[batch, query, hkv, :] = torch.tensor(row, dtype=torch.int64)
                valid_count[batch, query, hkv] = count

    return block_ids, valid_count


def make_fixed_fixture(
    config: FixtureConfig,
    *,
    device: torch.device,
) -> SparseMainFixture:
    """按 config 构造非退化 Q/K/V 和 canonical fixed-support metadata。"""

    if device.type != "cuda":
        raise ValueError("正式 S03 Fixture 必须放在 CUDA device")
    if config.num_kv_heads <= 0 or config.num_query_heads % config.num_kv_heads != 0:
        raise ValueError("Fixture 必须满足 Hq % Hkv == 0")
    if config.group_size > BLOCK_M:
        raise ValueError("当前候选要求真实 G 不超过 BLOCK_M")
    if config.head_dim != BLOCK_D or config.block_size != BLOCK_N:
        raise ValueError("当前两套 Fixture 必须与候选 BLOCK_D/BLOCK_N 对齐")

    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    q_cpu = torch.randn(
        (
            config.batch_size,
            config.sequence_length,
            config.num_query_heads,
            config.head_dim,
        ),
        generator=generator,
        dtype=torch.float32,
    ) * 0.5
    k_cpu = torch.randn(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.head_dim,
        ),
        generator=generator,
        dtype=torch.float32,
    ) * 0.5
    v_cpu = torch.randn(
        (
            config.batch_size,
            config.sequence_length,
            config.num_kv_heads,
            config.head_dim,
        ),
        generator=generator,
        dtype=torch.float32,
    ) * 0.5

    block_ids_cpu, valid_count_cpu = make_canonical_metadata(config)

    fixture = SparseMainFixture(
        config=config,
        q=q_cpu.to(device=device, dtype=torch.float16),
        k=k_cpu.to(device=device, dtype=torch.float16),
        v=v_cpu.to(device=device, dtype=torch.float16),
        block_ids=block_ids_cpu.to(device=device),
        valid_count=valid_count_cpu.to(device=device),
    )
    validate_sparse_main_inputs(
        fixture.q,
        fixture.k,
        fixture.v,
        fixture.block_ids,
        fixture.valid_count,
        block_size=fixture.block_size,
    )
    return fixture


def make_oracles(fixture: SparseMainFixture) -> tuple[AttentionOutput, AttentionOutput]:
    """用完全相同的 FP16 数值转 FP32，计算两份冻结 Reference。"""

    q_ref = fixture.q.to(torch.float32)
    k_ref = fixture.k.to(torch.float32)
    v_ref = fixture.v.to(torch.float32)
    gathered = gathered_sparse_gqa(
        q_ref,
        k_ref,
        v_ref,
        fixture.block_ids,
        block_size=fixture.block_size,
    )
    masked = masked_dense_gqa(
        q_ref,
        k_ref,
        v_ref,
        fixture.block_ids,
        block_size=fixture.block_size,
    )
    return gathered, masked


def report_difference(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> int:
    """打印绝对/相对误差与 mismatch 位置，返回 mismatch 元素数。"""

    actual_fp32 = actual.to(torch.float32)
    expected_fp32 = expected.to(torch.float32)
    absolute_error = torch.abs(actual_fp32 - expected_fp32)
    relative_error = absolute_error / torch.clamp(torch.abs(expected_fp32), min=1.0e-12)
    close = torch.isclose(actual_fp32, expected_fp32, rtol=rtol, atol=atol)
    mismatch_indices = torch.nonzero(~close, as_tuple=False)
    mismatch_count = int(mismatch_indices.shape[0])
    print(f"{name}_rtol={rtol}, {name}_atol={atol}")
    print(f"{name}_mismatch_count={mismatch_count}")
    print(f"{name}_mismatch_indices_first_16={mismatch_indices[:16]}")
    print(f"{name}_max_abs_error={absolute_error.max().item():.8e}")
    print(f"{name}_max_rel_error={relative_error.max().item():.8e}")
    return mismatch_count


def print_fixture_metadata(fixture: SparseMainFixture) -> None:
    """逐个打印 (q,hkv) row，便于 learner 先核对原始 metadata。"""

    ids_cpu = fixture.block_ids.cpu()
    count_cpu = fixture.valid_count.cpu()
    print("fixture_metadata_begin")
    for batch in range(fixture.config.batch_size):
        for query in range(fixture.config.sequence_length):
            for hkv in range(fixture.config.num_kv_heads):
                print(
                    f"metadata[b={batch},q={query},hkv={hkv}]="
                    f"ids={ids_cpu[batch, query, hkv].tolist()}, "
                    f"valid_count={count_cpu[batch, query, hkv].item()}"
                )
    print("fixture_metadata_end")


def main() -> None:
    parser = argparse.ArgumentParser(description="P3-C04 S03 Fixed-Support Sparse Main")
    parser.add_argument(
        "--case",
        choices=tuple(FIXTURE_CONFIGS),
        default="n34",
        help="n34 保留原 correctness Fixture；n256 使用 G=8 的可选配置。",
    )
    args = parser.parse_args()
    config = FIXTURE_CONFIGS[args.case]

    torch.set_printoptions(precision=8, linewidth=160, threshold=128)
    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"kernel_ready={KERNEL_READY}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    device = torch.device("cuda")
    print(f"device_name={torch.cuda.get_device_name(device)}")
    print(f"device_capability={torch.cuda.get_device_capability(device)}")
    print(
        "fixture_config="
        f"name={config.name},B={config.batch_size},N={config.sequence_length},"
        f"Hq={config.num_query_heads},Hkv={config.num_kv_heads},"
        f"G={config.group_size},D={config.head_dim},"
        f"block_size={config.block_size},Ksel={config.k_sel},seed={config.seed}"
    )
    print(
        "candidate_kernel_config="
        f"BLOCK_M={BLOCK_M},BLOCK_N={BLOCK_N},BLOCK_D={BLOCK_D},num_warps={NUM_WARPS}"
    )

    fixture = make_fixed_fixture(config, device=device)
    print_fixture_metadata(fixture)
    gathered, masked = make_oracles(fixture)

    oracle_o_mismatch = report_difference(
        "oracle_output",
        gathered.output,
        masked.output,
        rtol=ORACLE_RTOL,
        atol=ORACLE_ATOL,
    )
    if gathered.lse is None or masked.lse is None:
        raise AssertionError("两份冻结 Oracle 都必须返回 LSE")
    oracle_lse_mismatch = report_difference(
        "oracle_lse",
        gathered.lse,
        masked.lse,
        rtol=ORACLE_RTOL,
        atol=ORACLE_ATOL,
    )
    if oracle_o_mismatch or oracle_lse_mismatch:
        raise AssertionError("两份独立 Oracle 未在当前 FP32 比较口径下对齐")

    result = sparse_main_forward(
        fixture.q,
        fixture.k,
        fixture.v,
        fixture.block_ids,
        fixture.valid_count,
        block_size=fixture.block_size,
    )
    if result.lse is None:
        raise AssertionError("Sparse Main Host 必须返回 FP32 LSE")
    torch.cuda.synchronize()

    sample_queries = config.sample_queries
    print(f"sample_queries={sample_queries}")
    print(f"kernel_output_samples={result.output[0, sample_queries, :, :4]}")
    print(f"oracle_output_fp32_samples={gathered.output[0, sample_queries, :, :4]}")
    print(f"kernel_lse_samples={result.lse[0, sample_queries, :]}")
    print(f"oracle_lse_fp32_samples={gathered.lse[0, sample_queries, :]}")

    output_mismatch = report_difference(
        "kernel_output",
        result.output,
        gathered.output,
        rtol=O_RTOL,
        atol=O_ATOL,
    )
    lse_mismatch = report_difference(
        "kernel_lse",
        result.lse,
        gathered.lse,
        rtol=LSE_RTOL,
        atol=LSE_ATOL,
    )
    if output_mismatch or lse_mismatch:
        raise AssertionError("Sparse Main 与冻结 Oracle 不一致；先定位误差，不放宽容差")
    print("fixed_support_sparse_main_status=PASS")


if __name__ == "__main__":
    main()
