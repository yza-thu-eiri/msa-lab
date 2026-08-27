from __future__ import annotations

import torch


def validate_fixed_block_ids(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> None:
    """Validate Phase-1 fixed-selection metadata.

    Args:
        block_ids: Integer tensor shaped ``[B, N, Hkv, Ksel]``. Valid block
            IDs may appear in any order. ``-1`` is reserved for tail padding.
        seq_len: Causal self-attention sequence length. Phase 1 requires the
            query dimension of ``block_ids`` to equal this value.
        block_size: Number of key tokens in each zero-based key block.

    This function must reject malformed metadata instead of silently sorting,
    deduplicating, clipping, or inserting a local block.
    """

    # region C01-A：原始元数据约束

    if block_ids.ndim != 4:
        raise ValueError(
            f"block_ids must be rank-4 [B, N, Hkv, Ksel], "
            f"but got shape {tuple(block_ids.shape)}"
        )

    integer_dtypes = {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    if block_ids.dtype not in integer_dtypes:
        raise ValueError(
            f"block_ids must have an integer dtype, "
            f"but got {block_ids.dtype}"
    )

    if seq_len <= 0:
        raise ValueError(
            f"seq_len must be positive, but got {seq_len}"
        )

    if block_size <= 0:
        raise ValueError(
            f"block_size must be positive, but got {block_size}"
        )

    if block_ids.shape[1] != seq_len:
        raise ValueError(
            f"block_ids query dimension must equal seq_len, "
            f"but got query dimension {block_ids.shape[1]} "
            f"and seq_len {seq_len}"
        )

    n_blocks = (seq_len + block_size - 1) // block_size

    if torch.any(block_ids < -1):
        raise ValueError("negative block id or invalid padding")

    if torch.any(block_ids >= n_blocks):
        raise ValueError("block id out of range")

    metadata_rows = block_ids.reshape(-1, block_ids.shape[-1])
    for metadata_row in metadata_rows:
        seen_padding = False
        for block_id in metadata_row:
            if block_id == -1:
                seen_padding = True
            elif seen_padding:
                raise ValueError("padding must be at tail")

        block_ids_valid = metadata_row[metadata_row >= 0]
        if block_ids_valid.numel() < 1:
            raise ValueError("empty selection")

        if block_ids_valid.numel() != block_ids_valid.unique().numel():
            raise ValueError("duplicate block ids") 

    # endregion


def block_ids_to_group_mask(
    block_ids: torch.Tensor,
    *,
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    """计算每个 query/KV-group row 的精确 causal token support。

    输入：
        block_ids: ``[B, N, Hkv, Ksel]``，每个 row 选中的 block ID。
        seq_len: 序列长度 ``N``。
        block_size: 每个 block 包含的 token 数。

    输出：
        mask: ``[B, N, Hkv, N]`` 的 bool 张量。``mask[b,q,hkv,n]``
        为 True 表示 key token ``n`` 属于已选 block，并且对 query ``q``
        满足 causal 可见性。

    整体计算过程：
        1. 把每个选中的 block 展开成其中包含的全部 token 位置，使 block-level
           selection 变成 token-level 候选集合。
        2. 根据序列边界、padding 和 causal 关系过滤候选集合，只保留当前
           query 实际能够看到的 token。
        3. 把仍然可见的候选位置映射回原始长度为 N 的 key-token 轴。无效候选
           不产生贡献；多个候选指向同一 token 时，它们落到同一个位置。
        4. 将原始 key-token 轴上至少收到一次有效映射的位置标记为 True，得到
           每个 query/KV-group row 的 effective support。
        5. 检查每个 row 是否至少保留一个可见 token，避免后续 attention 在
           空 support 上归一化。

    这个函数只表达数学 support，不规定后续 gathered Reference 的存储顺序。
    """

    # region C01-B：Block ID 展开为候选 token

    validate_fixed_block_ids(
        block_ids,
        seq_len=seq_len,
        block_size=block_size,
    )
    B, N, Hkv, _ = block_ids.shape

    # token_ids [B, N, Hkv, Ksel]
    #     = block_ids [B, N, Hkv, Ksel] * block_size（标量）。
    # 运算作用：逐元素乘法会让张量中的每个 block ID 都乘同一个标量。
    # 本步目的：把每个 block ID 换算成该 block 的起始 token ID。
    token_ids = block_ids * block_size 

    # token_ids [B, N, Hkv, Ksel, block_size]
    #     = token_ids[..., None] [B, N, Hkv, Ksel, 1]
    #     + block 内偏移 [block_size]，加法使用广播。
    # 函数作用：torch.arange(block_size) 生成从 0 到 block_size - 1 的连续整数；
    # [..., None] 在末尾插入大小为 1 的轴，随后加法把两个大小为 1 的轴广播开。
    # 本步目的：把每个 block 的起始 token 展开成 block 内的全部 token ID。
    token_ids = token_ids[..., None] + torch.arange(block_size, device=block_ids.device)

    # token_ids [B, N, Hkv, T]
    #     = flatten(token_ids [B, N, Hkv, Ksel, block_size])。
    # 其中 T = Ksel * block_size，表示一行中展开后的候选 token 槽位数。
    # 函数作用：flatten(-2) 合并最后两个连续轴，不改变元素值及其线性顺序。
    # 本步目的：把“选择槽位”和“block 内位置”合成一个候选 token 轴 T。
    token_ids = token_ids.flatten(-2)

    # endregion

    # region C01-C：因果 support 与空 row 检查

    # query_idx [N] = 当前序列中所有 query 的位置编号。
    # 函数作用：torch.arange(seq_len) 生成整数张量 [0, 1, ..., N - 1]。
    # 本步目的：为每个 query row 准备自己的因果位置上界。
    query_idx = torch.arange(seq_len, device=block_ids.device)
    # query_idx [1, N, 1, 1] = query_idx [N] 增加 B、Hkv、T 广播轴。
    # 索引作用：None 会插入大小为 1 的新轴，不复制或改变原始位置值。
    # 本步目的：让每个 query 位置与对应行的全部候选 token 比较因果关系。
    query_idx = query_idx[None, :, None, None]

    # visible [B, N, Hkv, T]
    #     = token_ids [B, N, Hkv, T] 的合法范围条件
    #     & query_idx [1, N, 1, 1] 的因果可见条件。
    # 运算作用：比较运算逐元素产生 bool；& 对多个 bool 条件逐元素求逻辑与；
    # query_idx 中大小为 1 的轴会自动广播到 B、Hkv、T。
    # 本步目的：只保留没有越界、不是 padding、且不在 query 未来的 token。
    visible = (token_ids >= 0) & (token_ids < seq_len) & (token_ids <= query_idx)

    # safe_token_ids [B, N, Hkv, T]
    #     = clamp(token_ids [B, N, Hkv, T], 0, N - 1)。
    # scatter_add_ 要求所有 index 都合法，即使对应的 src 是 0；因此先把
    # padding 和越界 token ID 夹到 [0, N - 1]，visible=False 保证它们仍不产生贡献。
    safe_token_ids = token_ids.clamp(0, seq_len - 1)

    # counts [B, N, Hkv, N] = 为每个原始 key-token 位置分配一个计数器。
    # 函数作用：torch.zeros 创建指定维度、dtype、device 的全零张量。
    # 本步目的：准备按原始 token ID 累加候选槽位的可见次数。
    counts = torch.zeros(
        B, N, Hkv, seq_len,
        dtype=torch.int32,
        device=block_ids.device,
    )

    # counts [B, N, Hkv, N]
    #     = scatter_add(index=safe_token_ids [B, N, Hkv, T],
    #                   src=visible [B, N, Hkv, T])。
    # 函数作用：scatter_add_ 根据 index 指定的目标下标，把 src 中的值累加到
    # counts 的最后一轴；下划线表示 counts 会被原地修改，重复下标会相加。
    # 本步目的：把展开后的候选槽位累计到对应的原始 key-token 位置。
    counts.scatter_add_(
        dim=-1,
        index=safe_token_ids,
        src=visible.to(torch.int32),
    )

    # support [B, N, Hkv, N] = counts [B, N, Hkv, N] > 0。
    # 运算作用：逐元素比较生成同维度 bool 张量。
    # 本步目的：把计数转换成“该 token 是否属于 effective support”。
    support = counts > 0
    # has_support [B, N, Hkv] = support [B, N, Hkv, N] 在 key 轴 N 上做 any。
    # 函数作用：any(dim=-1) 归约最后一轴；只要该轴至少一个值为 True 就返回 True。
    # 本步目的：判断每个 batch/query/KV-group row 是否至少有一个可见 token。
    has_support = support.any(dim=-1)
    # empty_rows [B, N, Hkv] = 对 has_support [B, N, Hkv] 逐元素取反。
    # 运算作用：~ 对 bool 张量逐元素执行逻辑非。
    # 本步目的：定位完全没有 effective support 的非法 row。
    empty_rows = ~has_support

    if empty_rows.any():
        raise ValueError(
            "every query/KV-group row must have non-empty causal support"
        )

    # endregion

    return support
