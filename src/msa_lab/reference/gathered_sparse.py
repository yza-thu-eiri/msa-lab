from __future__ import annotations

import torch

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import block_ids_to_group_mask


def gathered_sparse_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """Phase-1 causal self-attention 的 gathered sparse GQA Reference。

    输入布局：
        q: ``[B, N, Hq, D]``
        k: ``[B, N, Hkv, D]``
        v: ``[B, N, Hkv, D]``
        block_ids: ``[B, N, Hkv, Ksel]``

    输出布局：
        output: ``[B, N, Hq, D]``
        lse: ``[B, N, Hq]``，使用自然对数

    整体计算过程：
        1. 使用 C01 得到每个 query/KV-group row 的 effective token support，
           明确当前 row 实际能够看到哪些原始 K/V token。
        2. 根据 GQA 的共享关系，把属于同一个 KV head 的 G 个 query heads
           组织在一起，使它们共同使用当前 row 选中的 K/V。
        3. 逐个处理 ``[batch, query, KV head]`` row。每个 row 只收集 support
           中的 M 个 K/V token，不保留完整的 Nk key-token 计算轴。
        4. 让当前组的 G 个 query heads 分别与这 M 个 K token 计算 scaled
           dot-product score，并且只在这 M 个 selected token 上归一化。
        5. 同时保存每个 query head 的自然对数归一化常数 LSE，并使用概率对
           selected V 加权求和，得到当前 row 的输出。
        6. 将所有 row 的结果写回内部 grouped storage，最后把 KV-group 轴和
           组内 head 轴重新合并为模型侧 Hq 布局。

    这个函数与 C02 masked-dense Oracle 表达相同的 attention 语义，但它只为
    effective support 中的 token 计算 score 和概率。Python 循环和小型中间
    张量在当前透明 Reference 中是允许的；本函数不能调用 C02 作为实现路径。
    """

    # region C03-A：输入约束、support 与 grouped Q

    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
        and isinstance(block_ids, torch.Tensor)
    ):
        raise ValueError("Q/K/V/block_ids must be torch.Tensor objects")

    if not (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and block_ids.ndim == 4
    ):
        raise ValueError("Q/K/V/block_ids must be rank-4 tensors")

    Bq, Nq, Hq, Dq = q.shape
    Bk, Nk, Hkv_k, Dk = k.shape
    Bv, Nv, Hkv_v, Dv = v.shape
    Bb, Nb, Hkv_meta, _ = block_ids.shape

    if (Bk, Nk, Hkv_k, Dk) != (Bv, Nv, Hkv_v, Dv):
        raise ValueError("K and V must have the same shape")

    if (Bq, Nq, Dq) != (Bk, Nk, Dk):
        raise ValueError("Q/K/V must agree in batch, sequence, and head dimension")

    if Dq <= 0:
        raise ValueError("Q/K/V head dimension must be positive")

    if (Bk, Nk, Hkv_k) != (Bb, Nb, Hkv_meta):
        raise ValueError("block_ids must align with Q/K/V in B, N, and Hkv")

    if Hkv_k <= 0 or Hq <= 0 or Hq % Hkv_k != 0:
        raise ValueError("Hq must be positive and divisible by positive Hkv")
    G = Hq // Hkv_k

    if not all(tensor.is_floating_point() for tensor in (q, k, v)):
        raise ValueError("Q/K/V must have floating-point dtypes")

    if not q.dtype == k.dtype == v.dtype:
        raise ValueError("Q/K/V must have the same dtype")

    if not q.device == k.device == v.device:
        raise ValueError("Q/K/V must be on the same device")

    if block_ids.device != q.device:
        raise ValueError("block_ids must be on the same device as Q/K/V")

    if block_size <= 0:
        raise ValueError("block_size must be positive")

    # support [B, Nq, Hkv, Nk]
    #     = C01(block_ids [B, Nq, Hkv, Ksel])。
    # 函数作用：block_ids_to_group_mask 校验并展开 selected block，返回 bool support。
    # 本步目的：得到每个 query/KV-group 对全部 key token 的可见性。
    support = block_ids_to_group_mask(
        block_ids=block_ids,
        seq_len=Nq,
        block_size=block_size,
    )

    # q_grouped [B, Nq, Hkv, G, D]
    #     = reshape(q [B, Nq, Hq, D])，其中 Hq = Hkv * G。
    # 函数作用：reshape 保持元素总数和线性顺序不变，只重新解释张量的轴。
    # 本步目的：把模型侧 query-head 轴拆成 KV-head 轴和组内 query-head 轴。
    q_grouped = q.reshape(Bq, Nq, Hkv_k, G, Dq)

    # output_grouped [B, Nq, Hkv, G, D] = 为每个逐行结果分配存储。
    # 函数作用：new_empty 继承 q_grouped 的 dtype、device，分配未初始化张量。
    # 本步目的：循环中每完成一个 row，就把 [G, D] 输出写到对应位置。
    output_grouped = q_grouped.new_empty((Bq, Nq, Hkv_k, G, Dq))
    # lse_grouped [B, Nq, Hkv, G] = 为每个逐行 LSE 分配存储。
    # 函数作用：new_empty 继承 q 的 dtype、device；内存中的初始值没有定义。
    # 本步目的：循环会覆盖每个合法 row，因此不需要预先填零。
    lse_grouped = q.new_empty((Bq, Nq, Hkv_k, G))

    # endregion

    # 逐个计算逻辑上长度可变的 [b, query, hkv] row。
    for b in range(Bq):
        for query in range(Nq):
            for hkv in range(Hkv_k):
                # region C03-B：规范有效索引与 K/V gather

                # support_row [Nk]
                #     = support [B, Nq, Hkv, Nk] 在 b、query、hkv 轴取一个位置。
                # 索引作用：三个整数索引各移除一个轴，末尾的 : 保留完整 Nk 轴。
                # 本步目的：得到当前 row 对全部 key token 的布尔 support。
                support_row = support[b, query, hkv, :]
                # selected_indices [M] = torch.where(support_row [Nk])[0]。
                # 函数作用：单参数 torch.where 返回每个维度上 True 元素的坐标张量；
                # 一维输入只返回单元素 tuple ([M],)，[0] 取出其中的索引张量。
                # 本步目的：把 dense bool support 压缩为实际需要 gather 的 token 下标；
                # M 是当前 row 中 True 的数量，不是完整 key 长度 Nk。
                selected_indices = torch.where(support_row)[0]

                # k_selected [M, D]
                #     = k [B, Nk, Hkv, D] 在 token 轴使用 selected_indices [M] gather。
                # 索引作用：整数 b、hkv 移除对应轴；张量索引 selected_indices
                # 在 Nk 轴执行高级索引，并保留其长度 M；末尾 : 保留 D。
                # 本步目的：只读取当前 row 实际可见的 M 个 K token。
                k_selected = k[b, selected_indices, hkv, :]
                # v_selected [M, D]
                #     = v [B, Nk, Hkv, D] 在 token 轴使用 selected_indices [M] gather。
                # 索引作用：与上一行完全相同，但被索引的源张量是 V。
                # 本步目的：用相同 token 顺序读取与 K 对齐的 M 个 V token。
                v_selected = v[b, selected_indices, hkv, :]

                # endregion

                # region C03-C：选中 token attention

                # q_row [G, D]
                #     = q_grouped [B, Nq, Hkv, G, D] 在 b、query、hkv 轴取一个位置。
                # 索引作用：三个整数索引移除 B、Nq、Hkv 轴，两个 : 保留 G、D 轴。
                # 本步目的：取出共享当前 KV head 的 G 个 query heads。
                q_row = q_grouped[b, query, hkv, :, :]
                # score_selected [G, M]
                #     = q_row [G, D] @ k_selected.T [D, M]。
                # 函数作用：transpose(-2, -1) 交换 K 的最后两个轴；@ 对 [G, D]
                # 与 [D, M] 做矩阵乘法，并把公共轴 D 求和收缩。
                # 本步目的：为 G 个 query heads 分别计算 M 个 selected-key 分数。
                score_selected = q_row @ k_selected.transpose(-2, -1)
                # score_selected [G, M]
                #     = score_selected [G, M] / sqrt(D)；缩放不改变维度。
                # 运算作用：** 0.5 计算标量平方根，除法把该标量广播到全部分数。
                # 本步目的：使用 scaled dot-product attention 的 1/sqrt(D) 缩放。
                score_selected = score_selected / (Dq ** 0.5)

                # prob_selected [G, M]
                #     = softmax(score_selected [G, M], dim=M)。
                # 函数作用：softmax(dim=-1) 在 M 轴做指数归一化，使每行概率和为 1；
                # 输入和输出维度保持相同。
                # 本步目的：每个 query head 只在当前选中的 M 个 key token 上归一化。
                prob_selected = torch.softmax(score_selected, dim=-1)
                # lse_row [G] = logsumexp(score_selected [G, M], dim=M)。
                # 函数作用：logsumexp(dim=-1) 稳定计算 log(sum(exp(x)))，并归约 M 轴。
                # 本步目的：为每个 query head 保存自然对数 softmax 归一化常数。
                lse_row = torch.logsumexp(score_selected, dim=-1)

                # output_row [G, D]
                #     = prob_selected [G, M] @ v_selected [M, D]。
                # 函数作用：@ 对 [G, M] 与 [M, D] 做矩阵乘法，公共轴 M 被求和收缩。
                # 本步目的：按概率加权求和 selected V，得到 G 个 query-head 输出。
                output_row = prob_selected @ v_selected

                # endregion

                # region C03-D1：当前 row 写回

                # output_grouped[b, query, hkv] [G, D] = output_row [G, D]。
                # 索引作用：左侧切片选中目标张量中的一个 [G, D] row 并原地写入。
                # 本步目的：把当前 row 的输出保存到对应 batch/query/KV-head 位置。
                output_grouped[b, query, hkv, :, :] = output_row
                # lse_grouped[b, query, hkv] [G] = lse_row [G]。
                # 索引作用：左侧切片选中目标张量中的一个 [G] row 并原地写入。
                # 本步目的：把当前 row 的 LSE 保存到相同位置。
                lse_grouped[b, query, hkv, :] = lse_row

                # endregion

    # region C03-D2：恢复模型侧布局

    # output [B, Nq, Hq, D]
    #     = flatten(output_grouped [B, Nq, Hkv, G, D], Hkv 与 G)。
    # 函数作用：flatten(2, 3) 合并第 2、3 轴，保持元素及 head 线性顺序不变。
    # 本步目的：把内部 Hkv、G 两个轴合并回模型侧 query-head 轴 Hq。
    output = output_grouped.flatten(2, 3)
    # lse [B, Nq, Hq] = flatten(lse_grouped [B, Nq, Hkv, G], Hkv 与 G)。
    # 函数作用：flatten(2, 3) 同样合并 LSE 的 Hkv、G 轴。
    # 本步目的：按与 output 相同的 head 顺序恢复模型侧 LSE 布局。
    lse = lse_grouped.flatten(2, 3)

    # endregion

    # region C03-E：等价性与性质（由外部 acceptance 验证）

    return AttentionOutput(output=output, lse=lse)

    # endregion
