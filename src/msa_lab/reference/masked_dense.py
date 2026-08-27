from __future__ import annotations

import math

import torch

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import block_ids_to_group_mask


def masked_dense_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    block_size: int,
) -> AttentionOutput:
    """Phase-1 causal self-attention 的 masked-dense GQA 语义 Oracle。

    输入布局：
        q: ``[B, N, Hq, D]``
        k: ``[B, N, Hkv, D]``
        v: ``[B, N, Hkv, D]``
        block_ids: ``[B, N, Hkv, Ksel]``

    输出布局：
        output: ``[B, N, Hq, D]``
        lse: ``[B, N, Hq]``，使用自然对数

    整体计算过程：
        1. 根据 GQA 的共享关系，把 Hq 个 query heads 组织成 Hkv 个组；每组
           包含 G 个 query heads，并共享同一个 K/V head。
        2. 保留完整的 query-token 轴和 key-token 轴，为每个 query head 计算
           对全部 key token 的 scaled dot-product score。这一步仍是 dense 计算。
        3. 使用 C01 生成的 effective support 屏蔽不可见位置，使 support 之外的
           token 不参与后续概率归一化。
        4. 每个 query head 只沿 key-token 轴归一化分数，同时计算对应的自然
           对数归一化常数 LSE。
        5. 使用归一化概率对共享的 V token 加权求和，得到每个 query head 的
           attention 输出。
        6. 将内部显式的 KV-group 轴和组内 head 轴重新合并为模型侧 Hq 布局，
           返回 output 和 LSE。

    这个函数故意保留完整的 Nq × Nk 分数矩阵，因此容易检查语义，但不用于
    表示真正 sparse 的执行成本。它是 C03 gathered sparse Reference 的独立
    对照标准。
    """

    # region C02-A：输入约束与显式 GQA 视图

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
        raise ValueError("Q/K/V/block_ids rank error")
    
    Bq, Nq, Hq, Dq = q.shape
    Bk, Nk, Hkv_k, Dk = k.shape
    Bv, Nv, Hkv_v, Dv = v.shape
    Bb, Nb, Hkv_meta, Ksel = block_ids.shape

    if not [Bk, Nk, Hkv_k, Dk] == [Bv, Nv, Hkv_v, Dv]:
        raise ValueError("KV shape unequal")

    if not [Bq, Nq, Dq] == [Bk, Nk, Dk]:
        raise ValueError("Q/K shape unequal in B, N, D ")

    if Dq <= 0:
        raise ValueError("Q/K/V head dimension must be positive")

    if not [Bk, Nk, Hkv_k] == [Bb, Nb, Hkv_meta]:
        raise ValueError("block_ids shape unequal in B, N, H ")

    if (Hkv_k > 0 and Hq > 0 and Hq % Hkv_k == 0):
        G = Hq // Hkv_k
    else:
        raise ValueError("GQA dimension invalid")

    if not (
        q.is_floating_point()
        and k.is_floating_point()
        and v.is_floating_point()
        and q.dtype == k.dtype == v.dtype
    ):
        raise ValueError("Q/K/V datatype unenqual")

    if not q.device == k.device == v.device:
        raise ValueError("Q/K/V device unenqual")

    if block_ids.device != q.device:
        raise ValueError("block_ids must be on the same device as Q/K/V")

    if not block_size > 0:
        raise ValueError("block size !> 0")

    # q_grouped [B, Nq, Hkv, G, D]
    #     = reshape(q [B, Nq, Hq, D])，其中 Hq = Hkv * G。
    # 函数作用：reshape 保持元素总数和线性顺序不变，只用新的轴解释同一批元素。
    # 本步目的：把模型侧 query-head 轴拆成 KV-head 轴和组内 query-head 轴。
    q_grouped = q.reshape(Bq, Nq, Hkv_k, G, Dq)

    # endregion

    # region C02-B：完整分数张量

    # q_for_scores_grouped [B, Hkv, G, Nq, D]
    #     = permute(q_grouped [B, Nq, Hkv, G, D])。
    # 函数作用：permute 按给定顺序重排轴，不改变元素值；这里的轴顺序是
    # [B, Nq, Hkv, G, D] 中的第 0、2、3、1、4 轴。
    # 本步目的：把 Nq、D 放在末尾，组成每个 batch/KV-group 的 Q 矩阵 [Nq, D]。
    q_for_scores_grouped = q_grouped.permute(0, 2, 3, 1, 4)
    # k_for_scores_grouped [B, Hkv, 1, D, Nk]
    #     = unsqueeze(permute(k [B, Nk, Hkv, D]))。
    # 函数作用：permute 把 K 的末尾矩阵轴排成 [D, Nk]；unsqueeze(2)
    # 在第 2 轴插入大小为 1 的轴，不复制元素。
    # 本步目的：让同一个 KV head 借助广播服务共享它的 G 个 query heads。
    k_for_scores_grouped = k.permute(0, 2, 3, 1).unsqueeze(2)

    # score_grouped [B, Hkv, G, Nq, Nk]
    #     = q_for_scores_grouped [B, Hkv, G, Nq, D]
    #     @ k_for_scores_grouped [B, Hkv, 1, D, Nk]。
    # 函数作用：@ 对最后两个轴执行矩阵乘法，并广播前面的 batch 轴；
    # 左矩阵 [Nq, D] 与右矩阵 [D, Nk] 的公共轴 D 被求和收缩。
    # 本步目的：计算每个 query head 对全部 Nk 个 key token 的点积分数。
    score_grouped = q_for_scores_grouped @ k_for_scores_grouped
    # score_grouped [B, Hkv, G, Nq, Nk]
    #     = score_grouped [B, Hkv, G, Nq, Nk] / sqrt(D)；缩放不改变维度。
    # 函数作用：math.sqrt(D) 计算标量平方根，除法把该标量广播到所有分数。
    # 本步目的：使用 scaled dot-product attention 的 1/sqrt(D) 缩放。
    score_grouped = score_grouped / math.sqrt(Dq)

    # endregion

    # region C02-C：Support mask 轴对齐

    # support_for_scores_grouped [B, Nq, Hkv, Nk]
    #     = C01(block_ids [B, Nq, Hkv, Ksel])。
    # 函数作用：block_ids_to_group_mask 校验并展开 selected block，返回 bool support。
    # 本步目的：得到每个 query/KV-group 对全部 key token 的可见性。
    support_for_scores_grouped = block_ids_to_group_mask(
        block_ids=block_ids,
        seq_len=Nq,
        block_size=block_size,
    )
    # support_for_scores_grouped [B, Hkv, Nq, Nk]
    #     = permute(support_for_scores_grouped [B, Nq, Hkv, Nk])。
    # 函数作用：permute(0, 2, 1, 3) 交换 Nq、Hkv 两个轴的位置。
    # 本步目的：让 mask 的 batch、KV-head、query、key 轴与 scores 对齐。
    support_for_scores_grouped = support_for_scores_grouped.permute(0, 2, 1, 3)
    # support_for_scores_grouped [B, Hkv, 1, Nq, Nk]
    #     = unsqueeze(support_for_scores_grouped [B, Hkv, Nq, Nk])。
    # 函数作用：unsqueeze(2) 在第 2 轴插入大小为 1 的新轴，不复制元素。
    # 本步目的：让同一份 KV-group mask 通过广播供 G 个 query heads 使用。
    support_for_scores_grouped = support_for_scores_grouped.unsqueeze(2)

    # score_masked_grouped [B, Hkv, G, Nq, Nk]
    #     = score_grouped [B, Hkv, G, Nq, Nk]
    #       按 support_for_scores_grouped [B, Hkv, 1, Nq, Nk] 填充无效位置。
    # 函数作用：masked_fill 在 mask=True 的位置写入指定值，其余位置保留原值；
    # ~ 对 bool mask 逐元素取反，因此这里选择的是无效 support。
    # 本步目的：把不可见 key 的分数设为 -inf，使其 softmax 概率严格为 0。
    score_masked_grouped = score_grouped.masked_fill(
        mask=~support_for_scores_grouped,
        value=-torch.inf,
    )

    # endregion

    # region C02-D：概率、LSE 与 V 聚合

    # prob_grouped [B, Hkv, G, Nq, Nk]
    #     = softmax(score_masked_grouped [B, Hkv, G, Nq, Nk], dim=Nk)。
    # 函数作用：softmax(dim=-1) 在最后一轴做指数归一化，使该轴概率和为 1；
    # 输入和输出维度相同。
    # 本步目的：让每个 query head 只在可见的 Nk 个 key 位置上形成注意力分布。
    prob_grouped = torch.softmax(score_masked_grouped, dim=-1)
    # lse_grouped [B, Hkv, G, Nq]
    #     = logsumexp(score_masked_grouped [B, Hkv, G, Nq, Nk], dim=Nk)。
    # 函数作用：logsumexp(dim=-1) 稳定计算 log(sum(exp(x)))，并归约最后一轴。
    # 本步目的：得到每个 query head 的自然对数 softmax 归一化常数。
    lse_grouped = torch.logsumexp(score_masked_grouped, dim=-1)
    # v_for_output_grouped [B, Hkv, 1, Nk, D]
    #     = unsqueeze(permute(v [B, Nk, Hkv, D]))。
    # 函数作用：permute 把 V 排成 [B, Hkv, Nk, D]；unsqueeze(2)
    # 在第 2 轴插入大小为 1 的轴。
    # 本步目的：组成 V 矩阵 [Nk, D]，并把同一组 V 广播给 G 个 query heads。
    v_for_output_grouped = v.permute(0, 2, 1, 3).unsqueeze(2)
    # output_grouped [B, Hkv, G, Nq, D]
    #     = prob_grouped [B, Hkv, G, Nq, Nk]
    #     @ v_for_output_grouped [B, Hkv, 1, Nk, D]。
    # 函数作用：@ 对最后两个轴执行矩阵乘法；[Nq, Nk] 与 [Nk, D]
    # 的公共轴 Nk 被求和收缩，前面的大小为 1 的轴广播成 G。
    # 本步目的：按注意力概率加权求和 V，得到每个 query head 的输出向量。
    output_grouped = prob_grouped @ v_for_output_grouped

    # endregion

    # region C02-E：恢复模型侧布局

    # output [B, Nq, Hq, D]
    #     = flatten(permute(output_grouped [B, Hkv, G, Nq, D]))。
    # 函数作用：permute 把 Nq 放回第 2 轴；flatten(2, 3) 合并连续的
    # Hkv、G 两个轴，保持 head 顺序 h = hkv * G + g。
    # 本步目的：把内部 grouped 布局恢复为模型侧输出布局。
    output = output_grouped.permute(0, 3, 1, 2, 4).flatten(2, 3)
    # lse [B, Nq, Hq]
    #     = flatten(permute(lse_grouped [B, Hkv, G, Nq]))。
    # 函数作用：permute 把 Nq 放回第 2 轴；flatten(2, 3) 合并 Hkv、G。
    # 本步目的：按与 output 相同的 head 顺序恢复模型侧 LSE 布局。
    lse = lse_grouped.permute(0, 3, 1, 2).flatten(2, 3)

    # endregion

    return AttentionOutput(output=output, lse=lse)
