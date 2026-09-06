"""Phase 2 P2-C02 canonical block selection learner scaffold。

本文件只固定已经由 learner 与 coach 共同确认的接口、数据流和 semantic
regions；核心计算保留为 learner-owned TODO。
"""

from __future__ import annotations

import torch


def select_topk_blocks(
    midx: torch.Tensor,
    *,
    block_size: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把 causal BlockMax 分数转换为 canonical selection metadata。

    输入：
        midx: [B,N,Hkv,Nb]

    输出：
        block_ids:   [B,N,Hkv,k]
        valid_count: [B,N,Hkv]

    已共同确认的数据流：

    ```text
    Midx
    -> current-local ranking score = +inf
    -> stable descending relevance sort
    -> take first k values / block indices
    -> selected value == -inf means invalid slot
    -> valid_count
    -> invalid block ID -> Nb sentinel
    -> ascending block-ID canonical sort
    -> Nb sentinel -> -1 padding
    ```

    本章只负责 selection metadata；C03 integration、KL、training 与 kernel
    均不在当前范围内。
    """

    # ============================================================
    # Minimal contract boundary
    # ============================================================

    # 这是课程内部 transparent Reference。midx 来自已完成的 P2-C01，因此默认
    # 信任其基础 tensor contract，不重复写 dtype/device/rank/每维正数等 defensive
    # validation。这里只检查会直接改变 selection 数学语义的参数/geometry：
    #
    # TODO（learner-owned）：
    # - block_size > 0；
    # - 1 <= k <= Nb；
    # - Nb == ceil(N / block_size)，避免独立传入的 block_size 与 C01 block
    #   geometry 不一致，导致 current local block 静默算错。
    #
    # 如需增加其他 validator，先说明删掉它会导致什么具体的静默数学错误；
    # 没有明确理由则不要增加。

    batch_size, sequence_length, num_kv_groups, num_blocks = midx.shape

    # ============================================================
    # C02-A — local-aware relevance ranking
    # ============================================================

    # 目标：
    #
    # midx [B,N,Hkv,Nb]
    # -> 每个 query 找到 current local block
    # -> 仅在 ranking 用临时 score 中把 local 改成 +inf
    # -> stable descending relevance sort
    # -> top_values / top_ids [B,N,Hkv,k]
    #
    # Tie contract：原始 block 轴按 ID 0..Nb-1 排列；stable descending
    # sort 在 relevance 相同时保留原始顺序，因此较小 block ID 优先。

    ranking_score = midx.clone()

    # TODO（learner-owned）：
    # 1. 生成 query position 对应的 local block ID：q // block_size；
    # 2. 构造可 broadcast 到 [B,N,Hkv,Nb] 的 local mask；
    # 3. ranking_score 的 local 位置改成 +inf；
    # 4. 沿最后一个 block 轴 stable descending sort；
    # 5. 取前 k 个 values / indices，得到 top_values / top_ids。

    # ============================================================
    # C02-B — real validity + valid_count
    # ============================================================

    # C01 已保证 future-only block score == -inf。
    # 因此即使所有 row 固定取 k 个位置，early query 中超出真实 visible-count
    # 的位置仍会保留 -inf，可据此识别 invalid slot。
    #
    # 注意：local 的 ranking value 被人为设为 +inf，但 local 本身是合法的；
    # 不要简单使用“是否 finite”来定义 validity。

    # TODO（learner-owned）：
    # 1. 根据 top_values 判断哪些 selected slots 真正 valid；
    # 2. 得到 valid_mask [B,N,Hkv,k]；
    # 3. 对最后一维计数得到 valid_count [B,N,Hkv]。

    # ============================================================
    # C02-C — canonical block metadata
    # ============================================================

    # top_ids 此时仍然是 relevance ranking order。
    # Phase 1 consumer 要求：
    #
    # valid block IDs 升序
    # +
    # invalid tail = -1
    #
    # 例如：
    #
    # ranking result: [4, 1, 3, invalid]
    # canonical:      [1, 3, 4, -1]

    # TODO（learner-owned）：
    # 1. 将 invalid top_id 临时替换成 num_blocks；
    #    合法 ID 最大只有 num_blocks - 1，因此这个 sentinel 必定排在末尾；
    # 2. 对 block ID 升序排序；
    # 3. 将 sentinel num_blocks 恢复为 -1；
    # 4. 得到 block_ids [B,N,Hkv,k]。

    # ============================================================
    # Final contract
    # ============================================================

    # TODO（learner-owned）：
    # return block_ids, valid_count

    raise NotImplementedError("P2-C02 learner scaffold：请完成 C02-A/B/C")
