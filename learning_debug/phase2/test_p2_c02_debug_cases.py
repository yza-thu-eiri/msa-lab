from __future__ import annotations

import torch

from msa_lab.reference.selection import select_topk_blocks


def test_debug_local_force_tie_and_canonical_order() -> None:
    """同时观察 forced local、relevance tie 与最终 ID 升序。"""
    neg_inf = float("-inf")
    midx = torch.tensor(
        [
            [
                [[1.0, neg_inf, neg_inf]],
                [[2.0, neg_inf, neg_inf]],
                [[4.0, 3.0, neg_inf]],
                [[4.0, 3.0, neg_inf]],
                [[5.0, 5.0, -10.0]],
            ]
        ],
        dtype=torch.float32,
    )

    block_ids, valid_count = select_topk_blocks(
        midx,
        block_size=2,
        k=2,
    )

    # q=4 的 local 是 block 2；剩余预算在同分的 0/1 中选择较小 ID 0。
    assert block_ids[0, 4, 0].tolist() == [0, 2]
    assert valid_count[0, 4, 0].item() == 2


def test_debug_early_query_invalid_tail() -> None:
    """观察固定 k 槽位如何经 -inf 变成 valid_count 与 -1 tail。"""
    neg_inf = float("-inf")
    midx = torch.tensor(
        [
            [
                [[1.0, neg_inf, neg_inf]],
                [[2.0, neg_inf, neg_inf]],
                [[2.0, 3.0, neg_inf]],
                [[2.0, 4.0, neg_inf]],
                [[2.0, 4.0, 9.0]],
            ]
        ],
        dtype=torch.float32,
    )

    block_ids, valid_count = select_topk_blocks(
        midx,
        block_size=2,
        k=3,
    )

    assert block_ids[0, 0, 0].tolist() == [0, -1, -1]
    assert valid_count[0, 0, 0].item() == 1
    assert block_ids[0, 2, 0].tolist() == [0, 1, -1]
    assert valid_count[0, 2, 0].item() == 2


def test_debug_groups_rank_independently() -> None:
    """同一 query 的不同 Hkv group 可以选择不同的 non-local block。"""
    neg_inf = float("-inf")
    midx = torch.tensor(
        [
            [
                [[1.0, neg_inf, neg_inf], [1.0, neg_inf, neg_inf]],
                [[2.0, neg_inf, neg_inf], [2.0, neg_inf, neg_inf]],
                [[9.0, 1.0, neg_inf], [1.0, 9.0, neg_inf]],
                [[9.0, 1.0, neg_inf], [1.0, 9.0, neg_inf]],
                [[9.0, 1.0, 0.0], [1.0, 9.0, 0.0]],
                [[9.0, 1.0, 0.0], [1.0, 9.0, 0.0]],
            ]
        ],
        dtype=torch.float64,
    )

    block_ids, valid_count = select_topk_blocks(
        midx,
        block_size=2,
        k=2,
    )

    # q=4 的 local 是 block 2；两个 group 的剩余预算分别选择 block 0/1。
    assert block_ids[0, 4, 0].tolist() == [0, 2]
    assert block_ids[0, 4, 1].tolist() == [1, 2]
    assert valid_count[0, 4].tolist() == [2, 2]
