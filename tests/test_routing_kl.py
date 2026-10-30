import math
from unittest.mock import patch

import torch

from msa_lab.reference.routing_kl import routing_kl_gqa


def test_routing_kl_matches_hand_computable_forward_kl() -> None:
    """固定 P/Q，钉住 KL(P_teacher || P_idx) 的方向与 token-axis sum。"""
    q = torch.ones(1, 2, 1, 1)
    k = torch.tensor([[[[math.log(0.75)]], [[math.log(0.25)]]]])
    q_idx = torch.ones(1, 2, 1, 1)
    k_idx = torch.tensor([[[[math.log(0.60)]], [[math.log(0.40)]]]])
    token_support = torch.ones(1, 2, 1, 2, dtype=torch.bool)

    actual = routing_kl_gqa(
        q,
        k,
        q_idx,
        k_idx,
        token_support,
        token_capacity=2,
    )
    expected = (
        0.75 * math.log(0.75 / 0.60)
        + 0.25 * math.log(0.25 / 0.40)
    )

    torch.testing.assert_close(actual, torch.tensor(expected), rtol=1e-6, atol=1e-6)


def test_routing_kl_averages_gqa_probabilities_not_logits() -> None:
    """Index student 精确匹配 mean(softmax(Main heads)) 时 KL 应为零。"""
    q = torch.tensor([[[[2.0], [0.0]], [[2.0], [0.0]]]])
    k = torch.tensor([[[[1.0]], [[-1.0]]]])
    token_support = torch.ones(1, 2, 1, 2, dtype=torch.bool)

    head_0_prob = torch.softmax(torch.tensor([2.0, -2.0]), dim=-1)
    head_1_prob = torch.tensor([0.5, 0.5])
    teacher_prob = (head_0_prob + head_1_prob) / 2

    q_idx = torch.ones(1, 2, 1, 1)
    k_idx = teacher_prob.log().reshape(1, 2, 1, 1)

    actual = routing_kl_gqa(
        q,
        k,
        q_idx,
        k_idx,
        token_support,
        token_capacity=2,
    )

    torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=1e-6)


def test_routing_kl_ignores_unselected_tokens_and_padding_slots() -> None:
    """同一 support 下，未选 token 数值和尾部 padding 都不应改变 KL。"""
    torch.manual_seed(4)
    q = torch.randn(1, 3, 1, 2)
    k = torch.randn(1, 3, 1, 2)
    q_idx = torch.randn(1, 3, 1, 2)
    k_idx = torch.randn(1, 3, 1, 2)

    token_support = torch.zeros(1, 3, 1, 3, dtype=torch.bool)
    token_support[..., 0] = True
    token_support[..., 2] = True

    without_padding = routing_kl_gqa(
        q, k, q_idx, k_idx, token_support, token_capacity=2
    )
    with_padding = routing_kl_gqa(
        q, k, q_idx, k_idx, token_support, token_capacity=3
    )

    changed_k = k.clone()
    changed_k[:, 1] = 10_000
    changed_k_idx = k_idx.clone()
    changed_k_idx[:, 1] = -10_000
    changed_unselected = routing_kl_gqa(
        q,
        changed_k,
        q_idx,
        changed_k_idx,
        token_support,
        token_capacity=3,
    )

    torch.testing.assert_close(with_padding, without_padding)
    torch.testing.assert_close(changed_unselected, without_padding)


def test_routing_kl_empty_rows_and_gradient_ownership() -> None:
    """空 row 保持有限；routing KL 只更新 Index Q/K，不更新 Main teacher。"""
    q = torch.ones(1, 3, 1, 1, requires_grad=True)
    k = torch.tensor(
        [[[[math.log(0.75)]], [[math.log(0.25)]], [[0.0]]]],
        requires_grad=True,
    )
    q_idx = torch.ones(1, 3, 1, 1, requires_grad=True)
    k_idx = torch.tensor(
        [[[[math.log(0.60)]], [[math.log(0.40)]], [[0.0]]]],
        requires_grad=True,
    )
    token_support = torch.zeros(1, 3, 1, 3, dtype=torch.bool)
    token_support[:, :2, :, :2] = True

    loss = routing_kl_gqa(
        q,
        k,
        q_idx,
        k_idx,
        token_support,
        token_capacity=3,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert q.grad is None
    assert k.grad is None
    assert q_idx.grad is not None
    assert k_idx.grad is not None
    assert torch.isfinite(q_idx.grad).all()
    assert torch.isfinite(k_idx.grad).all()
    assert q_idx.grad.abs().sum() > 0
    assert k_idx.grad.abs().sum() > 0

    empty_support = torch.zeros_like(token_support)
    empty_loss = routing_kl_gqa(
        q.detach(),
        k.detach(),
        q_idx.detach().requires_grad_(),
        k_idx.detach().requires_grad_(),
        empty_support,
        token_capacity=3,
    )

    assert empty_loss.requires_grad
    assert torch.isfinite(empty_loss)
    torch.testing.assert_close(empty_loss, torch.zeros_like(empty_loss))


def test_fault_without_teacher_detach_makes_main_gradient_eligible() -> None:
    """受控移除 teacher detach 后，Main Q/K 应立即获得 routing-KL 梯度。"""
    q = torch.ones(1, 2, 1, 1, requires_grad=True)
    k = torch.tensor(
        [[[[math.log(0.75)]], [[math.log(0.25)]]]],
        requires_grad=True,
    )
    q_idx = torch.ones(1, 2, 1, 1, requires_grad=True)
    k_idx = torch.tensor(
        [[[[math.log(0.60)]], [[math.log(0.40)]]]],
        requires_grad=True,
    )
    token_support = torch.ones(1, 2, 1, 2, dtype=torch.bool)

    # Fault 只存在于这个证据作用域；Reference 合同仍保留 teacher detach。
    with patch.object(torch.Tensor, "detach", lambda tensor: tensor):
        loss = routing_kl_gqa(
            q,
            k,
            q_idx,
            k_idx,
            token_support,
            token_capacity=2,
        )
    loss.backward()

    assert q.grad is not None
    assert k.grad is not None
    assert q.grad.abs().sum() > 0
    assert k.grad.abs().sum() > 0
