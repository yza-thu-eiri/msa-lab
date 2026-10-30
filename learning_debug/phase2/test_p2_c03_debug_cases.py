from __future__ import annotations

import torch

from msa_lab.backends.dense_sdpa import DenseSDPABackend
from msa_lab.config import ModelConfig
from msa_lab.model.msa_attention import CausalMSAAttention


def test_real_selection_replays_exactly_through_fixed_control() -> None:
    """真实 routing 的选择应能通过 fixed control 被精确重放。"""

    torch.manual_seed(7)

    cfg = ModelConfig(
        vocab_size=16,
        max_seq_len=8,
        d_model=8,
        n_layers=1,
        n_q_heads=4,
        n_kv_heads=2,
        d_ff=16,
    )
    cfg.validate()

    attention = CausalMSAAttention(
        cfg,
        layer_id=0,
        index_dim=3,
        block_size=2,
        top_k=2,
    )
    x_attn = torch.randn(1, 8, cfg.d_model)

    # 第一次运行真实 Index -> Selection 路径，并观察它实际交给 Main 的选择。
    real_output, real_aux = attention(x_attn, return_aux=True)
    real_block_ids = real_aux["layer_0.block_ids"]

    # 第二次绕过 Index/Selection，把同一份选择从控制边界直接交给 Main。
    fixed_output, fixed_aux = attention(
        x_attn,
        fixed_block_ids=real_block_ids,
        return_aux=True,
    )

    # 一旦两个分支在 block_ids 处汇合，后续 Main、flatten 和 o_proj 必须完全相同。
    assert torch.equal(real_output, fixed_output)
    assert torch.equal(
        real_aux["layer_0.main_lse"],
        fixed_aux["layer_0.main_lse"],
    )
    assert torch.equal(
        real_aux["layer_0.valid_count"],
        fixed_aux["layer_0.valid_count"],
    )

    # 只有真实路径运行了 Index，因此只有它拥有 midx 这个语义中间量。
    assert "layer_0.midx" in real_aux
    assert "layer_0.midx" not in fixed_aux

    # 最后一个 query 能看到 4 个 block，但预算只有 2：这里确实发生了稀疏选择。
    # current-local block 为 3；每个 KV router 都必须恰好选择 2 个有效 block，
    # 并且 local 在预算内恰好出现一次。
    last_ids = real_block_ids[0, -1]
    assert torch.all((last_ids >= 0).sum(dim=-1) == 2)
    assert torch.all((last_ids == 3).sum(dim=-1) == 1)


def test_all_visible_sparse_matches_dense_output_and_lse() -> None:
    """选择全部 causal-visible blocks 时，sparse Main 应退化为 dense。"""

    torch.manual_seed(11)

    cfg = ModelConfig(
        vocab_size=16,
        max_seq_len=8,
        d_model=8,
        n_layers=1,
        n_q_heads=4,
        n_kv_heads=2,
        d_ff=16,
    )
    cfg.validate()

    attention = CausalMSAAttention(
        cfg,
        layer_id=0,
        index_dim=3,
        block_size=2,
        top_k=4,
    )
    x_attn = torch.randn(1, 8, cfg.d_model)

    # N=8、block_size=2 时共有 4 个 block；top_k=4 会保留所有 causal-visible
    # blocks，未来 blocks 仍由 C01/C02 合同转成 -1 padding。
    sparse_output, sparse_aux = attention(x_attn, return_aux=True)

    # dense Oracle 必须复用同一个 attention module 的 Main 投影和 o_proj；否则比较的
    # 就不再是执行语义，而是两组不同参数。
    batch_size, sequence_length, _ = x_attn.shape
    q = attention.q_proj(x_attn).view(
        batch_size,
        sequence_length,
        cfg.n_q_heads,
        attention.head_dim,
    )
    k = attention.k_proj(x_attn).view(
        batch_size,
        sequence_length,
        cfg.n_kv_heads,
        attention.head_dim,
    )
    v = attention.v_proj(x_attn).view(
        batch_size,
        sequence_length,
        cfg.n_kv_heads,
        attention.head_dim,
    )

    dense_result = DenseSDPABackend()(
        q,
        k,
        v,
        causal=True,
        return_lse=True,
    )
    dense_output = attention.o_proj(dense_result.output.flatten(2, 3))

    torch.testing.assert_close(
        sparse_output,
        dense_output,
        rtol=1e-5,
        atol=1e-6,
    )
    assert dense_result.lse is not None
    torch.testing.assert_close(
        sparse_aux["layer_0.main_lse"],
        dense_result.lse,
        rtol=1e-5,
        atol=1e-6,
    )
