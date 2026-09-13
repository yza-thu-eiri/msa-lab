from __future__ import annotations

from torch import nn
import torch
from msa_lab.config import ModelConfig
from msa_lab.reference.index_blockmax import causal_index_blockmax
from msa_lab.reference.selection import select_topk_blocks
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa



class CausalMSAAttention(nn.Module):
    """P2-C03 learner-owned one-layer MSA attention。"""

    def __init__(
            self, 
            cfg: ModelConfig, 
            layer_id: int, 
            *,
            index_dim: int,
            block_size: int,
            top_k: int
    ) -> None:
        super().__init__()

        self.layer_id = layer_id
        self.n_q_heads = cfg.n_q_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_q_heads

        self.index_dim = index_dim
        self.block_size = block_size
        self.top_k = top_k

        self.q_proj = nn.Linear(
            in_features=cfg.d_model,
            out_features=self.head_dim * self.n_q_heads,
            bias=False
        )

        self.k_proj = nn.Linear(
            in_features=cfg.d_model,
            out_features=self.head_dim * self.n_kv_heads,
            bias=False
        )

        self.v_proj = nn.Linear(
            in_features=cfg.d_model,
            out_features=self.head_dim * self.n_kv_heads,
            bias=False
        )

        self.o_proj = nn.Linear(
            in_features=self.head_dim * self.n_q_heads,
            out_features=cfg.d_model,
            bias=False
        )

        self.q_idx_proj = nn.Linear(
            in_features=cfg.d_model,
            out_features=self.index_dim * self.n_kv_heads,
            bias=False
        )

        self.k_idx_proj = nn.Linear(
            in_features=cfg.d_model,
            out_features=self.index_dim,
            bias=False
        )


    def forward(
        self,
        x_attn: torch.Tensor,
        *,
        fixed_block_ids: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

        batch_size, sequence_length, _ = x_attn.shape

        # B,T,Hq*HEAD
        q = self.q_proj(x_attn).view(
            batch_size,
            sequence_length,
            self.n_q_heads,
            self.head_dim,
        )

        # B,T,Hkv*HEAD
        k = self.k_proj(x_attn).view(
            batch_size,
            sequence_length,
            self.n_kv_heads,
            self.head_dim,
        )        

        # B,T,Hkv*HEAD
        v = self.v_proj(x_attn).view(
            batch_size,
            sequence_length,
            self.n_kv_heads,
            self.head_dim,
        )        

        midx: torch.Tensor | None = None
        if fixed_block_ids is not None:
            block_ids, valid_count = fixed_block_ids, (fixed_block_ids >= 0).sum(dim=-1)

        else:
            x_idx = x_attn.detach()

            # B,T,Hkv*IDX
            q_idx = self.q_idx_proj(x_idx).view(
                batch_size,
                sequence_length,
                self.n_kv_heads,
                self.index_dim,
            )

            # B,T,IDX -> B,T,1,IDX
            k_idx = self.k_idx_proj(x_idx).unsqueeze(2)

            # [B, Nq, Hkv, num_blocks]
            midx = causal_index_blockmax(
                q_idx=q_idx,
                k_idx=k_idx,
                block_size=self.block_size
            )

            # [B,N,Hkv,k], [B,N,Hkv]
            block_ids, valid_count = select_topk_blocks(
                midx=midx,
                block_size=self.block_size,
                k=self.top_k
            )            

        # output: [B, N, Hq, D], lse: [B, N, Hq]
        main_result = gathered_sparse_gqa(
            q=q,
            k=k,
            v=v,
            block_ids=block_ids,
            block_size=self.block_size
        )

        # [B, N, Hq*D]
        main_output = main_result.output.flatten(
            start_dim=2, 
            end_dim=3,
        )

        # [B, N, Hq*D] -> [B, N, Hq*D=d_model]
        attn_out = self.o_proj(main_output)

        aux: dict[str, torch.Tensor] = {}
        if return_aux:
            if main_result.lse is not None:
                aux[f"layer_{self.layer_id}.main_lse"] = main_result.lse

            aux[f"layer_{self.layer_id}.block_ids"] = block_ids
            aux[f"layer_{self.layer_id}.valid_count"] = valid_count

            if midx is not None:
                aux[f"layer_{self.layer_id}.midx"] = midx

        return attn_out, aux