"""同一输入、权重和 teacher 下比较 bf16/FP32 Index 投影，不进行训练。"""
import json
import math

import torch
import torch.nn.functional as F

from audit_router_checkpoint_function import (
    CHECKPOINTS, RUN, ROOT, tensor_sha256, file_sha256, masked_center, masked_rms,
)
from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import (
    CharTokenizer, load_tiny_shakespeare_text, split_train_valid, sample_next_token_batch,
)
from msa_lab.model.initialization import build_model_from_dense_anchor


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = ExperimentConfig.load(RUN / "config.json")
    text = load_tiny_shakespeare_text(ROOT / cfg.train.corpus_path)
    ids, _ = split_train_valid(CharTokenizer.from_text(text).encode(text), train_fraction=cfg.train.train_fraction)
    xids, labels = sample_next_token_batch(ids, batch_size=cfg.train.batch_size,
        seq_len=cfg.train.seq_len, generator=torch.Generator().manual_seed(cfg.train.seed+1))
    hashes = {"input_ids_sha256": tensor_sha256(xids), "labels_sha256": tensor_sha256(labels)}
    old = json.loads((RUN / "fixed_batch_function_audit.json").read_text())
    assert hashes == old["batch"]
    model = build_model_from_dense_anchor(cfg.model, seed=cfg.train.seed).cuda().eval()
    attn = model.blocks[cfg.model.msa_layer_id].attn
    captured = {}
    def hook(module, args, output):
        captured["x"] = args[0].detach().float()
    handle = attn.q_idx_proj.register_forward_hook(hook)
    previous = {}
    records = []
    reference_x = None
    reference_teacher = None
    b, n = xids.shape
    h, d = cfg.model.n_kv_heads, cfg.model.msa_index_dim
    support = (torch.arange(n, device="cuda")[:, None] >= torch.arange(n, device="cuda")[None, :])[None, :, None, :].expand(b, n, h, n)
    with torch.no_grad():
        for label, path in CHECKPOINTS:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(xids.cuda(), labels.cuda(), main_mode="full", compute_routing_kl=True)
            x = captured["x"]
            if reference_x is None:
                reference_x = x.clone()
                # 固定 teacher：保持原 bf16 Main projection 路径。
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    q = attn.q_proj(x).float().view(b,n,h,cfg.model.n_q_heads//h,-1)
                    k = attn.k_proj(x).float().view(b,n,h,-1)
                score = torch.einsum("bnhgd,bmhd->bnhgm", q,k)/math.sqrt(k.shape[-1])
                reference_teacher = score.masked_fill(~support.unsqueeze(-2), -torch.inf).softmax(-1).mean(-2)
            assert torch.equal(reference_x, x)
            record = {"checkpoint": label, "sha256": file_sha256(path)}
            logits = {}
            for precision in ("bf16", "fp32"):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision=="bf16"):
                    q = F.linear(x, attn.q_idx_proj.weight).float().view(b,n,h,d)
                    k = F.linear(x, attn.k_idx_proj.weight).float()
                s = torch.einsum("bnhd,bmd->bnhm",q,k)/math.sqrt(d)
                centered = masked_center(s, support)
                logp = s.masked_fill(~support, -torch.inf).log_softmax(-1)
                p = reference_teacher
                kl = (p*(p.clamp_min(1e-30).log()-logp.masked_fill(~support,0))).sum(-1).mean()
                values = {"kl": kl.item(), "centered_logit_rms": masked_rms(centered,support)}
                if precision in previous:
                    values["delta_over_previous_rms"] = masked_rms(centered-previous[precision],support)/masked_rms(previous[precision],support)
                previous[precision] = centered.clone()
                logits[precision] = centered
                record[precision] = values
            record["bf16_fp32_logit_delta_rms"] = masked_rms(logits["bf16"]-logits["fp32"], support)
            records.append(record)
            print(json.dumps(record), flush=True)
    handle.remove()
    result = {"scope": "固定 Router 输入与 bf16 teacher，仅改变 Index projection 精度；TF32 关闭", "batch":hashes, "records":records}
    out = RUN / "fixed_batch_precision_audit.json"
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(out)


if __name__ == "__main__":
    main()
