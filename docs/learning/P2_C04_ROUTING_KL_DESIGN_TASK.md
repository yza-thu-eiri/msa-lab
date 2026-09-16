# P2-C04 — Routing KL + Gradient Ownership

## Status / freeze boundary

**P2-C04 已完成并冻结。**

本文件现在记录冻结的 chapter contract。已完成的透明 Reference、one-layer integration
与 evidence：

```text
src/msa_lab/reference/routing_kl.py
src/msa_lab/model/msa_attention.py
tests/test_routing_kl.py
tests/test_msa_routing_integration.py
```

最终 observed evidence：focused `9 passed`，full repository `23 passed`。C05 可以复用
同一 routing-KL 语义处理 full causal support 与 selected support，但不得为了训练状态机
重写本章 teacher/student/KL 或 gradient-ownership contract。

## Chapter question

C03 已证明 `Index -> Selection` 可以控制 sparse Main forward。C04 只回答：

> Top-k / block IDs 是离散 metadata，`q_idx_proj / k_idx_proj` 如何获得直接 routing supervision，同时 routing loss 不更新 Main teacher 或 shared backbone？

网页端理论已足够进入代码设计。本地 Codex 不重新从头讲 KL，除非实现暴露新的概念 blocker。

通用代码设计流程统一遵循：

```text
docs/learning/COACHING_PROTOCOL.md
```

---

## Frozen inputs

以下语义默认关闭，不因 C04 重做：

```text
C01:
Qidx/Kidx -> token score -> causal visibility -> BlockMax/Midx

C02:
Midx -> Top-k + current-local -> canonical block_ids / valid_count

C03:
x_attn
├-> Main Q/K/V
└-> stopgrad(x_attn) -> Index -> C01 -> C02 -> block_ids
                                                  ↓
                                       frozen Phase 1 Main
                                                  ↓
                                              O/LSE -> Wo
```

默认 Oracle / closed surfaces：

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
src/msa_lab/reference/index_blockmax.py
src/msa_lab/reference/selection.py
src/msa_lab/model/msa_attention.py   # C03 forward contract closed
```

C04 不为美观或性能重构 Phase-1 triple-loop sparse Reference。它继续作为 correctness Oracle；成熟 execution path 属于后续阶段。

---

## Theory contract

### Student

对一个 `(batch, query, Hkv router)` row：

```text
Index token-level score
-> restrict to the same effective support used by Main
-> softmax over all legal selected tokens
-> P_idx
```

不要使用 `Midx` / BlockMax score 作为 KL student。

### Teacher

对同一 effective support：

```text
Main selected-token logits per Q head
-> softmax independently per Q head
-> group Hq = Hkv * G
-> mean probabilities over G Q heads
-> P_teacher
```

必须是：

```text
mean(softmax(Main logits per Q head))
```

不能是：

```text
softmax(mean(Main logits across Q heads))
```

GQA 聚合发生在 probability / attention-mass 语义空间，不在 raw-logit 空间。

### Same support

Teacher 与 student 必须使用完全相同的 effective token support。沿用既有 support semantics：selected-block expansion、`-1` padding、sequence boundary、causal visibility、non-empty row。

不要为 C04 发明第二套 `block_ids -> token support` 语义。

### KL / reduction

使用 forward KL：

```text
D_KL(stopgrad(P_teacher) || P_idx)
```

对 Index logit `z_idx`：

```text
d KL / d z_idx = P_idx - P_teacher
```

KL 内部对 token/support probability 轴求和；随后：

```text
one KL per (batch, query, Hkv)
-> mean over valid rows
-> routing_kl scalar
```

不要再额外除 selected-token count。

### Lambda

总训练 loss 后续可写为：

```text
lm_loss + lambda_kl * routing_kl
```

`lambda_kl` 是 training hyperparameter。C04 不做 adaptive-lambda 研究。

### Gradient ownership

两个 detach 有不同职责：

```text
P_teacher.detach()
-> routing KL must not update Main teacher

x_idx = x_attn.detach()
-> routing KL must not flow through Index into shared backbone
```

Index projection 自身保持可导：

```text
routing KL -> q_idx_proj / k_idx_proj
```

目标 ownership：

| Parameter family | LM loss | routing KL |
|---|---:|---:|
| shared producer/backbone | update | blocked |
| Main Q/K/V/O | update | blocked |
| Index Q/K projections | no useful path through discrete selection | update |
| selection metadata | non-differentiable | non-differentiable |

### Selected-support limitation

Selected-support KL 只能教当前已选 support 内部的相对分布，不能直接指出重要但未选中的 block。

这个 blind spot 只记录，不在 C04 解决。C05 负责 warmup / sparse switch / resume。C04 只需要让同一 teacher/student loss 形式可以复用于 full causal support，避免 C05 再发明第二套 loss。

---

## C04-specific design questions

按 `COACHING_PROTOCOL.md` 的 architecture-to-code design gate，第一轮只解决高层设计。

### A. System placement

检查当前仓库并回答：

1. routing supervision 在 `CausalMSAAttention` / training surface 的逻辑位置是什么？
2. Main Q/K、Index Q/K、selection metadata、effective support 分别在哪里产生？
3. 哪些 C04 所需 Tensor 已经存在但只在局部 scope？
4. 哪些值值得跨 module 边界，哪些更适合最小 recompute？
5. 哪个 frozen module 不应仅为了暴露中间 score/probability 而被修改？

### B. Tensor / consumer ledger

至少追踪：

```text
x_attn
Main q/k
q_idx/k_idx
block_ids / valid_count
effective support or selected token IDs
Main selected logits/probabilities
Index selected logits/probabilities
P_teacher / P_idx
row KL
routing_kl
```

对每个重要状态写清：

```text
shape / axes
producer
consumer
autograd ownership
lifetime
cross-module or local
```

### C. Interface alternatives

至少比较：

1. C04 pure Reference/helper 消费 projected tensors + support；
2. `CausalMSAAttention` 内部 training-state / minimal aux；
3. frozen Main 外的最小 recompute；
4. 修改 frozen Reference 暴露内部 score/probability（默认不优先，除非真实消费者证明必要）。

比较：semantic clarity、graph lifetime、duplicate compute、coupling、selected/full-support reuse、future backend replacement。

learner 确认边界后再进入函数/file 设计。

### D. Semantic decomposition

确认接口后，只拆少量语义步骤，例如：

```text
recover effective support
construct Main teacher distribution
construct Index student distribution
compute row KL + valid-row reduction
assemble minimal routing training state if justified
```

不要预设“一步一个 helper / 一个 function 一个文件”。

---

## Implementation / integration rule

局部实现遵循：

```text
semantic step
-> current tensors/shapes
-> desired tensor
-> required PyTorch operation
-> learner writes core code
-> narrow verification
```

Standalone teacher/student/KL 正确后，再接入现有 one-layer MSA / training surface。

C04 不提前加入 C05 warmup/resume state machine，也不因为未来性能考虑修改 Reference execution structure。

---

## Required evidence

### Mechanism-level

1. hand-computable teacher/student/KL fixture；
2. GQA probability-average fixture，明确区别于 logit-average；
3. same-support / causal / padding correctness；
4. KL direction + valid-row reduction sanity；
5. `lambda_kl = 0` 或等价 no-routing-loss control；
6. upstream C01/C02/C03/Phase-1 regression。

### Gradient ownership probes

不要只通过源码中的 `.detach()` 推断 ownership，必须观察 gradient 或 parameter delta。

正确路径：

```text
Main params:        no routing-KL grad
shared backbone:    no routing-KL grad
Index q/k params:   non-zero routing-KL grad
```

Controlled fault A：移除 teacher detach，证明 Main Q/K 变成 routing-KL gradient eligible。

Controlled fault B：移除 Index-input detach，证明 routing-KL gradient 可以沿 `x_attn` 到 producer/backbone。

fault 只存在于 debug/evidence，不进入 Reference contract。

---

## Likely code surfaces — planning only

不要第一步就创建全部文件。真实设计确认后可能涉及：

```text
src/msa_lab/model/msa_attention.py
    minimal integration / state ownership if justified

src/msa_lab/reference/<routing-kl-related module>.py
    transparent C04 Reference if selected by interface design

learning_debug/phase2/test_p2_c04_*.py
    hand cases + gradient/fault probes

learning_tasks/phase2/test_p2_c04_*.py
    independent acceptance contract when appropriate

training/config surface
    lambda/support-mode only after standalone C04 semantics are correct
```

---

## Explicit non-goals

C04 不做：

- triple-loop sparse Reference performance refactor；
- Triton/CUDA；
- C05 warmup/switch/resume implementation；
- full routing training experiment；
- adaptive lambda；
- backbone joint-training research；
- CSR/worklist/production scheduling；
- aesthetic model/trainer/config refactor。

---

## Exit criteria

learner 能连通：

```text
discrete selection
-> direct routing supervision
-> same-support Main teacher / Index student
-> per-Q-head softmax
-> GQA probability mean
-> forward KL
-> P_idx - P_teacher gradient
-> valid-row reduction
-> lambda role
-> both detach boundaries
-> observed gradient ownership
-> selected-support blind spot
-> reusable full-support loss form for C05
```

且证据证明 routing-KL ownership 正确，没有破坏 frozen upstream semantics。

## First local Codex turn

第一轮只做：

1. 核对 `learn/phase2` 与 `CURRENT_STATE.md`；
2. 读取 `COACHING_PROTOCOL.md` 和本 task；
3. inspect C03/C01/support/Main 的真实代码；
4. 输出 module-level producer/consumer map；
5. 建立 C04 所需 Tensor / consumer ledger；
6. 比较 2–3 个合理接口方案；
7. 推荐第一个 design checkpoint 后停止讨论。

第一轮不要创建 C04 implementation、不要改 learner-owned source、不要打开完整 acceptance assertions，除非 learner 明确覆盖这个合同。
