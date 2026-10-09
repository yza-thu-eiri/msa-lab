# Phase 2 Learned-Routing Roadmap

## Goal

Phase 2 在冻结的 Phase 1 Main correctness baseline 上，建立可信的 learned-routing / training-semantics 闭环。它回答：

```text
support 从哪里来？
router 如何学习？
什么时候允许 routing 控制 Main？
如何证明训练状态、梯度归属和 routing 行为可信？
```

本文件只负责 **Phase 2 roadmap / chapter contract**，不拥有当前 active 状态，也不复制 active task 的完整实现说明。当前状态始终读取：

```text
docs/course_context/CURRENT_STATE.md
```

通用教学与代码设计流程读取：

```text
docs/learning/COACHING_PROTOCOL.md
```

## Route

```text
P2-C01 Index score + causal BlockMax
-> P2-C02 canonical Top-k selection
-> P2-C03 one-layer complete MSA forward
-> FORWARD HALF CLOSED
-> P2-C04 routing KL + gradient ownership
-> P2-C05 warmup / sparse switch + exact resume
-> P2-C06 tiny routing training + diagnostics + multi-layer promotion
-> GATE-P2

post-Gate optional:
P2-C07 Dense -> MSA transfer / CPT
```

Phase 2 仍是透明 PyTorch learned-routing / training-semantics 阶段，不把算法复杂度或 Python Reference timing 当作 production kernel 性能证据。

## Side bridge — FlashAttention algorithm preparation

learner 已在 Phase 2 主线之外完成 FlashAttention 的算法层初步学习。稳定记录：

```text
docs/learning/FLASHATTENTION_ALGORITHM_BRIDGE.md
```

该 bridge 的作用是提前建立后续 mature execution 所需的：

```text
tile-local score/probability lifetime
+ online softmax m/l/acc
+ recomputation
+ tile-local dP/dS
+ dQ vs dK/dV accumulation direction
```

它不改变 Phase 2 的 chapter progression，也不授权提前把 transparent sparse Main 改写成 Triton/CUDA/fused execution。

后续进入 Phase 3 时，P3-C02 可直接从算法到 Triton/GPU mapping 开始，不再从头重复 online-softmax 理论；P3-C04/C05 再把 selected `block_ids`、GQA group reuse 与 FlashAttention-style tiled Main 正式连接。

## Fixed notation

```text
B    batch size
N    causal sequence length
Hq   Main query-head count
Hkv  KV-head count / Index router-group count
G    Hq / Hkv
D    Main head dimension
didx Index head dimension
Bk   key-block size
Nb   ceil(N / Bk)
k    total selected-block budget, including current-local
```

核心数据流：

```text
x_attn [B,N,dmodel]
├-> Main Q/K/V
└-> stopgrad(x_attn)
    -> Qidx [B,N,Hkv,didx]
       Kidx [B,N,1,didx]
    -> token relevance
    -> BlockMax Midx [B,N,Hkv,Nb]
    -> canonical block_ids [B,N,Hkv,k]
    -> effective support
    -> sparse Main
    -> O/LSE
```

持续区分：

```text
Index score
!= Selection metadata
!= effective support
!= Main execution
```

---

## P2-C01 — Index Branch + Causal BlockMax

### Chapter question

> 如何用低维 Index 为每个 query / Hkv group 扫描 causal history，并把 token relevance 变成 block relevance？

### What stays

- Phase 1 support/Main semantics 不变；
- causal visibility 不变；
- GQA `Hq/Hkv/G` 语义复用。

### What changes

新增低维 Index：

```text
x_attn
-> Qidx / Kidx
-> token score Sidx [B,N,Hkv,N]
-> causal visibility
-> block-local max
-> Midx [B,N,Hkv,Nb]
```

### Core contract

- one Index Q router per Hkv group；
- shared singleton Kidx head；
- future-only / no-visible block -> `-inf`；
- BlockMax 是目标路径，block mean 只可作为教学反例；
- Index 仍含 `O(N^2)` scan，只是 coefficient 更小。

### Exit / evidence

learner 能 hand-compute tiny case，解释 causal BlockMax / shared Kidx / shape contract，并通过本章 narrow acceptance 与上游 regression。

Delivery：`Midx + visible-block semantics`。

---

## P2-C02 — Canonical Top-k Selection

### Chapter question

> block relevance 如何变成 deterministic、fixed-budget、可供 frozen Main/support 消费的 metadata？

### Data flow

```text
Midx
-> relevance ranking
-> guarantee current-local exactly once
-> enforce total budget k
-> canonicalize valid block IDs
-> ascending valid IDs
-> -1 tail padding
-> valid_count
```

### Core contract

```text
block_ids   [B,N,Hkv,k]
valid_count [B,N,Hkv]
```

要求：

- valid IDs distinct + visible；
- current-local exactly once；
- local 占用总预算 `k`，不是额外 `k+1`；
- valid IDs 使用 canonical ascending storage；
- `-1` 只在 tail padding；
- `valid_count` 与 valid prefix 一致；
- tie behavior deterministic。

### Exit / evidence

覆盖 ordinary Top-k、`k=1`、local 已/未 ranked、early query、ties、padding、future-only block，并通过 frozen support round-trip。

Delivery：`canonical block_ids / valid_count`。

---

## P2-C03 — One-layer Complete MSA Forward

### Chapter question

> 已正确的 Index、Selection、fixed-support Main 是否在一个 attention layer 中连接正确？

### Data flow

```text
x_attn
├-> Main Q/K/V -----------------------------┐
└-> stopgrad(x_attn) -> Index -> Selection  │
                                             v
                                  frozen Phase 1 Main
                                             │
                                             v
                                           O/LSE
                                             │
                                             v
                                            Wo
```

### Core design

- 先 fixed legal selection 作为 control；
- 再切换 real C01 + C02；
- failure 必须能归因到 Index / Selection / Main；
- 不为集成方便重构 frozen Main；
- 只暴露真实消费者需要的 metadata/state。

算法 ledger：

```text
Index ~ Hkv * didx * N^2
Main  ~ 4 * Hq * D * N * k * Bk
```

该 ledger 不是硬件 benchmark。

### Exit / evidence

fixed-selection replay、real selection path、all-visible/dense sanity、O/LSE correctness、上游 regression。关闭：

```text
FORWARD HALF CLOSED
```

详细历史复盘按需读取 `P2_C03_CLOSURE_AND_C04_BRIDGE.md`，不进入默认热上下文。

---

## P2-C04 — Routing KL + Gradient Ownership

### Chapter question

> discrete Top-k/block IDs 不提供直接连续梯度时，如何让 Index 学习，同时保证 routing auxiliary loss 不更新 Main teacher 或 shared backbone？

### Core semantics

```text
same effective support

Main per-Q-head logits
-> softmax per Q head
-> mean probabilities inside each GQA group
-> P_teacher.detach()

Index token logits on same support
-> softmax per Hkv router
-> P_idx

KL(P_teacher || P_idx)
```

不要使用 BlockMax/Midx 作为 student distribution，也不要先跨 Main Q-head 平均 raw logits。

### Gradient ownership

```text
routing KL -> q_idx_proj / k_idx_proj      allowed
routing KL -> Main params                  blocked
routing KL -> x_attn producer/backbone     blocked
```

### Exit / evidence

hand teacher/student/KL、GQA probability aggregation、same-support correctness、reduction sanity、gradient probe、两个 detach fault、lambda-zero control、上游 regression。

Selected-support blind spot 只记录；启动/切换策略属于 C05。

具体代码设计以 active task card 为准。

---

## P2-C05 — Warmup / Sparse Switch / Exact Resume

### Chapter question

> router 初始 support 不可靠时，如何获得足够监督并安全切换到 sparse routing？训练 authority 如何跨 checkpoint 精确恢复？

### Core concerns

- full-support / warmup teacher 与 selected-support training 的关系；
- 最小 mode/state machine；
- optimizer / scheduler / RNG / data cursor / routing mode 的 resume ownership；
- 恢复后行为必须与 uninterrupted run 一致。

这是新的 engineering/state domain；先读现有 checkpoint/resume infrastructure，再设计最小新增状态。

### Exit / evidence

transition trajectory、save/resume trajectory、mode/state exactness、无意外重新 warmup、上游 regression。

---

## P2-C06 — Real-Text MSA Training + Diagnostics (former C07 merged)

### Chapter question

> Can an existing small causal LM train on a ready-made real-text corpus with one or more
> Dense Attention layers replaced by MSA, and maintain reasonable validation loss through
> FULL→SPARSE while Router behavior is measurable?

### Main plan

```text
Tiny Shakespeare char-level corpus
-> reproducible Dense TinyLM baseline
-> replace one selected layer with MSA (single-layer model allowed)
-> LM loss + Routing KL in FULL
-> Router Coverage / Oracle Coverage and paired FULL/SPARSE evaluation
-> C05-controlled FULL warmup → SPARSE
-> Router fault and no-warmup comparison
-> optional multiple MSA layers
-> optional trained Dense checkpoint → MSA transfer/CPT on same small corpus
```

The previous synthetic associative-recall dataset is **optional** as a mechanism stress probe,
not required to unlock C06 training. Coverage retains the GQA per-head-softmax-then-probability-mean
definition, forced-local total-k Oracle, and sparse-active-row reduction.

Former standalone **P2-C07 is retired and merged into C06-F as optional Dense→MSA transfer/CPT**.
Richer WikiText/tokenizer/packing is only considered if a real consumer requires it; not a Gate P2
blocker. Long-term roadmapping belongs to `main:docs/learning/LONG_TERM_ROADMAP.md`.

### Exit evidence

Dense validation-loss baseline; one-layer MSA FULL train/backward and Index update;
hand-checkable Router/Oracle; paired FULL/SPARSE same-checkpoint evaluation; warmup→SPARSE
trajectory; one Router fault; no-warmup comparison; short multi-layer smoke. Transfer/CPT optional.
Training on short text is not proof of long-context routing usefulness or kernel speed.

---

## Data / corpus progression across later phases

数据复杂度随课程目标增加，而不是一次提前建设：

```text
P2-C06（已合并原 C07）
  Tiny Shakespeare 字符级真实文本 + Dense/MSA 训练对照
  + 可选关联检索 stress probe
  + 可选训练后 Dense -> MSA CPT
  目的：真实 LM 训练可用性、Router 诊断与切换正确性

Phase 3
  冻结并复用 P2 数据/fixtures
  目的：Kernel correctness / parity / profiler
  不把 dataset 变化与 backend 变化混在一起

Phase 4
  继续以 synthetic tensor / frozen tiny smoke 为主
  目的：metadata、scheduling、backward、production mapping

Gate 4 后的 A4000 真实训练项目
  FineWeb-Edu / FineWeb-Edu-Dedup 等现代公开预训练语料的受控子集
  例如按 1M~5M -> 10M -> 50M -> 100M+ token 逐级扩大
  目的：真正的小规模 pretraining experiment

更晚的长上下文实验
  PG19 / Project Gutenberg 等长文档语料
  目的：512 / 1K / 2K+ context 下验证 sparse attention 的长程价值
```

原则：数据工程只在出现真实消费者时增加；不要为了课程完整感提前引入 tokenizer、
streaming、cache、复杂 packing 或大规模 corpus 清洗。

---

## Deferred to later phases

Phase 2 不实现：

- Triton/CUDA sparse Main；
- reverse CSR / worklist / packed scheduling；
- custom fused backward；
- online-softmax production tiling；
- multi-CTA / hierarchical combine；
- performance-driven rewrite of transparent References。

这些属于后续 mature execution / production-mapping 阶段，届时应保留 transparent Reference 作为 Oracle 并做 parity。

FlashAttention bridge 已完成的是算法准备，不是上述 deferred implementation 本身；当前没有 Triton/CUDA correctness 或 A4000 performance 证据。