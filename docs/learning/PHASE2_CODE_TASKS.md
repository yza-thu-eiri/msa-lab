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

## P2-C06 — Tiny Routing Training + Diagnostics

### Chapter question

> routing 机制在一个已知远程依赖、可诊断的小任务上是否真的学会了，而不是仅仅 loss 可计算？

### Current minimal evidence spine

C06 先验证 Router 是否保留 Full Main 真正关注的 attention mass，不提前堆 metric catalog。

对每个 `[B, query, Hkv]` row：

```text
Full Main causal attention probability
-> G 个 Main Q heads 在 probability 空间平均
-> token probability 按 block 求和
-> block attention mass
```

首要诊断量：

```text
Router Coverage
= 实际 sparse block_ids 覆盖的 Full Main attention mass

Oracle Coverage
= 在相同 total-k + current-local 必选约束下，
  用 Full Main block mass 能达到的最大 coverage

Router Efficiency
= Router Coverage / Oracle Coverage
```

其中 Full causal probability 已自然把未来 token 置 0；Coverage 作为 scalar diagnostic
不复制 C02 的固定长度 metadata machinery。early query 中可见 block 少于 k 时，只使用真实
可见 block。Oracle 与 Router 必须遵守相同的 local 必选和总预算 k 规则。

这些量同时承担参数/任务诊断：

- Oracle 高、Router 低：routing learning 是主要问题；
- Oracle 高、Router 高：当前 sparse budget 与 Router 都合理；
- Oracle 低、Router 接近 Oracle：优先检查 `k / block_size / task`，而不是继续训练 Router。

Block Recall /论文式 Score Recall 可在需要解释“命中了哪些 block”时补充，但不是 C06
起步 blocker。

### Task/data scope

C06 的主任务保持**可诊断 synthetic task**：必须同时具有可预测结构、明确远程依赖和已知
relevant block。它用于隔离“Router 会不会学”这个机制问题。

现有 increment task 只适合作为 trainer sanity，因为 next-token 规律可由当前/local token
解决，不能作为 routing-learning 主证据。

真实自然语言只作为 C06 尾部可选 smoke，不替代 synthetic diagnostic task；若引入真实
语料需要明显的 tokenizer / packing / dataset 工程，则整体后移到 C07。

### Progression

```text
coverage/oracle contract
-> synthetic task sanity
-> tiny overfit
-> one-layer routing training
-> low-frequency Full Main diagnostic during sparse training
-> problem-driven deeper diagnostics only when needed
-> one controlled fault
-> one controlled comparison
-> multi-layer promotion
```

### Core evidence

至少区分：

- task learnability；
- Router Coverage / Oracle Coverage；
- support/selection behavior；
- gradient/update ownership；
- state/resume；
- fault/comparison evidence。

指标必须问题驱动，不提前堆 catalog。

---

## GATE-P2

Gate P2 证明的是 learned-routing training system 的语义与训练闭环可信，不证明 production kernel 性能。

核心 bundle 应覆盖：

```text
Index semantics
+ canonical selection
+ one-layer sparse forward
+ KL / gradient ownership
+ warmup / switch / resume
+ tiny routing learning evidence
+ upstream regression
```

同时保留 compact experiment manifest：config / seed / mode / checkpoint / key metrics。

---

## P2-C07 — Dense -> MSA Transfer / CPT（可选）

只有 Gate P2 后、且真实应用需要时再进入。

问题：

> 如何把已验证 router/sparse path 加到已有 dense model，并观察切换后的恢复与稳定性？

它不是 Gate P2 blocker。

如果进入 C07，这里是**第一次正式引入真实文本数据管线**的合理位置：

```text
WikiText-103（或同级小型公开语料）
-> 现成 tokenizer（默认优先复用成熟 tokenizer，不在此自训）
-> token stream / sequence packing
-> train/eval split
-> Dense checkpoint -> MSA continued pretraining
```

C07 的目标是验证真实文本上的 transfer/CPT 语义，不在这里扩大到大规模 corpus 工程。

---

## Data / corpus progression across later phases

数据复杂度随课程目标增加，而不是一次提前建设：

```text
P2-C06
  可诊断 synthetic task
  + 可选极小真实语料 smoke
  目的：隔离 routing learning correctness

P2-C07（可选）
  WikiText-103 等小型真实语料
  + tokenizer / token stream / packing
  目的：第一次真实 Dense -> MSA CPT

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