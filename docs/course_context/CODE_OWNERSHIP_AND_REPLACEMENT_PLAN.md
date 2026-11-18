# 代码所有权与渐进替代合同

## Purpose

本文件只负责长期 ownership / promotion / maturity-unlock 规则，不拥有当前 active chapter 状态。动态课程状态始终读取：

```text
docs/course_context/CURRENT_STATE.md
```

## 长期目标

learner 的长期目标是主导 Infra 侧技术设计与 Algorithm–Infra Co-design，而非只会调用现有框架。在 active learner path 中亲自分析、拆解、实现并验证会改变以下语义的核心机制：

```text
model
attention
routing
training state
GPU execution
inference state / KV cache
execution scheduling / distributed state
```

初始 dense seed 与 frozen References 作为稳定 baseline / differential Oracle 保留；完成一次学习练习不等于自动替换 active runtime。

```text
learning completion != automatic promotion
```

promotion 必须由真实主线消费者 + learner 明确确认触发。

## 当前 ownership 类型

### Frozen correctness Oracle

默认只读，除非明确 reopen：

```text
src/msa_lab/contracts/support.py
src/msa_lab/reference/masked_dense.py
src/msa_lab/reference/gathered_sparse.py
src/msa_lab/reference/gathered_sparse_backward.py
```

P2-C01 Index/BlockMax 与 P2-C02 Selection 的语义同样作为后续 routing Oracle 使用；后续章节默认消费其 contract，而不是随意重构。

### Dense seed / learner reconstruction

Foundation dense reconstruction 的目标是亲手搭建并理解 dense core，不是自动替换 active runtime。

```text
seed active baseline
+ learning_scratch learner reconstruction
```

只有真实消费者要求、且 learner 明确同意 promotion 时，才重开替代流程。

### Learner-owned future core

下列类型的核心机制原则上由 learner 理解并拥有：

- MSA integration / routing aux / KL ownership；
- mode / resume / training-state semantics；
- routing task / metric semantics / training main path；
- Index/Main GPU kernels；
- Hybrid Autograd；
- reverse metadata / worklists / GPU backward scheduling；
- incremental inference / paged state / stateful attention；
- request lifecycle / scheduler / task graph / 代表性 runtime；
- distributed computation / state movement 的核心设计与代表性实现。

### Mechanical support

以下辅助代码可由 Codex 更直接维护，前提是不隐藏算法、梯度、状态转换或 execution 语义：

- thin CLI；
- JSONL / manifest；
- repetitive serialization；
- parameterized regression plumbing；
- mechanical fixture/config code。

## Promotion / replacement rule

每个明确启动 promotion 的 core component 都要通过三层证据：

1. learner 能提供 hand case、边界例或独立 semantic Oracle；
2. 保持真实上游/下游 contract，并通过最窄检查与必要稳定回归；
3. 与 seed / frozen Reference 做 differential，或明确记录有意变化的合同边界。

一次只 promotion 一个完整语义组件。未通过证据，不扩大到下一个组件。

测试采用混合 ownership：learner 为新核心机制提供最小可解释 evidence；Codex 可以维护独立 acceptance、参数矩阵和回归脚手架，但不得把 test Oracle 塞入 learner source。

## Learning-surface unlock map

学习面只在对应阶段/task 明确解锁。下面是稳定 roadmap，不代表当前 active 状态：

| Learning surface | Earliest stage |
|---|---|
| dense core reconstruction / source understanding | Foundation Interlude |
| optional dense active-source promotion | 真实消费者 + learner 明确确认 |
| block/support semantics | Phase 1 |
| masked-dense semantic Oracle | Phase 1 |
| gathered sparse Main forward Reference | Phase 1 |
| LSE / gradient properties / fixed-selection manual backward | Phase 1 |
| Index Branch / BlockMax / Top-k / local rule | Phase 2 |
| routing KL / detach / gradient ownership | Phase 2 |
| warmup / sparse switch / exact resume | Phase 2 |
| routing task / diagnostics / multi-layer training | Phase 2 |
| Index BlockMax GPU kernel | Phase 3 |
| group-reuse sparse Main GPU execution | Phase 3 |
| Hybrid Autograd integration | Phase 3 |
| incremental inference / KV cache / paged memory / stateful attention | Phase 4，对应 task 激活后 |
| reverse metadata / worklists / slot/combine | Phase 5-C01 |
| GPU sparse backward / complete training backend | Phase 5-C02/C03 |
| 单卡训练系统与诊断 | Phase 5-C04（独立训练实践可提前，证据抵扣） |
| 请求调度 / streaming / task graph / lowering / 受限 runtime | Phase 6，对应 task 激活后 |
| 分布式训练 / 推理 / 跨设备状态迁移 / co-design | Phase 7，对应 task 激活后；独立已授权真实项目可提前 |

2026-11-18 经 learner 确认修订为 P3–P7 线性主题路线，详见
`docs/learning/AI_INFRA_CURRICULUM.md`。课程规划不授权提前实现 future core；
通用编译器、完整 serving 和 GPU OS 不作为必修实现。

Phase 1 manual backward 是 fixed-selection、透明、数学型 Python Reference。它不会自动解锁 custom autograd、reverse metadata、fused kernel 或 production scheduling。

## Active task requirement

每个新的 learner-owned 核心 task card 应说明：

- learner-owned source / intended edit surface；
- read-only acceptance/evidence；
- semantic boundary；
- completion commands / evidence categories；
- explicitly deferred production concerns。

具体教学节奏由 `docs/learning/COACHING_PROTOCOL.md` 负责，不在这里重复。

## Reference -> mature implementation

```text
semantic freeze != permanent implementation freeze
```

透明 Reference 可以保留低效循环、显式 materialization 或重复计算，以换取可审计性。后续性能阶段应建立独立 mature path 并证明 parity，而不是直接把 Oracle 改造成难读的 production 实现。

## Phase boundary principle

不要在早期文档中预填未来 kernel API 或 scheduling 答案。未来各 Phase 的具体接口必须等真实 task / consumer 出现后，再按 architecture -> data flow -> interface 的设计流程共同确定。
