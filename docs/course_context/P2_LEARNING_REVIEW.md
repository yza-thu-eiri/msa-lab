# Phase 2 · 学习复习入口（不是新课程）

> 仅提炼已经有来源支持的历史知识。**P2 Gate 已通过≠当前无需提示就能重建**。原始实验、代码和调查过程仍在原文件中，本页适合在 P3/P4 再使用 P2 机制时先读。

## 跨章节机制地图

```text
Qidx/Kidx → token relevance → causal BlockMax (C01)
→ local-aware top-k / valid_count / canonical block_ids (C02)
→ effective causal support → Main O/LSE (C03)
→ teacher/student same support + Routing-KL gradient ownership (C04)
→ FULL/SPARSE policy + exact resume (C05)
→ Router 学习与真实 NTP 后果 (C06)
→ FF/SF/FS/SS 多层传播与切换策略 (C07)
```

## 按机制恢复，而不是从头读七章

| 核心机制 | 一句话恢复模型 | 曾出现/容易出现的错误 | 详见 |
|---|---|---|---|
| Index score | Qidx 随 Hkv group，Kidx 单一 head 广播；先合法 causal token score，后 BlockMax | Kidx 的 singleton 不等于 Main K/V head 只剩一个 | [C01 task](../learning/P2_C01_INDEX_BLOCKMAX_TASK.md) / [API notes](../learning/PYTORCH_PHASE2_NOTES.md) |
| Canonical Top-k | local 占总预算 k；ranking 决定选谁，block ID 升序决定存储合同；-1 是无效尾部 | 把 -1 直接参与升序，或认为 local 额外增加一个名额 | [C02 task](../learning/P2_C02_SELECTION_DESIGN_TASK.md) |
| MSA module integration | 参数归 Module，Tensor/metadata 归一次 forward；Index 和 Main 在 block_ids 合流 | 写了三个正确 helper，但说不清公开接口和消费者 | [C03 closure](../learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md) |
| Routing-KL | Teacher/Student 在相同有效 support 上比概率，detach 约束梯度流向 Index | 单看 KL 标量，不追踪 teacher 和输入 ownership | [C04 findings](courses/phase2/C04/findings.md) |
| FULL/SPARSE 与 resume | mode 是 execution control，切换 authority 是完成的 global_step；resume 需要 RNG/optimizer/data cursor | 错把 mode 作为待训练或额外持久参数 | [C05 findings](courses/phase2/C05/findings.md) |
| 功能影响 | KL、Coverage、support 改变、logit 和 NTP 分属不同因果层级 | KL plateau ≠ 模型任务必然失败 | [Router 阅读版](../learning/MSA_ROUTER_REVIEW_GUIDE.md) |
| 两层系统与公平实验 | FF/SF/FS/SS 是同权重模型的不同 execution states；评价策略时统一比较预算和终态 | 用单步节省替代 time-to-final-convergence | [C07 findings](courses/phase2/C07/findings.md) |

## Router 专题：统一使用原有阅读版

这部分原本就有一份完整、成熟的 [MSA Router 调查阅读版](../learning/MSA_ROUTER_REVIEW_GUIDE.md)，已按四个问题、术语、关键实验、结论边界和 30 秒记忆卡组织。**它才是 C06/C07 的首选复习正文**；本页只做 P2 全局知识导航，不另造一份相同教材。

- 想快速恢复 Router 结论：读 **Router 阅读版**。
- 需要重建“竞争假设如何被实验淘汰”：读 [七案决策证据索引](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)，再查 [Router 查账版](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md)。
- 需要逐 token 解释 NLL / top-1 的反直觉例子：读 [Wiki 的概率与离散判定机制](../knowledge/pilot/token-decision-boundaries.md)。
- 需要核对历史 run 的可访问性：读 [实验产物清单](P2_EXPERIMENT_ARTIFACT_AVAILABILITY.md)。目前 GitHub 未跟踪其中 32 个 `runs/` 引用，不代表本地不存在。

## 下次怎么复习

- **P3-C03 Index Kernel**：先无提示画 `[B,N,Hkv,Nb]` 的来源、causal -inf、local/top-k 的不变量。
- **P3-C04 Sparse Main**：解释 `block_ids → effective support → gather K/V → O/LSE`，以及为什么独立 Oracle 仍重要。
- **P3-C06 Hybrid Gradient**：先回想 Routing-KL 的两个 detach、mode/state 与 independent gradient ownership。
- **P4 Worklist**：联系 `support metadata` 与真实任务调度；数学上支持集小不代表物理开销小。

## 掌握证据的边界

P2 Gate 已有技术测试/训练/两层干预证据，见 [Gate P2 handoff](courses/phase2/GATE_P2/HANDOFF.md)，但**没有系统的跨周无提示保持证据**。本页仅帮助恢复。具体知识重要性与再提取时机由 [知识保持矩阵](../learning/KNOWLEDGE_RETENTION_MATRIX.md) 管理。

Archive 资料不删改：包括 `courses/phase2/C04–C07/{findings,progress}.md`、`PYTORCH_PHASE2_NOTES.md` 以及 Router 调查笔记。
