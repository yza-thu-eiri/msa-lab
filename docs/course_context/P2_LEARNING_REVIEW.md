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
| 功能影响 | KL、Coverage、support 改变、logit 和 NTP 分属不同因果层级 | KL plateau ≠ 模型任务必然失败 | [Router playbook](../learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md) |
| 两层系统与公平实验 | FF/SF/FS/SS 是同权重模型的不同 execution states；评价策略时统一比较预算和终态 | 用单步节省替代 time-to-final-convergence | [C07 findings](courses/phase2/C07/findings.md) |

## Router 调查与两层切换：优先恢复的四个判断

这部分已经按**七个决策问题**从大规模原始调查材料核对，详细数值、假设竞争和适用范围见 [P2-C06/C07 决策索引](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)。这里只保留需要你未来能重新解释的机制：

1. **参数更新 ≠ 函数拟合**：Index 有梯度、optimizer 更新，冻结 Main 后也仍出现 full-pool KL 平台；固定小样本可更好拟合，不能直接得出“`didx=16` 是唯一根因”。
2. **代理指标 ≠ 任务后果**：Sparse support 丢失概率质量并影响 logits，但 token NLL 读取 `Δlogsumexp − Δtarget_logit`；对 83,616 个 token 的历史单层数据，4.73% 的 top-1 更换不等于同等程度的 accuracy 净下降。
3. **结构保护 ≠ 当前任务最优**：forced-local 主要防止 block boundary 的 recency hole；与 unforced 相比，这次冻结模型的平均 Coverage、NTP 反而略差。mass-Oracle 也不等于 NTP Oracle。
4. **端点漂移 ≠ 时序震荡；短期扰动 ≠ 长期病态**：真正切换要保留共同 checkpoint/optimizer/RNG/data cursor。C06 的 100-step 对照未见 sparse feedback 放大 ABA；C07 的两层 population 观察也未见广泛 downstream support 级联。但两层不证明深层。

**真实 learner 的历史修正**：两层是同一个双路径 MSA 模型的 FF/SF/FS/SS 状态；切换策略应比较**同质量目标下累计 compute/time-to-convergence**，而不是只比较第一次或第二次切换的 spike。需要跨日保持时，优先要求对新的实验独立设计一个控制变量对照，而不是背诵 C06/C07 的所有小数。

## 下次怎么复习

- **P3-C03 Index Kernel**：先无提示画 `[B,N,Hkv,Nb]` 的来源、causal -inf、local/top-k 的不变量。
- **P3-C04 Sparse Main**：解释 `block_ids → effective support → gather K/V → O/LSE`，以及为什么独立 Oracle 仍重要。
- **P3-C06 Hybrid Gradient**：先回想 Routing-KL 的两个 detach、mode/state 与 independent gradient ownership。
- **P4 Worklist**：联系 `support metadata` 与真实任务调度；数学上支持集小不代表物理开销小。

## 掌握证据的边界

P2 Gate 已有技术测试/训练/两层干预证据，见 [Gate P2 handoff](courses/phase2/GATE_P2/HANDOFF.md)，但**没有系统的跨周无提示保持证据**。本页仅帮助恢复。具体知识重要性与再提取时机由 [知识保持矩阵](../learning/KNOWLEDGE_RETENTION_MATRIX.md) 管理。

Archive 资料不删改：包括 `courses/phase2/C04–C07/{findings,progress}.md`、`PYTORCH_PHASE2_NOTES.md` 以及 Router 调查笔记。
