# MSA 跨阶段机制知识库（试点）

> Karpathy 式 Markdown Wiki 的独立可撤销实验。这里是机制综合层，不是课程、当下进度、Learner Notes 或原始实验结果。资料取自固定历史起点 `be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。

## 机制导航

| 问题 | Wiki 页 |
|---|---|
| 数学 GQA 共享为何不一定减少显存流量？ | [GQA 的物理 IO](gqa-sharing.md) |
| block IDs 为什么不等于真实可读 token？ | [Support 合同](support.md) |
| FLOPs 少为何端到端更慢？ | [执行成本](execution-cost.md) |
| Scan 中 Work/Span 如何转换成时间？ | [Scan 与同步](scan-cost.md) |
| KL/Coverage 是否代表 NTP 表现？ | [Routing 证据层级](routing-evidence.md) |
| NLL 变好而 top-1 变错是什么机制？ | [NLL、Top-1 与 BF16](token-decision-boundaries.md) |
| Index 明明在更新，为什么 KL 仍平台？ | [优化与函数拟合](optimizer-function-gap.md) |
| 同一组参数为什么不同层的 Router 拟合难度差这么多？ | [层位置与 GQA Teacher 混合](layer-position-teacher-mixture.md) |
| 静态差异为什么不等于真实训练病态？ | [稀疏切换与多层传播](sparse-transition-dynamics.md) |

这些知识页互相链接，并用固定 Git commit 引用已存在的来源。原始资料不复制进这里；知识页可以随着新实测修订，但必须保留原有证据边界。

## 操作

1. Ingest：先找已经有的概念页，确认新来源是在补充、修订、反驳还是没有信息增益。
2. Query：针对跨章节问题从知识页恢复因果链，再打开原始来源核实。
3. Lint：按 [Schema](SCHEMA.md) 核查链接、来源、证据等级、过度泛化；用 [评估问题](EVALUATION.md) 与普通 Archive+Review 做对照。

试点不预设 Wiki 优于现有笔记，也不自动导入用户私密会话或更改 CURRENT_STATE。

## 增量来源更新

历史 C06/C07 证据的第一次受控 ingest 记录在 [INGEST_LOG](INGEST_LOG.md)。这里的“生长”既包括创建新机制页，也包括修订旧页，而非统计 Markdown 文件数。
