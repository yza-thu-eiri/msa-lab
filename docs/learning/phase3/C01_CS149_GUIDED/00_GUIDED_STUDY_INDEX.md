# P3-C01 · CS149 × MSA 引导式学习入口

> v2.1 课程资料从已提供的原创课程包迁入 GitHub（2026-10-30）。本页是稳定导航；**动态进度仅以 [CURRENT_STATE](../../../course_context/CURRENT_STATE.md) 为准**。章节合同见 [C01 TASK](../../../course_context/courses/phase3/C01/TASK.md)，已完成单元的实际学习难点见 [学习笔记](05_LEARNER_NOTES.md)。

## 学习资料

- [S01–S09 深度机制讲义](02_S01_TO_S09_TEACHING_NOTES.md)：按 CS149 L1–L9 讲解原理、代价、反例和 MSA 迁移。
- [独立思考题与 Checkpoints](03_QUESTION_BANK_AND_CHECKPOINTS.md)：问题先行，不预先公布参考答案。
- [S01 完整教案](04_S01_FULL_LESSON.md)：历史入门材料，**不要求当前重做**。
- [Learner 学习笔记与难点](05_LEARNER_NOTES.md)：按 S 单元记录实际理解、难点和未验证项；不同于预编写的教案。
- **[P3-C01 联合章节总结](06_CHAPTER_REVIEW.md)**：C01 Gate 完成后，把 GPT 理论机制、Codex 本地 GPU 观察与 W07 复习稿接在一起；优先用它恢复知识，不把同一章重新学九遍。
- [CS149 L1–L18 知识覆盖与归属](01_CS149_ALL_18_LECTURES_MAP.md)：后九讲在 P4/P5 阅读或迁移；不是 C01 先修门槛。

## P3-C01 的九个单元

| 单元 | 对应 CS149 | 目标 |
|---|---|---|
| S01 | L1 | 并行动机、Work/Span、速度与效率 |
| S02 | L2–3 | 多核、SIMD、并发执行与不同层次的并行 |
| S03 | L3 | Latency/Bandwidth、延迟隐藏与编程抽象 |
| S04 | L4 | 数据依赖、合法并行变换与 DAG |
| S05 | L5 | 任务粒度、负载均衡、调度开销 |
| S06 | L6 | Locality、Communication、Tiling、Arithmetic Intensity |
| S07 | L7 | GPU Grid/Block/Warp/SM、SIMT、Coalescing、Occupancy、Spilling |
| S08 | L8 | Reduction、Scan、数据竞争、变长输出位置所有权 |
| S09 | L9 | Matmul/Attention、端到端 Performance Ledger、Profiler |

## 进度与笔记分工

真实当前进度只读取 [CURRENT_STATE](../../../course_context/CURRENT_STATE.md)，本索引不重复维护“正在 S08/S09”等动态信息。

- 预先规定**学什么**：课程索引和正式讲义。
- 课堂遇到困难时**怎么讲**：直接调整对话中的图、解释和最小代码，通常不修改课程计划。
- S 单元学完**真正留下什么**：汇总到一份 [学习笔记](05_LEARNER_NOTES.md)，只记录关键模型、个人难点和必要证据，不归档逐轮问答。
- Phase 完成后的长期总结：沿用既有 Phase Summary / Learner Retrospective 结构，提炼重要机制、实际证据与后续脆弱点。

## 教学规则

- 每次推进一个主要机制：先解释模型和实际情境，再要求 learner 给出推导或设计。
- 术语首次出现须解释；不要跳过中间层直接引入大量 GPU 架构名称。
- 用 P1/P2 Reference 和真实 profiler 做验证时，分开已观测事实、演示假设与推测。
- P3-C01 不要求直接写完整 Triton Kernel；C02 才开始。
- 将 [长期知识保持矩阵](../../KNOWLEDGE_RETENTION_MATRIX.md) 的 F06/F07 在自然节点无提示复现；不回退当前章节。
- 课程来源：[Stanford CS149 Fall 2025 官方讲次](https://gfxcourses.stanford.edu/cs149/fall25/lecture/)。文档为原创中文解释，不转载学校讲义原文。
