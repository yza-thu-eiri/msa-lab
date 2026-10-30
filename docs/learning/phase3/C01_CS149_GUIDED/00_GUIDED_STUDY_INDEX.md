# P3-C01 · CS149 × MSA 引导式学习入口

> v2.1 课程资料从已提供的原创课程包迁入 GitHub（2026-10-30）。本页是稳定导航；**动态进度仅以 [CURRENT_STATE](../../../course_context/CURRENT_STATE.md) 为准**，实际对话 checkpoint 见 [C01 TASK](../../../course_context/courses/phase3/C01/TASK.md)。

## 学习资料

- [S01–S09 深度机制讲义](02_S01_TO_S09_TEACHING_NOTES.md)：按 CS149 L1–L9 讲解原理、代价、反例和 MSA 迁移。
- [独立思考题与 Checkpoints](03_QUESTION_BANK_AND_CHECKPOINTS.md)：问题先行，不预先公布参考答案。
- [S01 完整教案](04_S01_FULL_LESSON.md)：历史入门材料，**不要求当前重做**。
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
| **S08（当前）** | L8 | **Reduction、Scan、数据竞争、变长输出位置所有权** |
| S09 | L9 | Matmul/Attention、端到端 Performance Ledger、Profiler |

## 当前进度边界

用户已在网页端推导 S01–S07 的大量核心机制，最近已完成对 Register/Shared Memory、Block/Warp、Tile 复用、occupancy 与 spill 的诊断讨论；**下一自然学习点为 S08 Reduction/Scan 的正确性与并行映射**。不从 S01 重教，也不把当日练习判定为延迟保持成功。S09 与 C01 的真实 GPU 性能/访存实验尚未完成。

## 教学规则

- 每次推进一个主要机制：先解释模型和实际情境，再要求 learner 给出推导或设计。
- 术语首次出现须解释；不要跳过中间层直接引入大量 GPU 架构名称。
- 用 P1/P2 Reference 和真实 profiler 做验证时，分开已观测事实、演示假设与推测。
- P3-C01 不要求直接写完整 Triton Kernel；C02 才开始。
- 将 [长期知识保持矩阵](../../KNOWLEDGE_RETENTION_MATRIX.md) 的 F06/F07 在自然节点无提示复现；不回退当前章节。
- 课程来源：[Stanford CS149 Fall 2025 官方讲次](https://gfxcourses.stanford.edu/cs149/fall25/lecture/)。文档为原创中文解释，不转载学校讲义原文。
