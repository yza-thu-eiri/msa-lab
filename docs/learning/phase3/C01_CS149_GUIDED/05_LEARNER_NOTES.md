# P3-C01 学习笔记与难点总结

> 这里是**学完一个 Study Unit 后的学习成果与难点记录**，不是预先发放的标准讲义、课程任务书或逐轮聊天日志。
> 内容依据当时网页端解释/反馈整理；“理解了”只指当场能跟上机制，**不等于独立编码、GPU 实测或跨周无提示保持已经证明**。
> 正式知识范围见 [课程索引](00_GUIDED_STUDY_INDEX.md)，系统讲解见 [教学讲义](02_S01_TO_S09_TEACHING_NOTES.md)。Phase 结束时再依已有 `PHASE1_SUMMARY` 与 `PHASE1_LEARNING_RETROSPECTIVE` 的方式，提炼稳定机制和长期脆弱点，而不是复制这里的每一行。

## P3-C01 简明复习入口（截至 2026-10-30）

> 下表来自可恢复的 **GPT 项目历史对话摘要/学习过程**，而非教材目录；它不等于有可移植的原始对话 URL，也不能证明无提示的跨周掌握。详细正文与代码见本文件 S08 章节和正式讲义。

| 范围 | 对话中出现的 learner 实际行为 / 难点 | 当前合理判断 |
|---|---|---|
| Work/Span 与并行效率 | 曾计算 W=20、Span=10、4 处理器理论下界 10、实际 12；能意识到理论下界不等于真实时间 | 当场参与推导；调度/通信等额外开销仍需在具体 case 解释 |
| 任务粒度 | 对 4.4→3.3→3.6 的时间对照指出存在 sweet spot，继续拆分会放大调度成本 | 已有有效的概念应用证据；长期保持未测 |
| Latency hiding 与 GPU 抽象 | 回答过利用率/等待重叠题目，随后明确表示不理解 SM、Warp、SIMT 的层级关系 | **真实学习难点**：必须从硬件执行层级建立心智模型，不可直接跳到 occupancy 性能结论 |
| Occupancy / spilling | 后续尝试用 SM 实际利用率解释性能，并讨论线程/寄存器压力/spill 的权衡 | 概念已讨论，不等于 profiler 独立归因熟练 |
| 其余 S02/S04/S06/S07 项目 | 讲义中覆盖 SIMD、依赖 DAG、tiling、coalescing 等；缺少逐点可核验的 learner 独立推导记录 | **只标历史覆盖，不能自动写“掌握”** |
| S08 Reduction/Scan | 同步与共享内存所有权、Upsweep/Downsweep、算法时间拆账出现实际困难并经解释 | 本页下文留完整机制和难点；数值系数属于教学假设，不是 A4000 实测 |
| S09 | 按 `CURRENT_STATE` 为下一教学单元 | 未开始，不提前生成总结 |

**回查与下一次使用**：课程内容见 [正式讲义](02_S01_TO_S09_TEACHING_NOTES.md)；独立算法与测量任务遵循 [C01 TASK](../../../course_context/courses/phase3/C01/TASK.md)；不要在知识整理分支更新课程状态。后续进入 S09 前，优先让 learner 自己解释一条真实性能成本链，再针对欠缺部分讲解。

## S08 · 最小复习卡（2026-10-30）

**核心模型**：Warp 内的 Shuffle 在 Thread 私有寄存器间交换值；Block 内利用显式声明的 `__shared__ partial[]` 和所有线程共同参与的 Barrier 合并跨 Warp 结果。Barrier 保护的是特定阶段的读写先后与可见性，**不是要求所有 Thread 在屏障之后同时开始执行**。

**Scan 机制**：counts `[2,0,3,1]` 的 Exclusive Scan 为 `[0,2,2,5]`，用于分配互不冲突的写入区间。Hillis–Steele 逐轮从前序偏移读旧值；Blelloch 先保留区间和，再用 `P(right)=P(parent)+Σ(left)` 传播前缀。这里的 `Σ(left)` 是 Up-sweep 旧左兄弟区间和，而不是左子节点的当前前缀。

**本次真实卡点**：`partial[warp_id]` 的所有权与数组来源、`__syncthreads()` 的真正含义、Inclusive→Exclusive 是否存在原地覆盖、Blelloch 的信息沿同一棵树如何传递，以及为何只比较 Work/Span 不足以决定 GPU 延迟。

**成本判断**：先列 `launch / IO / Barrier / round / arithmetic` 再给假设参数计算；本次 1024 元素比较中的 µs/ns 数值是**教学假设，非 A4000/A6000 实测**。真正拐点要看通信实现和同条件计时。

**证据边界**：当场机制已讨论并得到 learner 理解反馈；尚未完成独立高性能 Kernel 构造、GPU 对照测试和跨周无提示保持。

[完整 S08 留档](06_S08_DISCUSSION_ARCHIVE.md) · [正式机制讲义](02_S01_TO_S09_TEACHING_NOTES.md)

