# P3-C01 · 并行计算与 GPU 执行（章节合同）

**branch:** `learn/phase3`  
**current progress authority:** [CURRENT_STATE](../../../CURRENT_STATE.md)  
**formal curriculum:** [S01–S09 课程索引](../../../../learning/phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md)  
**teaching reference:** [S01–S09 机制讲义](../../../../learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md)  
**learner-specific summary:** [C01 学习笔记](../../../../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)

## Chapter Question

如何把并行算法中的工作量、依赖、数据所有权和访存行为映射到 GPU 执行，并通过正确的测量证据分析成本？

## 学习范围与深度

- **S01–S05（并行基础）**：Work/Span、Amdahl、延迟隐藏、算法依赖、粒度与调度。
- **S06–S07（GPU 基础）**：Locality、Tiling、FLOPs/bytes/AI、Grid/Block/Warp/SM、Coalescing、Occupancy、Spilling。
- **S08（并行原语）**：Reduction / Scan 的线程与结果所有权、Shuffle / Shared Memory / Barrier、Work/Span 和时间组成。
- **S09（性能闭环）**：Matmul/Attention 与完整执行链路的分层成本账本、Profiler 和测量边界。

本章要求能解释原理、独立追踪简短 CUDA 代码、判断读写竞争并提出可验证的成本假设。**不要求从零开发完整高性能 CUDA/Triton Scan Kernel**；系统的 Kernel 实现/编译产物属于 C02 以后。

## 最小实证与退出条件

1. **算法和正确性**：能解释 Work/Span、Warp/Block 内结果传递、同步范围、write ownership，以及 Reduction/Scan 的代码行为。
2. **性能模型**：能拆分算术量、数据移动、同步/启动、资源并发成本，区分理论估计、假设参数与设备观测。
3. **GPU 观察**：复用既有 Reference trace，完成至少一次连续与跨步访存对照，用 CUDA Event / Profiler 区分 host/device 时间与证据边界。
4. **学习保持**：按已有知识矩阵在自然消费者处进行无提示恢复；本章对话理解不等于跨周长期记忆验收。

只有真实证据完成并经 learner 确认，才关闭本章/进入 C02；不得把未运行的实验写成已通过。

## 文档职责

- **本文件**：固定章节问题、知识范围、验收和边界；不记课堂问答、例子、临时授课顺序。
- **正式讲义**：讲授机制、代表例子与正确性/成本模型；仅在发现实质性知识缺失或错误时修订。
- **学习笔记**：每完成一个 Study Unit，总结掌握的机制、实际难点、修正后的理解、必要代码锚点和待验证项；不伪称延迟记忆已稳定。
- **CURRENT_STATE**：只记录当前 Chapter/Study Unit 与重要阻塞，不追踪每一轮解释。
- **历史代码/实验证据**：继续由各自已有的报告、trace、提交和 Gate 记录承担，不复制到学习笔记。
