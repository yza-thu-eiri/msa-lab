# P3-C02 · 从 Triton Tile 到 Online Softmax Kernel（章节合同）

**状态**：2026-11-01，经 learner 明确同意开始学习而激活；S01 Program/Tile、S02 Load/Store/Mask 与 S03 Reduction 已完成，下一步准备 S04 Online Softmax；**C02 Gate 尚未完成**。唯一动态状态来源为 [CURRENT_STATE](../../../CURRENT_STATE.md)。
**先修**：[P3-C01 联合章节总结](../../../../learning/phase3/C01_CS149_GUIDED/06_CHAPTER_REVIEW.md)（Gate 已完成）；[长期知识保持矩阵](../../../../learning/KNOWLEDGE_RETENTION_MATRIX.md) 的 F05（LSE）与 FA01（FlashAttention online softmax），只在自然使用点无提示恢复，不为复习退回原章。
**课程范围权威**：[AI Infra 课程 · P3 C02](../../../../learning/AI_INFRA_CURRICULUM.md)。
**S01 术语与硬件模型的固定真源**：[GPU 执行概念图：Kernel / CTA / Block / Warp / Thread / SM / Triton Instance / Tile](../../../../learning/phase3/C02_GPU_EXECUTION_CONCEPT_MAP.md)；基础概念不清时先按对象类型恢复，不再用含糊的“通常一一对应”跳过范围条件。

## Chapter Question

从 `y[i] = f(x[i])` 到 `softmax(x)`：如何让一个 Triton 程序实例拥有一块逻辑数据（tile），在正确处理边界、归约和在线归一化的情况下完成真正 GPU 计算，并读懂编译产物与硬件成本？

**先解释数据与行为，再讲专业名词。** 本章重点是 Triton 的 GPU 编程模型，不是重新抄 P3-C01 CUDA 硬件科普，也不直接编写完整 FlashAttention / MSA 稀疏 Main。

## 学习顺序（逐单元讲解→learner 推导→小步 patch→实测）

| 单元 | 首要机制 | 只需到什么程度 |
|---|---|---|
| **S01 · 为什么 Triton 这样编程？** | 从 GPU→SM、CUDA Grid→CTA/Thread Block→Warp→Thread 的执行关系与同一计算的 CUDA 责任出发，理解 Triton 为什么改用数据块/程序实例表示工作；严格区分逻辑 Tile、CTA、真实线程及编译映射 | **先建立完整的概念因果链**，仅在理解后才转入 `tl.program_id` / `tl.arange` 和实例输出所有权；不能靠算对 offsets 宣称懂执行模型 |
| **S02 · Load/Store/Mask** | 从输出区间推导输入指针偏移，处理非整除尾部，建立独立 correctness Oracle | 亲自完成一个最小 elementwise kernel 的核心寻址与 mask，不交付完整成品 |
| **S03 · Reduction 与执行布局** | tile 内 max/sum 的合并范围、输出所有权；改变 tile/warps 引起的真实资源限制 | 一维或行级小 reduction，含边界与多形状回归 |
| **S04 · Online Softmax** | FP32 稳定的 `m/l` 状态，跨 tile 合并、重标定、mask 与 LSE 的角色 | 一个小型分段 online-softmax GPU 路径与 PyTorch reference 数值对齐；不写完整 attention |
| **S05 · IR/PTX、正确性与成本** | 观察编译器如何把 tile/程序实例降到真实 GPU 指令；寄存器、warp、访存与 Event/Profiler 的测量边界 | 在本机不同 tile/num_warps 配置中给出可解释的 correctness、时间与最少一个真实编译/资源观察；无指标则标未验证 |

单元并非刚性五份新文档；记录真实困难于章节学习笔记，必要源码及原始 benchmark 归原始实验目录，最后合并一个章节总结。S01 已完成基础机制、learner-run 数值核对和一份真实 TTGIR/PTX 核心路径解释；S02 已完成 learner-owned Tail Mask Kernel、A4000 原始运行与独立 PyTorch Reference 对齐；S03 已完成 learner-owned 两阶段 sum、Host 中间 Tensor/双 Launch 与六形状回归。现有证据不代表 S04/S05 或 C02 Gate 已完成。

## 最小实现与 Gate

1. **语义正确**：用已有 PyTorch/Numpy Reference 独立验证 elementwise、reduction 和分段 online-softmax；必须包括 `N` 不能整除 tile 的尾块、极端 logits 和 mask；避免把 padding 作为真实元素参与统计。
2. **数据所有权解释**：learner 能给出 `program_id × tile` 到每个输出/中间状态的映射，并说明哪些值归一个程序实例、哪些需要跨实例归并。区分逻辑 tile 与实际线程/warp 布局。
3. **编译解释**：至少读一段真实生成 IR/PTX 或编译元信息，解释其中一个与访问/资源/执行布局有关的观察；不能由源码的向量表达式自行声称硬件如何安排每个 lane。
4. **性能证据**：本机 RTX A4000 的正确性与至少一组有预热、可追溯的 CUDA Event/等效设备时间测量；对比 tile/warp 配置，记录真实版本、GPU、输入、计时边界与原始样本。没有测到的数据、没有观察到的 IR/寄存器不能写为已证。
5. **学习归因**：Codex 支持环境/测试/脚手架，learner 必须实际参与核心寻址、归约/在线状态和性能归因设计；API 不记得只查文档，不当作机制失败。C02 Gate 须本地证据加 learner 确认后才能关闭并解锁 C03。

## 工程边界与分工

- **网页 GPT**：从 C01 GPU 模型桥接到 Triton tile、数学与状态推演、未见输入的小问题；不直接给全部最终实现。
- **本地 Codex**：在确认 `learn/phase3` 与工作区安全后，提供可理解的最小脚手架、逐步操作命令、失败定位；**由 learner 本人运行 GPU/编译观测并先看真实原始输出**。Codex 不代跑本轮实验，不覆盖 learner-owned 源码，不因开始 C02 就替 learner 写完整个练习。
- Phase1 correctness Reference / P2 Index/Selection/Main 合同保持冻结；P3-C03/C04/C05/C06 不抢跑。
- 优先使用现有 `.venv`；**先检测 Triton 包、torch、A4000 驱动的实际情况**，无安装授权时不擅自升级 torch/CUDA/driver/toolkit。既有 ncu 仅按权限与条件复用。
- 资料优先官方 [Triton Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)、[Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) 与 [API](https://triton-lang.org/main/python-api/triton.language.html)；参考它们的**编程模型**，不按网页样例机械复制最终作业。

## 当前唯一下一动作（2026-11-01，S04 Online Softmax 准备）

**已完成的输入事实**：learner 已亲自完成并运行 S01 `partial_sum`、S02 Tail Mask 与 S03 两阶段 sum。S03 第一阶段让每个 Program 写独立 `partial[pid]`，第二阶段由一个 Program 按 `num_partials` Mask 并归约；`N=1/256/257/300/512/513` 的 A4000 raw run 均与独立 PyTorch Reference 对齐。详细代码、真实卡点、原始路径与未证边界见 [C02 learner notes](../../../../learning/phase3/C02_LEARNER_NOTES.md)。这不证明多轮归约、max、性能、Online Softmax 或 S05 Gate。

**下一轮入口**：先不写 Kernel，从一小段 logits 的稳定 softmax 数学与状态所有权开始：

1. 明确普通 softmax 为什么需要减去最大值，以及整段计算真正需要保留哪些标量状态。
2. 把 logits 分成两段，手推第二段出现更大最大值时，第一段已经累计的指数和为什么必须重标定。
3. 明确每段的局部最大值、局部指数和、跨段合并公式、尾部 mask 单位元与最终输出/归一化所需数据。
4. 上述语义确认后，再共同设计 learner-owned 最小 Online Softmax 实验与独立 PyTorch Reference；不提前交付完整实现。

**停止条件**：下一轮只进入 S04 数学、Tensor/状态与接口设计；不自动运行 GPU，不进入 benchmark、Profiler、S05 Gate 或 C03。
