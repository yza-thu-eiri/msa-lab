# P3-C01 联合章节总结｜从并行程序到 GPU 实际成本

> **状态与用途**：P3-C01 于 **2026-11-01** 完成原章节 Gate，当前课程状态见 [CURRENT_STATE](../../../course_context/CURRENT_STATE.md)。这份总结把 **GPT 网页中的机制学习**和 **Codex 本地的代码、测量与调试**连接起来，帮助隔月回来时恢复分析方法。它不是第二套 S01–S09 讲义，不代替 [S08–S09 真实学习笔记](05_LEARNER_NOTES.md)、[GPU 证据](../../../../evidence/p3_c01_coalescing_ncu.md) 或 [W07 深度稿（历史形成于 S09/Gate 之前）](https://github.com/yza-thu-eiri/msa-lab/blob/371e5ff0614ab5f90fba251c62a9807a045e1689/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md)。
>
> **读法**：先看下面的机制线和实测反例；只在想复原公式、代码或实验环境时打开对应原文。不把“AI 解释过”或“Codex 运行过”自动写成 learner 已能无提示独立重建，更不把当日 Gate 当跨周记忆测试。

## 1. 本章真正解决了什么问题？

同一个算法，从纸面到 GPU 实际运行，至少要经过四次判断：

1. **能并行多少？** 先看哪些工作互不依赖、哪些必须等待；不把理论下界当必然运行时间。
2. **每个线程具体做什么？** 谁读哪一个数、把结果写给谁、何时要等别人；正确结果不只取决于每个线程自己的公式。
3. **GPU 需要移动多少数据、占用哪些资源？** 同样的逻辑字节量，读地址的组织、缓存复用、寄存器和线程资源可能不同。
4. **到底在哪里变慢？** 要区分整个 Python 调用、CPU 提交与等待、GPU 内单个 kernel、Profiler 中的一次硬件采样；不能把不同范围的时间随意相加或相减。

这四步是一条分析链，**不是四套需要分开背诵的术语**。本章的研究价值在于：能先预测“可能贵在哪里”，然后用正确的测量查明哪些预测成立。

## 2. 把 S01–S09 连成四条可恢复的机制

### A. 并行上限 ≠ 可以安排到机器上的实际速度（S01–S05）

- **总工作量** Work：所有任务的工作成本相加。**最长依赖链** Span：一项必须等上一项结束的最长路径。对 `P` 个理想同速执行单元，`T_P ≥ max(W/P, Span)`；这是**下界**，不是任何调度都能达到的时间。
- 任务不可再拆、任务分配不均、同步/调度成本，都会使真实运行时间高于下界。把任务分细可能改善分配，也可能增加管理成本。
- MSA 中同一个 query 的 Index 部分可以并行算多个 score tile，**但选出最终 block IDs 之后，Main 才能可靠读取相应 K/V**。提前运行 Main 不叫优化，而是改变了依赖关系。

**真实 GPT 学习痕迹（仅有历史检索摘要）**：2026-10-29 的 S01 留有 `W=20`、`Span=10`、4 个处理器、理论下界 10、较粗任务实际 12 的推理和纠正记录；讨论重点是“下界为什么不一定达到”及“改粒度能否减少处理器等待”。来源为 [W08 事件 E048（H 级历史摘要）](https://github.com/yza-thu-eiri/msa-lab/blob/371e5ff0614ab5f90fba251c62a9807a045e1689/docs/knowledge/workstreams/W08/EVENT_LEDGER.md)。**缺完整消息原文**，所以只保留可核的事件范围，不补造具体独立答题全过程；S02–S07 也不据教学讲义推定逐单元答题已经通过。

### B. 算对一行不等于所有线程合起来算对（S07–S08）

- 在 GPU 上，同一个 Block 内线程各有自己的值。一个 Warp 内可以互相读取寄存器；跨 Warp 常需要共享内存。**先确定谁负责写最终结果**，再确定如何通信。
- Reduction 把多个部分结果汇总给指定线程；Scan 则把前面所有元素的总和分配到各个位置，能为变长输出确定互不重叠的写入区间。
- Hillis–Steele Scan 每轮必须统一读取**上一轮**的值，再更新本轮值；若用同一共享数组，读旧值和写新值之间、下一轮开始之前都要做好块内同步。Blelloch 需要先保存各子区间总和，再将前缀向下分发；其 Work 与 Hillis–Steele 不同，**更少加法并不自动更快**。

**真实 GPT 学习痕迹**：S08 笔记记录了把 `partial[warp_id]` 误认为硬件自动提供、误解 `__syncthreads()` 为“同步后同时运行”、对另一个数组做 inclusive→exclusive 右移的依赖误判，以及 Blelloch Down-sweep 中旧左区间和的来源。这些属于**当场学习记录**；代码例和复杂度估算不是实测或独立编写高性能 Scan 的证明。详细过程见 [S08 learner notes](05_LEARNER_NOTES.md) 和 [W07 §1–5](https://github.com/yza-thu-eiri/msa-lab/blob/371e5ff0614ab5f90fba251c62a9807a045e1689/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md)。

### C. 数学计算少，不等于 GPU 真实成本少（S06–S07、S09）

- FLOPs 是数学运算工作量；逻辑 bytes 是程序需要读/写的数据量；**硬件层面的 L1 请求、L2 读取与显存传输**，还受地址排列、缓存和重用影响。三者不互相替代。
- Fusion（把多个 kernel 融合）可以减少中间数据回写和调用开销，但可能增多每线程同时活着的中间量，增加寄存器压力、减少能同时驻留的线程组，甚至使部分数据溢出到较慢存储。不能仅因省掉一次 launch 就断言总体变快。
- 同一个线程有多条互不依赖计算链，是**指令内部的独立性**（ILP）；GPU 可切换多个 Warp 来覆盖等待，是**线程间的独立性**（TLP）。更多 ILP 可能用掉更多寄存器、间接削弱 TLP。比较两种写法要同时看依赖、资源和实际计时。

**真实 GPT 学习痕迹**：S09 笔记记录了你曾问“ILP/TLP 是否只是寄存器用法不同”“编译器和 SM 谁决定寄存器资源”“为什么 CUDA Event 由 CPU 调用却测到 GPU 时间”等问题。纠正之后的模型都在 [S09 learner notes](05_LEARNER_NOTES.md)；不能把同日能跟上讲解自动提升成跨周稳定掌握。

### D. 先说明测的是什么，再讨论为什么快慢（S09）

- 没有正确同步的 Python 计时，可能主要测到了 CPU **发出任务**的时间，不能称为 GPU 已经算完的时间。
- CUDA Event 由 CPU 放入同一 Stream 的任务序列，在 GPU 真正执行到事件时记录设备时间戳。两事件之差适用于它们包围的设备工作段；**不等于若干 kernel 的 self time 机械求和**，中间还可能有空隙。
- Nsight Systems 的时间线主要帮助查 CPU 发射、等待和 GPU 空档；Nsight Compute 深入看单个 kernel 的资源与内存请求。Profiler 可改变执行与缓存条件，因此它的 `duration` 不能与另一组正常 warm-run Event 样本直接混为一个分布。

**贯通 P1 的旧证据**：[P1-C05 GPU facts](../../../../evidence/p1_c05_gpu_facts.md) 记录透明 gathered Reference 的数千个小 kernel、DtoH 和同步；当时“逻辑 QK/PV FLOPs 较少却完整调用非常慢”应被解释为**实现路径和 host-driven 调度问题**，不能说成稀疏注意力的性能定律。采样少、实现类型不同，均须保留限制。

## 3. GPT 理论 → Codex 实践：本章最值得长期保存的一次反例

### 先看实际做了什么

在一份 `32×32` 的 FP32 数据块内，每个 GPU 线程负责**连续写一个输出**，但两种 kernel 的读取地址不同：

```text
连续读取：  y[row, col] = x[row, col]
跨步读取：  y[row, col] = x[col, row]   （相当于块内转置）
```

一个 Warp 有 32 个线程，每个线程读取 4 字节。第一种相邻线程读相邻地址；第二种相邻读地址相距 `32×4=128` 字节。**两种输出本来就不同**，所以必须分别拿自己的正确答案核对，不能要求两个输出数组完全相等。

本地 Codex 的 [findings](../../../course_context/courses/phase3/C01/findings.md) 记录 learner 已参与地址映射推演，进一步澄清了**“两个正确的不同输出”**这一实验合同。脚本由本地工作流完成并有真实运行结果；现有记录**不能证明 learner 独立从零完成整份 CUDA 实现**。

### 再看数学预测与实测哪里不同

设备：**RTX A4000 / SM86**；输入和输出各 128 MiB，`float32`，`block=256`；连续与跨步各取 30 次预热后 Event 样本。

| 层面 | 连续读 | 跨步读 | 这能说明什么 |
|---|---:|---:|---|
| 两个 kernel 自己的输出正确性 | PASS | PASS | 读取语义没错；不是同一输出的真假对比 |
| 每个 L1 全局读取请求触及的 32B sector 数 | **4** | **32** | 跨步请求在 L1 的 sector 数确实放大 **8×** |
| 本次 L1 sector lookup 命中比例 | 0% | **87.5%** | 跨步版后续访问复用前面装入的数据 |
| 实际从 DRAM 读取 | **134.22 MB** | **134.26 MB** | **没有**放大 8× |
| 正常 CUDA Event 中位时间 | **0.688128 ms** | **0.697120 ms** | 跨步约为连续的 **1.0131×**，不是 8× |

**为什么这样？** 跨步版的一次 Warp 请求触及很多分散的 sector，但后续 Warp 又访问到相同数据块内的其他元素，使先前进入 L1 的数据得到利用。因此本次测到的 L1 **请求量**增多，并不意味着每次都需要去 L2 或显存重新读。它只证明**这个 tile 顺序、数据规模、内存系统下**的实际情况；换成 Attention K/V 的布局、换调度或换缓存条件，结论未必相同。

**数据来源与边界**：[A4000 原始样本汇总和 Nsight Compute 指标](../../../../evidence/p3_c01_coalescing_ncu.md)；[CUDA/NVRTC 实验代码](../../../../benchmarks/gpu/coalescing_probe.py)；[可生成独立原始运行目录的脚本](../../../../benchmarks/gpu/run_coalescing_probe.sh)。正式 raw run ID：`20261031_215115_6701`，位于本地 Git 忽略的 `runs/` 中，**当时尚未因该次 Git 推送而自动远程备份**。2026-11-20 dated update：R4 已在固定正式 ref 读到 [该 run 的 event/ncu/status](https://github.com/yza-thu-eiri/msa-lab/tree/30a03c751590f88d86da14ac001e875ecd20dbfd/runs/p3_c01_coalescing/20261031_215115_6701)；并非全量 runs 或 P1 Chrome trace 的远端验证。上述事件是已归档的 Codex 真实实验结果，不是网页推理、GPU 重跑或跨机器复现。

### 为什么没有拿 Profiler 的运行时长去减 CUDA Event？

本次 Nsight Compute 为采集计数器，使用多次 replay 和不同的缓存控制条件；Event 是正常预热下的执行样本。**两者实验边界不同**。Profiler 提供“哪些 sector 实际请求/命中”；Event 提供“正常执行有多长”，二者互相解释，但不应该混为一次可加减的计时。

## 4. 本章 Gate、个人掌握与未来任务，各证明到哪里？

| 项目 | 目前能说什么 | 不能说什么 |
|---|---|---|
| **章节工程 Gate** | 本地记录显示正确性、Event、Nsight Compute 数据已完成复核，learner 确认于 2026-11-01 关闭 | 不代表代码已经达到生产性能 |
| **GPT 理论学习** | S01–S09 按课程覆盖；S08、S09 留有具体当场问题与修正模型，S01 有有限历史事件摘要 | 不冒充 S02–S07 的完整独立答题记录或跨周稳定记忆 |
| **Codex 本地实践** | 学员参与地址/正确性合同，真实 GPU 运行并核对结果；脚本与工具输出有证据索引 | 不把 Codex 的代码、调试和测量自动归属为学员独立实现 |
| **历史原始资产** | Git 有可追溯的总结报告、脚本、数值；本地 run ID 明确 | 2026-11-20 仅指定 C01 run 的 raw 文本得到远端核查；其余 `runs/` / P1 trace 不作全量备份声明 |
| **C02 的预备能力** | 有 Work/Span、线程结果所有权、访存/缓存、成本归因等已讲授与当场实践基础 | 截至 2026-11-01 原 review 当时尚未实现/验证 Triton online softmax 或 Sparse Main，C02 尚未激活；不以该历史截面判断当前掌握 |

## 5. 将来不用重读本章：在这些真实任务里恢复就够了

- **第一次读 Triton tile 代码时**：问“这些线程/程序实例负责写哪个输出，哪些中间结果必须共享”？从 S07/S08 恢复结果归属与同步，而不是重背全部 CUDA 名词。
- **第一次移动 Q/K/V tile 时**：问“相邻线程实际读哪些地址，哪一级数据可以被后续计算复用”？把第 3 节“4 vs 32 但 DRAM 约相同”的反例迁移到**新**访问模式，不能预设能同样命中。
- **第一次建立 online softmax 流程时**：结合 [FlashAttention 既有桥接笔记](../../KNOWLEDGE_RETENTION_MATRIX.md) 的 `FA01`，追踪归一化状态和每个输出行的合并依赖。此前懂得 Scan 并不等于已经完成这一实现。
- **第一次发现 Kernel 比预期慢时**：先明确测量边界；再分清 host 发射/同步、实际设备 kernel、L1 请求、L2/DRAM、寄存器占用与 Warp 等待，找**第一个可以用真实指标验证的猜想**。

以上是**后续自然使用场景**，不是现在必须加考四次，更不要求为了本章重启 W01–W07 归档工程。上述为 2026-11-01 原收口状态 `P3-C01 complete / P3-C02 planned_not_active`；现行进度只读 [CURRENT_STATE](../../../course_context/CURRENT_STATE.md)。

## 6. 原文入口（只读需要的那份）

| 想找的内容 | 一份对应原件 |
|---|---|
| 学什么、各 S 的理论推导 | [课程索引](00_GUIDED_STUDY_INDEX.md) → [S01–S09 讲义](02_S01_TO_S09_TEACHING_NOTES.md) |
| GPT 阶段真实难点与纠正 | [Learner Notes](05_LEARNER_NOTES.md)（S08/S09 有详细记录；S01–S07 不倒填） |
| S08 Reduction/Scan 深推、线程屏障 | [W07 V2 Main（S09 前历史稿）](https://github.com/yza-thu-eiri/msa-lab/blob/371e5ff0614ab5f90fba251c62a9807a045e1689/docs/knowledge/workstreams/W07/V2_MAIN_REVIEW.md) |
| 真正 GPU 测量结果 | [P3-C01 A4000 evidence](../../../../evidence/p3_c01_coalescing_ncu.md) |
| 实验实现和重现入口 | [GPU benchmark README](../../../../benchmarks/gpu/README.md) |
| 阶段闭环、未证事项与 C02 边界 | [C01 HANDOFF](../../../course_context/courses/phase3/C01/HANDOFF.md) |
| 后续必须能自然复用哪些知识 | [长期知识保持矩阵](../../KNOWLEDGE_RETENTION_MATRIX.md) |

> **收口原则**：本章真正需要长期保留的不是 `ncu` 的每个选项，而是“先认清依赖与数据流，再按硬件层次预测成本，用同口径的实测修正预测”的能力。若未来首次接触新 Kernel 时恢复不了这条链，才针对当时的真实失败补学；不因当前 Gate 通过而宣布延迟记忆通过。
