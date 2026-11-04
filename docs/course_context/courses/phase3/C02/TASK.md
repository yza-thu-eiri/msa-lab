# P3-C02 · 从 Triton Tile 到 Online Softmax Kernel（章节合同）

**状态**：2026-11-01 激活；S01 Program/Tile、S02 Load/Store/Mask、S03 Reduction 与 S04 Dense FA2 Forward correctness 已完成。隔离 `X -> LSE` 仅保留为可选诊断。**S05 与 C02 Gate 尚未完成**。唯一动态状态来源为 [CURRENT_STATE](../../../CURRENT_STATE.md)。
**先修**：[P3-C01 联合章节总结](../../../../learning/phase3/C01_CS149_GUIDED/06_CHAPTER_REVIEW.md)（Gate 已完成）；[长期知识保持矩阵](../../../../learning/KNOWLEDGE_RETENTION_MATRIX.md) 的 F05（LSE）与 FA01（FlashAttention online softmax），只在自然使用点无提示恢复，不为复习退回原章。
**课程范围权威**：[AI Infra 课程 · P3 C02](../../../../learning/AI_INFRA_CURRICULUM.md)。
**S01 术语与硬件模型的固定真源**：[GPU 执行概念图：Kernel / CTA / Block / Warp / Thread / SM / Triton Instance / Tile](../../../../learning/phase3/C02_GPU_EXECUTION_CONCEPT_MAP.md)；基础概念不清时先按对象类型恢复，不再用含糊的“通常一一对应”跳过范围条件。

## Chapter Question

从 `y[i] = f(x[i])` 到完整 Dense Attention Forward：如何让一个 Triton 程序实例拥有一块逻辑数据（tile），在正确处理边界、归约和在线归一化的情况下完成真正 GPU 计算，并读懂编译产物与硬件成本？

**先解释数据与行为，再讲专业名词。** 本章重点是 Triton 的 GPU 编程模型，不是重新抄 P3-C01 CUDA 硬件科普；S04 实现有明确边界的单头 Dense FA2 Forward，不扩成 production FlashAttention 或 MSA 稀疏 Main。

## 学习顺序（逐单元讲解→learner 推导→小步 patch→实测）

| 单元 | 首要机制 | 只需到什么程度 |
|---|---|---|
| **S01 · 为什么 Triton 这样编程？** | 从 GPU→SM、CUDA Grid→CTA/Thread Block→Warp→Thread 的执行关系与同一计算的 CUDA 责任出发，理解 Triton 为什么改用数据块/程序实例表示工作；严格区分逻辑 Tile、CTA、真实线程及编译映射 | **先建立完整的概念因果链**，仅在理解后才转入 `tl.program_id` / `tl.arange` 和实例输出所有权；不能靠算对 offsets 宣称懂执行模型 |
| **S02 · Load/Store/Mask** | 从输出区间推导输入指针偏移，处理非整除尾部，建立独立 correctness Oracle | 亲自完成一个最小 elementwise kernel 的核心寻址与 mask，不交付完整成品 |
| **S03 · Reduction 与执行布局** | tile 内 max/sum 的合并范围、输出所有权；改变 tile/warps 引起的真实资源限制 | 一维或行级小 reduction，含边界与多形状回归 |
| **S04 · 完整最小 Dense FA2 Forward** | 分块 `QK^T`、FP32 `m/l/acc`、跨 tile 重标定、Key Mask、最终 `O=acc/l` 与 LSE | learner 选择直接完成 `Q/K/V -> O,LSE`；隔离 `X -> LSE` 只作为出错时的可选诊断，不是前置关卡 |
| **S05 · IR/PTX、正确性与成本** | 观察编译器如何把 tile/程序实例降到真实 GPU 指令；寄存器、warp、访存与 Event/Profiler 的测量边界 | 在本机不同 tile/num_warps 配置中给出可解释的 correctness、时间与最少一个真实编译/资源观察；无指标则标未验证 |

单元并非刚性文档数量；记录真实困难于章节学习笔记，必要源码及原始 benchmark 归原始实验目录，最后合并一个章节总结。S01 已完成基础机制、learner-run 数值核对和一份真实 TTGIR/PTX 核心路径解释；S02 已完成 learner-owned Tail Mask Kernel、A4000 原始运行与独立 PyTorch Reference 对齐；S03 已完成 learner-owned 两阶段 sum、Host 中间 Tensor/双 Launch 与六形状回归；S04 已完成 learner-owned Dense FA2 Forward、五形状回归与 late-max 在线重标定稳定性验证。现有证据不代表 S05 或 C02 Gate 已完成。

### S04 固定实践合同

初始配置：

```text
Q[32,64] FP16, K[70,64] FP16, V[70,32] FP16
O[32,32] FP16, LSE[32] FP32
BLOCK_M=16, BLOCK_N=32, BLOCK_DK=64, BLOCK_DV=32
grid=(2,), num_warps=4
每个 Program 拥有 16 个候选 Query 行，沿 K/V 行方向处理 3 个 Tile
```

learner 亲自实现 Q/K/V/O 二维寻址、Query/Key Mask、分块 `QK^T`、FP32 `m/l/acc` 在线状态、跨 Tile 重标定、`O=acc/l` 与 LSE 写回。独立 Oracle 使用 PyTorch FP32 Score/Softmax/累加，并显式展示 Score、概率、O 与 LSE。至少验证 70 个 Key 的尾块、数值稳定性和多形状正确性。明确不包含 Backward、Causal、Multi-head/GQA、Dropout、Sparse Index、Tensor Core 极致调优或 production FlashAttention；若完整 Kernel 出错且无法局部定位，才按需使用保留的 `X -> LSE` 隔离脚本。

## 最小实现与 Gate

1. **语义正确**：用已有 PyTorch/Numpy Reference 独立验证 elementwise、reduction 和 S04 Dense FA2 Forward；必须包括维度不能整除 tile 的尾块、稳定 online-softmax、O 与 LSE；避免把 padding 作为真实元素参与统计。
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

## S04 correctness 证据（2026-11-04）

learner-owned Kernel 位于 `runs/p3_c02_dense_fa2_learner/dense_fa2_forward_experiment.py`。它完成 Q/K/V 二维 stride 寻址、Query/Key Mask、逐 K/V Tile 的 QK、FP32 `m/l/acc` 更新、late-max 重标定，以及 O/LSE masked store。当前精度链为 FP16 Q/K/V load、FP32 QK 累加与在线状态、FP16 `P` 参与 PV dot、FP32 `acc`、FP16 O 与 FP32 LSE。

原始 A4000 evidence：

```text
20261104_185832  baseline Q[32,64], K[70,64], V[70,32]
                   O mismatch=0, max abs error=9.4190e-05
                   LSE mismatch=0, max abs error=4.7684e-07
20261104_190559  5 shapes: (1,1), (16,32), (17,33), (32,70), (33,65)
                   all_shape_cases_passed=5；所有 O/LSE mismatch=0
20261104_190945  上述 5 shapes + late-max rescale
                   score maxima -1000 -> 0 -> 1000；最后 Tile 概率质量=1
                   O 全为 3，LSE=1001.791748046875；O/LSE mismatch=0
```

三次 run 的 `exit_code.txt` 均为 0，stdout/stderr 原样保存。它们证明当前合同下的数值正确性、尾部形状和一次强 late-max 重标定；没有证明 backward、causal、multi-head/GQA、任意 DK/DV block、production FlashAttention、性能或最终硬件布局。

## 当前唯一下一动作（2026-11-04，S05 开始前）

先设计 S05 的最小 evidence contract，不立即运行：以已经通过 correctness 的 baseline 为锚点，明确如何保存真实 TTGIR/PTX/编译元信息、资源信息和 warm GPU timing 原始样本；随后只选择一个受控变量（tile 或 `num_warps`）做对照，并在每个配置下继续验证 correctness。learner 应先阅读真实产物、提出观察，再讨论编译布局与性能归因。

停止边界：当前只准备 S05 入口，不采集数据、不修改 Kernel 做优化、不启动 Profiler/C03，也不宣布 C02 Gate 完成。
