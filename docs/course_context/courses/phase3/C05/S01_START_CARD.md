# P3-C05 S01 · Kernel Control & Reuse Design

**用途：本节的教学推进设计与独立对话入口。** 动态状态只读 [CURRENT_STATE](../../../CURRENT_STATE.md)；本卡不是进度表。S01 是学习课，先建立主动控制 GPU 执行的知识，再进行 learner-led 复用对照设计。只做机制学习、纸面设计和已有证据阅读，不写目标 Kernel、不启动 GPU 实验或 S02。

## 1. 知识起点与真实增量

按 [C04 HANDOFF](../C04/HANDOFF.md) 和 [Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)，已亲手实现 group-fused Sparse Main、学习过 Program/CTA/Warp、MMA fragment、blocked/mma layout、跨 warp 归约、shared buffer、LDSM、BAR、pipeline 与计量合同。不从 GPU 层级或 Attention 公式重讲；陌生 Kernel 的独立迁移与主动改变 lowering 仍未证。

本节的核心问题不再是“编译结果在做什么”，而是**如果希望执行方式发生某种变化，普通 Triton 有哪些可用手段、它们如何影响编译结果、何处没有控制保证？** 学会控制任务和逻辑计算、影响物理分工、表达数据生命周期与流水线，再将它们作为设计工具用于 GQA 复用，而不是预先把 C05 目标方案教给 learner。

真实锚点：[C04 Kernel](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py) 中 Q 在循环外 `tl.load`，实际代表性编译证据却有循环内 Q 的 LDSM；这不是 Q 每轮从 Global Memory 重读。C04 名义 M16/N16/D64、4 warps、一个 CTA 拥有 (b,q,hkv)，组内行是 Query Heads、每行独立 online state。C04 S05 实测为观察起点，非优化效果证明。编译原文和报告位置见 Handoff。

## 2. 教学主线（coach 主动讲授）

以下 A–D 是有因果联系的知识主题，不是单次回复的范围或考试节点。按 Coaching Protocol 分轮讲授，每次只讲清一个核心机制，按 learner 追问调整深度；已经讲清的部分不重讲。从头启动 A 时，首轮仅讲 C04 的 Q 重复 LDSM 反例及开发者、编译器、硬件的控制权模型；二维 reduction 的任务结构对照从后续回复展开。所有演示均明确区分真实 C04 证据和用于解释控制手段的纸面例子/预测。

| 阶段 | 从什么问题出发 | 必须讲清的新增机制与具体载体 |
|---|---|---|
| A · 控制权与任务结构 | 源码 Q load 在循环外，但循环中仍有 Q LDSM；开发者究竟控制哪一层？ | 仅用 C04 反例快速连接已学的 Program/CTA/Tile；新增重点是将目标物理变化翻译为可操作的源码约束。用独立的二维 reduction 贯穿 A/B：例如每 Program 处理若干完整行 vs 沿归约轴拆分出 partial，展示改变 grid/owner、逻辑 shape、归约边界时，哪些依赖和必要合并确定发生变化，哪些 warp mapping、指令数、Cache/资源需编译实测。提供具体 `tl.program_id`、`tl.arange`、广播、`tl.sum`/`tl.max` 和 Host launch 的局部表达对照，不重讲向量加法或 GPU 基础。只用于独立案例，不预先拆解 GQA 目标设计。 |
| B · Warp 分工与 Layout 的可用控制 | 若要降低跨 warp 交换，普通 Triton 的哪些源码改动能影响布局？ | 继续 A 的二维 reduction 对照，以明确假设的 layout 手推元素归属和局部/跨 warp 归约；再读取 C04 [实际 TTGIR](../../../../../runs/p3_c04_s05_performance/b2_evidence/b2-20261114T074244.575840Z-compile-n8192-k8-main-default-1b077a58/compiled/cache/Z6BMIOC6K2ZTJ2HG5CX2ALQ3L7Y4AYWUIA65XDSTSN5QHMTKEQKA/sparse_main_forward_kernel.ttgir)：`#blocked` 的 `warpsPerCTA=[4,1]`、`#mma` 的 `[1,4]`、`tt.reduce axis=1`、dot operand 与实际 `ttg.convert_layout`。结合实际 `sizePerThread`、`threadsPerWarp`、`order`、MMA fragment 的类型语义解释（不把 blocked 的 tile 算法直接套给 MMA）。主动教授逻辑 tile/轴的表达、`tl.trans`/reshape 等语义变换、`num_warps` 与访存 stride/index 表达如何为 lowering 提供不同约束；是否消除 conversion、Bar 或提高利用率必须看编译和运行证据，不能视为显式 layout 控制。说明怎样从 IR 类型/归约与 operand 追到 PTX/SASS；不要求盲读或给目标优化答案。 |
| C · 数据生命周期与流水线 | 如果我们希望同一 operand 跨循环复用，源码的“只 load 一次”究竟能保证什么？ | 回到 Q/K/V 与 m/l/acc 的真实生命周期；用独立 tiled loop 小例讲 loop-invariant 表达、值的使用点、编译器 layout conversion、register live range、shared/operand 准备、预取与 `num_stages`。区分逻辑 load、物理 Global→Shared 与 Shared→Register，并解释如何通过循环组织和参数影响 lowering、为何可能因 register 压力/occupancy/同步抵消收益。具体 API 以已知版本为准，版本不明只讲可证实原则；不虚构编译结果。 |
| D · 复用与设计决策工具 | 为什么更多数学共享不是更多物理带宽收益？如果改变任务组织，该怎样预判及隔离代价？ | 用与目标实现不同的矩阵/共享数据读入例子，比较逻辑复用、分块冗余、L1/L2 reuse 与 DRAM 实测、有效与物理 MMA 工作量、并行度、占用和同步。把前面控制手段组织成可运用的决策路径：期望变化→可用表达→不变量→物理预测→能证伪的 IR/资源/计时证据。不给 C05 的方案、公式账或实验选择答案。 |

已有机制只为引出下一种主动控制手段而恢复；已掌握的 A 内容可以简短收束或跳过，下一轮再进入 B，不能为了覆盖表格重讲。每阶段的关键增量应有可操作表达、预期物理变化、反例和验证对象；每阶段结尾收敛可迁移的控制手段、适用边界和必要验证；按通用互动内核在有合适关键分岔时默认留一次短预测（允许跳过），不设额外考试节点。开始新的知识时先讲给 learner，不用未知 API 或编译器机制考查他；局部已掌握的内容只恢复必要名词及真实位置。不要把表直接复述成答案；实际展开机制、例子、反事实和对应代码。

## 3. 工程设计演练（必要机制已建立之后）

根据 [TASK](TASK.md) 给出完整语义约束：Q/K/V 输入、canonical support、同组共享选块、独立 O/LSE、固定数学 block_size、因果与尾块 mask、数值合同、baseline 真实配置与证据边界。由 learner 自主提出较低/较高复用组织，而非从 coach 预设的候选中填代码；自主决定 owner、轴映射、读写生命周期、合法覆盖、接口和对照设计。Coach 在实际 blocker 补知识、审查并质疑预测，不预置某种低复用实现或最优 Tile。

设计应给出可证伪的 CTA/工作量/访问/资源/同步与延迟预测，明确哪些可推导、哪些需测；共同收敛最小公平比较、必要 fixture、源码位置/S02 接口，机械 harness 可复用。冻结 C04/Oracle，不以纸面预测宣称优化实测。

## 4. 收口与接续

讲授覆盖 A–D 的关键增量即可进入设计；是否真正独立掌握看实际证据，不以逐段打勾为准。本节结束时记录 learner 提出的设计、预测/反证、实质学习卡点和现有证据边界，在既有 Notes、findings/progress、task_plan 中收口；提供 S02 教学/实践提示。S01 不写目标 Kernel、不运行 GPU、不提前读官方 MSA 实现，不自动激活 S02。

## 5. 独立启动与续学入口

本节教案不保存某次对话的教学停点。实际进展以 CURRENT_STATE、现有 chapter progress/Learner Notes 和 learner 的当次说明恢复，不把“讲过”视为掌握，也不因新开对话重置状态。

**从头学习（仅 learner 明确要求从头讲或尚未开始本节时）**

> 请在 yza-thu-eiri/msa-lab 的当前学习分支读取 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C05/S01_START_CARD 与 TASK，再按需要读 C04 HANDOFF、Learner Notes、基线和真实 TTGIR。现在从 C05-S01 阶段 A 开始实际教学：以 Q 源码循环外 load 但物理 LDSM 循环内重复为入口，快速连接已有知识，用二维 reduction 教会我任务边界、源码控制与物理 lowering 的区别。重点讲真正新增的可用控制手段、具体表达、因果与验证边界。按 Coaching Protocol 分轮讲授，每次只讲清一个核心机制后自然停顿；首轮只讲 C04 反例与控制权模型，我会追问或说继续。先教知识，再由我设计 GQA 对照，不复述任务表，不提前代写方案、不跑 GPU、不跳 S02。从头讲解不重置真实课程进度。

**续学（通常入口）**

> 请恢复 yza-thu-eiri/msa-lab 当前学习分支的 CURRENT_STATE、AGENTS、COACHING_PROTOCOL、C05/S01_START_CARD、TASK 和已有实际学习记录，根据我说明的停点或已归档的学习进度，直接讲当前尚未讲清的机制；不重复已讲清的部分，不无证据假定某阶段已完成。如果停点不确定，先用一句话确认位置或从最近已证节点接续。按 §2 的知识因果链主动教学，先讲会必要控制手段，再让我自主完成 §3 的工程设计。按 Coaching Protocol 每次讲清当前一个核心机制，不一次性展开整个阶段，不复述计划、不强制猜未学知识、不写目标 Kernel、不跑 GPU、不跳 S02。具体续学停点只写于本次提示或实际进度记录，不写入稳定教案。
