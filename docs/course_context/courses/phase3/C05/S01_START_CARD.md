# P3-C05 S01 · Kernel Control & Reuse Design

**用途：本节的教学推进设计与独立对话入口。** 动态状态只读 [CURRENT_STATE](../../../CURRENT_STATE.md)；本卡不是进度表。S01 是学习课，先建立主动控制 GPU 执行的知识，再进行 learner-led 复用对照设计。只做机制学习、纸面设计和已有证据阅读，不写目标 Kernel、不启动 GPU 实验或 S02。

## 1. 知识起点与真实增量

按 [C04 HANDOFF](../C04/HANDOFF.md) 和 [Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)，已亲手实现 group-fused Sparse Main、学习过 Program/CTA/Warp、MMA fragment、blocked/mma layout、跨 warp 归约、shared buffer、LDSM、BAR、pipeline 与计量合同。不从 GPU 层级或 Attention 公式重讲。新的缺口是：把期望的线程/warp/operand/shared 数据映射直接写成 DSL 约束，并判断哪些物理结果仍由编译器决定。仓库 `uv.lock` 锁定 Triton 3.6.0；该版本 Gluon 提供 SM86 可用的 `mma_v2` 和 Ampere `async_copy`。

本节核心问题是：**先明确希望 GPU 怎样组织任务、分布数据和复用 Operand，再选择能直接表达这些约束的编程抽象；最后验证编译器实际生成了什么。** Triton 用于 Program/Grid/CTA ownership、逻辑 Shape/Tile 与算法依赖；当需要显式指定 register/lane/warp/CTA 分布、Shared Memory Layout、MMA Operand 或 Ampere 异步复制时，直接使用 Triton 3.6.0 Gluon。普通 Triton 的自动 lowering 仍作为对照和抽象边界，不把间接影响当作最终控制目标。随后将这些手段用于 GQA 复用设计，不预先给出目标方案。

真实锚点：[C04 Kernel](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py) 中 Q 在循环外 `tl.load`，实际代表性编译证据却有循环内 Q 的 LDSM；这不是 Q 每轮从 Global Memory 重读。C04 名义 M16/N16/D64、4 warps、一个 CTA 拥有 (b,q,hkv)，组内行是 Query Heads、每行独立 online state。C04 S05 实测为观察起点，非优化效果证明。编译原文和报告位置见 Handoff。

## 2. 教学主线（coach 主动讲授）

以下 A–D 是有因果联系的知识主题，不是单次回复的范围或考试节点。按 Coaching Protocol 分轮讲授，每次只讲清一个核心机制，按 learner 追问调整深度；已经讲清的部分不重讲。从头启动 A 时，首轮仅讲 C04 的 Q 重复 LDSM 反例及开发者、编译器、硬件的控制权模型；二维 reduction 的任务结构对照从后续回复展开。所有演示均明确区分真实 C04 证据和用于解释控制手段的纸面例子/预测。

| 阶段 | 从什么问题出发 | 必须讲清的新增机制与具体载体 |
|---|---|---|
| A · 任务组织与 CTA Ownership | 如何把二维计算拆成 Program/CTA 的独立工作？完整行归约与拆分归约轴的区别是什么？ | 以独立二维 reduction 贯穿 A：每 Program 处理若干完整行 vs 沿归约轴拆分 partial。用具体 `program_id`、`arange`、广播、`sum/max` 与 Host grid 表达，讲清 grid/owner、逻辑 Shape、归约边界和必要合并如何共同定义算法执行结构。这里只讨论任务所有权与依赖，不重讲 GPU 基础，也不提前拆解 GQA 目标设计。 |
| B · 显式 Thread/Warp Layout 与 MMA Operand | 如果目标是明确指定元素由哪些 Thread/Lane/Warp 持有，怎样直接表达？MMA Operand 与 accumulator 的布局又怎样关联？ | 以 A 的二维 reduction 和一个独立矩阵乘法例子，使用 Triton 3.6.0 Gluon：`BlockedLayout(size_per_thread, threads_per_warp, warps_per_cta, order)`、`SliceLayout`、`convert_layout`；再连接 `NVMMADistributedLayout(version=[2,0])`、`DotOperandLayout(operand_index=0/1)` 与 `nvidia.ampere.mma_v2`。逐层手推 register/lane/warp 的元素映射，解释布局转换是否需要跨线程/跨 warp 通信及其成本。对照普通 Triton 的自动布局，但不再用普通 Triton 的间接技巧模拟显式布局。真实代码锚点使用 Triton v3.6.0 官方 [Gluon layouts tutorial](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/02-layouts.py) 与 [Ampere mma_v2 test](https://github.com/triton-lang/triton/blob/v3.6.0/python/test/gluon/test_core.py#L1423-L1455)；回看 C04 TTGIR/PTX 作为自动 lowering 对照。布局是显式编译约束，不等于精确物理寄存器编号或最终 SASS 保证。 |
| C · Operand 生命周期与异步数据移动 | 如何把 Shared→Register 的 Operand 准备放在循环外/内表达？怎样组织 Ampere 异步复制与多缓冲？ | 使用 Gluon shared-memory descriptor 的 `allocate_shared_memory`、`.store()` / `.load(layout)`，结合 `DotOperandLayout` 和 `mma_v2`，在独立示例中显式比较 Operand 在循环外准备、循环内准备的 SSA 使用关系；再用 SM86 可用的 Ampere `async_copy`、commit/wait 与多缓冲解释预取流水线。区分“源码/IR 中定义在循环外”与“最终无 spill 且物理寄存器常驻”：前者可明确表达，后者仍需 TTGIR/PTX/SASS、寄存器/Shared 资源和性能证据验证。不得把该示例变成 C05 GQA 目标答案。 |
| D · 抽象选择与复用成本 | Triton、Gluon、CUDA/CuTe 分别适合控制到哪一层？更显式的布局/复用为什么仍可能变慢？ | 用非目标矩阵/共享数据示例比较逻辑复用、分块冗余、L1/L2 reuse 与 DRAM 实测、有效/物理 MMA 工作量、并行度、寄存器/Shared 占用和同步。形成可执行判断：目标物理变化→选能表达约束的最高层抽象→预期 IR/指令/资源变化→反证与实测。Triton 用于高层任务/Tile；Gluon 用于显式 Layout、Shared Memory、MMA Operand 与支持的异步机制；只有需求超出 Gluon 表达能力时才考虑 CUDA/CuTe。不给 C05 的 GQA 方案或最优参数。 |

已有机制只为引出下一种主动控制手段而恢复；已掌握的 A 内容可以简短收束或跳过，下一轮再进入 B，不能为了覆盖表格重讲。每阶段的关键增量应有可操作表达、预期物理变化、反例和验证对象；每阶段结尾收敛可迁移的控制手段、适用边界和必要验证；按通用互动内核在有合适关键分岔时默认留一次短预测（允许跳过），不设额外考试节点。开始新的知识时先讲给 learner，不用未知 API 或编译器机制考查他；局部已掌握的内容只恢复必要名词及真实位置。不要把表直接复述成答案；实际展开机制、例子、反事实和对应代码。



## 2.1 控制抽象选择与版本边界

- 本仓库 `uv.lock` 解析到 Triton `3.6.0`（作为 Torch `2.11.0+cu128` 的依赖）；硬件教学目标为 A4000/SM86。以该 tag 的源码/API 为准，不拿 `main` 最新 API 假定本地可用。
- Triton：优先表达 Program/Grid/CTA ownership、逻辑 Shape/Tile、算法依赖和常规 kernel 计算；自动 Layout 足够时不为显式而显式。
- Gluon：当设计需要直接规定 register/lane/warp/CTA 的元素分布、Shared Memory descriptor/layout、MMA v2 Operand 或 Ampere `cp.async` 时使用。Gluon 与 Triton 共用编译器栈，但把更多数据布局/移动决策交给开发者。
- CUDA/CuTe：只有当目标约束超出 Gluon 可表达范围，或必须直接控制更低层硬件机制时才考虑；本节不展开完整 CUDA/CuTe/CUTLASS 课程。
- **显式 DSL 约束 ≠ 物理结果绝对保证**：Gluon 能表达布局、Operand 类型、Shared Memory 操作和异步依赖；物理寄存器分配、spill、最终指令选择/调度及性能仍由编译和硬件决定，必须核对生成证据。
- 版本依据：[Triton v3.6.0 Gluon layouts](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/02-layouts.py)、[Ampere `mma_v2`](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/experimental/gluon/language/nvidia/ampere/__init__.py)、[Ampere `async_copy`](https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/gluon/03-async-copy.py)。源码存在与版本锁定不等于本机 import/compile 已验证；S01 只读和教学，不运行 GPU。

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
