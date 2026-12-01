# P3-C05 · S04 Start Card — Structural Optimization Design & Implementation

> 2026-11-30 learner 确认教学改革。本页唯一有效续学教案；旧教案在 Git 历史 afeeff69961179f2fc72303bc34c722d5d0386c5，不能作为当前指令。动态状态以 [CURRENT_STATE](../../../CURRENT_STATE.md)、范围与 Gate 以 [TASK](TASK.md)、通用教学以 [COACHING_PROTOCOL](../../../../learning/COACHING_PROTOCOL.md) 为准。

## 当前问题和起点

在保持 Sparse Attention 语义下，独立组织计算、数据分布和生命周期，预测物理动作并用真实证据核对，最终判断现有 Prefetch 取舍。S03 已关闭；Q Hoisted High 为基线。首轮 K-only/KV Prefetch 已有 count 1–8 O/LSE parity、编译/资源、hot benchmark、NCU、W/L/A 与 opcode 证据。2026-11-30 learner 确认 count=0 为非法输入；以 Host 拒绝验证替代 GPU defensive 分支，负例实测待完成。完整 Gluon baseline 由 coach 提供，learner 自主修改关键变体；独立 Gluon 正向组织与证据选择尚待补桥，不重开 C01–C04。详细设计、教学审计及未证边界见 [findings](findings.md)、[progress](progress.md)、[S03 Review](S03_REVIEW.md)、[Learner Notes](../../../../learning/phase3/C05_LEARNER_NOTES.md)。

## 当前有效路径（仅三个环节）

| 环节 | 核心能力、先修与材料 | 实际停止条件 |
|---|---|---|
| 1 正向桥接 | **一个小型二维 transpose 数据组织问题**。复用 C01 的 `benchmarks/gpu/coalescing_probe.py` 中连续/跨步访问，以及 C02 的 Tile/mask 经验。先借真实 CUDA thread-centric 代码说明为什么同一线程映射可让一端连续、另一端跨步；再用隔离小例教授线程内、warp 内、跨 warp 数据交换和 Gluon 的 Layout/convert_layout。已有知识直接复用；若 thread/shared/sync 仍阻塞，才经确认补一个最小 CUDA 实践，不展开完整 CUDA/C++。正向练习候选：32×32 FP32 row-major transpose，4 warps/CTA；先教独立示例，之后 learner 自己设计直接路径与有布局决策的变式，允许查 API；不提前提供目标实现。 | learner 能解释线程 ownership、读写地址、为何需要/不需要通信；亲手完成一个有布局决策的有限变式，正确性对照与至少一项编译证据核验预期；已有等价独立证据可抵扣。无需加速、无需新 profiler 大矩阵，不增 Gate。 |
| 2 迁移 High | 固定 N4096/C8/High：K/Q load→Operand 准备与 QK MMA→Reduction/Online state→PV/写回。先补最小 MMA fragment 消费约束，再解释 dot layout 转换；不按 SASS 顺序。按需复用 shape/stride/mask、softmax 和生命周期。真实源码 `runs/p3_c05_gluon_sparse_main/sparse_main_gluon_q_hoisted.py`；真实编译证据 `runs/p3_c05_s05_prefetch_performance/run_20261129T065506Z_yOJSDxqK/n4096_c8/high.ttgir`、`high.ptx`，SASS `runs/p3_c05_s05_prefetch_performance/ncu_20261129T074808Z_fyf2xZgy/n4096_c8_high_sass.txt`，按问题选择并核对 cubin 身份、GUI 行号/PC。 | 能说明整体物理数据流，代表性修改会怎样影响搬运、计算、通信、资源；能自主选择、定位和核对一项适当原始证据并说明局限，允许文档/API/机械定位辅助，不要求每项重复做实验。 |
| 3 回归工程 | 复用既有 Prefetch 证据，先完成 Host 对 count=0 的拒绝验证与 S04 收口，经 learner 确认进入 S05 完成最终取舍。保持原设计预测、语义、测量合同与反证边界。 | S04 原任务及 Host 拒绝 count=0 的证据、必要个人能力与 Review 完成后经确认收口；S05/Gate 仍按 TASK 单独启动、验收。未证微观根因留档，不要求新加速。 |

环节是有限知识/工程主题而非固定回复数；每轮一个机制。初次完整示范→共同分析→有限自主应用；导师负责机械定位/统计和必要工具解释，随后撤除支架，learner 负责设计、核心实现、亲自运行及原始证据初判。不得把导师演示当独立能力。具体 Gate 在正式验收前按 TASK G01–G07 确定，不新增验收范围。

## 当前续学停点（2026-12-01，直接开始）

已完成带支架的 transpose 桥接（真实 A4000 正确性/编译证据，非独立实现）、High K ownership/replication/同步、Prefetch 资源取舍，并共同推导 1W/2W/4W 的 QK/PV MMA 及 Q/K/P/V/acc 理论载荷。Learner 主动总结先数学 tile、指令粒度、分工、搬运、资源与失配成本。尚未完成独立正向设计、定向原始证据选择、Host count=0 负例。新 Warp 布局均未编译/实测；静态布局复制与动态 MMA 必须区分。

当前实际停点：learner 明确休息，E3 第一张表经导师讲解填写完成；E3 第1问的跨 Warp 载荷已讲解但未独立复算。E1 指令计数主要正确，PV 分块轴需修正；E2 Operand/acc dtype、理想切分与 MMA 实际分配及每 Thread/CTA 口径曾混淆，已纠正讲解，不能记为独立掌握。原练习题设未在各题重申所需物理约束，造成反复教学摩擦；已提供逐题解题导引 PDF（对话附件，不是仓库内文件）。

下一实际教学动作：从 E3 第1问开始，按 learner 当轮选择复算或继续 E3 第2问；每次仅一小题，先给齐题目要求、对象/统计层级、所有已知 shape/layout/dtype、单位、计算方法和必要非目标例子，确认理解后才让 learner 计算。无需再回看聊天寻找前提；已讲解的答案不算独立证据。随后按原练习 E4/E5/E6 收敛设计成本账与自主方案审查，定向原始证据仍待完成；实际变体实验合同另行确认。保留原三环节、Host count=0 负例、Gate 和权限，不自动推进。

## 从头教学入口（仅明确要求从头时使用）

读取 C01 `benchmarks/gpu/coalescing_probe.py` 的 `load_contiguous` / `load_stride32`，从同一个 32×32 FP32 Tile 的两个真实地址映射出发：相邻 lane 读连续元素或跨步元素，但两者都连续写出。用几个 lane 展示转置时直接选定输出 owner 为何导致一端跨步；这次只讲“逻辑转置与读写 ownership 的矛盾”，不是重讲 cache/sector 全章。随后再教跨线程交换能怎样改变物理访问组织；CUDA 片段仅作为线程视角，不把它扩成语言课。小例与 High 真实数据流衔接。若已熟悉第一段则简短确认并直接接数据交换。后续停点按真实学习记录，不重新从头。

## 禁止扩张与权限

- 不逐条翻译 PTX/SASS、不追常量 bank offset/全量寄存器 def-use、不穷举 opcode、完整 CFG/DAG 或 ptxas 调度；IR 按问题选择，若来源映射不确定则明确限定。
- 暂停 W/Stall 微观归因；本轮允许继续上述有限正向布局设计教学，新增实际 Attention 变体须在设计审查后明确确认，不默认扩展其他候选。不得披露封存导师候选或提前官方 MSA 答案。
- 冻结 C04/Reference、High 基线及历史 runs；不代跑 GPU、不修改 learner-owned Kernel。新小例由 learner 在独立路径实现，先确认具体练习合同和执行权限；不得将小例视为完整 CUDA 实践或新增 Gate。
- count=0 不以 count 1–8 证据替代；不新增 GPU 分支，核验 Host 拒绝非法输入；不自动关闭 S04、激活 S05/C05 Gate/C06。达到当前停点则推进；反馈不懂/太深/偏题按协议即时纠偏，第二次同类摩擦暂停支线。

## 独立续学提示

> 继续 P3-C05-S04。核验 learn/phase3 最新远端 HEAD，依次读 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C05 TASK 与本卡。按本卡唯一有效三环节及「当前续学停点」直接教学：从 E3 第一张表后的真实停点继续，先明确每小题题意和全部计算前提，再按 E3-E6 完成成本账与自主设计审查，完成 Host 非法输入边界，再按原合同收口。不要汇报计划、不通读 PTX/SASS、不重学已掌握知识。导师先讲陌生机制，小例练习归 learner；真实证据按问题选择。只补阻塞前置、达到停点即推进；保留已有成果及 Host count=0 拒绝验证待办，不代跑、不改 Kernel、不自动激活后续。
