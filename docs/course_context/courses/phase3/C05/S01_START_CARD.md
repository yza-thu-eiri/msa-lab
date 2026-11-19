# P3-C05 S01 · Kernel Control & Reuse Design

**用途：本节的教学推进设计与独立对话入口。** 动态状态只读 [CURRENT_STATE](../../../CURRENT_STATE.md)；本卡不是进度表。S01 是学习课，先建立主动控制 GPU 执行的知识，再进行 learner-led 复用对照设计。只做机制学习、纸面设计和已有证据阅读，不写目标 Kernel、不启动 GPU 实验或 S02。

## 1. 知识起点与真实增量

按 [C04 HANDOFF](../C04/HANDOFF.md) 和 [Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)，已亲手实现 group-fused Sparse Main、学习过 Program/CTA/Warp、MMA fragment、blocked/mma layout、跨 warp 归约、shared buffer、LDSM、BAR、pipeline 与计量合同。不从 GPU 层级或 Attention 公式重讲；陌生 Kernel 的独立迁移与主动改变 lowering 仍未证。

本节的核心问题不再是“编译结果在做什么”，而是**如果希望执行方式发生某种变化，普通 Triton 有哪些可用手段、它们如何影响编译结果、何处没有控制保证？** 学会控制任务和逻辑计算、影响物理分工、表达数据生命周期与流水线，再将它们作为设计工具用于 GQA 复用，而不是预先把 C05 目标方案教给 learner。

真实锚点：[C04 Kernel](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py) 中 Q 在循环外 `tl.load`，实际代表性编译证据却有循环内 Q 的 LDSM；这不是 Q 每轮从 Global Memory 重读。C04 名义 M16/N16/D64、4 warps、一个 CTA 拥有 (b,q,hkv)，组内行是 Query Heads、每行独立 online state。C04 S05 实测为观察起点，非优化效果证明。编译原文和报告位置见 Handoff。

## 2. 教学主线（coach 主动讲授）

以下是有因果联系的完整机制阶段，不是硬性小节数或每阶段考试。一次讲完整的一个阶段，按 learner 追问调整深度；已经讲清的部分不重讲。所有演示均明确区分真实 C04 证据和用于解释控制手段的纸面例子/预测。

| 阶段 | 从什么问题出发 | 必须讲清的新增机制与具体载体 |
|---|---|---|
| A · 控制权与任务结构 | 明明源代码已把 Q load 放到循环外，为什么实际仍可能重复准备 MMA operand？为什么不能靠一行源码直接指定物理执行？ | 以该 C04 反例区分语义/逻辑任务控制、编译器 lowering、物理指令与硬件调度。随后用独立的 128 元素向量或小矩阵工作例子比较改变 program 划分、grid、逻辑 shape/tile 时哪些计算/通信/复用边界真的改变，哪些仅间接影响。保留 CTA 数、有效与名义工作量、资源、cache locality 的各自口径。连接 C04 固定 token、组内 M 轴，不推导目标对照架构。 |
| B · Warp 分工与 Layout 的可用控制 | 如果希望减少跨 warp 数据交换，为什么改 `num_warps` 或 Tile shape 不等于指定每个 lane 的工作？ | 先用独立的 2D row reduction 小例说明 layout 对元素、lane、warp 的映射如何决定局部/跨 warp 归约，再用 C04 真实 blocked/MMA/DotOperand 片段解释 `sizePerThread`、`threadsPerWarp`、`warpsPerCTA`、`order` 及 conversion（在实际 IR 出现何者即读何者）。对照改变逻辑 shape/轴组织、`num_warps`、算子表达的可能作用；普通 Triton 的 layout 由 lowering 选择，不能承诺某个精确 warp 映射、MMA 指令或 barrier 数。教如何从 TTGIR/PTX 找验证对象，而非让 learner 盲找。 |
| C · 数据生命周期与流水线 | 如果我们希望同一 operand 跨循环复用，源码的“只 load 一次”究竟能保证什么？ | 回到 Q/K/V 与 m/l/acc 的真实生命周期；用独立 tiled loop 小例讲 loop-invariant 表达、值的使用点、编译器 layout conversion、register live range、shared/operand 准备、预取与 `num_stages`。区分逻辑 load、物理 Global→Shared 与 Shared→Register，并解释如何通过循环组织和参数影响 lowering、为何可能因 register 压力/occupancy/同步抵消收益。具体 API 以已知版本为准，版本不明只讲可证实原则；不虚构编译结果。 |
| D · 复用与设计决策工具 | 为什么更多数学共享不是更多物理带宽收益？如果改变任务组织，该怎样预判及隔离代价？ | 用与目标实现不同的矩阵/共享数据读入例子，比较逻辑复用、分块冗余、L1/L2 reuse 与 DRAM 实测、有效与物理 MMA 工作量、并行度、占用和同步。把前面控制手段组织成可运用的决策路径：期望变化→可用表达→不变量→物理预测→能证伪的 IR/资源/计时证据。不给 C05 的方案、公式账或实验选择答案。 |

每阶段结尾收敛可迁移的控制手段、适用边界和必要验证；不必逐段强制小测。开始新的知识时先讲给 learner，不用未知 API 或编译器机制考查他；局部已掌握的内容只恢复必要名词及真实位置。不要把表直接复述成答案；实际展开机制、例子、反事实和对应代码。

## 3. 工程设计演练（必要机制已建立之后）

根据 [TASK](TASK.md) 给出完整语义约束：Q/K/V 输入、canonical support、同组共享选块、独立 O/LSE、固定数学 block_size、因果与尾块 mask、数值合同、baseline 真实配置与证据边界。由 learner 自主提出较低/较高复用组织，而非从 coach 预设的候选中填代码；自主决定 owner、轴映射、读写生命周期、合法覆盖、接口和对照设计。Coach 在实际 blocker 补知识、审查并质疑预测，不预置某种低复用实现或最优 Tile。

设计应给出可证伪的 CTA/工作量/访问/资源/同步与延迟预测，明确哪些可推导、哪些需测；共同收敛最小公平比较、必要 fixture、源码位置/S02 接口，机械 harness 可复用。冻结 C04/Oracle，不以纸面预测宣称优化实测。

## 4. 收口与接续

讲授覆盖 A–D 的关键增量即可进入设计；是否真正独立掌握看实际证据，不以逐段打勾为准。本节结束时记录 learner 提出的设计、预测/反证、实质学习卡点和现有证据边界，在既有 Notes、findings/progress、task_plan 中收口；提供 S02 教学/实践提示。S01 不写目标 Kernel、不运行 GPU、不提前读官方 MSA 实现，不自动激活 S02。

## 5. 独立启动或续学提示词

> 这是一节 MSA 学习课，不是工程派单。请担任我的 AI Infra 研究导师，在 yza-thu-eiri/msa-lab 的 learn/phase3 读取 AGENTS、CURRENT_STATE、COACHING_PROTOCOL，以及 C05/S01_START_CARD 和 TASK；因实际教学需要再读 C04 HANDOFF、Learner Notes、基线源码或编译原文。
>
> 目标是从“能看懂已有 Kernel”进步到“知道有哪些真正可用的手段主动影响执行，以及控制权的边界”。按 Start Card §2 的因果主线教我：从源码和物理执行不一一对应的真实问题进入，展开任务结构、Warp/Layout 可用控制、生命周期/Pipeline 和资源复用取舍。不要复述课程表、给任务清单或把我直接推进设计题。一次讲透一个内聚机制阶段，包含原理、具体例子、反事实、可用技术手段与边界；我会随时打断。已学的 C04 GPU 基础不重讲。
>
> 这是 S01 已开始后的续学：上一学习对话已讲过阶段一 Program/Ownership/逻辑 Tile，但未获得独立掌握结论。先以一句话连接已讲知识，默认进入阶段 B：使用独立的二维 row reduction 和 C04 真实 layout 片段，带我学怎样主动影响 Warp 分工以及普通 Triton 为什么不保证指定布局。若我指出阶段 A 仍有问题，就先把它讲透。不要重新启动课程或为了 cold start 再考一遍。
>
> 只有必要机制讲清后才将 GQA 复用对照的架构、拆解、预测交给我，审查我的设计而不泄露目标方案；不写目标 Kernel、不跑 GPU、不跳 S02。根据实际学习过程总结归档，不把上一轮讲过的内容写成我已经掌握。
