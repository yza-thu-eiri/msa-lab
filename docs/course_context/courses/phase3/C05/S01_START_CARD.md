# P3-C05 S01 · Kernel Control & Reuse Design

**用途：新对话正式启动 S01。** 备课不等于激活；只有 learner 明确启动后才更新 CURRENT_STATE。网页学习即可，不需要 GPU 或本地源码修改。

## 输入与任务

先读仓库 [AGENTS](../../../../../AGENTS.md)、[CURRENT_STATE](../../../CURRENT_STATE.md)、[教学协议](../../../../learning/COACHING_PROTOCOL.md)、[本章 TASK](TASK.md)、[task_plan](task_plan.md)、[C04 HANDOFF](../C04/HANDOFF.md)、[C04 Learner Notes](../../../../learning/phase3/C04_LEARNER_NOTES.md)。必要时核对 [课程总纲](../../../../learning/AI_INFRA_CURRICULUM.md)、[Learner Profile](../../../LEARNER_CURRICULUM_PROFILE.md)、[真实基线源码](../../../../../runs/p3_c04_sparse_main_learner/sparse_main_experiment.py) 和 C04 Handoff 指向的原始编译/性能证据。不要以旧计划替代实际 C04 closure。

C04 已有一个 CTA 对 (b,q,hkv) 的 group-fused Q-outer 实现；组内 head 独立 m/l/acc 和 O/LSE，共享选块及 K/V。C05 需补较低复用路径的配对证据，并完成自主结构性优化，不重复 C04。

## 教学次序

1. 从具体的优化问题开始，解释怎样从 Triton 源码到实际物理执行：program/grid 与 owner、逻辑 tile/shape、warp 数、layout/lowering、数据生命周期、loop/pipeline、寄存器/shared 资源与验证边界。区分直接控制、间接影响和编译结果；使用当前真实 kernel 的局部例子，不做 GPU 基础重讲或术语清单。先完整讲一个内聚机制阶段，让 learner 随时打断；不给完整对照实现。
2. 在真实消费者处做简短 ownership/shape 恢复（近期已自主证明则不重复）。给明确的非考查背景、语义合同和实际基线。由 learner 先提出不同组内复用组织，解释 owner、数据流和输出覆盖，预测 CTA/工作量、K/V 访问、layout、register/shared、同步/并行权衡，并说明哪些预测必须实测。不预置 per-head 或某个 subgroup 作为唯一正确设计。
3. 审查 learner 方案，按实际 blocker 补机制；共同确认一个最小公平对照及可证伪预测，确定 S02 的接口/源码位置、必要 fixture 和证据合同。允许复用已有 harness 的机械部分，不能修改原始 C04。

## 本节收口

- learner 能用具体例子区分普通 Triton 控制与 lowering 的边界；
- 形成 learner 自己的设计、正确性不变量、预测/反证和最小实验比较方案；
- 记录有证据的结论与真实学习卡点，完成 S01 Notes/Planning 和 S02 独立启动提示；
- 不写核心 Kernel、不运行 GPU、不自动启动 S02、不提前读取官方 MSA 方案。

完整 S01 学习过程采用一个连贯机制阶段一轮的节奏，避免反复小测、过度碎片化和刚性小时预算。若新 API/编译知识缺失，先讲必要内容再由 learner 自主设计；不得用未提供的背景作为考查内容。

## 新对话启动句

> 正式启动 MSA P3-C05 S01：Kernel Control & Reuse Design。先读取 learn/phase3 的 AGENTS、CURRENT_STATE、COACHING_PROTOCOL、C05 TASK/task_plan/S01_START_CARD 及 C04 HANDOFF/Learner Notes，按已确认的新路线学习。请先讲清普通 Triton 如何控制物理执行及其边界，再由我主导 GQA 复用对照的架构、拆解与预测。不提前给完整方案、不写 Kernel、不跑 GPU、不跳 S02。按真实学习过程及时总结归档。
