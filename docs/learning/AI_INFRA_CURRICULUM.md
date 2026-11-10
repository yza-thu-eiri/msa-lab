# 从 MSA 实验走向 AI Infra：合并课程设计

日期：2026-10-30；轻量路线修订：2026-11-01。状态快照：**Gate P2、P3-C01 已通过；P3-C02 S01 已完成，S02 待推进；C03–C06 未激活**。实时学习状态始终以 `CURRENT_STATE.md` 为准。
当前学习状态只读取 `docs/course_context/CURRENT_STATE.md`。
本文件维护跨阶段详细课程；简要导航见 `LONG_TERM_ROADMAP.md`，
P2 执行合同见 `PHASE2_CODE_TASKS.md` 与 `P2_TRAINING_TO_P3_PLAN.md`。
历史上本设计先保存在 C06 planning 中，现随用户批准晋升为稳定课程文档。

## 1. 结论：保留实验深度，改变它在课程中的位置

推荐路线是“渐进扩展”，不是把当前 MSA 课推倒重来，也不是在结尾附加几篇 runtime 论文。

```text
P2：算法与训练行为可信
  单层诊断收口 → 两层交互最小闭环
                  ↓
P3：把已知算法变成可解释的高效 GPU 执行
  硬件与测量 → tile/布局 → Index/Main → GQA reuse → hybrid integration
                  ↓
P4：把不规则计算变成可调度的工作
  metadata → backward ownership → task graph → bounded runtime experiment
                  ↓
P5（新增）：让执行能力进入真实推理与双卡系统
  KV cache/prefill/decode → 请求调度 → 双卡通信与并行 → 系统论文回看
```

四层传播和训练策略研究不取消：在 P3 有可用 backend 后回访。是否要先完成 P4 backward，
取决于实际训练成本；不能把“前向变快”误写成“训练已经变快”。完整的 pretraining/CPT
作为上述主线之后的项目选项，不再是唯一毕业出口。

课程最终产出不是一个大型自研框架，而是一条能解释、能运行、能测量、能复盘的链：
**算法选择 → Tensor 生命周期 → kernel → 调度 → 模型级性能与质量。**

## 2. 现状诊断：已经获得什么，缺口在哪里

### 已经完成的资产

- P1 的 support、masked/gathered Main、fixed-selection backward 和性能反例可继续作 Oracle。
- P2 C01–C05 已覆盖 Index/Selection、KL ownership、mode 和 resume；不因新课表重做。
- C06 已不是“尚未训练”的准备阶段。已有真实语料、训练与固定 teacher 排查、layer0/1
  对照、paired FULL/SPARSE、逐节点传播、token cohort、BF16 margin、mass-Oracle 审计。
- C07 已完成两层 FF/SF/FS/SS、同步/逐层 schedule、SS 短续训与7 checkpoints×4 batches
  population interaction；当前两层未见广泛 support 级联，同步切换为默认。
- FlashAttention 的 online softmax、重算和 dQ/dKV 累加方向已经有算法理解；P3 从映射到
  GPU 开始，不另开一轮纯公式课程。

### C06 真正改变了哪些课程判断

| 实测经验 | 对后续课程的影响 |
|---|---|
| 固定 32 条的 KL 平台经 LR/初始化/拆 batch 排查仍存在 | 不以 KL 趋零作为执行阶段准入条件，也不宣称唯一根因是 didx=16 |
| 中间扰动可传到 logits，但 NLL 后果与中间 RMS 弱耦合 | kernel 除 O/LSE parity，还保留模型级分布/NLL 检查 |
| BF16 margin/tie 能改变部分 correctness 分类 | 不以逐 token argmax 完全一致替代数值合同 |
| mass-Oracle 优化 Coverage，不保证改善 NTP | 分开选择质量、功能后果与执行性能 |
| C06 深入归因主要是末层干预；C07 已补前层扰动到后层 Router | 两层最小闭环已满足 Gate；任意深度稳定性留给正式回访 R |
| Reference 很透明，但长跑与离线审计成本高 | 为长期训练研究先补执行能力，而非持续增加 Reference 长跑 |

证据入口：`docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md`；
数据入口：`runs/c06_c_historical_paired_audit/`。本文不重新计算实验数据。

### 旧路线的主要问题

1. **算法研究容易成为无穷前置条件。** 刚拟定的 C07 把四层训练与 no-warmup 比较纳入 P2，
   对单纯研究 MSA 合理；对新的广义 Infra 目标偏重。进入 GPU 阶段不要求先找出最佳训练策略。
2. **P3 到 P4 的桥不完整。** 会写 kernel 并不等于懂 compiler/runtime；需要显式认识布局、
   lowering、依赖、同步、工作粒度和调度开销，不能直接跳到 megakernel。
3. **推理系统不应只作为训练后的附录。** Prefill/decode、KV cache、请求生命周期改变
   Tensor 形状、生命周期和性能目标，应形成独立系统模块。
4. **新论文不能反向主导实现目标。** MSA 提供不规则任务，不代表动态 runtime 必然有收益。
   对照必须包括普通 kernels、静态融合与 CUDA Graphs 等更简单路径。
5. **资源升级不是复杂度升级的命令。** 双卡首先增加可比较的实验资源，之后才引入通信问题。

附件中“C06 尚无实测”的前提已失效。现有 Reference、实验和调查笔记保留；调整的是未执行的
工作顺序和必修深度，不是重写已完成历史。

## 3. 三条路线比较

以下是课程设计估计，不是硬件测量或交付日期。

| 路线 | 完整性与迁移价值 | 难度/耗时 | 核心产出 | 主要风险 |
|---|---|---|---|---|
| A 保守：原 P2→P3→P4，系统论文选读 | MSA 训练/执行深入，推理与 runtime 缺口仍在 | 增量最小，但 P2 长跑可能继续扩张 | MSA kernel/backward 与训练案例 | 会优化局部算子，系统推理仍跳跃 |
| **B 渐进扩展（推荐）**：收紧 P2，P3 补 compiler 观察，P4 补任务调度，新增 P5 | 主线完整，能迁移到一般算子和推理问题 | 多几个系统学习块；每块有独立退出点 | kernel、稀疏执行、微型 runtime、推理/双卡证据 | 需严格限制各章实现规模 |
| C 全面并行重构：同时发展算法、编译器、runtime、serving | 理论范围最大，实际完成度不确定 | 最高；多领域同时成为 blocker | 潜在统一研究系统 | 容易只剩集成工作，难归因，也难由 learner 亲自掌握 |

选 B 的原因不是“少做”，而是每一层都能消费上一层的真实问题。P4 不以做出通用 compiler
为目标，P5 不以复刻生产 serving 框架为目标。

## 4. P2–P4 章节处置

P3 编号沿用现有 FlashAttention bridge；旧 P4 只有主题级规划，下面的 P4 编号是建议新编排，
不冒充已存在的冻结 task card。

| 原内容 | 建议处置 | 理由 / 新归属 |
|---|---|---|
| P2 C01–C05 | 保留、冻结 | 语义与状态合同是所有后续工作的基础 |
| C06 A/B/C 与 B2.5 | 保留完成证据 | 不重复 LR/seed/token 全量排查 |
| C06 support 反事实与单层实际切换 | 反事实已完成，切换必做 | 已有功能敏感性证据；补真实 sparse 训练闭环 |
| 新 C07 两层 FF/SF/FS/SS | 保留必做，简化为机制章 | 最小多层反馈证据，不为四个 mode 各跑长训练 |
| 新 C07 四层/完整 no-warmup 比较 | 迁移到高效 backend 后的模型回访 | 保留研究价值，不再作为 P2 硬门槛；已获 learner 确认 |
| C07 schedule、didx、全支持监督修复 | 条件性研究 | 只有可复现失败需要区分时启动 |
| P3 C01 GPU/profiler | 保留并补 hardware ramp | 从 P1 的执行现象进入 SM/warp/存储与资源约束 |
| P3 C02 reduction/online softmax | 保留、合并布局与 IR 观察 | 不重复 FA 数学，用已有算法学习 kernel 表达 |
| P3 C03 Index BlockMax | 保留；计入 Selection 全路径成本 | 不 materialize token score 不等于端到端已经高效 |
| P3 C04 sparse Main | 保留 | irregular load、逐 query support 与 online softmax 的结合 |
| P3 C05 GQA reuse | 保留，作为同一路径优化而非新框架 | 用实际流量/资源证据检验 KV 复用 |
| P3 C06 hybrid autograd | 保留，增加模型级回归 | 可训练桥不冒称高速 backward |
| P4 reverse metadata/worklist | 保留，整合为 C01 | 为 dKV ownership 和负载均衡提供真实消费者 |
| P4 sparse backward/slot-combine | 保留，整合为 C02 | 对比 reduction ownership，不只追求融合 |
| compiler/task graph | 新增 P4 C03 | 从数学依赖到可执行任务；静态计划作为基线 |
| persistent runtime | 新增 P4 C04，限定机制实验 | 不要求全面 MPK 复现，也不要求一定更快 |
| production integration | 缩为 P4 C05 的性能/正确性复盘 | 多设备、serving 和规模化移入 P5/后续项目 |
| GPU OS、完整编译器、完整服务框架 | 阅读/延后研究 | 不作为课程 gate |

## 5. 推荐课程：每章只交付一个完整问题

工作量以“专注学习单元”估计：每单元约 2–3 小时讨论、编码、测试或复盘；不含无人值守
长训练和环境故障。范围是排课参考，达到 gate 即结束，不按耗时凑章节。

### P2 closure record：行为闭环已完成

| 章 / 前置 | 问题与技术 | Learner 实现/阅读边界 | 最小实验与验收 | 估计 |
|---|---|---|---|---|
| C06 收口；已完成 | 已知 support 扰动有后果后，真实切换怎样适应？ | 参与分叉和判据设计；沿用已有 trainer，不另造框架 | paired/Oracle/forced-unforced、共同状态 FULL/SPARSE 分叉、+100 endpoint 与5-step trajectory | 2–4 单元（历史） |
| C07 最小多层；已完成 | 上游稀疏会否改变下游选择与误差？ | 亲自设计每层 mode、KL reduction、局部/累计统计；只增加必要集成 | FF/SF/FS/SS、SS 短续训、schedule 与 population interaction；28/28 audit batches 完成 | 4–7 单元（历史） |

P2 建议 gate：真实单层切换可信、最小多层输入反馈可观测、指标可解释、证据可重放。
不要求四层获益、最佳 schedule 或 Index 完美拟合。新 C07 的前层 Router 必须基于共同 Main
准备，不能把独立训练的 layer0/1 直接拼成公平比较。

2026-10-29 review 已按上述边界通过 Gate P2。完整交接见
[Gate P2 handoff](../course_context/courses/phase2/GATE_P2/HANDOFF.md)。

### P3：kernel 与编译结果

**P3-C01 的正式细化教学入口**：[当前任务与真实进度](../course_context/courses/phase3/C01/TASK.md)；[CS149 S01–S09 导读](phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md)、[逐单元深度讲义](phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md)、[无提示题库](phase3/C01_CS149_GUIDED/03_QUESTION_BANK_AND_CHECKPOINTS.md)。CS149/PMPP 为机制教学主线，S08 Reduction/Scan、S09 端到端性能分析之后才进入 C01 硬件实验与 C02 Triton。不能以六章概要替代 S01–S09，也不能因已经谈过概念而直接宣称 C01 完成。


**长期保持入口（不新增章节）**：每个 C01–C06 在**实际调用旧机制的自然节点**，按 [长期知识矩阵](KNOWLEDGE_RETENTION_MATRIX.md) 第 4 节选 1–2 项贴近当前消费者的旧知识，做 5–10 分钟无提示重建；近期在真实实现中独立使用过的可跳过。映射建议：C01→F06/F07，C02→F05/FA01，C03→R01/R02，C04→F02/F03，C05→F01/F06，C06→F04/R04。**已经开始的 C01 不回退重做章节开场**，等学到成本模型/Profiler 的对应位置再回忆 F06/F07。

**教材与进度边界**：本表提供跨阶段目标及旧知识消费者，不能覆盖 learner 已确认的更细课程安排（如 CS149/PMPP 的 S01–S09 教学单元），也不能替代 [CURRENT_STATE](../course_context/CURRENT_STATE.md) 的仓库进度。已开始学习的单元按现有教学进度继续，只在实际遇到相应机制时嵌入复习；后续课程版本统一须独立核对，不由本次复习制度变更隐式完成。


| 章 / 前置 | 问题与技术 | Learner 实现/阅读边界 | 最小实验与验收 | 估计 |
|---|---|---|---|---|
| C01；P2 gate | 为什么少算还慢？SM/warp、寄存器/shared/global、launch、带宽、占用率 | 亲画工作与数据生命周期；使用 profiler，不造 profiler | 一段现有 Reference trace + 一个连续/跨步访存微实验；能区分 host gap、带宽与计算限制，记录测量边界 | 3–5 |
| C02；C01+FA bridge | 公式如何成为 tile 程序？Triton program、mask、reduction、layout、FP32 accumulator | 实现小 reduction/online-softmax kernel；读一段生成 IR/PTX，必要时最小 CUDA 对照 | 改 tile/warp 配置，观察数值、时间、寄存器或 spill；含边界 mask；无需从零手写完整 dense FA | 5–8 |
| C03；C02 | Index score 如何生产后即 reduce？dot、causal BlockMax、Top-k 边界 | 实现 tiled score→BlockMax；Selection 保持已有语义，按 profile 决定是否优化 | score 不落全量 N²，BlockMax/selection parity，ties 与小 margin；计入 selector/metadata 时间，未优化者明确记账 | 4–7 |
| C04；C03 | 不规则 support 下怎样运行 online softmax？ | 实现 fixed-support sparse Main forward；保留 Oracle | O/LSE、causal/padding、全支持 parity；多形状 latency/memory；先固定 support，再接动态 routing | 6–10 |
| C05；C04 | GQA 数学共享如何变物理复用？tile reuse、布局、并发资源 | 在同一路径上实现一种 group-reuse 方案 | 与非复用路径配对；K/V 访问、延迟与资源占用；变慢也须能归因，不以理论 bytes 冒充实测流量 | 4–7 |
| C06；C05 | 新 forward 怎么进入训练？autograd saved state、重算、fallback | 设计 hybrid ownership，接已有透明 backward；不提前写 production backward | 梯度 parity、短更新轨迹、冻结模型 NLL/分布回放；列清 fallback 成本，分开 forward 与 step speed | 4–7 |

P3 gate：有可信 forward 路径、能解释 compiler 输出与资源权衡、可训练桥与成本账。
不能只以“比 Python 快”作为性能成果；至少包含适用的高效 dense baseline，报告规模与稀疏度。
不同 query 的选块可能不同，不能默认整个 Q tile 共享相同 support；这正是 C04/C05 的设计问题。

#### P3 中间成果检查点（不新增章节，也不替代原 Gate）

- **作品检查点 A｜完成 C04 后**：固定 support 的 Sparse Main Forward 可运行；复用独立 Oracle 检查 O/LSE、因果、padding、不同 shape；与合理的高效 dense baseline 测量，并记录至少一次真实故障或性能归因。可以作为第一份 GPU 算子工程案例；**不要求完整反向或全形状加速**。
- **作品检查点 B｜完成 C06 后**：将 GPU Forward 接入现有 TinyLM / Hybrid Autograd，验证梯度、短训练回归和 checkpoint 相关合同；分开报告 kernel latency、显存与完整 step time。明确此时 backward 可为 PyTorch bridge，**不能宣称已实现高性能 GPU Sparse Backward**。
- 检查点提供创业与社招方向的可展示证据，允许在达标后提前接受真实技术面试/项目检验；不改变 C01–C06 的顺序，不将作品包装/求职准备设置成技术 Gate 前置条件。

**模型回访窗口 R（不另造大阶段）：** P3-C06 后先测实际 train/eval 成本。成本可接受时做
四层同模型内六模式评估、FULL/SPARSE 续训及公平 no-warmup；否则安排 P4-C02 后执行。
沿用先前计划的同 anchor/数据/token 预算规则，warmup 成本计入，逐层统计不能只给均值。
回访预估 4–8 单元加训练；只选一个有证据指向的修复，不重新扫全部 LR/seed。

### P3 后训练系统实践窗口（训练/创业优先，条件性安排）

P3-C06 后可先安排一段独立的训练系统实践，不必完成 P4-C03/C04 才接触真实 GPU 分布式训练。复用已有 TinyLM/Reference 与训练状态合同，使用现成 PyTorch 框架；不自行重造 DDP/FSDP/NCCL。

- **单卡先行**：记录真实训练 step 的算子、显存、同步/host 开销和优化前后证据；检查数值与恢复。
- **共享双卡可用时**：先做环境/拓扑/占用 preflight，再做标准 DDP 的 global batch、梯度/更新、吞吐、通信与 checkpoint 对照；不得假设两张 A6000 随时空闲或 NVLink/P2P 已具备。
- **出口**：形成一个能独立解释与复现的训练性能/故障调查案例。FSDP2、TP、更大规模及生产运维经验依后续真实需求延伸；双卡不可用时记录阻塞，转入单卡或 P4/P5，不阻塞主线。
- **与模型回访 R 的关系**：这是训练系统技能窗口，不能代替已经约定的四层与 no-warmup 回访；R 仍按其独立成本条件执行或标明尚未执行。

### P4：稀疏执行、compiler 与 runtime

**跨阶段复用**：C01 对接 P1/P2 support/selection；C02 对接 P1 backward 与 P3 hybrid；C03–C05 复用此前的系统 dataflow、性能证据和反事实诊断。冷启动与每周滚动抽检沿用 [COACHING_PROTOCOL](COACHING_PROTOCOL.md)；P4 Gate 抽检 P1–P4 的部分核心能力，不逐 Phase 全量重考。


| 章 / 前置 | 问题与技术 | Learner 实现/阅读边界 | 最小实验与验收 | 估计 |
|---|---|---|---|---|
| C01；P3 | 谁消费每块 K/V？正向/反向 metadata、worklist、分布偏斜 | 手构小 reverse map，再实现必要 metadata；不先做通用 allocator | uniform/hot-block 两种 support；无遗漏重复、确定映射；把构建成本计入，说明何时可复用 | 4–7 |
| C02；C01+P1 backward | dQ 与 dKV 怎样获得写入所有权？atomics、slot/combine、recompute | 实现 sparse backward 的一个可信路径，再对比一种 ownership 方案 | 固定 support 梯度、竞争热点、临时内存、完整 step 延迟；检查 GQA reduction 与 support 外梯度 | 7–12 |
| C03；C02 | 算子图怎样降成 task graph？read/write set、依赖、tiling、liveness | 用小型 Python 数据结构表达一个固定 DAG 和静态计划；读 MPK lowering，不建通用编译器 | 两生产者→归约→消费者的手验；静态执行与基线 parity，证明提前消费会错；比较普通 launch/CUDA Graphs | 4–6 |
| C04；C03（条件性深入） | 何时 GPU 自调度值得？原子队列、发布/获取顺序、终止、资源上界 | 先单 CTA bounded queue，再扩到有驻留保证的小型生产者/消费者实验；读 MPK/Event Tensor | 比较静态多 kernel、graphs、静态融合与受限 persistent worker；含倾斜负载、队列开销、重复运行与无死锁证据 | 6–10 |
| C05；C03（按实际瓶颈） | 融合边界到底应放哪里？局部性、调度成本、维护成本 | 选一个实际 MSA 区段做静态或任务式实现；不强制全模型 megakernel | 同语义同工作量的完整 region 测量，保存数值与模型回归；采用更简单方案也可通过 | 3–5 |

P4-C03 的依赖/静态 Task Graph 基础保留为跨层核心；C04 的 bounded persistent runtime 为**有真实动态调度问题时才深入的研究选项**，C05 按实际执行瓶颈选择实现路线，不以完成 C04 为硬前置。
P4-C04 是 runtime 机制实验，不是把全部 MSA 塞进队列。若工具链不支持原论文实现，
用课程自有微实验检验依赖与调度即可，不以搭建论文环境取代学习。
跨 CTA 等待不能假定所有 CTA 同时驻留；只有明确 forward-progress、内存可见性和终止条件后才扩展。

**MSA×runtime 的可检验假设：** 某个 query/group 的候选 score 必须完成足够的全局比较，
才能确定其 Top-k 并启动相应 Main；不能“算出任意一个 block score 就当最终选择”。
可能的流水是不同 query/group 之间的 Index→Selection→Main 重叠，而非消除同一 query
的选择依赖。先画 DAG、测独立任务量与元数据成本，再决定是否实现。

### P5：推理与双卡系统（新增的长期模块）

**顺序说明**：P5-C01/C02 的推理与请求调度路线，在 P3 Gate 后就可以解锁，**不要求先完成 P4 全部章节**；是否先走 P4 稀疏 backward 或 P5 推理，按创业任务与当时最有价值的实际问题决定，不意味着两条主线并行启动。

**历史知识不过期**：P5 继续从已学 A 类机制抽样，借推理与双卡的真实实现验证 P3 性能/内存、P4 调度/ownership、P1/P2 数学/研究判断。P5 Gate 不因早期 Phase 数目变多而线性加长复习，优先用跨层变形问题。


| 章 / 前置 | 问题与技术 | Learner 实现/阅读边界 | 最小实验与验收 | 估计 |
|---|---|---|---|---|
| C01；P3 Gate 后可解锁 | 为什么 prefill/decode 不同？KV 生命周期、增量状态、带宽 | 实现最小 dense KV cache 与 greedy decode；读 paged cache，MSA 增量 Index 作为迁移 | 每步 cached/uncached logits parity；context/batch 扫描；prefill、decode、显存分别记账，不要求生成文本“好看” | 4–7 |
| C02；C01 | 请求调度如何改变性能？continuous batching、队列、TTFT/TPOT、goodput | 实现简化离线到达序列调度，不做 HTTP 产品；paged metadata 可做小迁移练习 | 同请求轨迹比较静态/动态 batching，记录完成与取消、长短请求、吞吐与尾延迟；CUDA Graph 捕获边界 | 4–7 |
| C03；C01+训练实践窗口（双卡可用） | 为什么双卡不一定快？collective、DP/TP、通信计算比 | 复用训练实践窗口的 DDP/通信证据，再研究一个双卡线性层 TP 分解；读 sharding，不重写通信库 | 核对既有 DDP 的 global batch/梯度证据；TP 数值与同步时间线；小 batch decode 的 TP 盈亏 | 5–8 |
| C04；C02/C03 | 论文机制解决的是哪层瓶颈？ | 对照 MPK/Event Tensor/LithOS/lithos-metal；选择一个现象复验，不完整复现四个系统 | 一份“瓶颈→机制→代价→适用条件→本机证据”比较；将论文数字与本机结果分开 | 3–5 |

P5 gate：能从模型计算推导状态/请求/通信成本，并用正确测量解释系统选择。
后续专题由兴趣选择：较真实的小规模训练、长上下文 MSA、推测解码、量化、GPU 共享或 runtime 研究。
这些不在此次同时启动。

## 6. 学习深度地图

这里沿用既有 maturity 分类，不新增评分体系。Must Implement 指亲自掌握并实现一个最小核心，
不是自行重造整个上游框架。

| 领域 | 必须理解 Must Understand | 必须实现 Must Implement | 阅读 Read-only / 可选迁移 / 延后研究 |
|---|---|---|---|
| Attention/数值 | GQA、support、KL/coverage/NLL、累加与离散选择敏感性 | 已有 Oracle；新 kernel 的 parity fixture | QK 新参数化、全面容量研究延后 |
| GPU hardware | warp/SM、存储层级、occupancy、带宽/算力约束 | 最小访存和资源实验 | 新架构专属机制按需读，不要求 A6000 复现 Hopper/Blackwell |
| Triton/CUDA | program/tile、layout、mask、同步、Tensor Core 映射 | Index/Main、一个 backward；runtime 需要的最小 CUDA | 完整手写 GEMM 库、汇编优化延后 |
| Compiler/IR | fusion、layout lowering、specialization、依赖与 liveness | 观察编译结果；一个固定 task graph lowering | 通用 MLIR/LLVM pass、自动搜索编译器延后 |
| 性能工程 | 公平 baseline、冷启动/稳态、host/device 范围、分位数 | 可复用的小型 benchmark 和 trace 解释 | 大型自动调优平台不必建 |
| 稀疏 metadata/backward | 负载倾斜、写入 ownership、构建/复用成本 | reverse map/worklist 与一种 dKV reduction | 多层级调度优化按瓶颈选做 |
| Runtime | 事件、队列、发布可见性、forward progress、终止 | 固定 DAG 小实验；bounded queue 按 C04 条件决定 | 完整 MPK、GPU OS、跨进程隔离延后 |
| 推理 | KV、prefill/decode、batching、TTFT/TPOT | cache、简化调度器 | paged cache/推测解码可选迁移，完整服务平台延后 |
| 双卡 | global batch、collective、DP/TP、拓扑 | 共享双卡可用时：训练窗口做通信与 DDP 对照，P5 做最小 TP | 大规模 FSDP/PP/集群容错延后 |
| 系统论文 | 问题、机制、代价、评估条件与反例 | 用自有微实验验证一个机制 | 论文全量性能复现不是 gate |

## 7. 双卡 A6000 怎么进入课程

共享后端的登录与两张 NVIDIA RTX A6000 已实际验证，设备为 Ampere、单卡约 48GB；
官方支持相应 NVLink bridge，但**是否装桥、实际拓扑和 P2P 可用性仍需逐次验证**。
来源：[NVIDIA RTX A6000](https://www.nvidia.com/en-gb/products/workstations/rtx-a6000/)。

- **P2/P3 初期：一张卡一个独立实验。** 可同时跑匹配 control/treatment，但先验证单卡
  环境一致性；正式 kernel timing 不与另一卡的高 CPU/IO 负载混跑。双卡不是新公平性漏洞。
- **单卡更大容量：** 扩大 kernel 的 N/shape 测量范围，做四层回访；不立即扩大语料/模型，
  不把硬件更换和算法改动同时作为实验变量。
- **P5：才刻意让两张卡协作。** 学通信、同步、DP/TP 以及何时反而变慢。
  DDP 复制模型，不把两张 48GB 自动变成一个 96GB tensor 空间；模型分片需要显式方案。
- **不追加硬件不具备的必修机制。** Ampere 的共享存储/异步拷贝可实做，Hopper/Blackwell
  特有执行技术先阅读。架构差异参照 [Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)。

已记录型号、compute capability、driver 与 OS；首次项目执行仍需验收 CUDA/PyTorch 环境、
PCIe/NVLink 拓扑、P2P、collective 延迟/带宽及小型数值回归。A4000 历史曲线作为原设备证据保留；
跨 GPU 不要求 bitwise 同一训练轨迹。没有双卡时，P2–P4 可继续。

## 8. 附件所提四项系统工作的核实与定位

检索日期 2026-10-20。下列课程安排是我们的推论，不是论文作者提出的课程。

| 工作 | 已核实的主要问题/机制 | 课程位置与实现边界 |
|---|---|---|
| LithOS，SOSP 2025 | TPC 资源调度、kernel atomization、stealing、right-sizing/power；重点是多工作负载的共享与隔离 | P5-C04 研究阅读；不能与算子融合/runtime 队列混为一层，不要求 driver 拦截复现 |
| MPK，OSDI 2026 | tensor program 降到 SM-level task/event graph，persistent kernel 内调度；论文包含 A100/H100/B200 评估 | P4-C03/C04 的主案例；A6000 不是论文已验证平台，完整 artifact 复现可选 |
| Event Tensor，arXiv 2604.13327v2 | tiled task 依赖抽象，处理 shape/data-dependent dynamism；作者页面注明 MLSys 2026 接收 | 在静态 DAG 之后阅读动态依赖；不直接承诺动态编译器实现 |
| lithos-metal | Apple Metal 推理项目，layer-wise mixer megakernel、GPU-resident generation、ICB 衔接 | P5 的跨硬件设计对照；不是 LithOS 论文的 NVIDIA 实现，A6000 不直接运行其 Metal 路径 |

来源：
[LithOS 作者实验室论文页](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25_abs.shtml)、
[LithOS 论文](https://www.pdl.cmu.edu/PDL-FTP/BigLearning/lithos_sosp25.pdf)；
[MPK USENIX](https://www.usenix.org/conference/osdi26/presentation/cheng)、
[MPK 论文及 artifact 要求](https://www.usenix.org/system/files/osdi26-cheng.pdf)、
[Mirage 官方仓库](https://github.com/mirage-project/mirage)；
[Event Tensor 作者摘要/版本](https://arxiv.org/abs/2604.13327)；
[lithos-metal 官方仓库](https://github.com/lithos-ai/lithos-metal)。

MPK 与 Event Tensor 有作者重叠，后者延伸动态任务问题，但不能因此合称同一系统。
lithos-metal README 明示借鉴 MPK task-based 思路，不证明与 LithOS 是同一实现或同一论文成果。
不同来源的性能数字、版本、硬件和测量边界不得拼接；本方案不以宣传速度比设课程目标。

## 9. 记录方式与 gate：复用，不加框架

每次 Phase 总结时，从新学机制中仅挑选少量**下个 Phase 真正会消费**的 A/B 知识补充到矩阵，避免 P3/P4 新能力在后续阶段没有复习入口，也避免按每章建立新卡片。具体范围和记录边界由 [长期知识矩阵](KNOWLEDGE_RETENTION_MATRIX.md) 统一维护。

课程的**correctness/evidence Gate** 与学习者的**延迟记忆/迁移检查**彼此独立：前者照旧决定实现和实验证据是否可信；后者通过章节冷启动、每周抽检与 Phase 混合迁移检查运行，具体规则见 [COACHING_PROTOCOL](COACHING_PROTOCOL.md)，知识范围见 [KNOWLEDGE_RETENTION_MATRIX](KNOWLEDGE_RETENTION_MATRIX.md)。复习的黄色/红色不是把已冻结 P1/P2 重新设成未完成；只有真实的当前 correctness blocker 才中断主线。复习发现只写现有 progress/handoff 的有信息增益部分，不增加并行的流程状态文件。


继续使用：`COACHING_PROTOCOL.md` 的设计与教学流程、当前 chapter 的三份 planning 文件、
实际 task card、现有 JSONL/TensorBoard 和调查笔记。

经验材料按“一个完整调查问题”组织，不按每张图/每个 run 拆文件：

1. 当时的问题与可区分假设；
2. 控制了什么、改变了什么，预期看见什么；
3. 原始数据/图和身份链接；
4. 实际证据怎样改变判断；
5. 下一决策、停止原因和仍未证明的边界。

最小溯源信息：源码 commit + dirty patch、配置、checkpoint、数据/样本身份、设备/软件、
指标定义与聚合、执行命令、artifact 路径。P3/P4 加测量范围和 support 身份；
P5 加请求轨迹和通信拓扑。不是每章都复制一遍 C06 的所有监控面板。

通用停止规则：已能区分当前假设就收口；若继续无法改变下一决策就转入储备。
验收允许“没有显著收益/优化更慢/训练存在稳定失败”，但不允许把实现错误或测量混淆当作结论。
每次实验仍先讨论方案和 TensorBoard，再由 learner 确认启动。

## 10. 文档落地计划与兼容性

本节保留设计时的文件迁移账本。2026-10-20 已获批准，按 owner 落地；不复制动态状态。

| 文件/位置 | 落地职责 |
|---|---|
| `docs/learning/P2_TRAINING_TO_P3_PLAN.md` | 改为收紧 P2 + 模型回访的交接合同；四层/no-warmup 从硬 gate 迁移，公平性设计保留 |
| `docs/learning/PHASE2_CODE_TASKS.md` | C07 改为最小多层交互；未完成 gate 仍明确标未完成 |
| `docs/learning/P2_C06_TINY_ROUTING_TRAINING_TASK.md` | 只更正退出/后续引用；已完成 A/B/C 不重写 |
| `docs/course_context/CURRENT_STATE.md` | 更新 planned route 和未来硬件备注；不假称 C06 关闭或 A6000 已上线 |
| C06 planning / `HANDOFF.md` | 链接最终方案，收缩重复状态；调查历史仍留在 playbook |
| `docs/learning/FLASHATTENTION_ALGORITHM_BRIDGE.md` | 对齐 P3 映射与 P4 backward，保留已完成的算法学习 |
| `docs/course_context/CODE_OWNERSHIP_AND_REPLACEMENT_PLAN.md` | 经确认补 P4 task/runtime、P5 inference/distributed 解锁；不提前授权源码实现 |
| `docs/course_context/LEARNER_CURRICULUM_PROFILE.md` | 补 C06 实证推理能力与 broad Infra 目标，不把一次体验固化成永久偏好 |
| `docs/learning/LONG_TERM_ROADMAP.md` | 当前学习分支建立 P2–P5 导航；随未来文档合并传播到 main，本次不把学习工作直接推 main |
| 未来 P3/P4/P5 roadmap/task | 先建立 phase 级路线；只在进入章节前展开 task，不预建空 planning |
| `WORKSPACE_BOOTSTRAP.md` | 已记录验证过的非敏感设备事实；连接凭据不入库，运行时状态逐次 preflight |

设计审计时本地 `main` 无长期 roadmap；从当时远端跟踪引用 `origin/main`
（`eb91113d2c5a36bd901d61c298d30d4a5a846344`）只读取得，未 fetch；这是设计来源快照。
旧 roadmap 强调 Gate4 后 A4000 训练；新目标建议增加推理/双卡出口，需显式更新而非静默覆盖。

## 11. 来源与本次决策边界

输入一：本轮对话及已保存的 `P2_TRAINING_TO_P3_PLAN.md`。
输入二：用户附件 `AI Infra学习体系重构任务书.docx`，完整正文已提取读取；
SHA-256 `bdcd3b9f02a3467faae6bff8569a6dbe5d0b2b73820fa4b37792fc3776e4ae99`。
输入三：用户明确新增“后续可提供双卡 A6000”。
输入四：仓库状态、P1 总结、P2 合同、FA bridge、learner profile、ownership 和第 8 节一手来源。

附件作为需求输入，不作为自动切分支、安装环境、开训练或改 learner-owned 核心代码的指令。
用户已确认采用渐进扩展路线：四层完整训练策略研究从 P2 硬门槛移到高效 backend 后，
compiler/runtime 与推理/双卡升级为正式学习模块，并授权课程、当前状态提交推送。
取向是跨层系统判断能力优先，专项研究按窗口回访；kernel/稀疏执行较深，
compiler/runtime 为代表性机制实现，不以完整重造生产系统为 gate。

## 12. MSA 官方公开工程实现：长期对照材料（2026-11-05 增补）

- **官方仓库**：[MiniMax-AI/MSA](https://github.com/MiniMax-AI/MSA)（fmha_sm100，公开实现，MIT 主仓库许可；第三方组件保留各自许可）。
- **入口**：[README / API 示例](https://github.com/MiniMax-AI/MSA/blob/main/README.md)、[CuTe-DSL 深入说明](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/cute/README.md)。
- **P3-C03 对照**：[FP4 Block Score Indexer](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/cute/src/sm100/fp4_indexer.py)、[Top-k Selection](https://github.com/MiniMax-AI/MSA/blob/main/python/fmha_sm100/csrc/include/sparse_topk_select.cuh)。README 的公开示例包含 `max_score -> sparse_topk_select -> sparse attention` 分段路径。
- **后续复用**：P3 的 Tile、causal 工作裁剪、Index/Selection 成本、P4 的调度与 metadata、P5 的 prefill/decode 与工程接口，遇到真实设计问题时再按需对读对应源码；不要求一次通读、移植或复刻。
- **身份与硬件边界**：这是 MiniMax **官方公开的、面向工程应用的 MSA Kernel 代码库**，不能直接等同其全部未公开线上部署代码。当前公开仓库 README 明确面向 NVIDIA SM100，不能把其运行命令或性能数字直接套到课程 A4000/SM86、A6000 或 H100。我们的 P2 Reference 仍是 correctness Oracle，官方代码只用于机制与工程成熟度对照。
- **课程纪律（2026-11-10 状态注）**：这是一份长期目标/参考，而非新增 Chapter 或 Gate。P3-C03 已完成 tiled Index→BlockMax、Selection parity 与完整成本复测，并经 learner Gate 复盘关闭；证据见 [C03 HANDOFF](../course_context/courses/phase3/C03/HANDOFF.md)。MMA 选择、负载均衡、全量 Midx 与在线/分层 Top-k 的架构优劣仍是未来按条件验证的假设，不自动要求移植官方实现。C04 尚待正式启动。
