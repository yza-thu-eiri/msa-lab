# P3-C05 · S04 Start Card — Structural Optimization Design & Implementation

2026-11-28 learner 明确授权关闭 S03、同步状态并进入 S04；本卡为独立新对话入口。动态状态唯一以 [CURRENT_STATE](../../../CURRENT_STATE.md) 为准；范围与 Gate 以 [TASK](TASK.md) 为准。S03 已收口；本次不修改源码或运行实验。

## 研究问题与真实起点

针对 Q Hoisted High 的实际访存依赖暴露，在保持 Sparse Main 数学/数值/ownership 合同下，能否用有限额外状态实现可验证的结构优化？基线 `runs/p3_c05_gluon_sparse_main/sparse_main_gluon_q_hoisted.py`（blob d7e4fb6d42a3490b0928cab477f7bd837d67f62e）。S03 工程证据见 [S03 Review](S03_REVIEW.md)，本轮自主设计过程见 [Learner Notes](../../../../learning/phase3/C05_LEARNER_NOTES.md) 和 [findings](findings.md)。

K8 High 原 SASS：K 两个主要直接消费者 Long Scoreboard All Samples 4664+493=5157，V 四个对应 PRMT 直接消费者为0；支持 K 暴露依赖而非 V 整条路径无压力。该结果不是访存服务时延、关键路径贡献或预期加速值。既有热计时/NCU 不替代新变体测量。

## 已确认的首轮设计（learner 提出，coach 审查）

- K-only 单级跨迭代预取。先首块 Load；稳态消费 current K 并在其消费前发射 next K；尾块单独消费。逻辑 carried state 为 k_cur 与 blk_cur，另保留原 m/l/acc。learner 最终确认保存 blk，避免重复读取 block ID；V 同轮加载，派生 metadata 可重算。无需手工 shared ping-pong 或 cp.async 作为第一版前提。
- valid_count=0 不读首/末块并保持原空支持语义；=1 跳过稳态；一般 N>=1 有 N-1 次稳态及一次尾部消费；奇偶均支持。保持 selected-only、causal/tail、O/LSE、遍历顺序、dtype、CTA ownership、layout 与 frozen Oracle。各轮 K/blk 必须匹配。
- 预测（待证）：K consumer 暴露等待减少；逻辑 K/V/Block ID 读取和 HMMA 工作不增加（实际计数核验）；额外 K live range、地址重算、MOV、静态代码及寄存器/occupancy/spill 可能抵消收益；V 等待可能重新暴露。时延不保证下降。
- 纸面设计已审查，不是实现、编译证据或性能 PASS；不预置完整模块树/代码或强制下一优化对象。

## 2026-11-28 历史 Teaching Progression / 实际第一步（初次启动）

1. 新对话直接接续 **learner 主导实现拆解**：从实际基线入口和调用链出发，让 learner 提出变体文件与接口、核心函数组织、数据流及边界处理、最小正确性验证。必要时 coach 先用独立最小例讲清 Gluon loop-carried Tensor、动态分支/类型 layout 一致性或 jit helper；不把已掌握的 DAG/流水线重新讲一遍，不用陌生 API 猜题。先审查 learner 方案，核心实现由 learner 完成。
2. learner 亲手实现、调试，先做独立 Oracle O/LSE 与基线 parity；覆盖 0/1/2/奇数/多块、causal/tail 和有效前缀等合同允许的边界，先核对 fixture 能否合法表达空支持，不制造非法输入。保留代码身份、失败、命令和原始输出；不修改 C04/Reference/C03 或现有 High 基线。
3. correctness 成立后检查真实编译产物：TTGIR carried values、PTX/SASS 实际 Load 与 consumer 的位置、回跳与尾部；资源与动态工作预测。由 learner 首读和解释，coach 辅助核验。性能计量及完整归因按 TASK S05，经明确同意才启动该单元；本单元可以收集必要编译/诊断证据，不提前宣布 Milestone B。
4. 本人要求优化到能力边界，而非仅做够最低次数。首轮完整工程闭环后，以真实证据及新增机制学习价值决定是否修订/新增候选；若局部知识/API 缺口可补则先教后继续，若需要大规模后续领域或边际学习价值低则收口。不承诺固定次数、速度收益或任意扩大章节；不把预审候选作为必须完成清单。S04/S05 的阶段切换和追加实践按实际进度及 learner 确认办理。

## 权限与证据

网页导师负责机制、审查和证据归因支架；本地 Codex 可协助授权的机械脚手架、API、集成和归档。核心设计/实现、GPU 与 Profiler 运行、原始输出初判归 learner；本次无代跑或修改 learner-owned 源码授权。冻结 baseline/Oracle，保留现有 runs。导师侧预审内容保密，不读取/披露给 learner 作为提前答案。S05/C05 Gate/C06 未激活；Gate 仍以 TASK G01–G07 为准，实际验收前再确定细则。

## 历史独立启动提示（初次启动，不用于当前续学）

> 请正式启动 P3-C05-S04（Structural Optimization Design & Implementation）。先核验 yza-thu-eiri/msa-lab 的 learn/phase3 最新远端 HEAD，依次读取 AGENTS.md、docs/course_context/CURRENT_STATE.md、docs/learning/COACHING_PROTOCOL.md、C05 TASK 与 S04_START_CARD.md；按需回读 S03_REVIEW、Learner Notes、findings/progress、实际 Q Hoisted 源码及原始 NCU/SASS。S03 已关闭，不重讲。首轮 K-only Prefetch 的纸面方案已由我提出并经审查，直接进入我主导的实现拆解：代码组织、接口、跨轮状态、边界、最小正确性证据；不要代写核心实现或代跑实验。先补必要的局部 API/机制再让我设计，不重复已完成的推导。遵循 Start Card 的教学推进；完成首轮工程闭环后依据真实数据和学习增量决定是否进一步深入，不规定优化次数、不强求加速。保密导师预审候选，不提前给出后续优化答案或官方实现。及时归档实际进展；S05、C05 Gate、C06 不自动激活。

## 2026-11-30 续学教案 · Gluon → Physical Execution（当前入口）

本节替代上方历史启动提示作为**续学**入口，不回滚 S04、不另设 Study Unit 或 Gate。Learner 已做 Prefetch 结构修改并参与实测与归因；统计/原始数据与边界见 [findings](findings.md)、[progress](progress.md)、[Learner Notes](../../../../learning/phase3/C05_LEARNER_NOTES.md)。当前暂停 W 的细粒度归因和新优化设计；不是重新学习已掌握的 Occupancy、Scoreboard、单条指令或 Attention 数学。

**实际先修缺口**：learner 刚建立初步 Gluon 表达与单条指令阅读能力；从高级操作到线程/寄存器数据分布、物理动作、lowering、指令组的对应尚不稳固。此前导师从 NCU 热点直接要求判断冗余/优化，跳过此桥接，且局部深挖过长。这是教学设计缺口，不算 learner 未通过已教内容。

**能力边界**：能从源码预测物理操作类别、使用真实 TTGIR/PTX/SASS 核对代表性操作组、追踪对当前问题有用的局部数据依赖、联系 NCU 成本与源码可控性。可查阅文档和工具。无需脑内生成精确 SASS、穷举每条指令、构建完整 kernel 的 register-level DAG、预测 ptxas 精确调度或学习完整编译器内部实现。区分源码语义依赖、实际寄存器/内存依赖和动态发射/等待。现有 C05 TASK G01–G07 原样保留，具体 Gate 在实际验收前另定。

### Teaching Progression（按知识依赖，非一次回复目录）

| 顺序 | 核心机制、真实教材与能力停点 |
|---|---|
| A 数据分布 | 从 High 的 K tile 和已有 BlockedLayout、SliceLayout 出发，沿一个小 tile/若干 lane 解释 shape、register/lane/warp ownership、重复/广播；能由 layout 判断代表性元素归属与跨线程动作，不要求手算全部元素。 |
| B Layout Conversion | 延续同一 K tile 到 permute/convert_layout(dot_b)，区分逻辑转置、分布改变、寄存器内重排、warp shuffle 与 shared bridge；借真实 TTGIR/PTX/SASS 说明该次实际 lowering，不假定每种转换均产生全部动作。 |
| C MMA | 同一 QK 的 mma_v2、mma_layout、DotOperandLayout、accumulator、scale；说明物理 MMA shape、warp fragment、K 分段、累加与逻辑 tile 的关系；核对代表性 PTX/SASS 指令组，不逐条穷举。 |
| D Reduction / Online Softmax | 延续 scores→max/sum/exp→m/l/acc 的代表性段，解释线程内、warp 内及必要跨 warp 归约与数据分布、状态更新，核对真实指令组及同步条件。 |
| E 地址/Mask/控制流 | 从实际 block ID、ktokens、stride、token_valid、valid_score 出发，解释标量/分布式索引、broadcast、predicate、循环与编译特化，区分必要计算和可疑重复，借实际 IR 核验。 |
| F 综合迁移 | 先由导师完整示范一组，再共同读同类一组，最后 learner 借资料独立分析一个规模有限的新操作组：语义→物理动作→真实 IR/指令→关键依赖→成本和控制边界。代表性小案例即可；不设额外形式化 Gate。 |
| G 回归现有 Prefetch | 使用已归档 W/L/A、opcode 差异和 producer/consumer 证据，从已学机制出发判别必要工作、可能冗余与可控性。若存在可信修改才由 learner 自主设计并在获授权后实施/验证；若没有则保留失败结论，停止深挖。 |

A–E 是主题而非必须逐项重讲的课表；已熟悉的局部机制直接复用。每轮只讲一个连贯机制，不以目录、术语、长统计表或考试代替实际教学；陌生机制导师先示范，不让 learner 猜。机械统计与定位由导师/Codex 辅助；新实验、核心设计、实施及原始输出初判仍按协议分工。优先用已有证据，不主动重采集。

### 实际第一段教学

先读 `runs/p3_c05_gluon_sparse_main/sparse_main_gluon_q_hoisted.py` 的真实 layout 声明和 K load→QK 段，从 K tile 的逻辑 shape 与 BlockedLayout 如何分配给 warp/lane/register 开始讲。选一个最小可核的真实例子解释元素归属，后续再接 permute/convert_layout 和 MMA；不要第一轮倾倒整条 lowering 链。以 High 作为首次教学基线，K-only 留作对照与迁移。旧 `ir_dumps_q_hoisted/n256/` 等产物可按需读取，真实匹配条件先核对；NCU Source/SASS 使用已归档 run，禁止把不同配置/二进制强行对应为同一个实测。若缺所需产物，明确标教学示例或报告缺口，不伪造 lowering。

### 收口边界

- count=0 defensive 路径仍待完成，不能用 count 1–8 parity 代替。
- S04 尚未关闭；现有性能证据提前采集并归档，不代表 S05 已正式激活。完成必要教学、正确性边界及实际能力核验后，按 TASK 与 learner 确认收口/切换。
- 不要求新方案一定加速；不因指令计数增量自动认定可消除；不展开封存的导师候选、官方 MSA 方案或未来章节。

### 当前独立续学提示

> 继续 P3-C05-S04，按本卡 2026-11-30 续学教案执行 Gluon → Physical Execution 知识桥接。先核实 yza-thu-eiri/msa-lab 的 learn/phase3 最新 HEAD，依次读取 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md、C05 TASK 与本卡，回读必要 findings/progress/Learner Notes 和 High 源码/真实产物。保留此前 Prefetch 的全部工程证据，暂停 W 的微观归因和新优化设计，不重复宏观 W/L/A、单条 SASS 和已讲清的 Stall。我的 Gluon 编程和单条指令阅读仅初步建立，尚不能可靠从源码解释物理指令组；导师先按 A 的实际第一段开始讲授真实 K tile 的 layout/ownership，而不是重新给计划或要求我分析陌生指令。每轮一个机制，先讲具体过程，熟悉后共同分析再独立迁移。机械统计由导师负责。目标是源码到物理执行的可核对理解与工程判断，不是人肉编译器或完整 SASS DAG。保留 count=0 待办，不修改 Kernel、不代跑 GPU，不自动激活 S05/Gate/C06。
