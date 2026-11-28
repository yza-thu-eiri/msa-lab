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

## Teaching Progression / 实际第一步

1. 新对话直接接续 **learner 主导实现拆解**：从实际基线入口和调用链出发，让 learner 提出变体文件与接口、核心函数组织、数据流及边界处理、最小正确性验证。必要时 coach 先用独立最小例讲清 Gluon loop-carried Tensor、动态分支/类型 layout 一致性或 jit helper；不把已掌握的 DAG/流水线重新讲一遍，不用陌生 API 猜题。先审查 learner 方案，核心实现由 learner 完成。
2. learner 亲手实现、调试，先做独立 Oracle O/LSE 与基线 parity；覆盖 0/1/2/奇数/多块、causal/tail 和有效前缀等合同允许的边界，先核对 fixture 能否合法表达空支持，不制造非法输入。保留代码身份、失败、命令和原始输出；不修改 C04/Reference/C03 或现有 High 基线。
3. correctness 成立后检查真实编译产物：TTGIR carried values、PTX/SASS 实际 Load 与 consumer 的位置、回跳与尾部；资源与动态工作预测。由 learner 首读和解释，coach 辅助核验。性能计量及完整归因按 TASK S05，经明确同意才启动该单元；本单元可以收集必要编译/诊断证据，不提前宣布 Milestone B。
4. 本人要求优化到能力边界，而非仅做够最低次数。首轮完整工程闭环后，以真实证据及新增机制学习价值决定是否修订/新增候选；若局部知识/API 缺口可补则先教后继续，若需要大规模后续领域或边际学习价值低则收口。不承诺固定次数、速度收益或任意扩大章节；不把预审候选作为必须完成清单。S04/S05 的阶段切换和追加实践按实际进度及 learner 确认办理。

## 权限与证据

网页导师负责机制、审查和证据归因支架；本地 Codex 可协助授权的机械脚手架、API、集成和归档。核心设计/实现、GPU 与 Profiler 运行、原始输出初判归 learner；本次无代跑或修改 learner-owned 源码授权。冻结 baseline/Oracle，保留现有 runs。导师侧预审内容保密，不读取/披露给 learner 作为提前答案。S05/C05 Gate/C06 未激活；Gate 仍以 TASK G01–G07 为准，实际验收前再确定细则。

## 独立启动提示

> 请正式启动 P3-C05-S04（Structural Optimization Design & Implementation）。先核验 yza-thu-eiri/msa-lab 的 learn/phase3 最新远端 HEAD，依次读取 AGENTS.md、docs/course_context/CURRENT_STATE.md、docs/learning/COACHING_PROTOCOL.md、C05 TASK 与 S04_START_CARD.md；按需回读 S03_REVIEW、Learner Notes、findings/progress、实际 Q Hoisted 源码及原始 NCU/SASS。S03 已关闭，不重讲。首轮 K-only Prefetch 的纸面方案已由我提出并经审查，直接进入我主导的实现拆解：代码组织、接口、跨轮状态、边界、最小正确性证据；不要代写核心实现或代跑实验。先补必要的局部 API/机制再让我设计，不重复已完成的推导。遵循 Start Card 的教学推进；完成首轮工程闭环后依据真实数据和学习增量决定是否进一步深入，不规定优化次数、不强求加速。保密导师预审候选，不提前给出后续优化答案或官方实现。及时归档实际进展；S05、C05 Gate、C06 不自动激活。
