# Learner Curriculum Profile

## Purpose

This is a living document for the learner's personal course-design and coaching preferences across the MSA project and later technical learning projects.

It is **not** a rigid teaching script. It records stable preferences, current implementation maturity, lessons from completed phases, and hypotheses that should be re-evaluated as the learner becomes more experienced.

Course design should consider all important dimensions together. No single rule such as “always simplify”, “always learner-first”, “always one concept per chapter”, or “always maximize technical completeness” should dominate the curriculum at the expense of the others.

## 1. Course-design objective

A strong course should optimize several dimensions simultaneously:

- technical correctness and completeness;
- dependency order and conceptual continuity;
- clear explanation logic;
- gradual difficulty growth;
- visible position in the whole system;
- appropriate chapter/checkpoint granularity;
- theory-to-code pacing;
- implementation feasibility for the learner's current coding fluency;
- correctness evidence and independent Oracles;
- failure diagnosis rather than only happy-path completion;
- engineering realism without premature production complexity;
- performance awareness with clear phase boundaries;
- transfer to broader systems and future projects;
- long-term recoverability of learned code and reasoning.

Different chapters may weight these dimensions differently, but important dimensions should not be ignored without an explicit reason.

## 2. Current learner profile

### Stronger areas

The learner can often understand and verbally explain algorithmic intent before being able to implement it fluently. In Phase 1, the learner became comfortable with core GQA mapping, causal support, masked-versus-gathered attention semantics, basic FLOPs/bytes/arithmetic-intensity reasoning, CUDA Event timing, and the distinction between transparent Reference behavior and production-kernel performance.

The learner benefits from symbolic derivation, shape ledgers, independent Oracles, small controlled experiments, and explaining the meaning of an implementation in their own words.

### Current bottleneck

Conceptual understanding and implementation fluency are not yet synchronized.

A frequent state is:

```text
I understand what the algorithm should do
-> I can describe the expected tensors
-> but I do not yet know which PyTorch operations/APIs to combine
-> therefore a blank-page implementation can feel impossible
```

This should be treated as an implementation-knowledge gap, not automatically as a conceptual misunderstanding.

The course should distinguish at least:

- concept difficulty;
- mathematics-to-tensor correspondence difficulty;
- PyTorch/API implementation difficulty;
- codebase-integration difficulty;
- new tool/domain difficulty.

## 3. Preferred explanation style

### 语言与机制讲解偏好（详细执行以 COACHING_PROTOCOL 为准）

面向 learner 的 Codex 解释、注释、docstring、scaffold TODO、review 和解释性报错采用中文；代码标识符、API、shape、公式及必要的英文术语保留原拼写。术语须有可指认的真实对象，中文表述不能牺牲机制深度。

有效教学通常遵循：**为什么要引入这一层 → 旧方法的具体限制 → 新机制如何实际工作 → 用同一任务展开数据与执行 → 对应数学/Tensor/API → learner 亲手验证与解释原始证据**。这是思考顺序而非强制八段式模板；已懂的内容不重复讲，首次进入新领域要补足真正的基础。

进入新 Chapter 要说清相对上一章保留/改变了什么、为什么需要新模块、下游谁消费结果，但不应在每一轮重述课程全貌。概念本身复杂时允许深入全面讲解，不以人为限字数回避基础问题；用户只问局部 API 时直接回答。

## 4. Learner-first 与数学到代码

Learner 通常能提前理解数学和目标，却可能因 Tensor 表达、API 或陌生工具无法从 blank page 实现。对于实际已懂的机制，独立提出语义中间状态和架构有较高价值；对于新机制，应先由 coach 主动讲授，提供足以迁移的例子，而不是在尚未学会时要求自主猜测。Phase 1 Profiler 和 P3-C02 IR 学习是需要真正新领域教学而非一串 API 的典型案例。

有效的数学到代码方法是把一个数学步骤与当前/目标 Tensor、shape/axis、操作/API 和实际验证对应起来；完整模块和最终消费者始终可见。任务拆解和 scaffold 的执行细节由 [COACHING_PROTOCOL](../learning/COACHING_PROTOCOL.md) 唯一维护。

## 6. Learning-oriented code comments

Code comments are an important learning artifact for this learner.

The learner often rewrites comments to translate implementation details into their own mental model. Comments should therefore help preserve the bridge between:

```text
mathematics
<-> tensor meaning / axis ownership
<-> PyTorch operation
<-> concrete syntax
```

High-value comments explain one of the following:

- why a code block exists mathematically;
- what a tensor means and what its important axes represent;
- why a shape transformation is needed for the next mathematical operation;
- what a newly learned API does in this specific context;
- where a local row/group/selected tensor eventually reads from or writes back to.

Low-value comments that merely restate syntax, such as “reshape tensor” or “compute max”, should be avoided unless they add semantic information.

After an important implementation checkpoint, a short learner-driven annotation pass may be useful so the code remains understandable after a long break.

## 7. Chapter and checkpoint granularity

大型章节按自然系统依赖推进；一个 helper 或 API 不应单独构成课程。Learner 更适合围绕一个完整主题渐进学习、看见完整模块及消费者，并在每次讲清一个核心机制后有自然的追问机会；教学阶段不必在单次回复内讲完。细粒度 checkpoint 是定位卡点和验收的辅助，不用来人为阻断完整实现；不得因讲义/输出长度删减必要内容。缺少新概念背景时，应先给必要的完整教学，再交给 learner 主导设计，不默认以任务或测验为开场。

Phase 1 C01–C03 平衡较好；C04 的数学到 Tensor 对应需要有序推进；C05 Profiler 引入多个新工具/领域时，技术上合理的任务仍可能具有很高学习门槛。工具学习应由真实问题驱动，以可理解的示例和因果解释连接实际任务，避免配置项和计数器目录式教学。

## 9. Evidence-driven learning

A successful implementation should not be accepted only because it runs or because the final loss decreases.

Whenever practical, design evidence that isolates the mechanism being learned:

- hand-computable examples;
- independent semantic Oracles;
- property tests;
- boundary cases;
- autograd/reference comparisons;
- controlled faults;
- controlled comparisons with a written hypothesis;
- explicit evidence boundaries describing what a measurement cannot prove.

Phase 1's independent support/attention References, manual-backward comparisons, CUDA Event timing, and Profiler attribution are important positive examples.

Failure diagnosis is part of the learning objective. The learner should understand how to separate semantic failure, contract failure, gradient/ownership failure, state failure, data failure, and performance/execution failure.

## 10. Scope and maturity management

Course content should distinguish among:

- core concepts that must be mastered;
- core implementation work that must be completed;
- concepts that should be understood but need not be implemented yet;
- useful enrichment or transfer exercises;
- explicitly deferred production concerns.

Do not let optional maturity work become an accidental blocker for the core phase.

Likewise, do not remove important engineering/performance context merely to make a course feel simpler. Instead, explain its role and assign the appropriate depth for the current phase.

Phase 1 demonstrated the value of keeping transparent References frozen even when they are slow, while deferring vectorization/fusion/kernel work to later phases.

## 11. Phase 1 retrospective baseline

### What worked well

- The large route `support -> semantic Oracle -> gathered execution -> backward -> GPU evidence` was strong.
- C01-C03 were generally smooth and logically progressive.
- Independent Oracles and narrow tests built confidence before optimization.
- Learner-first reasoning was useful when the implementation search space was manageable.
- C04's mathematics-to-code correspondence was valuable when progressed incrementally.
- Shape ledgers and semantic naming helped restore context after breaks.
- CUDA Event and Profiler ultimately established a useful separation between latency measurement and execution attribution.
- Frozen References prevented premature optimization from destroying semantic Oracles.

### What created friction

- C04 became substantially harder than C01-C03 because mathematical backward and concrete tensor/code implementation had to be aligned carefully.
- The learner did not primarily struggle because the backward formula was impossible; the difficulty was controlling the step-by-step mathematics-to-code correspondence.
- C05 theory/ledger work was relatively smooth, but Profiler introduced an entire unfamiliar domain at once. Parameters, APIs, tables, and trace analysis significantly increased the entry barrier.
- The learner can sometimes explain the intended algorithm while being unable to write any code from a blank page because required PyTorch implementation knowledge is missing.
- Fine-grained helper/API work can obscure the whole design when it becomes the visible structure of the lesson.
- Important code comments written in the learner's own language materially improve understanding and future recovery.

## 12. How to use this profile

### Dense core ownership preference

Learner 明确希望最终 active learner path 中的非平凡模型、attention、routing、训练
状态与 kernel runtime 都是自己亲手重建的代码；初始 seed 可以保留为只读 Oracle，
但不能永久充当黑盒核心。实现顺序应遵循“先完整理解调用链，再逐个 component
reconstruction/promotion”的模式，而不是要求 learner 在不了解 model shell 时直接
接入新算法。

对已有 baseline 的正确支持方式是：保留它用于差分、回归与恢复，不代写其替代品；
让 learner 为每个核心机制亲写一个 hand evidence 或 semantic Oracle，Codex 只补充
重复性 test matrix 和运行脚手架。这个偏好适用于后续 P2–P7，但不授权重写已冻结的
learner-owned Phase 1/P2 References。

Before designing or revising a phase/chapter, review the curriculum across multiple dimensions rather than applying one rule mechanically.

Useful review questions include:

- Is the technical content complete enough for the phase objective?
- Are prerequisites and chapter order natural?
- Is the explanation path simple and direct?
- Does difficulty rise reasonably across concept, implementation, and tooling dimensions?
- Is the whole-system position visible?
- Is implementation support appropriate for current coding fluency?
- Are new APIs distinguished from new domains?
- Can the learner build the math-to-code mapping rather than only copy it?
- Will comments and notes allow the code to be understood again later?
- Does every important mechanism have evidence that actually isolates it?
- Are failure modes taught where useful?
- Are optional, transfer, and production concerns correctly scoped?
- Does the course leave reusable reasoning patterns beyond the specific algorithm?

## 13. Living-document policy

### 2026-10-20 经确认的课程取向

learner 在审阅得失后接受“跨层系统判断能力优先”：MSA 是连续案例，而非穷尽全部专项
研究后才进入 GPU 的门槛。kernel/稀疏执行深入实现，compiler/runtime 采用代表性机制，
推理与双卡成为正式后续模块；不要求重造完整生产框架。
四层与完整训练策略研究必须正式回访，不能以主线推进为由无声丢弃。

C06 中已反复展现的数据阅读、假设修订和证据边界判断应作为后续教学起点。
保持先商定实验和 TensorBoard、再启动、再共同解释的节奏；不把这条偏好解释成
每个异常都必须无限排查。当前路线详见 `docs/learning/AI_INFRA_CURRICULUM.md`。

### 2026-11-01 P3-C02 实际教学摩擦与修正

**失败模式（多轮复现）**：未先说清 GPU 工作是怎样从数据任务分配到 CTA、Warp、SM，就直接用 Triton API/术语表和小算术题推进；概念越多反而越难辨别。随后按同一真实任务解释每层为什么存在、如何协作、资源边界与反例，learner 明确反馈清晰度提升。应将**因果解释深度和能否被 learner 独立复述**作为质量判据，而不是解释篇幅、图表多少或 Gate 速度。

**明确偏好**：GPU/编译/Profiler 等实验必须由 learner 本人实际运行、看到完整原始输出、先做个人观察和解释，才接受助手提供统计与分析；“Codex 自动跑完，只交摘要”被明确否定。此处是学习偏好与历史反馈；执行规则只由 [COACHING_PROTOCOL](../learning/COACHING_PROTOCOL.md) 维护，不在 profile 复制。

**当前技能约束与成功修复**：learner 在本次之前没有 LLVM IR、PTX、汇编或其他编译器中间表示阅读经验。把完整 TTGIR/PTX 直接交给 learner 并要求自行找证据，是一次明确的教学设计失败；raw-first 不等于 blind-first。有效修复路径是先确认背景，再沿真实文件按“单行 IR 句型与类型 → `loc` → blocked layout → `tt.reduce` → PTX 指令/寄存器/predicate → 线程地址 → warp shuffle → shared memory/barrier → 写回”逐层建立语法和机制。learner 随后能独立手推线程读取位置、识别 shared-memory 跨 warp 桥接并追问通用 lowering 的冗余操作；这是本轮有效的即时理解证据，但尚不是跨日保持或独立阅读陌生 Kernel 的证据。

### 2026-10-29 确认的长期记忆机制（待实测）

learner 认可在继续 P3–P7 主线时建立简单、持续的知识保持机制，不接受“P1/P2 复习一次就算永久掌握”，也不希望在每个 Phase 结束时按历史阶段逐章重学。试行：新章相关旧知识 5–10 分钟无提示冷启动、学习活跃周约 20 分钟滚动抽检、Phase 结束 45–60 分钟跨阶段迁移；通过旧机制在新工程任务中的真实复用提高保持。只对数学/Tensor/ownership 等关键能力保持长期独立提取；API 和实验历史数字按需查阅。错因分提取不足与机制/迁移缺口，不因简单 API 遗忘重教整章。

这些是 2026-10-29 的**历史试行安排，不是该机制已经有效或 learner 已经长期记牢的实证结论**。2026-11-18 已取消固定时长与按小时触发的教学约束；保留自然复用、轻量抽检和阶段迁移，当前规则以 Coaching Protocol 为准。知识优先级和历史证据见 `docs/learning/KNOWLEDGE_RETENTION_MATRIX.md`；执行规则由 `docs/learning/COACHING_PROTOCOL.md` 唯一维护。经过 P3 实际使用后再评价是否调整频率、负担或是否值得准备离线 PDF 题册。

### 2026-11-18 P3-C04 收口后的能力与行为观察

**当前技能约束（随实践更新，不固化为性格）**：数学理解领先于 Tensor→Triton 表达流畅度。改变 ownership 后对轴、stride、mask、online state 的重建还需提高自动化程度；已经亲手完成 Sparse Main 并通过 fixed/dynamic/full-support GPU 正确性。不能因此推定陌生 Kernel 独立实现速度或跨周保持。C05 的训练重点是普通 Triton 物理布局/复用与单一受控 patch 的完整优化闭环；C06、P4-C03 与 P5-C02 在真实新任务中恢复 shape 和 ownership，而非重讲整章。

**有效且应复用的行为**：learner 对统计分母、单位、计数集合和数学 support 语义敏感；会主动算理论基线（cp.async 固定差额→预取→PTX 核实），会质疑不恰当实验（Full Support 不验证 Selection、独立计时），会从执行机制回到架构与 IO 成本（KV-outer、partial merge、causal exposure、packing）。应由 learner 先提出调查目标和 best guess，导师指明原始文件/视图/统计合同，learner 先解释，再比较竞争假设。独立完成新问题的指标定位与证据采集仍待练习。

**稳定偏好与失败模式**：用户此前确认“一次一个完整机制/阶段”，要求保留完整因果深度，允许打断，不因小 API 遗忘或题面含糊强迫反复答题；2026-11-19 澄清此处“阶段”是知识主题，而非单次回复范围。S05 的真实问题引出了高价值扩展，却未及时收口；learner 明确要求非阻塞主题后置至具体消费者，已学内容完整复盘而非删除。导师负责主动管理范围，扩展先征求同意。官方实现比较应在自主设计冻结后再经 learner 确认，不提前泄露答案。历史 elapsed calendar 不冒充实际学习小时。操作规则由 COACHING_PROTOCOL 唯一维护。

**下次复用入口**：[C04 Learner Notes / 个人能力与行为复盘](../learning/phase3/C04_LEARNER_NOTES.md)、[C04 Gate Handoff](courses/phase3/C04/HANDOFF.md)。本条为本章观察，不是新的课程 Gate 或强制全量复习清单。

### 2026-11-18 路线修订：learner 明确确认的长期目标与教学偏好

- 目标是以研究分析为核心竞争力、主导 Infra 侧技术，与算法老师共同设计 Infra-friendly 算法；通用工程基础支撑完整训练/推理、研究验证及实际落地，不以成为专职 Kernel Engineer 为目标。长期专项为 KV Cache/压缩、Realtime、跨模型状态。
- 必须亲手做核心机制、允许磕碰。重要的不是全部代码终身手写，而是曾掌握且能够独立恢复、识别 AI 设计错误、接管修复。分析与拆解权归 learner，不能只练填代码。先给足必要背景和工具，不替代核心推理。
- 采用 P3→P4→P5→P6→P7 内聚主题的线性顺序，专项研究与独立训练可提前消费基础；保持及时章/阶段总结和验收，沿途积累资产，作品包装不是学习目的。
- Gate 提前明确必须验收的能力范围，具体题目和条件根据真实进展在验收前确定；不接受纯定性判定，也不提前冻结远期详细指标。取消刚性时间预算，以真实学习价值和目标证据控制范围。历史事实可因证据纠错，主线有实质偏差时果断修订。

以上是明确确认的目标/偏好，不是新的个人能力实测结论。执行规则和课程范围分别见 COACHING_PROTOCOL 与 AI_INFRA_CURRICULUM。

### 2026-11-19 C05-S01 教学入口反馈

Learner 明确指出启动提示词没有起到引导学习的作用，并认可将教学设计与工程/验收设计分开：备课必须确定真正新增的知识和因果推进，coach 先教会必要机制及控制手段，之后才要求自主设计与实践。先讲清内聚机制、非任务清单或术语目录。同日实际启动 S01 时，learner 指出整段 A 一次性输出导致追问和回查困难，明确要求分轮讲授、保留机制深度；不重新引入碎片化问答或固定篇幅。已读/已讲不自动证明掌握，不对 S01 完成度作未经确认的推定。该条是教学设计反馈；不是新个人能力缺陷或 Gate，具体执行集中于 COACHING_PROTOCOL 与对应 Start Card。

### 2026-11-20 引导式互动与迁移指针

针对新 ownership 下 Math→Tensor/Axis/State 迁移的不稳定与此前讲授/提示摩擦，采用主动建构、受控变式及最小充分支架；放行旧题仅表示继续。具体执行规则见 [COACHING_PROTOCOL](../learning/COACHING_PROTOCOL.md)，本条不构成教学效果已验证或跨周保持结论。

This profile should evolve after every major learning phase.

New observations should be classified as one of:

- **stable preference** — repeated across phases and likely reusable;
- **current-skill constraint** — important now but expected to diminish with practice;
- **successful pattern** — worked well and should be reused where relevant;
- **failure pattern** — created avoidable friction;
- **open hypothesis** — plausible but not yet supported by enough learning experience.

Do not convert a single successful or frustrating episode into a permanent hard rule without further evidence.
