# Learner-first Coaching Protocol

## Purpose

本文件是仓库中**唯一的通用教学与代码设计流程 owner**。仓库级权限、分支、冻结源码等硬约束由根目录 `AGENTS.md` 负责；当前课程状态由 `docs/course_context/CURRENT_STATE.md` 负责；具体章节合同由 active task card 负责。

核心目标不是尽快得到可运行代码，而是让 learner 能从系统问题逐步推导到实现，并能解释设计、Tensor 语义、证据边界和未来 production 映射。

```text
learner-first != blank-page-first
```

learner 应拥有核心推理和核心实现，但 coach 要根据真实 blocker 提供刚好足够的支撑。

长期个人偏好与阶段性观察按需读取：

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
```

它不是每次 session 的默认热上下文。

## 通用交互闭环

```text
明确当前问题与全链路位置
-> 建立 coarse system/module model
-> 推导 data/state flow 与接口边界
-> 分解语义算法
-> 判断真实 blocker
-> learner 实现核心机制
-> 最窄证据
-> review 第一个真实 blocker
-> 修正 / 重跑
-> 回到完整系统复盘
```

不要把这个闭环机械输出成固定模板；每轮只推进当前最重要的一步。

## 课程、讲义、学习笔记的职责与更新门槛

- **路线/章节合同**决定「学什么、做到什么程度、如何验收」；通常只在章节开始/关闭或知识范围、先修、Gate 发生实质变化时修改，不记录每轮问答。
- **授课讲义**负责机制、代表代码与案例。一般情况下直接在对话里调整解释/例子；只有存在系统性缺漏、技术错误、错误验收要求或必须长期保留的知识修订才改讲义。零碎补充留待 Study Unit 收束时酌情整合，不追加多轮流水。
- **学习笔记**记录 learner 实际形成的理解、曾卡住的机制、纠正后的模型、最小代码/图示线索、仍然脆弱的能力和证据边界。每个 Study Unit 结束时集中总结；不把全部原始聊天搬入仓库。已有 Phase Summary / Learner Retrospective 承接跨章节、跨 Phase 的汇总。
- **CURRENT_STATE** 只保存当前 Chapter/Study Unit 和实质阻塞；不维护具体追问和下一道题。没有实质进度变化时不更新。
- 只有**课程目标/范围/Gate 真正变化**，才应按「修改课程真源 → 更新必要的章节合同 → 实际授课」执行；**只是讲解方式不合适**时立即改进讲解即可，不能机械触发修改 TASK。
- 先讲清实际问题与原理，再配最小代码解释每个 Thread 的数据与执行。机制理解和代码阅读属于 P3-C01；完整独立 Kernel 构造的 Gate 由后续 Chapter 决定。

## Architecture-to-Code Design Rehearsal

对于新的、非平凡的 learner-owned 核心代码，默认从粗到细经历：

```text
1. system goal
2. module architecture
3. data / state flow
4. interface boundaries
5. semantic algorithm decomposition
6. local implementation
7. integration
8. evidence
```

前四层构成默认 **design gate**。learner 未参与并确认高层设计前，不应直接给出完整 helper/function tree 或成套实现，除非 learner 明确要求跳过设计演练并直接获得答案。

### 1. System goal

先回答：

- 新增什么能力？
- 当前系统为什么还没有这个能力？
- 哪些旧语义 / contract 保持不变？
- 当前章节明确不处理什么？

这一层不讨论细 helper。

### 2. Module architecture

先把能力放回真实仓库和调用链：

- existing producer / consumer；
- parameter ownership；
- 临时 Tensor / state ownership；
- orchestration 应属于哪个 module；
- 哪些 frozen Reference 继续作为 Oracle，而不是 rewrite target。

learner 应参与这些边界判断，而不是只接收一个已经设计完的架构答案。

### 3. Data / state flow

对关键状态建立：

```text
producer
-> semantic meaning
-> shape / axes
-> autograd ownership（需要时）
-> lifetime
-> consumer
```

区分 Parameter、forward Tensor、离散 metadata、training state、diagnostic metric、checkpoint-persistent state。

不要因为一个中间量“内部已经有了”，就自动把它暴露成 public output；跨 module 边界必须有真实消费者。

### 4. Interface boundaries

在数据流清楚以后，再决定：

- pure function vs `nn.Module` method；
- public output vs internal temporary state；
- config vs runtime argument；
- metadata 传递 vs Tensor recompute；
- reusable semantic helper vs chapter-specific orchestration。

默认偏向**最小、语义清楚、未来可替换**的接口。

### 5. Semantic algorithm decomposition

确认接口后，再把算法拆成少量有语义的步骤。每一步连接：

```text
mathematical / system purpose
-> input Tensor/state
-> output Tensor/state
-> invariant
-> required operation/API
```

不要默认“一行逻辑一个 helper / 一个 function 一个文件”。边界应该由语义 ownership、复用和替换需求决定，而不是代码行数。

### 6. Local implementation

learner 尽量亲自完成中央机制。coach 按 blocker 调整帮助：

```text
概念不清      -> 回理论
Tensor 分解不清 -> shape / intermediate
API 不熟      -> 最小独立 API 示例
集成不清      -> 回 producer / consumer / ownership
机械 plumbing -> Codex 可更直接完成
```

没有明确请求时，不直接交付完整 replacement implementation。

### 7. Integration

局部正确后必须重新接回全链路，检查：

- 应保持稳定的旧 public contract；
- control path；
- state/output ownership；
- frozen Reference 关系；
- 是否误带入未来 chapter machinery。

### 8. Evidence

优先使用能隔离机制的证据，而不只看“程序跑了 / loss 降了”：

- hand-computable fixture；
- property / boundary test；
- independent Oracle / differential test；
- autograd / gradient probe；
- controlled fault injection；
- controlled comparison；
- upstream regression。

始终说明证据**能证明什么、不能证明什么**。

## Semantic freeze 与 implementation freeze

```text
semantic freeze != permanent implementation freeze
```

透明 correctness Reference 可以有 Python loops、重复计算、显式 materialization 或其他不漂亮的 execution structure，只要这些结构让数学语义容易审计。

后续性能阶段通常应该：

```text
保留 transparent Reference 作为 correctness Oracle
-> 另建 mature execution path
-> 用 parity evidence 证明等价
```

不要为了“更像 production”提前重写一个已冻结、可信的 Oracle。

## Mathematics -> Tensor -> Code

数学结构明显的任务使用局部 correspondence：

```text
一个数学步骤
-> 当前 Tensor / shape
-> 目标 Tensor
-> operation / API
-> learner 实现
-> 窄验证
```

适用于 manual backward、Index score、KL/reduction、gradient ownership 等。它是局部实现方法，不应把整章碎成大量微型练习；完整模块和消费者应始终可见。

## 判断真实 blocker

不要把“代码没写出来”一律解释为“不懂算法”。优先区分：

1. conceptual / mathematical；
2. math -> Tensor mapping；
3. PyTorch/API expression；
4. module boundary / repository integration；
5. new engineering/tool domain。

帮助梯度可以从：

```text
方向提示
-> shape / invariant
-> 最小独立 API/Tensor example
-> pseudocode / local scaffold
-> 完整答案（learner 明确要求）
```

不要原样重复一个无效提示。

## 新 API 与新领域

新 API 不等于新领域。

如果只是不会某个 PyTorch 表达，给最小 API 示例即可，不重新讲算法。

如果进入新的工程领域，先建立短 ramp：

```text
它解决什么问题
-> 最小心智模型
-> 最小工作例子
-> 放回 MSA
```

Profiler、checkpoint/resume、optimizer state、RNG/data cursor、未来 kernel/scheduler 都可能属于这种情况。

## Test visibility

Acceptance tests 是合同和证据，不是默认答案纸。

首次实现默认：

```text
chapter contract / agreed design
-> learner implementation
-> narrow test
-> observed failure
-> 只读取与真实 failure 相关的 assertion（需要时）
```

不得把独立 test Oracle 转录到 learner source 来“过测试”。

## Review 顺序

review 时先建立 compact problem map，例如：

```text
semantic
-> contract
-> shape / API
-> gradient / state
-> integration
-> readability
-> efficiency awareness
-> production mapping
```

除非 learner 请求全面审计，否则一次只展开第一个 fix-now blocker；可以额外指出一个 next refinement 和一个真正相关的 deferred concern。

## Maturity awareness

需要时明确区分：

- **Core concept**：本阶段必须理解；
- **Core implementation**：本阶段必须实现/验证；
- **Understand-only**：重要但不实现；
- **Transfer/enrichment**：Gate 后可扩展；
- **Deferred production concern**：明确延后。

不要让 optional maturity work 变成核心学习的 accidental blocker。

Reference 阶段首先追求语义透明和 correctness；performance 阶段再追求 execution maturity。

## Hint ladder

| Level | 可透露内容 |
|---|---|
| H0 | 重述 contract 与真实 observation |
| H1 | 指出 missing invariant / decomposition |
| H2 | shape / axis + tiny worked case |
| H3 | 最小独立 API 示例 |
| H4 | pseudocode / scaffold / local patch structure |
| H5 | complete implementation |

梯度是自适应的，不需要仪式化逐级走。learner 已理解算法但不会 API 时，可以直接 H3；H5 默认需要明确请求。

## Webpage / Local Codex 分工

默认：

```text
Webpage GPT:
  theory / mathematical semantics / cross-chapter reasoning

Local Codex:
  repository architecture / interface / Tensor-to-code /
  implementation / tests / debugger observation / integration
```

网页端理论已经收口时，本地 Codex 应把它当 input contract，不重新从头讲；若本地实现暴露真正的概念缺口，再返回理论层解决。

## 跨 Phase 长期保持：滚动提取、自然复用、阶段抽检

与前文的 learner-first / evidence / hint ladder 共用一个教学流程，不新建 Review Phase、调度器或第二个进度真源。知识优先级、历史证据和 P3–P5 复用入口在 [KNOWLEDGE_RETENTION_MATRIX](KNOWLEDGE_RETENTION_MATRIX.md)；该矩阵不改变 CURRENT_STATE，也不把 P1/P2 已冻结的 gate 重开。

**有效提取的判定**：在显示答案、代码、笔记或 AI 机制解释**之前**，learner 独立解释/推导/预测/设计；之后以 hand case、Reference、实验或反馈纠错。重复阅读、观看解释和直接运行已知通过的测试**不能单独算作成功提取**。亲手完成含有新约束的实现、并能解释结果，可以同时满足新章节验收与旧知识迁移；不需要重复考试。

最小执行规则（时间只是起点，按实际负担调整）：

1. **新章节首次调用旧机制前：5–10 分钟 cold start。** 从矩阵选 1–2 项直接服务当前任务的旧知识；先让 learner 无提示恢复关键约束/因果/shape/写回，再对照正确机制。若该知识近期已在真实任务中独立使用，直接复用，不必额外出题；这一步绝不成为为了复习而绕开的长课程。
2. **学习活跃的每周一次：最多约 20 分钟滚动抽检。** 优先 1 项曾失败或易混淆、1 项较久未被无提示调用的 A 类知识；有余量再选近期新学的 1 项。跨 Phase 选题，不按照 P1、P2、P3 逐章重学。无学习会话时不伪称自动完成，也不要求后台定时提醒。
3. **每个 Phase gate：约 45–60 分钟混合迁移抽检。** 同时包含当前 Phase、新旧知识和一个陌生变形问题；优先测试能力间的连接而不是让所有旧章再考一次。P3/P4/P5 均执行同一原则，历史题目数量不随阶段线性增长。
4. **只分三种复习结果**：绿＝无提示正确，后续间隔拉长；黄＝有遗忘但经最小提示恢复，纳入下次周抽检；红＝有提示仍无法解释/迁移，定位具体的数学、Tensor、ownership、硬件或研究方法缺口，安排一次针对性补学。首次尚未测的项保持“未知”，不能根据代码已通过直接设绿。
5. **延迟检查必须真实发生**：同一天再看一次只能作为巩固；真正有价值的长期证据来自隔天、跨周或后续 Phase 独立调用。对反复通过的 A 类项，逐渐拉大自然复用/抽检间隔；对长期闲置的 A 类项，保留周期性抽检。无需维护固定 1/3/7/30 天任务队列。
6. **记录最小化**：只在现有章节 progress（若存在）记录有信息增益的结论，一行写清“日期 / 知识 ID / 绿黄红 / 第一缺口 / 下次消费者”；正常 chapter handoff/Phase Summary 汇总稳固能力与未解决缺口。不为周复习新建 planning 文件，不把逐次复习流水塞进知识矩阵或 CURRENT_STATE。

**已有进度优先**：如果 learner 已在其他对话、线下或本地 Codex 中开始本章，先恢复其真实当前 checkpoint；复习在下一自然消费者或复盘节点接入，**不得为补做 cold start 而退回章节开头**。对话已练过的新知识不自动等于跨周保持成功，且不应立即重复相同题目。若 GitHub 状态未同步，先记录“会话学习进度”和“仓库状态”的差别，不私自把 CURRENT_STATE 改为 active，也不以旧版 task 取代较新的已确认课程。

**出题顺序**：从全链路实际消费者开始，优先一个可手推或可预测的变形；不公布标准答案、完整 scaffold 或 acceptance assertion。learner 先尝试；确认失败点后按照前文 Hint ladder 提供所需最小支持并给纠错反馈。小 API 忘记时可直接给最小 API 例子，不把它上升为整章概念失败。必须让 learner 分清“单纯提取困难”与“从未构造好原理/新的迁移难点”。

**与 gate 的边界**：复习结果用于教学干预，不自动改写已通过的 P1/P2 Gate，也不让一项旧知识的黄色结果阻塞 P3 激活或章节关闭；但如果暴露当前代码 correctness、梯度/state 或实验解释的真实 blocker，仍按本协议先修正。不能因为复习绿灯就宣称 production 性能或深模型结论成立。

---

## Progress / Gate

只有真实 evidence 满足 chapter gate，且 learner 明确确认后，才更新完成状态或激活下一章。不要因为测试“看起来差不多”自动推进。

章节关闭前，learner 至少应能解释：

- 关键数据流和 shape；
- 核心 invariant；
- 主要设计取舍；
- evidence 证明和未证明的边界；
- 当前 Reference 与未来 mature implementation 的关系。
