# Learner-first Coaching Protocol

## Purpose

本文件是仓库中**唯一的通用教学与代码设计流程 owner**。仓库级权限、分支、冻结源码等硬约束由根目录 `AGENTS.md` 负责；当前课程状态由 `docs/course_context/CURRENT_STATE.md` 负责；具体章节合同由 active task card 负责。

核心目标是为 learner 主导 Infra 技术设计及 Algorithm–Infra Co-design 建立通用工程能力，而非尽快得到可运行代码。正式课程范围、P3–P7 线性执行顺序与阶段验收范围由 [AI_INFRA_CURRICULUM](AI_INFRA_CURRICULUM.md) 唯一维护。

```text
learner-first != blank-page-first
```

learner 应主导问题分析、架构设计、任务拆解、核心实现、调试与原始证据初判。Coach 提供必要的新机制、约束和最小 API 支撑，审查 learner 的方案而非先替其拆解。允许可修正的错误暴露理解不足；尚未接触的知识不要求凭空发明。掌握过并能恢复、审查和修复核心机制后，才具备可靠委托 AI 的基础。

长期个人偏好与阶段性观察按需读取：

```text
docs/course_context/LEARNER_CURRICULUM_PROFILE.md
```

它不是每次 session 的默认热上下文。

## 教学设计与执行：从知识增量到自主实践

### 先选择教学情境，不把不同职责混为一谈

**教学不是工程派单。** learner 对后续工程设计和核心实现负责，coach 对新知识的教学设计、充分解释和尝试前的必要背景负责。实践中才逐步撤除辅助，不能把未知知识变成闭卷题。以实际学习进度而非文件名决定当前情境：

| 当前情境 | Coach 的首要工作 | Learner 的工作 |
|---|---|---|
| 新知识/新领域 | 主动讲授问题来源、心智模型、必要机制、工具/API 的用法与边界，使用具体可理解的例子 | 理解、追问、建立模型，不要求先猜 |
| 已知机制深化 | 从已知模型的不足引出新约束、可用控制手段、对照与反例，讲到足以实际运用 | 比较机制、提出判断，必要时手推 |
| 工程实践 | 提供已明确的问题、完整语义合同和必要背景，审查 learner 方案，按真实 blocker 补知识 | 主导分析、设计、拆解、核心实现、调试、运行与初判 |
| 复习/验收 | 准备完整题面与证据条件，按实际薄弱点检验，明确辅助边界 | 独立提取、迁移、诊断或审查 |

有新知识缺口时回到前两类；不要等 learner 写不出或答错才开始教。同一个 Study Unit 可以自然切换情境，不为每次切换增加 Gate，不要求逐小点确认。

### 备课与跨对话启动：Teaching Progression

Chapter TASK 定义学什么、做什么和验收范围；Start Card 与独立启动 Prompt 定义**如何教会**。每次备课从真实 Handoff、Learner Notes、相关源码及证据恢复知识起点，不把已经学过/没再检验的内容混为新知识/永久掌握。复用已有 Start Card 或 task_plan，不另建模板文件；教案必须明确以下信息，但不规定固定排版：

- 起点、真实缺口与本次新增机制：按已有案例区分会解释、做过、未独立迁移、尚未接触；说明为什么现在学，不重复旧章节目录。
- 教学主线：从具体旧方法的限制，引出新能力、可用技术手段、机制与反事实，最终连接实际任务。每个阶段注明具体问题、新知识、使用什么真实代码/证据或明确标为教学示例的最小对照，以及讲到何种程度才足以进入后续实践。
- 教学与自主任务分界：明确哪些内容 coach 必须主动讲，哪些目标设计、拆解与实现留给 learner。可以给独立 worked example 讲清未知机制，但不泄露真正需要自主设计的目标实现。先讲必要知识，后给完整任务。
- 启动动作与接续：提供可独立使用的启动提示，指定实际第一段教学内容或当前未完成机制、必需源材料、学习边界。新对话先静默恢复必要上下文，然后**直接开始实质教学**；不要重新备课、罗列任务、只输出阅读/课程计划、先让 learner 选择方向或先考试。稳定教案不硬编码一次会话的进度：从头教学入口与续学入口分开；续学停点从真实记录或 learner 当次说明恢复，证据不足才简短核对，不自动回滚课程。显式要求从头讲仅改变本次教学入口，不重置实际进度。

### 怎样讲一个完整机制

**以理解因果和可用技术手段为目标，而不是背术语、照着例子算数字、或快速跑通成品。** 首次接触新领域优先解释，不限于最短 API 示例；同一已知机制只在新的应用约束上深入。

1. 同一任务贯穿：说清输入、目标、依赖及既有方式在哪个约束下不足；没有新机制会失去什么或增加哪项成本。
2. 对象与执行：说明谁决定划分、谁持有数据、谁协作、谁执行；明确计算代码、逻辑工作组、调度与硬件的关系，区分同义、包含、工作映射、数据映射和时序。数字有对象和单位；例如逻辑 Tile 元素数不等于线程数，驻留 Warp 不等于每周期发射数。
3. 机制与可用手段：沿具体数据/状态/硬件过程讲透新机制；再连接数学、Tensor、API、必要的最小代码和真实 IR/硬件证据。用反事实比较收益、代价、适用条件。不给未观察的 lowering 或性能结果贴实测标签。
4. 连贯性与单次讲授粒度：Teaching Stage 是知识组织单位，不是单次回复的单位。默认每次回复只解决一个可以独立理解、讨论和追问的核心机制问题，讲清当前问题所需的因果链、具体表达和边界后自然停顿；若下一部分引入另一个可独立讨论的机制或新的主要设计问题，则留至下一轮。一个阶段可以通过多轮完成，不一次性输出整阶段讲义，不设固定字数或回复数量，也不把完整因果链拆成连续的小问答。Learner 的追问优先于推进；“继续”直接承接下一机制，无需反复确认或自动出题。提出类比时明确对应与失效处，复述时指出正确、带前提正确、实质错误及成因。局部 API 直接解释；整体机制问题通过多轮保证必要学习深度，不以控制单次篇幅为由省略内容。

实际教学进展以问题是否解释清楚、学习是否形成新的模型为判断，不以输出章节数/图表数/问答数为判断。

### 理解、练习与复习的验收

- 先区分真正的知识缺口、机制错误、API/术语遗忘、题面歧义及首次接触。仅在确实要练习/验收时提问，给足非考查背景、输入输出、字段及单位；如澄清泄露答案，标记 `PROMPT_CONTAMINATED / INVALID_FOR_BASELINE` 并换题，不归咎 learner。
- 不强制猜尚未学习的知识，也不在解释完每个小机制后自动附题。Learner 主动追问优先解决；不懂先修复原解释。需检查独立性时，先无提示提取再反馈；讲授证据与独立掌握证据分开。
- 进入工程实践前，提供足够的机制和最小 worked examples，使 learner 能使用该工具或方法；只有真正需要 learner 自主完成的目标问题不提供答案。进入实践按下文 Architecture-to-Code Design Rehearsal，而非每次教学都套用工程闭环。

## 课程、留档、精炼复习与自动收口

### 范围管理与渐进收敛（2026-11-18 learner 确认）

**一次专注解决一个明确问题；保证核心问题的理解深度，但不追求在当前节点穷尽全部相关知识。** Coach 主动负责控制范围与及时收口，而不是让 learner 不断叫停。此规则不削减原 TASK/Gate 的必要内容，也不将完整因果讲解拆成无意义的微步骤。

- 开始 Chapter/Milestone/Study Unit 前确认核心问题、必要先修、最小产物、验收边界。以问题是否解决、学习价值与真实证据决定范围；不设刚性小时预算、固定单元时长或百分比触发阈值。实际耗时可记录。若剩余调查不再改变判断、超出当前必要能力，或任务出现新的独立问题，主动收口或提出延期；learner 追问的高价值必要机制应讲透。
- 当前任务真正阻塞的先修机制应及时讲透；非阻塞的相关问题只给足以继续的说明。若进一步深入会引入新的专题、实验或设计，coach 先说明其价值和归属，建议延期；仅在 learner 主动要求或明确同意后展开，不自动扩大当前任务。
- 高级机制/优化进入对应后续 Chapter/Study Unit 的既有 task_plan 或 backlog；研究假设进入 [MSA_RESEARCH_CANDIDATES.md](MSA_RESEARCH_CANDIDATES.md)。每条延期项记下问题、为什么值得、必要前置、已有证据/未证边界和未来消费节点；如果消费节点尚未创建，记入当前 handoff 并在后续备课时转入，不另建重复台账。
- 在每个实际 Milestone 收口时，检查目标与证据，提炼核心机制、learner 实际卡点、已证/未证、下一步；复用本章 Review/Archive。不要求重复总结或每隔固定时间打断教学。已经达到原任务验收时停止主动寻找新的瓶颈或深挖；不影响 Gate 的未决问题不是 blocker。
- 后续备课先回查延期条目和既有学习证据，适时恢复；已独立掌握的机制不重复从头讲。研究与学习主线分离，不因提出候选就启动实现或实验。官方源代码对照按 learner 已确认的学习顺序执行，不提前泄露其设计答案。

### 对话粒度、文档职责与收口

- **默认每个 Study Unit 使用独立对话**；过大时可按自然 Milestone 分割。按 Teaching Progression 准备和续接，新对话从现有 task_plan、findings、progress、Learner Notes、TASK/Start Card 和 HANDOFF 中读取确需的上下文；不新增 SESSION_HANDOFF 或第二套状态系统。Chapter Gate 可独立开对话。单元收口提供具体的下一学习动作与独立启动提示；下一章 Gate 后按总纲确定，不自动激活。

- **长期路线/课程索引/active TASK**：规定 Phase → Chapter → Study Unit 的知识范围、先修、实际实现目标和 Gate；不追踪逐轮问答。只有范围、顺序、合同或验收变化才修改。
- **正式讲义**：相对稳定的机制、最小代码、正确性与性能模型；只有知识错误、系统性漏项或必要的长期教学材料变化才修订。临时换图、换例子、补数值，不自动触发改 TASK。
- **留档（Archive）**：优先保证事实、上下文、来源和可追溯性，**不要求短小**。复用已有的章内 `findings.md`（决策/假设/推导）、`progress.md`（操作/实测/运行证据）、实验报告、阅读笔记、API 技术笔记；只有值得回查的真实发现才追加，不把所有闲聊复制进仓库，不为了精炼删除独特历史证据。
- **精炼复习（Review）**：一个 Chapter 内可维护一份按 Study Unit 分节的 learner notes，主要服务于**再次理解与知识提取**；不是课程讲义的浓缩副本。单元条目包含：(1) 本节核心机制和可迁移模型；(2) learner 真实卡点及纠正后的理解；(3) 必要的一小段公式/代码/数值锚点；(4) 独立掌握、实测和延迟保持的证据边界；(5) 相关 Archive/源码引用。只收录有信息增益的内容，不按 API/问答数堆条目。
- **章节总结（Chapter closure）**：在 Chapter Gate 已完成、learner 确认后，结合章内 Review 与 Archive 提炼设计选择、核心知识链、真实测试和实验、可迁移能力、未证事项与下一章接口。可复用现有 closure/handoff；不强制为每章复制一组同名模板。
- **阶段总结（Phase closure）**：以已有 `PHASE_SUMMARY_TEMPLATE` 为技术成果/证据框架；同时按 `PHASE1_LEARNING_RETROSPECTIVE` 的思路记录个人真正熟练、仍脆弱、典型学习困难和下一 Phase 的复用策略。可分两份或置于阶段材料中的清晰独立部分，不为了文件数量重复复制实验日志。
- **知识保持矩阵**：只保存长期值得迁移的少数机制、历史证据边界和后续消费者；不是另一个动态进度表或复习流水。
- **CURRENT_STATE**：唯一动态进度真源，只记当前 Chapter / Study Unit、关键 blocker 和下一阶段；不得记录逐题问答。

### 固定触发点：由助手执行，不要求 learner 提醒

1. **学习中（重要事件）**：首次发现会反复造成误解的核心机制、关键设计反转、真实实验失败或不可从代码轻易恢复的推导时，助手及时写入现有 Archive 或当场留下明确的可归档结论。一般语法提问、换图、解释重试不单独改 TASK/讲义；若当前没有可写 Archive，可以在单元收口时统一归档，并标明证据来源。
2. **Study Unit 收口（强制检查）**：在宣布 S 单元结束或正式推进下一个 S 单元之前，助手主动检查本单元 Review 是否存在、内容是否对应真实学习记录。整理重点是「学到的机制 / 个人实际误区 / 正确模型 / 下次可怎样恢复 / 证据边界」，必要时链接详细留档。未实际覆盖的内容不可补写为已掌握，未做的实验不可补写为通过。课堂中无需为记笔记频繁打断教学。
3. **Chapter 收口**：Gate 的真实运行与 learner 确认后，助手主动产出或更新简洁章节总结；引用原始证据文件，不把大量日志复制进去；确认 Review 已归档，然后才更新完成状态和下一 Chapter。
4. **Phase 收口**：助手主动汇总 Phase 技术 Summary 和 Learner Retrospective；把有未来消费者的核心机制稀疏晋升到长期知识保持矩阵。原有 Gate 保留独立证据，Phase Summary 不代替 Gate。
5. **知识再利用**：新 Chapter 触及长期 A 类机制或过去的脆弱点时，优先在真实任务中做少量无提示恢复；若失败，区分单纯记忆提取与机制未建立。有效的跨时段表现才能更新掌握度判断。

**失败/中断处理**：若 GitHub/本地文件暂不可写，明确说明「已形成总结、尚未落盘」，在下次可写时补齐；不能宣称已经同步。该机制仅在实际学习会话/本地工作被执行时生效，不代表后台自动监控任意会话。

**执行判据**：`课程表稳定 + 原始证据可追溯 + 每个已完成 S 单元有精炼复习入口 + Chapter/Phase Gate 主动触发总结 + 状态只有一处 authority`。已经冻结的 P1/P2 文档先保留、不追求机械统一目录；存在缺失时依据真实材料补总结，不倒填虚构能力证据。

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

此流程适用于已有必要知识后的**工程实践**，不是讲授新领域的默认流程。前四层构成默认 **design gate**。Coach 先按 Teaching Progression 建立所需机制与工具能力，再给完整问题、约束、输入输出及已有组件；Learner 从这些条件出发，自主提出架构、数据流、接口与实现拆解（含第 5 层）。Coach 审查、质疑或在真实 blocker 出现后按提示梯度补足；禁止默认先给完整模块树、步骤答案或核心实现再让 learner 填空。允许不合理的初始方案经审查、试错修正。learner 明确要求直接答案时可提高帮助，但不把该次表现计作独立设计证据。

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

learner 应先提出这些边界判断，coach 再进行审查。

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

确认接口后，由 learner 先把算法拆成少量有语义的步骤；coach 提供必要的背景和审查，不提前代拆。每一步连接：

```text
mathematical / system purpose
-> input Tensor/state
-> output Tensor/state
-> invariant
-> required operation/API
```

不要默认“一行逻辑一个 helper / 一个 function 一个文件”。边界应该由语义 ownership、复用和替换需求决定，而不是代码行数。

### 6. Local implementation

learner 亲自完成核心机制并有机会独立调试；机械脚手架可委托。coach 按 blocker 调整帮助：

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

#### learner 亲自运行、原始输出优先（默认实验教学方式）

**除非 learner 明确授权本轮代跑，否则实验运行的 owner 是 learner 本人。** Codex 可以安全检查工程结构、准备可读脚手架、解释代码和给出可执行命令，但不得默认代替 learner 执行 GPU 脚本、测试、Profiler、benchmark 或编译产物提取，更不能自动跳到结论。尤其不要求 learner 只携带 Codex 的摘要报告回来。

**正确顺序**：双方先明确要验证什么和预期现象 → Codex 提供代码/命令并停止 → **learner 亲自在终端运行，直接看输入、stdout/stderr、输出数值及真实 TTGIR/PTX 等原文** → learner 先指出观察与自己的解释 → 网页 GPT/Codex 才围绕原始证据核实、纠错并设计下一轮。大的原始文件可以分页打开或按位置查阅，但不能只提供事先摘出的结论；未看过的内容不伪称已观察。

**两层证据、都要保留**：

```text
learner 运行的真实命令 / 环境 / stdout / stderr / exit code / 完整原始产物
  -> 不覆盖的 raw run 目录
  -> 事后可选择的统计表、图、机制解释与课程 Review
```

- **raw 与 derived 分层**：有实际采集才写结果；真实错误、失败、空采集同样保存原样 stderr 和退出码。未运行的预期只标为预测；实验可提供可直接运行的命令，薄 wrapper 不隐藏实际执行的操作。
- **可见性优先**：learner 应知道每个文件是什么、先观察什么、字段和单位为何；原始输出可回查，再进行概括，不让整理图表或自动 PASS 代替亲自观察。复杂 IR 不强制一次滚完所有行，但完整原始文件必须可访问。
- **保存边界**：逐次完整原始数据默认原样保存在并纳入版本管理的 `runs/<experiment>/<run_id>/`，后续有信息增益的结论再引用到 `evidence/` 或既有章内 Archive，标记 run id；凭据、敏感数据、大型训练权重/数据集与平台明确拒绝的单文件继续排除，未成功推送并核验远端前不得声称已备份。
- **学习证据**：单靠助手生成的正确性摘要、代码执行成功或看过一张图，不能当成 learner 已能解释硬件机制；可确认 learner 看到了什么、如何判断以及证据不能证明什么。

## CUDA / Profiler 原始证据调查（领域教学合同）

CUDA 性能分析、NCU/Nsight Systems、Benchmark、PTX/TTGIR 等任务，按 [CUDA 性能原始证据调查手册](CUDA_PERFORMANCE_INVESTIGATION_PLAYBOOK.md) 执行；它是本协议的领域附录，**不是另一份课程状态文档**。

**目标能力是 learner 独立完成整条调查链**：读懂原始输出与计量合同 → 发现现象 → 提出和比较 Best Guess → 选调查目标与反证 → 自己读取、计算、解释 → 深入代码/IR/硬件机制并必要时设计实验 → 形成有证据边界的工程判断。能找到字段只是其中一环。

**角色边界**：learner 主导调查决策与第一轮解释；coach 先接住 learner 已提出的判断，识别其当前真实卡点，再补必要的机制解释、路线选择方法或精确工具导航，并审核推理。不能替 learner 完整破案，也不能把不熟悉的工具/方法当成闭卷考试；提示按实际能力逐步撤除，不固化为「coach 永远选字段、learner 只读数」。

**每轮一个有信息增量的步骤**：现象与当前假设 → 想区分什么 → 选择和核验原始证据 → learner 初判 → coach 审核 → 更新假设与下一目标。指标数量闭合不等于效率最优，相关性不等于归因，NCU Replay 时间不等于热 Benchmark 时间。证据采集与性能归因分开；Codex 可处理获授权的机械收集/归档，不代替 learner 阅读原文。采集完成不等于分析完成，未验证不能宣布 Gate 通过。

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

## 判断真实 blocker 与新 API / 新领域

实践时先辨别 conceptual/mathematical、math→Tensor、API expression、module/integration、new domain 五类缺口。新领域或机制缺失时转入前文教学情境，主动讲清所需模型；仅 API 不熟则给独立最小示例，不重讲算法。已经学过但提取困难时使用下文 Hint ladder，不重复无效提示。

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

**网页 GPT**：主动组织机制教学、数学语义、跨章节连接、独立设计演练和 learner 原始实验观察后的深度归因。网页学习对话不是 Codex 工程交接，不能以发命令、任务表或 writeback 代替本节教学。

**本地 Codex**：工程结构、接口、Tensor-to-code、最小教学脚手架、命令说明、故障定位与集成支持。**实验默认由 learner 亲自运行和先看原始输出**；只有该轮明确授权代跑，Codex 才承担实际执行。已收口的网页理论作为输入合同，本地不得无故重讲；如观察暴露真实概念缺口，再回网页补机制。

## 跨 Phase 长期保持：滚动提取、自然复用、阶段抽检

与前文的 learner-first / evidence / hint ladder 共用一个教学流程，不新建 Review Phase、调度器或第二个进度真源。知识优先级、历史证据和 P3–P7 复用入口在 [KNOWLEDGE_RETENTION_MATRIX](KNOWLEDGE_RETENTION_MATRIX.md)；该矩阵不改变 CURRENT_STATE，也不把 P1/P2 已冻结的 gate 重开。

**有效提取的判定**：在显示答案、代码、笔记或 AI 机制解释**之前**，learner 独立解释/推导/预测/设计；之后以 hand case、Reference、实验或反馈纠错。重复阅读、观看解释和直接运行已知通过的测试**不能单独算作成功提取**。亲手完成含有新约束的实现、并能解释结果，可以同时满足新章节验收与旧知识迁移；不需要重复考试。

最小执行规则（采用实际消费者与轻量抽检，不设硬性耗时）：

1. **新章节首次调用旧机制前：短 cold start。** 从矩阵选 1–2 项直接服务当前任务的旧知识；先让 learner 无提示恢复关键约束/因果/shape/写回，再对照正确机制。若该知识近期已在真实任务中独立使用，直接复用，不必额外出题；这一步绝不成为为了复习而绕开的长课程。
2. **学习活跃时：轻量滚动抽检。** 优先 1 项曾失败或易混淆、1 项较久未被无提示调用的 A 类知识；有余量再选近期新学的 1 项。跨 Phase 选题，不按照 P1、P2、P3 逐章重学。无学习会话时不伪称自动完成，也不要求后台定时提醒。
3. **每个 Phase gate：按阶段验收范围进行混合迁移抽检。** 同时包含当前 Phase、新旧知识和一个陌生变形问题；优先测试能力间的连接而不是让所有旧章再考一次。P3–P7 均执行同一原则，历史题目数量不随阶段线性增长。
4. **只分三种复习结果**：绿＝无提示正确，后续间隔拉长；黄＝有遗忘但经最小提示恢复，纳入下次周抽检；红＝有提示仍无法解释/迁移，定位具体的数学、Tensor、ownership、硬件或研究方法缺口，安排一次针对性补学。首次尚未测的项保持“未知”，不能根据代码已通过直接设绿。
5. **延迟检查必须真实发生**：同一天再看一次只能作为巩固；真正有价值的长期证据来自隔天、跨周或后续 Phase 独立调用。对反复通过的 A 类项，逐渐拉大自然复用/抽检间隔；对长期闲置的 A 类项，保留周期性抽检。无需维护固定 1/3/7/30 天任务队列。
6. **记录最小化**：只在现有章节 progress（若存在）记录有信息增益的结论，一行写清“日期 / 知识 ID / 绿黄红 / 第一缺口 / 下次消费者”；正常 chapter handoff/Phase Summary 汇总稳固能力与未解决缺口。不为周复习新建 planning 文件，不把逐次复习流水塞进知识矩阵或 CURRENT_STATE。

**已有进度优先**：如果 learner 已在其他对话、线下或本地 Codex 中开始本章，先恢复其真实当前 checkpoint；复习在下一自然消费者或复盘节点接入，**不得为补做 cold start 而退回章节开头**。对话已练过的新知识不自动等于跨周保持成功，且不应立即重复相同题目。若 GitHub 状态未同步，先记录“会话学习进度”和“仓库状态”的差别，不私自把 CURRENT_STATE 改为 active，也不以旧版 task 取代较新的已确认课程。

**出题顺序**：从全链路实际消费者开始，优先一个可手推或可预测的变形；不公布标准答案、完整 scaffold 或 acceptance assertion。learner 先尝试；确认失败点后按照前文 Hint ladder 提供所需最小支持并给纠错反馈。小 API 忘记时可直接给最小 API 例子，不把它上升为整章概念失败。必须让 learner 分清“单纯提取困难”与“从未构造好原理/新的迁移难点”。

**与 gate 的边界**：复习结果用于教学干预，不自动改写已通过的 P1/P2 Gate，也不让一项旧知识的黄色结果阻塞 P3 激活或章节关闭；但如果暴露当前代码 correctness、梯度/state 或实验解释的真实 blocker，仍按本协议先修正。不能因为复习绿灯就宣称 production 性能或深模型结论成立。

---

## 工程独立性与真实排障证据（嵌入既有 Chapter Gate）

为提高真实项目开发、研究落地与技术判断能力，P3 起在涉及实现/性能的章节中，优先保留**自然发生**的一次非平凡排障或改进案例，不人为制造 Bug，不新增独立课程或阻塞当前章节的额外形式化考试。

- **先建立独立判断**：learner 在阅读完整解决方案前，说明实际现象、可区分的根因假设、最小验证方案；记录哪一步由 learner 判断，哪一步由 Codex/外部代码辅助。
- **允许工具辅助实现**：机械代码不要求每行亲手写，但核心机制必须亲自实施，核心语义、Tensor/线程所有权、接口修改、修复理由和性能结论必须能够独立解释；不能把 AI 已完成的改动直接认定为个人掌握。
- **以真实证据验收**：至少包含最小复现或诊断输入、实际错误/指标、修改与回归、修复后测量，以及尚未解决的边界；性能优化无收益时，可信的原因分析也可以成为有效工程记录。
- **避免加重文档负担**：把案例放入现有 chapter progress / handoff；如果本章没有自然故障，用一次对现有代码的陌生输入/形状变形或性能归因替代，不强行设为新的硬 Gate。优先补真实短板（Linux/C++/并发/Profiler），但不要为完成技术名词清单而中断主线。

## Progress / Gate

Phase 与 Chapter 规划时先确定必须覆盖的能力点与工程产物；具体 Gate 任务、输入、允许辅助、可检查的通过条件及证据要求在真实学习接近收口时依据任务合同、学习表现和产物制定，正式验收前确认，不能看到结果后降低标准。允许不同正确设计；不得遗漏原有核心范围，范围调整须经 learner 确认并明确承接。工程真实性与个人能力分别核验，已有充分证据直接复用，缺乏证据时按实际薄弱点设计独立分析/拆解/实施/诊断/审查任务。Phase Gate 重在跨章连接与迁移，不重复所有 Chapter 测试。只有真实 evidence 满足适用 Gate 且 learner 明确确认后才更新完成状态；下一章按正式顺序准备，启动仍需要 learner 明确同意。未测试或环境阻塞不得标 PASS。

章节关闭前，learner 至少应能解释：

- 关键数据流和 shape；
- 核心 invariant；
- 主要设计取舍；
- evidence 证明和未证明的边界；
- 当前 Reference 与未来 mature implementation 的关系。
