# GPT × Codex 知识沉淀与跨端交接：一次性整理计划

> 状态：**IN PROGRESS / 首轮样板阶段，所有 T1–T7 尚未通过完整验收**。2026-10-30 启动。该文件是一次性整改的任务与验收清单，**不是第二套课程表、动态 CURRENT_STATE 或强制新增 Gate**。
>
> 整改工作分支：`chore/gpt-codex-knowledge-rebuild`，自 `learn/phase3@be0f2c8` 分出；原 `learn/phase3` 不写入。已有历史整理方案见 `DOCUMENTATION_CONSOLIDATION_PLAN.md`（P2 时代的 control-plane 清理）；本计划继承其「单一 authority / 旧资料冷存 / 不改 learner-owned 源码」原则，不重新执行已完成工作。

## 1. 要解决的实际问题

学习发生在 ChatGPT（理论推导、问答、复习、机制图）与 Codex（本地工程实现、诊断、测试、Profiler）两端。GitHub 是**共同持久化与交接介质**，但当前：
- `CURRENT_STATE` / `TASK` / `COACHING_PROTOCOL` 已有清晰职责；GPT/Codex 之间仍可能存在未推送更改、状态滞后和重复解释。
- P1 的 Phase Summary + Learner Retrospective、P2 的 API Notes + C03 Closure + C04–C07 Findings/Progress + P2 Gate Handoff 各有价值，但学员个人难点的覆盖与收口并不连续。
- P3-C01 的 S08 已有 Learner Notes；S01–S07 的历史理解尚未形成可信、连贯的复习入口。
- 课程计划和讲义曾被频繁写入逐轮课堂细节，应阻止再度膨胀。

**目标**：保留可查证的完整留档、形成便于再次理解的精炼复习入口；切换 S / Chapter / Phase 时由助手按规则主动收口，而非要求 learner 想起来提醒。GPT 与 Codex 任一端可以恢复最新**已提交**的课程状态、理解难点和代码证据。

**非目标**：重建课程、逐轮导出全部聊天、重新验收 P1/P2、整理和重写所有旧实验日志、自动化读取未公开的 GPT/Codex 会话、提前建立向量数据库/知识图谱系统。

## 2. 权威与产物归属

| 信息 | 唯一 owner / 既有文件模式 | 修改频率 |
|---|---|---|
| Phase/Chapter/Study Unit 路线及知识范围 | `AI_INFRA_CURRICULUM.md` + 当前 Chapter 的教学索引 | 真正变更课程时 |
| 当前实际章节/关键 checkpoint | `docs/course_context/CURRENT_STATE.md` | 实质进度切换时 |
| 具体章节目标、任务、Gate | active Chapter `TASK.md` /既有 chapter task card | 章节启动、实质合同改变、收口 |
| GPT/Codex 通用教学和总结流程 | `docs/learning/COACHING_PROTOCOL.md` | 稳定策略改变时 |
| Codex 仓库访问、权限、分支硬约束 | 根目录 `AGENTS.md` | 硬规则改变时 |
| 可追溯的研究/工程事实与变更 | 现有 `findings.md`/`progress.md`、试验报告、源码提交、trace、API 笔记 | 有真实信息增益时；允许长 |
| 学员个人理解与复习 | Chapter 内 Learner Notes，按 Study Unit 分节 | 完成 Study Unit 时 |
| Chapter 真实知识与证据总结 | 既有 Closure/Handoff 或同等章节结束材料 | Gate 通过并经 learner 确认 |
| Phase 技术总结与个人能力复盘 | Phase Summary + Learner Retrospective（可引用 Gate Handoff） | Phase Gate |
| 重要知识的长期消费者/提取结果 | `KNOWLEDGE_RETENTION_MATRIX.md`；必要时 Chapter progress | 长期重要性变化 / 有效延迟复习结果 |

**两类知识文件**：
- **Archive**：允许很长，重视原始上下文、推导、竞争假设、参数、失败、日志、来源。不会随机作为日常热上下文读取；可以持续追加，不为版式而清洗历史事实。
- **Review**：短而密，重视可恢复的心智模型、真实难点、纠正后的理解、最小公式/代码锚点、还不能宣称掌握的部分；通过路径/commit/实验 ID 指向 Archive，不复制长证据。

**证据等级**：`已讨论`、`当场能解释`、`无提示复现`、`代码/测试验证`、`设备实测`、`延迟保持验证` 分开标注；不可互相自动升级。

## 3. 交接与更新协议（两端共用）

1. **启动**：确认目标分支与最新已同步提交；读取 `CURRENT_STATE`、active `TASK`、必要的 Coaching Protocol，随后按需读取 Review/Archive。Codex 另行遵守本地工作树/分支检查；GPT 的 GitHub 视图不能代表 Codex 未提交工作树。
2. **GPT 学习**：解释原理、协同推导，识别重要困难；在真正的 Study Unit 收口时写入 Review；只有机制缺漏或错误才修订正式讲义，**不逐轮修改 TASK**。
3. **Codex 实施**：learner-owned 核心实现必须遵守既有授权；`progress` 保存实际运行命令与输出，`findings` 保存重要设计判断；不会把假设性能当作 GPU 结果。
4. **重要交接**：在单元结束、具有交接价值的实验完成、Chapter Gate、Phase Gate 时，将相应文档落盘并提交；交接信息使用 **branch + commit + 文件路径 + 已验证/未验证边界 + 下一个消费者**，不复制整个聊天。
5. **接续**：另一端重读当前 GitHub 文件与提交（不可依赖早先的回答缓存），明确区分远程已提交状态、本地未 push 状态、对话中尚未落盘的推导。
6. **冲突**：发现两端同时修改同一文件或远程 SHA 已变化时停止覆盖，读取双方内容，以最小差异合并；不能盲目 force-push / 用“最新时间”判定哪端更正确。
7. **权限与敏感信息**：不在公共仓库加入未获授权的聊天原文、个人资料、私密实验/内部材料或任何密钥；大型 runs/checkpoint/trace 不能因为文档有路径就宣称已备份。

## 4. 整改任务与验收

### A. 制度与同步（优先）

- [ ] **T1 — 文件与信息 owner 审计**。列出当前课程/状态/Coaching/API Notes/Review/Findings/Progress/Gate 文件、主要入口、重复权威和断链；不删除独有历史证据。**产出**：一张紧凑审计矩阵。**通过**：每种关键信息可定位唯一 owner；旧文档被正确分类为冷档或当前文件。
- [ ] **T2 — 固定 Archive / Review / Chapter / Phase 总结合同**。沿用已有 `COACHING_PROTOCOL` 的收口触发；只在确实必要处明确模板和路径规则，避免另建第二套协议。**产出**：短执行规范与一个单元样板。**通过**：不必由 learner 提醒便能收束新 S 单元，且不额外修改 TASK。
- [ ] **T3 — GPT ↔ Codex 双端交接合同**。规定读取、提交、SHA 防覆盖、本地未同步、实验引用和 provenance。**产出**：可照着做的跨端交接步骤。**通过**：双方都能从同一 commit 恢复一致的 active chapter、证据边界和下一动作。

### B. 历史与当前知识（在不重跑 P1/P2 Gate 的前提下）

- [ ] **T4 — P1/P2 历史整改**。P1 优先复用 `PHASE1_SUMMARY`/`PHASE1_LEARNING_RETROSPECTIVE`，不机械重写。P2 从 `PYTORCH_PHASE2_NOTES`、C03 Closure、C04–C07 Findings/Progress、Gate P2 Handoff 中提炼**精炼学习入口**与缺失的个人学习复盘。原始文件保留并引用。**产出**：P2 Review + Learner Retrospective（可引用现有技术 Handoff）。**通过**：无虚构的无提示保持或新实验结论。
- [ ] **T5 — P3-C01 样板整理**。保留既定 S01–S09 课程，已覆盖的 S01–S07 依据可查对话/课程材料谨慎补记，证据不足标明未知；S08 原笔记减轻重复教材内容、增强回查来源；S09 依固定流程执行。**产出**：可快速阅读的 P3-C01 Review 与完整引用。**通过**：GPT/Codex 任一端无需遍读课程讲义即可知道已学、弱点与待测。

### C. 真正验证和收口

- [ ] **T6 — 真实跨端演练**。利用 P3-C01 S09 和其 GPU 观察任务：GPT 形成成本模型与 Review → Codex 在本地跑现有允许的 CUDA Event/Profiler 证据 → GitHub commit → GPT 读取实测并解释假设偏差 → Gate 真实满足后由 learner 确认章节完成。**产出**：可追溯的测试记录及双端交接结果。**通过**：不存在对未 push 代码或未实测数据的隐性假设。
- [ ] **T7 — 全局一致性检查与冻结**。检查路径/引用/branch/commit/角色归属/冻结源码、历史留档及无效重复入口；记录保留的缺口，不为整洁删除证据。**产出**：简短整理报告。**通过**：后续课程只需按触发节点更新，不再定期全面迁移。

**推荐实施顺序**：T1 → T2 → T3 → T5 → T6（先验证活跃课程）→ T4 → T7。T4 不阻塞 P3 继续学习；T6 必须是新制度能否正常运作的事实检验。

## 5. 可生长 LLM Wiki：独立评估，不预先承诺迁移

Karpathy 原始提案：`https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f`（2026-04-04）。核心 `raw`（不可变来源）/ `wiki`（LLM 维护的交叉链接知识）/ `schema`（维护合同），通过 `ingest`、`query`、`lint` 积累知识。该提案是模式而非固定软件框架。

**当前决策**：尚未决定引入；先不建立第二个 `CURRENT_STATE`、不整体移动历史文档、不在代码仓库启动数据库、向量引擎或 Web UI。

### 候选路线

- **A：现状增强**：Archive + Review + 单一状态，补固定触发和交接，额外成本最低。
- **B：小型 Markdown Wiki 试点（推荐作为研究对象）**：在隔离目录或独立临时 repo 维护少量跨章概念页、`index.md`、轻量 provenance 和 lint；资料源直接引用现有冻结文件/固定 Git commit，而不是把整个旧仓库复制到 `raw/`；两端用 GitHub 读取。只支持 `ingest → query → lint`，不加数据库。
- **C：完整 Karpathy 风格 Wiki**：多主题自动回填概念页、文献与代码/实验关联、Obsidian/可视化、可选全文检索及定期完整性检查；只有 B 有证据收益才考虑。
- **D：向量 RAG / 图数据库 / 完整自动知识流水线**：目前不作为默认；证明确有检索瓶颈或复杂关系需求后再评估。

### 试点假设、边界与对照

1. 选 6–12 份**可公开、可以追溯的现有资料**，覆盖 P1 Attention/GQA、P2 Router/support、P3 GPU costs/Profiler。另选 3–5 个跨领域问题（例如 selection metadata → GPU 访存成本、Work/Span → runtime 测量、GQA 数学共享 → 物理 IO）。不随机拷贝 GPT 私人对话。
2. 比较 **A 现状增强** 与 **B 小型 Wiki**。评价：答案正确性、原始来源可追溯、跨章节关联质量、检索/解释所需时间与阅读量、后续资料增量维护成本、矛盾/陈旧项、人工复查负担。
3. 重点检查 `source` 与 `claim` 分离：正确性证据、硬件实测、教学假设、learner 当场理解、科研开放假设不得混写为确定性陈述。代码事实必须带分支/commit 或固定版本；过时文档不能覆盖最新状态。
4. 首轮由 GPT 或 Codex 草拟 Wiki、另一端进行至少一次交叉复查，采用人工抽样、Git diff、固定 query 集；每次 ingest 不要求无差别编辑十几个页面。
5. **接受条件**：至少在跨章知识恢复、稳定引用或解释质量上有可观察的提升，同时没有明显增加同步冲突和人力审稿成本。若收益不明显，保留 Archive+Review，废弃试点不影响既有课程。

### 防止知识库变成新负担

- Wiki 维护的是**相对稳定的机制和经来源支持的综合认识**，不维护动态课程进度、临时 session、未完成计划和 live benchmark 结果。
- 原始资料可被引用但不可无来源改写；Wiki 页由模型起草且可重编译，learner 的判断不因 LLM 编写而失去最终决定权。
- 图谱是 Markdown 相互链接关系，不等于需要立即引入 Neo4j 或完整本体。
- 搜索/Obsidian 是可选的查看与检索工具，不是架构先修。
- 实际的 GPT ChatGPT 历史对话与 Codex 本地材料只有可读/授权/已提交的部分能进入这个共享流程；不得假称全量自动采集。

## 6. 最终目标

对 GPT / Codex 的正常学习和开发不增加繁重手续；新知识能存入 Archive，结束单元后稳定提炼 Review，跨主题价值足够高的机制可进一步进入可增长 Wiki（**若试点证明必要**）。所有重要结论有来源，复习可以按个人薄弱点启动，代码证据与数学知识能相互链接；原课程体系、唯一进度 authority 和 learner-owned 权限不被改写。


## 7. 整理分支工作记录

- 2026-10-30：已创建独立整理分支，基线 `learn/phase3@be0f2c8`。T1 审计见 [KNOWLEDGE_FILE_AUDIT](KNOWLEDGE_FILE_AUDIT.md)；T2 直接复用现有 `COACHING_PROTOCOL`，未重造协议；T3 双端交接见 [GPT_CODEX_HANDOFF](GPT_CODEX_HANDOFF.md)。
- 此前误将文档初稿创建视作任务完成，现已纠正：T1–T5 均仅形成首轮产物，尚未按任务定义完成全面审查与验证；T6/T7 也未通过。不得将种子页面数量或初版复盘等同于知识库整体整理完成。

- 2026-10-30：T4 已形成 `P2_LEARNING_REVIEW.md` 和 `PHASE2_LEARNING_RETROSPECTIVE.md`，不修改既有 P2 Gate 事实；T5 已在 P3-C01 Learner Notes 补齐**有对话证据**的 S01–S07 回顾，证据不足处明确标 unknown，S09 未学不先写。Wiki 试点见 `docs/knowledge/pilot/`（五个机制页 + schema/index/evaluation），目前没有 A/B 结果。
- 2026-10-30：静态 GitHub 审计发现一次 branch-local 错误的中间 Tree 提交，已在 `0fc7b63` 完全恢复。后续比较源提交 `be0f2c8` 的最终文件树，无历史文件删除；记录见 `GPT_CODEX_KNOWLEDGE_REBUILD_STATUS.md`。T6 的**真实 GPU 双端往返**与完整的 T7 真实环境验收仍待执行。

## 8. 2026-10-30 状态纠正

由于此前在只生成样板和摘要的情况下错误勾选了 T1–T5，现统一恢复为未通过验收。当前已有：独立安全分支、文件归属初审、交接合同草稿、P2 Review/Retrospective 初稿、P3-C01 部分对话摘要、五个 Wiki 种子概念页、静态链接检查。**没有完成**：P1–P3 逐章逐来源的覆盖审计、完整项目对话和 Codex 记录检索、材料级结论核验与纠错、增量 Wiki 维护试验、双端真实交接、设备证据/质量 A/B、全链路自动化验证。

完成标记今后只在**交付范围得到实证覆盖、验收条件被实际核验**后勾选；创建文件本身不能作为充分条件。

## 9. 自动执行分工与暂停点（不要求 learner 持续参与）

> 本段把整改拆成可由 GPT/Codex 各自完成的工作包。**授权范围仅限独立整理分支的非 learner-owned 文档、脚本和试点**；不自动合并、不更改真实课程状态、不伪造个人掌握证据。每项完成必须在来源账本中有依据，不因为提交了文件而打勾。

### A 类：无需 learner 参与，直接执行

| 工作包 | 具体动作 | 可验收产物 | 完成判据 |
|---|---|---|---|
| A01 结构盘点 | 枚举 Git Tree 全部 Markdown，记录路径、大小、角色、优先级、已核验状态；其他代码/实验另列 | [来源覆盖账本](KNOWLEDGE_SOURCE_LEDGER.md) | 文件全集与源 commit 对齐；尚未读的标 Indexed |
| A02 历史来源读取 | 批次阅读 P1/P2 Course/Notes/Findings/Progress、P3 Teaching/Notes，形成 claim→来源→证据类别索引 | 历史主张与未解矛盾清单 | 重要 claim 均能回到具体版本文件/章节；并非扫描标题 |
| A03 对话证据恢复 | 利用可读取的 GPT 项目对话，分辨用户原话、AI 解释与独立实践；记录真实错因和纠正过程 | 个人学习摩擦索引 | 有原对话时标来源；仅有摘要时写 summary-only，不能伪造准确引用 |
| A04 历史精炼复习 | 以 A02/A03 为证据修订 P1/P2 Review 与 Phase Retrospective；删除“教材摘要代替学习证据” | 精炼 Review + 来源对照 | 抽样来源核验通过；重要错误/反例/证据边界保留 |
| A05 Wiki 内容整理 | 对当前试点做来源核验、跨章机制链接、矛盾检测、增量 ingest 方案 | Wiki seed + 修订记录 | 页面不是章节副本；claim 有版本来源和类型 |
| A06 静态质量审计 | Git diff 全仓排除意外删除；Markdown 内链、来源链接、脚本 lint、单一状态权威 | 审计报告 | 实际运行与读数区分；记录失败与不支持的检查 |
| A07 双端交接准备 | 编写与实验无关的 read/write/commit contract、Codex 可执行核查命令及交接示例 | Handoff 规范与入口 | 任意一端能从远程 commit 找到 active task 和来源，不依赖未 push 内容 |

**A 类允许自动判断“某资料不值得进入日常复习”**，但必须保留 Archive 来源。不能将旧档案大规模格式化、删除或移动。

### B 类：工作由 AI 主导，但依赖当前无法直接验证的外部环境

| 工作包 | AI 预先做好 | 实际阻塞点 |
|---|---|---|
| B01 Codex 本地完整源码/实验盘点 | 准备 git status、tracked/untracked、runs/checkpoint/trace 完整性核对与脱敏规则 | 尚未连接的本地工作树、未 push 文件 |
| B02 真正 GPU/P3-C01 S09 对照 | 设计实验清单、数据口径、比较问题和结果表 | 实际 GPU 环境、运行授权与真实 stdout / trace |
| B03 Wiki A/B 用户收益 | 构造固定问答集、来源核验规则、计时和审查表 | 有可重复的两种检索执行与使用反馈才能认定收益 |
| B04 会话全量审计 | 已可按主题查回个人历史摘要和项目对话线索 | 无法证明完整覆盖所有 GPT/Codex 会话；原始全量导出需有适当访问渠道 |

B 类只能标 **prepared / blocked / tested**，不能以书面设计当实测完成。

### U 类：保留给 learner 的必要判断（集中到最后）

1. **知识真实性抽检**：审阅 2–4 个高价值难点与修正模型，判断是否确实符合自己的理解路径；未知项可保留 unknown，不需要补考所有旧章。
2. **外部资源的权限决策**：是否允许访问/导出未同步的本地 Codex/GPU 产物、不能直接读取的历史会话或私有资料。
3. **正式合并和课程 Gate**：确定是否把经审计的整理分支合入 `learn/phase3`；真实技术 Gate 仍由原课程流程确认。

**执行原则**：先尽可能完成 A，再把 B 的全部环境问题汇成一份交接包；只有 U 类产生实质决策时才向 learner 提问。不把普通继续阅读、选章节、修改 Markdown 变成反复确认项。没有后台工作会话时也不宣称自动继续运行。

### 初始来源边界与防倒填

- 结构层：全仓 Markdown 首轮已建 [SOURCE_LEDGER](KNOWLEDGE_SOURCE_LEDGER.md)，所有行默认 Indexed。**“被目录收录”不等于“已详细阅读”。**
- 上传课程包：P1–P5 phase packets、Phase Summary Template、P3 v2.0/v2.1 是课程历史来源；GitHub 当前课程作为活动依据。完整历史包明确标记 `LOCAL_ONLY`，不得为了知识库试点复制到公开 GitHub。
- 个人历史：历史项目对话线索可指引 A03，但课程讲义不构成 learner 实际成功作答的证据；需要原话时若未能检索，保持 summary-only/unknown。
- 整理分支：仅包含文档/试点/静态工具调整，不覆盖既有分支，不把整理过程的状态误写入 `CURRENT_STATE.md`。


## 10. 每一小批知识整合的验收关口

每次只处理一个清楚限定的来源/机制范围，并在**继续下一批之前**做文档整合验收；不要用新实验、重跑测试或链接数量代替整合质量。

1. **忠实性**：逐条对比新摘要与原始 Findings、Progress、对话证据；检查数值、时序、实验条件、语气与因果解释有没有被误写。
2. **完整性**：检查删减后是否丢掉改变结论的反例、适用范围、未验证项和真正的 learner 误区。
3. **非重复性**：先查看已有 Review/Archive/Wiki 谁承担这个职责。若已有更好的阅读版，只补链接或修正它，不另写平行总结。
4. **可用性**：从精炼入口能快速找到原始证据；查无来源的断言、失效/失真引用与累赘篇幅。

**关口结果**只记三态：`通过`、`修订后通过`、`未通过/待核查`。每批把发现、修订、剩余限制简短写入已有来源账本；绝不只凭“已经创建文件”宣布完成。**验收后暂停并向 learner 报告**，由 learner 决定何时继续下一批。此关口仅评价知识整合，不等价于项目代码/GPU 运行 Gate。
