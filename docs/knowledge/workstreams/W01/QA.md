# W01 · 文档整合质量自验收（Stop Report）

**Branch**：`knowledge/w01-phase1`  
**共同基线**：`knowledge/dispatch-base@f533c6411a0b5c4b16f5eac7087618a733769321`  
**历史来源 SHA**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`  
**质量验收对象**：本工作包 `SOURCES.md`、`CLAIMS.md`、`REVIEW_CANDIDATES.md`。只检查它们对 P1 原始资料的忠实度及整理价值，**不是旧实验重跑或用户个人知识测验**。

## Gate A · 覆盖和文件所有权

- 必读文件：10/10 已获取并按目标段落阅读；具体行号与职责见 [SOURCES](SOURCES.md)。
- 本包共 19 条有固定来源位置的主张；五张问题导向的复习候选卡。
- **技术历史文档覆盖**：COMPLETE（任务卡规定的十份文件均纳入）。
- **上游原始对话、GPU trace、当时 dirty patch、延迟保持证据**：未独立访问；综合 `source_coverage=PARTIAL`。
- 修改范围必须限制在 `docs/knowledge/workstreams/W01/`；不修改历史 Freeze、源代码、测试、CURRENT_STATE 或其它分支的内容。

## Gate B · 逐条来源—整理一致性复核

按 `CLAIMS.md` 逐条对照原文的关键措辞/公式和限制条件；以下不仅核查链接是否存在，也核查提炼是否修改了对象、强度或适用范围。

| Claim | 原文核对主题 | 结果 | 新文本正确保留 / 特别注意 |
|---|---|---|---|
| [P1-01](CLAIMS.md) | C01 raw metadata: tail-only -1 / unique / raw order | PASS | 没有从 raw ID 推导排序保证；保持无序合法和非法重复的区别 |
| [P1-02](CLAIMS.md) | C01 block interval → clipping → causal → nonempty | PASS | 保留了 final partial block 及 empty row 拒绝条件 |
| [P1-03](CLAIMS.md) | C01 future-only semantic no-op | PASS | 只在另外选块仍提供有效 support 时允许，未漏掉限定 |
| [P1-04](CLAIMS.md) | C02 GQA 共享 K/V/support 与 Hq 映射 | PASS | 保留组内 query heads 各自 P/O/LSE 的限定 |
| [P1-05](CLAIMS.md) | C02 dense score 和 key-axis mask | PASS | 原文是大写标题 Full score tensor；文字匹配初次大小写不一致，重新核对语义无误 |
| [P1-06](CLAIMS.md) | C03 ascending effective indices、gather-only | PASS | 只对有效 token index 做 canonical，不声称 raw block_ids 被重新排序 |
| [P1-07](CLAIMS.md) | C03 same-support masked/gather O/LSE | PASS | 明确必须相同合法有效 support，没有扩大为任意 selection |
| [P1-08](CLAIMS.md) | C04 one-token output-only vs optional LSE gradient | PASS | 输出路径对 score 梯度为零，与显式 grad_lse 下可非零被清楚区分 |
| [P1-09](CLAIMS.md) | C04 fixed selection/no block_ids gradients | PASS | 没有把 P2 的 learned router backward 反向套到 P1 |
| [P1-10](CLAIMS.md) | C04 GQA group + cross-query scatter-add | PASS | 原始支持集外 exact zero 只针对 K/V；没有错误扩大到 Q |
| [P1-11](CLAIMS.md) | API Notes / C04 的 LSE 两种角色 | PASS | saved reconstruction 状态与真正收到 grad_lse 的输出分开 |
| [P1-12](CLAIMS.md) | API Notes new_empty/zeros_like/writeback | PASS | 保留全覆盖初始化前提、原 token 梯度累加语义 |
| [P1-13](CLAIMS.md) | C05 GQA 物理 IO 复用限制 | PASS | 原文为跨行句子；初次单行词串未命中，按原句重新核对；不从 Hkv 少推 latency 必然好 |
| [P1-14](CLAIMS.md) | Summary 的 1/2.65 与 Reference 仍慢 | PASS | 保留 A4000/tiny/FP32/Ksel=2/transparent 的上下文 |
| [P1-15](CLAIMS.md) | Event / Profiler / Perfetto 的不同口径 | PASS | 没有把 profiler self-time 或 span 当做稳定 latency |
| [P1-16](CLAIMS.md) | C05 freeze 的 50/13/14 历史 gate | PASS | 仅标 source-reported，未写 W01 当下重跑通过 |
| [P1-17](CLAIMS.md) | Retrospective 当时 Fluent/Fragile 分类 | PASS (historical only) | 只是已有个人学习复盘的报告，未新增无提示长期测试 |
| [P1-18](CLAIMS.md) | Retrospective 不熟练 API/UNCERTAIN | PASS (historical only) | 没有从代码使用推断 Fluent，未把 API 卡顿泛化成数学不会 |
| [P1-19](CLAIMS.md) | C04→C05 状态及旧 packet erratum | PASS (document context) | 保留两个不同冻结时间点；勘误仅据 C04 Freeze 报告，不假称重新检阅原 ZIP |

这 19 项包括数值（Ksel、1/2.65、50/13/14）、否定/条件（future-only、fixed selection、kernel 速度不能外推）、结构/所有权（GQA、dK/dV）、反例（M=1 的 LSE 分支）、历史学习证据（Fluent/Fragile/UNCERTAIN）与版本时点。源文件中的对应段落已阅读，自动化关键词检查 19 项中首次有两处**纯文字匹配**失败：C02 标题大小写、C05 跨行句子；人工对照完整原句后均非语义不一致。关键词命中本身不等于完整语义 QA，因此本表保留了针对因果和限定的核对结果。

## Gate C · 新旧整合效果和去重

| 既有文档 | 检查结果 | 本包的处理 |
|---|---|---|
| Phase 1 Summary | 已经完整记载 P1 技术链、冻结、性能与后续边界 | **不重写**；SOURCES 只作导航，CLAIMS 只做跨阶段选点和证据约束 |
| Phase 1 Learner Retrospective | 已经记录历史学习状态、教学失败及 API 熟悉度 | **不重写**；复习卡不提升为当下 fluent |
| PYTORCH_PHASE1_NOTES | 已有完整 API/shape 语义字典 | 不复制 26 条 API；仅在卡 3 等必要处引用 |
| C01–C04 Task / Freeze | 已有原始合同、验证梯度和异常边界 | 不将旧执行历史移入 Review；通过 pinned source 回查 |
| C05 Freeze | 已有可追溯性能/Profiler 限定 | 只做“算法少算不等于 Reference 快”的恢复卡 |

**候选质量**：5 张卡均围绕后续真实消费者可能提出的一个具体恢复问题；它们不新增未经来源支持的技术结论。**W90 可择需吸收、合并或仅保留导航**，不应自动五卡全搬到正式 Review。

## Gate D · 路径与代码边界

- 初稿在写 QA 之前检查过 3 份 Markdown 中的 **66 处链接**；这是改写前的历史审计数，不能当作新版统计。
- `SOURCES.md` 的来源 SHA 和 `CLAIMS.md` 固定链接均指向同一历史基线，未引用尚未存在的 W02/W03 输出。
- **未执行**任何 Python 单测、旧 CUDA profile、训练或 GPU 实验，也未运行代码源码 hash 重验；此次 QA 的 PASS 只针对文档提炼质量。

## 自验收结论与剩余风险

- **material_quality = PASS**（限定于本轮 19 条 source-grounded 重要主张和五张候选卡）。
- **source_coverage = PARTIAL**（十份必读文档已覆盖，但个人原始聊天、当地 GPU trace 与独立延迟记忆证据不在本包）。
- **未解决且不阻塞本包文档质量**：是否有未收录的 P1 真实学习困难，要待 W08 对话来源访问能力；是否保留全部五卡，要待 W90 的跨阶段全局去重。
- **停止点**：提交此 QA 后结束 W01，不主动合并到 W90 staging，也不修改正常课程分支。用户可依此表抽查至少 8 条 claim 与原文，作 ACCEPTED / REVISE / ACCEPTED_PARTIAL 决定。


## 复习卡可读性返工与再次验收（2026-10-30）

**用户验收意见**：整体材料可用，但复习卡中出现过多黑话和英文术语，影响快速恢复理解。因此修改范围严格限定为 `REVIEW_CANDIDATES.md`，不改 SOURCES/CLAIMS 的技术依据。

**改写规则**：

- 每张卡采用“用自己的话说出原因 → 一个有数值/位置的小例子 → 一句话自测 → 来源”的顺序；术语放在解释之后，避免用 `effective support` / `owner` / `ABI` / `no-op` 等词代替解释。
- 保留本阶段必要的 `Q/K/V`、`LSE`、`GQA` 和 `CUDA Event/Profiler`，第一次出现时直白解释用途；不再把大段张量 shape、英文 pipeline 当成复习的先决条件。
- 技术边界不删：①空有效支持集必须拒绝；②相同 K/V 不等于相同 Q 输出或真实访存节省；③多个查询共享 K/V 时梯度累加、固定离散选择不求导；④只有输出路径时单 token 的 score gradient 为零，显式 LSE 输出梯度可能非零；⑤A4000 的 1/2.65 计算量不能推广为 kernel 加速结论。
- 文档去重：仍保持 5 张恢复卡，不复制 PHASE1_SUMMARY、Retrospective 或完整 API Notes。19 条 CLAIMS 与冻结源链接不变。

**文档一致性复核**：以 CLAIMS P1-01–19 和原 P1 C01/C02/C04/C05 来源交叉检查上面五个解释，未增加新的实验结果、learner 掌握状态或改写历史结论；五张卡的新例子是数学/索引举例，不标为 GPU 实测。

**结论**：修订稿属于**可读性改写**，保持原先 `material_quality=PASS`（源文忠实性）；用户是否认为“能快速恢复理解”仍需实际阅读后的独立验收，不应自称体验已通过。原来 `source_coverage=PARTIAL` 不变。

**通俗复习版落盘后补查**：四份交付 Markdown 共 84 处链接；本地检查了相对路径是否存在、固定 GitHub 来源是否使用同一个原始 SHA，未发现断链或来源版本漂移。此项仅验证链接目标及路径规则，非对远端页面逐个重新下载。复习卡统一为标准 Markdown，并将 CUDA Event 明确限定为划定范围内的 GPU 执行时间。


## 二次审阅：历史学习记录、复习权重与代码实施（2026-10-30）

**为什么改**：这轮检查的不只是技术主张准确性，而是复习材料是否真正对准 learner 当时暴露的困难。[历史对话审计](HISTORY_DIALOGUE_AUDIT.md) 用冻结 Retrospective 与可恢复的摘要线索重建了粗粒度学习路径；**摘要不是原文引用**。

| 二次审阅检查 | 来源对照结果 | 处理 |
|---|---|---|
| C01/C02 的因果 support、GQA 是否值得每次重讲？ | 既有 Retrospective 将这些列为当时 fluent/quick recall | 保留两张短恢复卡，但标为 30 秒确认，不要求反复练习 |
| C04 的主要困难只是能否说出 dQ/dK/dV 公式吗？ | Retrospective 明确指出全图位置、张量形状和写回 ownership 更脆弱 | 卡 3 增加“临时选中位置→原序列写回”的三步代码检查 |
| C04 的 LSE 为何反复难懂？ | Retrospective/C04 Task 均区分 saved state 与可微输出 | 卡 4 使用单分数从 2→3 的具体反例，保留 output-only 的限定 |
| C05 已知“少算不一定更快”，为何还要复习？ | Retrospective 把 FLOPs/AI 边界列为较熟悉，但 Profiler 表/时间线检索列为脆弱 | 卡 5 转为“先确定诊断问题→选工具→回到代码”，不把 Event 与 Profiler 的统计范围混淆 |
| API 语法是否全部加进复习正文？ | API Notes 的 where/arange/broadcast/Profiler 配置仍有历史未内化记录 | 不新增长 API 卡；在文末提供按需查阅入口 |
| GPT/Codex 原始对话是否全查过？ | 目前只有 GitHub 历史复盘和部分项目对话摘要；原始 session/完整用户回复不可得 | source_coverage 保持 PARTIAL；单独 [只读 Codex 提取任务](CODEX_LOCAL_P1_EXTRACTION_TASK.md)，不假称已找到原始会话 |

**源文一致性复核**：未改动原 19 条 CLAIMS 的任何公式、数值或设备结论；新增的 C04 写回检查与 C05 诊断路径都明确来自原 Retrospective 的历史困难描述及 P1 Task/Freeze。LSE 从 2 变 3 的例子属于直接按单元素 logsumexp 定义构造的**教学算例**，不是设备读数或历史用户答题。

**改进范围**：`REVIEW_CANDIDATES.md`、`SOURCES.md`、本 QA，新增 `HISTORY_DIALOGUE_AUDIT.md` 与 `CODEX_LOCAL_P1_EXTRACTION_TASK.md`。仍不编辑既有 Phase Summary/Retrospective、CURRENT_STATE、src/tests、Gate 或原始证据。**material_quality=PASS（待用户最终体验验收）**；**source_coverage=PARTIAL**（历史对话和 Codex 原始记录未全面核验）。

本次自验收完成后继续停止在 W01，不扩展到 W02 或进行 W90 合并。

## 2026-10-31 · 深度机制复习修订验收（优先于上文旧“五卡”说明）

**变更目标与触发原因**：用户明确反馈“基础概念卡过浅，难以把忘记的代码实现/算法推导拉回已有水平”。此次不是修改 W00 派工词，而是将本工作包的 `REVIEW_CANDIDATES.md` 改为技术机制恢复正文；旧 QA 中“五张卡/通俗卡”的描述仅是历史快照，**不再描述当前交付**。

**技术核查**：
- C01–C03：明确 raw block_ids、causal effective support、canonical token indices 的不同；masked-dense 与 gathered 等价限于相同合法有效 support。
- C04：补齐 `Q[G,D], K/V[M,D], S/P[G,M]` 的完整反向 shape ledger；按 `dP=dO Vᵀ → dS=P⊙(dP−sum(P⊙dP))+optional grad_lse·P → dQ/dK` 验收顺序和收缩轴。
- C04 手算：使用独立新增的 `G=2,D=1,M=2` 例子；本轮以 NumPy 进行算式核对，`dS=[[-2.5,2.5],[-5,5]]`、`dV_sel=[1.5,1.5]`、`dK_sel=[-12.5,12.5]`、`dQ=[0,0]`；这验证**教学算例算术**，**不是历史 Gate 或 learner 的独立回忆实测**。
- C04 写回：`selected[M]` 是原 token 索引，一行内唯一；`dQ` 对其唯一 query-head 槽直接赋值，`dK/dV` 对跨 query 共享的原 K/V 位置累加。用两个 query 共同命中 token 1 的情形检查覆盖写入会丢梯度。
- C04 LSE：区分 saved backward state 与真正获得 `grad_lse` 的可微输出；单 token support 的 output-only score gradient 为零、显式可微 LSE 路径可能非零。
- C05：保留 Event/Profiler/trace 的测量范围差别，明确 Event 结果取决于设备标记点的位置，不简单声称“排除所有 CPU 导致的空洞”；保留 RTX A4000 / tiny FP32 / Ksel=2 / transparent Reference 限定。
- 资料组织：核心内容集中于完整反向、写回所有权、LSE 和 Profiler；基础索引与 API 回查降为可跳过第二部分。

**验证边界与状态**：
- `material_quality = PASS`（仅表示静态来源约束、公式/小算例及证据边界复核，非用户学习体验）。
- `source_coverage = PARTIAL`（仍未取得完整 GPT/Codex 原始会话及长期记忆测验）。
- `review_recoverability = UNTESTED`（本轮已提供可追踪算法与代码状态，但尚未收到用户以此稿实际复习的验收；不得声称已把学习水平恢复）。
- 没有重跑 GPU、Autograd Oracle、课程 Gate 或 production kernel。未修改原始 P1 来源、正式 Summary、CURRENT_STATE 或其它 WID 文件。
