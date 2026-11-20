# MSA 长期知识保持矩阵（V0.1）

> 2026-10-29 建立。**课程进度**始终以 [CURRENT_STATE](../course_context/CURRENT_STATE.md) 为准；本文件仅持有“哪些知识值得长期独立提取、曾有哪些学习证据、将在哪里再使用”的静态索引。
>
> 范围：从已冻结的 P1/P2 学习证据出发，索引未来 P3–P7 的知识消费者。本文件不记录 learner 每次对话的当前 S 单元，也不替代未同步的课程版本或 [CURRENT_STATE](../course_context/CURRENT_STATE.md)。已经开始的章节不能为了新增复习规则而回退。
>
> P1/P2 的代码及实验验收**不是** 7/30 天后能无提示重建的证据；下列“历史证据”不应直接改写成当前记忆水平。来源主要是 [P1 学习复盘](../course_context/PHASE1_LEARNING_RETROSPECTIVE.md)、[P1 总结](../course_context/PHASE1_SUMMARY.md)、[P2 Gate handoff](../course_context/courses/phase2/GATE_P2/HANDOFF.md)、[P2→P3 交接](P2_TRAINING_TO_P3_PLAN.md) 与 [AI Infra 课程](AI_INFRA_CURRICULUM.md)。

## 1. 使用边界

- **A**：跨阶段必须能独立解释、推导或迁移的核心能力。滚动抽检优先；一次做对不代表永久毕业。
- **B**：理解原理、能够借助资料迅速恢复的系统合同。新章节实际调用或阶段综合题时抽检，不刻意背诵实现细节。
- **C**：按需查阅的 API 选项、历史数值、配置参数和原始 trace。仅保留检索入口，无常规记忆测试。
- 历史证据分“**曾主动解释** / **曾暴露脆弱点** / **已验收但延迟待测**”。“熟练”只描述当时可见行为，不是当前绿色状态。
- 仅在**先无提示尝试、后获得反馈/验证**时，才将一次活动计为有效提取；看解释、重读代码、运行既有测试本身不算。测试可以口头、纸笔或代码形式。
- 本矩阵按**机制**而非按每个 API/函数收录。未使用的 A 类知识也要有轮到的机会；近期真实任务自然调用成功的知识，不在同周机械重复。
- 缺口分两种：**提取失败**（看少量线索即可恢复）与 **机制/迁移失败**（有提示仍讲不清或不会用于新问题）。后者才需要单独补学，不能简单归类为“忘了”。

## 2. P1 核心知识

| ID | 知识/长期目标 | 级别 | 历史证据（不是当前记忆状态） | 冷启动题的题干方向 | 自然调用 |
|---|---|---|---|---|---|
| F01 | GQA 分组与 Tensor semantic axes：从 Hq/Hkv/G 推出布局及共享关系 | A | 曾主动解释；复杂 grouped/row/selected 轴曾脆弱 | 给 Hq、Hkv、D，画出单 row 的 Q/K/V、softmax 与写回轴 | P3-C04/C05；P4-C03；P5-C02 |
| F02 | raw block IDs → effective causal token support；metadata 不等于实际读取集合 | A | 曾主动解释；跨模块边界曾混淆 | 提供跨 block 边界的 query，手工列合法 token、padding 与 consumer | P3-C03/C04；P4-C03；P5-C01 |
| F03 | masked-dense Oracle 与 gathered selected-only Main 的同语义、不同工作路径 | A | P1 等价性验收；曾能解释两条路径 | 同一 fixed support 为什么 O/LSE 应一致？哪个路径能作独立 Oracle？ | P3-C04；P5-C02 |
| F04 | Attention backward：dV/dP/dS/dQ/dK、GQA 共享、跨 query scatter-add | A | P1 manual backward 数值验收；全局写回 ownership 曾脆弱 | 固定一组 Q[G,D]、K/V[M,D]，重建反向计算和原 token 梯度累加 | P3-C06；P5-C02 |
| F05 | LSE 的 softmax 数值状态、输出和可选可微路径 | A | P1 实现与测试通过；角色区别曾脆弱 | LSE 在重建概率、输出与 grad_lse 三种场景分别干什么？ | P3-C02/C04/C06；P4-C03；P5-C02 |
| F06 | FLOPs/bytes/arithmetic intensity 与数学稀疏性、物理 IO 复用的区别 | A | 曾多次主动解释；C04 learner 主动参与理论/物理 IO 归因，Q 重复 LDSM 说明逻辑复用不等于物理留存（见 [C04 Handoff](../course_context/courses/phase3/C04/HANDOFF.md)、[Learner Notes](phase3/C04_LEARNER_NOTES.md)）；独立陌生配置优化与跨周保持未证 | FLOPs 降低为何仍可能更慢？数学 GQA sharing 为什么不保证数据未复制？ | P3-C01/C05；P6-C04 |
| F07 | CUDA Event / Profiler / timeline 的证据边界与归因路径 | A | 主要概念曾能解释；独立定位视图与指标曾脆弱 | 遇到 sparse latency 高，按 host、sync、launch、memory、kernel 次序提出最窄测量 | P3-C01；后续所有性能实验 |
| F08 | Dense GQA、attention module、TransformerBlock、TinyLM 的参数及接口所有权 | B | F0–F3 learner candidate 重建完成；延迟待测 | 从输入 token 到 logits 追踪参数拥有者与临时 Tensor | P3-C06；P4-C01 |

## 3. P2 与 FlashAttention 核心知识

| ID | 知识/长期目标 | 级别 | 历史证据（不是当前记忆状态） | 冷启动题的题干方向 | 自然调用 |
|---|---|---|---|---|---|
| R01 | Index score → causal BlockMax；共享 Kidx、future-only = -inf | A | P2-C01 语义验收；延迟待测 | 给一段手算 score，解释为什么是 block max、哪些块不可见 | P3-C03 |
| R02 | Canonical Top-k：local 在总预算内、tie、valid_count、-1 尾部填充 | A | P2-C02 边界测试验收；延迟待测 | local 已/未进入候选时，如何保持无重复、有效前缀和确定性？ | P3-C03；P5-C01 |
| R03 | Index/Selection/Main 数据流、参数 ownership、fixed-vs-real control | A | P2-C03 集成证据；延迟待测 | 只给 x_attn，画到 O/LSE，说明注入 fixed block_ids 可隔离哪段错误 | P3-C04/C06；P6-C03 |
| R04 | Routing-KL：同支持集的 teacher/student、先 softmax 后跨 Q-head 平均、双 detach | A | P2-C04 数值/梯度探针已验收；延迟待测 | 去掉两个 detach，分别预测哪些参数会获得 KL 梯度；Top-k 本身如何处理？ | P3-C06；模型回访 R |
| R05 | FULL/SPARSE mode、step authority、checkpoint/exact resume | B | P2-C05/C06 状态证据已验收；延迟待测 | 在切换点保存并恢复，哪些状态必须保存、哪些可由 global_step 派生？ | P3-C06；模型回访 R |
| R06 | 实验设计、最小反事实、证据边界及停止规则 | A | P2-C06/C07 有多轮实际假设修订和调查证据 | 两个指标冲突时，提出至少两个可区分解释和一个控制变量实验 | 所有 P3–P7 实验 |
| R07 | Coverage / mass / logit margin / NLL：不同层面的功能后果 | A | P2-C06 paired/token/mass-Oracle 审计；延迟待测 | Coverage 相近而 NLL 不同，怎样定位 support、输出与 logits 的差异？ | P3-C03/C06；模型回访 R |
| R08 | 多层 FF/SF/FS/SS 的局部误差、累计误差和非加性交互 | B | C07 两层干预与 population audit 已完成；深模型未证明 | 说明同权重四模式比较的价值；I 的正负号不能单独证明什么？ | 模型回访 R；P4/P6 系统级诊断 |
| FA01 | FlashAttention online softmax m/l/acc、跨 tile rescale 与重算思路 | A | 算法 bridge 后已在 P3-C02 Dense FA2、P3-C04 Sparse Main 亲手实现并通过相应测试；独立迁移和延迟保持不由历史 Gate 自动证明 | 两块 score tile 合并时，如何保持正确全局 softmax 分母和累积输出？ | P3-C02/C04；P5-C02 |

**C 类只保留索引**：torch.where/flatten 等零散语法，Profiler 的完整 option 表，各次 C06/C07 训练的全部参数/数值/step，历史 checkpoint 哈希，以及未作为后续消费者的微小实现细节。无法回忆 C 类内容不视为学习失败；需要时查原文档、代码或 trace。

## 4. 新阶段的跨阶段提取入口（规划，不代表激活）

| 章节 | 优先自然提取（1–2 项即可） | 新任务中的迁移 |
|---|---|---|
| P3-C01–C04（历史） | F06/F07、F05/FA01、R01/R02、F02/F03 | 保留历史真实使用证据，不回退 |
| P3-C05 | F01、F06、F07 | 复用与物理资源、对照、主动优化 |
| P3-C06 | F04、R04（兼顾 R05） | saved/recomputed state、梯度、训练 |
| P4-C01 | F08、F05、FA01 | 增量语义、position、logits parity |
| P4-C02/C03 | F01、F02、F03、F06 | 动态页表/ownership、非连续状态消费 |
| P5-C01 | F02、R02、R03 | reverse map、热点与构建成本 |
| P5-C02/C03 | F04、F05、R04、R05、R07/R08 | 梯度归属、GPU 反向、模型回访 |
| P5-C04 | R05、F07、R06 | 真实训练状态与性能诊断 |
| P6-C01/C02 | F08、R06、F07 | 请求、状态、调度、取消/背压 |
| P6-C03/C04 | R03、F06/F07、R06 | 任务依赖、fusion 与执行成本 |
| P7-C01–C03 | F06/F07、R05、F08 | 通信/计算、分片、状态迁移 |
| P7-C04 | R06/R07、F06/F07 | 跨层 co-design、质量与系统评价 |

近期在真实任务中无提示成功使用过的可跳过，改选长期闲置或曾失败的 A 项；以 [正式总纲](AI_INFRA_CURRICULUM.md) 的新 ID 为准，不机械重考历史。P3 新机制在 P3 Gate/Summary 时按真实消费者增补，不在本次路线修订中虚构延迟提取结果。

## 5. 后续阶段如何增长（不让复习成本随章节数量增长）

P3–P7 学到的新知识不自动逐章节加入 A 类。只有在**阶段总结时**，从真正有后续消费者的机制中选取少量（初始参考每 Phase 3–6 项）追加到本矩阵；缺少长期价值的知识放 B/C，不重复已有机制。重点是例如 P3 的 Work/Span、GPU 并行执行、tile/数值状态、memory/occupancy、kernel correctness 及其系统取舍，是否能在 P4/P5 重新迁移；这些目前仅是未来候选，**不是已完成或已通过的状态**。

新增条目仍只记录 ID、语义目标、历史学习证据、无提示变形题与下游消费者。Phase 摘要和真实复习结果决定后来是否提升、合并或降级，不因 Phase 增多而机械延长滚动抽检，优先实际薄弱点与自然消费者（固定时长已于 2026-11-18 取消）。

## 6. 复习结果写在哪里

- **学习现场**：依照 [COACHING_PROTOCOL](COACHING_PROTOCOL.md) 的轻量提取规则。若当前章节有 progress 文件，仅为**有信息增益的**复习写一行：日期 / 知识 ID / 冷启动表现（绿、黄、红）/ 第一处遗漏 / 下次复用位置；无需每次创建文档，也不以测试题数量充当进度。
- **Phase 完成**：在正常 Phase Summary / handoff 增加一个简短段落，归纳跨阶段抽检到的稳固能力、未消除缺口与未来复用位置。原本的 correctness/performance Gate 仍由自身证据判定。
- **本矩阵**：仅在正式修改知识重要性、章节关系或长期历史证据时更新；**不保存逐次复习流水，也不成为第二个 CURRENT_STATE**。
- 若没有已激活的 planning/progress，不为复习预建文件或改变当前章节的激活状态。P1/P2 掌握度抽检属于可选诊断，不是推进当前章节的前置硬门槛。

## 7. 待实测、不可先宣称已掌握

A 项（当前 14 项；另 3 项为 B 类）目前没有一项能够仅凭仓库记录宣称“经过多周延迟提取仍稳定”。首次真实冷启动后再区分：
- **绿**：不看原文即可独立给出正确机制或迁移解答，拉长复习间隔；
- **黄**：有遗忘，小提示后恢复，优先进入下次周复习；
- **红**：有提示仍不能重建或迁移，补相应机制，不重复全部章节。

此分类用于指导后续学习，不是替代具体 chapter correctness gate 的数字评分。
