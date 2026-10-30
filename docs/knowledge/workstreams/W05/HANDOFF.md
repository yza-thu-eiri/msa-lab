# W05 完成交接 · P2-C06 C/D 的文档整合

**交付性质**：完整主题范围的来源对照和候选 Review；**不是**实验重新验证，更不是用户已确认长期掌握。原始课表/代码/Gate/原 Router 阅读版全部保留，只写 W05 独占目录。

## 三个已闭环阶段

| Stage | 内容 | 核心保留的非等价关系 | 交付 |
|---|---|---|---|
| S1 | 固定 layer1-50k 的 token 传播与58个特殊翻转 | Mass Loss ≠ hidden/logits RMS ≠ signed target NLL ≠ top1 | CLAIMS C01–C15, QA S1 |
| S2 | Mass-Oracle, block morphology, recency, forced-local | Coverage oracle ≠ task oracle；护栏结构理由 ≠ 净任务收益 | CLAIMS C16–C28, QA S2 |
| S3 | 同源20k、FULL/SPARSE各100步、5-step support轨迹 | actual mode train gap ≠ 同权重 execution gap；endpoint drift ≠ temporal ABA | CLAIMS C29–C44, QA S3 |

## 真正的长期 Review 所属权

- 既有 `docs/learning/MSA_ROUTER_REVIEW_GUIDE.md` 是完整 Router 调查的**唯一成熟读者版**，不用再复制一份 C06 教材。
- 本包 `REVIEW_CANDIDATES.md` 三张机制卡仅供将来 P3 GPU parity、support policy 与训练动态的复习；由 W90 按信息增量择优选择，而不是整包拼到正式 Wiki。
- `SOURCES.md` 指向每个实际阅读段落；`CLAIMS.md` 含44条证据；`QA.md` 含分阶段源文一致性验收及全包最终验收；`LOCAL_CODEX_EXTRACTION_TASK.md` 列本地未跟踪产物的 S1–S3 后置只读检查任务。

## 不应从本包推断的结论

- 没有重新运行 TensorBoard/GPU、未核验实际历史 CSV/JSON/checkpoint；历史记录只能标 source-reported。
- 无法取得 C06-C/D 的完整用户逐字问答，不能写“现阶段能独立恢复这些结论”。
- 短程单层结果不能推广到四层、长期训练、80xH100 或未来 fused sparse Kernel 性能。
- 文档范围已完成不等于该 worker 分支已经被用户接受；后者需用户单独验收后才会进入 W90。

**状态**：`document_topic_coverage=COMPLETE`, `material_quality=PASS (source-text fidelity)`, `raw_source_coverage=PARTIAL`, `learner_retention=UNCONFIRMED`, `user_acceptance=PENDING`, `merge=NO`。

## 给 W90 的表达约束（经用户反馈）

- **面向用户的 Review 不要复制证据账本的术语密度**。应该按「直接的问题 → 直观解释 → 为什么 → 原文证据 → 适用范围」组织。
- “同权重差值”“回切”“理想选块”等术语第一次出现就讲清楚实际指什么；不是研究必需的缩略语尽量删去，英文术语放末尾小对照表以便回源码。
- 先讲数字用来判别什么，减少没有直接解释意义的比率、设备名、case ID；保持 `CLAIMS.md` 的完整精确数字，不牺牲溯源。
- 当前 `REVIEW_CANDIDATES.md` 已按上述规则重写，待用户对新的手机稿确认可读性。**原来 QA 的技术一致性 PASS 不等于阅读体验已被接受。**

## v3 技术复习手稿写作标准（取代此前过度通俗化建议）

用户不希望用扫盲式语言代替技术手稿。W90 采用 W05 版本时应保留数学符号、关键术语、实验对照与数字；每个生僻术语在第一次出现时说明对象和作用，删掉的是**未经解释的黑话与密集缩写**，不是技术深度。常用技术术语（support、NLL、logits、checkpoint、Oracle）可以自然保留。

必须区分：① 面向长期复习的机制解释；② 含精确数值/异常和来源的 claim ledger。v2 “通俗版”被用户反馈未通过，v3 `REVIEW_CANDIDATES.md` 是最新候选，等待用户复核；不要在 W90 直接并入正式学习材料。

## 当前唯一有效的复习手稿与阶段总结标准（覆盖上述历史版本提示）

- 当前读者手稿是 `REVIEW_CANDIDATES.md` **v4.1**；上文 v2/v3 的表述保留为历史修订背景，**不再代表最新指导标准**。
- 使用准确必要的专业术语与公式，但第一次出现生僻词时必须交代对象、计算意义、为什么影响判断。删的是未经解释的黑话，不是必要的技术内容。
- 公式和示意图仅在解释机制、界定边界或隔离实验变量时保留。W05 的三组核心关系、两张概念示意图即可，不要求额外凑数量。
- 阶段交接总结用于记固定合同/证据/下一入口，个人技术手稿用于恢复因果机制，CLAIMS 负责历史原文溯源；这三类用途不要混写。具体分支审查见 `STAGE_SUMMARY_STYLE_REVIEW.md`。
- 用户已初步认可 v4.1 的方向，但 `user_final_approval=PENDING`、`learner_retention=UNCONFIRMED`、`merge=NO`。
