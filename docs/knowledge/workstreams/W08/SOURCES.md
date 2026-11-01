# W08 · SOURCES：来源覆盖与可信度

> **2026-11-01 补充：六份 ChatGPT 原始导出已收到并做了限定范围审查**。原文恢复了 34 个 MSA 主项目会话及 21 条可定位学习事件；旧文中“原始对话/消息 ID 不可获取”的表述是 **2026-10-30 历史状态**，请以 [Stage D 最新审查](STAGE_D_CHATGPT_EXPORT_REVIEW.md) 为准。此更新不证明独立长期保持，不代替 Git/Codex/run 证据；私有原文没有上传 GitHub。


> 2026-10-30。独立来源版本 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`，派工基线 `knowledge/dispatch-base@f533c6411a0b5c4b16f5eac7087618a733769321`。本包只在 `docs/knowledge/workstreams/W08/` 写入。**没有取得所有 GPT 历史对话的完整导出、原始 message ID 或永久链接。** 因此本包 `source_coverage=PARTIAL`；不能把当前会话附带的历史片段、工具返回的用户消息摘要称作“完整会话”。

## 实际接触的来源

| 来源 | 实际读取范围及版本 | 证据层级 | 可以与不可以说明 |
|---|---|---|---|
| [P1 Learner Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md) | 154 行全文，冻结源 commit | R：历史二次学习复盘 | 记载 GQA、backward、Profiler 的历史难点；原 Codex/GPT 逐轮记录本轮不可逐一核验 |
| [P3 C01 Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md) | 61 行全文，冻结源 commit | R：Study Unit 回顾 | S08 当场 Reduction/Scan/Barrier 的错误模型与纠正；未证明无提示重建、GPU 测试 |
| [Coaching Protocol](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/COACHING_PROTOCOL.md) | 全文可访问，重点核对第 40–64、318–356 行 | P：流程权威 | Archive/Review、对个人学习证据与阶段状态的规范；不是学习表现本身 |
| [Learner Profile](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/LEARNER_CURRICULUM_PROFILE.md) | 全文可访问，重点核对 §2、§4、§11、§13 | R：长期偏好归纳 | 阻塞类型与教学配合；不是每一个难点的原始对话 |
| [Current State](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/CURRENT_STATE.md) | 当前 P2 Gate/P3 C01 区段 | S：技术进度 authority | P1/P2 Gate、P3-C01 激活等进度；不证明长期记忆 |
| [C03 Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md) | C03 §3/§8/§11 及设计路径 | R：历史工程/学习复盘 | 验证设计问题与其完成阶段，非逐字聊天 |
| [C07 Findings](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/courses/phase2/C07/findings.md) | learner correction / 收敛成本 / held-out boundary 节 | R：历史设计记录 | 可指认 learner 变更的判断，不能代替其原始对话全文 |
| 当前项目内可见的历史用户消息**片段** | P2 2026-09-03 / 09-07 / 09-13 / 09-16、2026-08-26 profiler、2026-10-29 长期记忆提问等；**不是完整 thread** | D：project-context excerpt | 可直接看到部分 user 消息内容；没有可稳定定位的 message ID/URL，不把片段拼成完整访谈 |
| 对过去会话的个性化历史检索 | 2026-07-28 GQA、07-30 support、08-26 复学、08-30 P1 复盘、09-02 backward、09-04 checkpoint storage、09-06 C02、09-07 C03、10-29 P3 等 | M：retrieved conversation summary | 返回历史用户消息的日期/概述；有时包含短引述，但**不是完整聊天原文** |
| 已上传 `05_COVERAGE_AUDIT.zip`、`06_FULL_COURSE_ARCHIVE_LOCAL_ONLY.zip` | 检查 ZIP 文件清单、coverage audit 及 LOCAL_ONLY README | X：**排除**个人学习事实源 | 前者含“学习者模拟审计”，后者是课程设计历史，不是真实学生聊天日志；不得把模拟错误/完成状态写进 learner evidence |
| GitHub/Codex 原始终端会话、全部 GPT Archive/已归档聊天 | **未拿到可枚举的全集、原始 transcript 或未 push local logs** | U：不可访问 | 可设“缺口”并交由 W09 本地只读溯源；绝不推测具体错误、发言或 session ID |

## 来源等级

- **D (direct visible excerpt)**：本项目上下文中确实可见用户一句或几句提问/反馈；不是线程全文。允许陈述“当时明确提问/反对”，但不能断言之后全部独立通过。
- **M (conversation retrieval summary)**：历史检索给出某日用户行为或问答概述，仍缺完整问答链；不写用户逐字引号。
- **R (repository retrospective)**：仓库中当时的复盘/Findings/Study Unit 留档，对学习状态属于二次叙述；需防止 Codex AI 代写被误归 learner。
- **P (policy)**：教学习惯和证据规则，不产生能力结论。
- **X (excluded)**：教学计划、模拟旅程审计、AI 自己的解释，不能当作个人作答。
- **U (unavailable)**：完全未知/无法访问；`delayed independent recall` 对所有未实测项保持 `UNKNOWN`。

## 关键来源缺口

1. 目前没有可核验**全部 GPT 原始历史（含归档）**的全集及逐条原文，所以全会话覆盖率**不可计算**，不得写 100%。
2. 2026-07/08 的 P1 原始 Codex 交互只能由 Retrospective 和部分历史检索返回概述；完整原文、独立 coding 探针无法确认。
3. P2-C04/05 和 P2-C06/07 的文档虽然记录了用户设计纠正和实验决策，但本轮没有足够网页原始对话；不能将科研决策记录当“用户能独立复现全部实验”。
4. P3-C01 S01–S07 有教学覆盖及部分演算摘要；S08 有本地 Learner Notes；无实测 7/30 天保持与 S09 GPU Evidence。
5. 本地 Codex 可能保存工程会话、补丁和 stdout；**通常无法倒推出 GPT 网页端当时的真实措辞或思想过程**。这两类缺口不得混淆。

## 去重规则

- P1 详细机制看 [原 Retrospective](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md)；
- P2 C03 设计路径看 [Closure](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md)；
- C06/07 真实实验看原 Findings/Router 调查；
- P3 S08 看 [Learner Notes](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md)；
- 本包只记录**学习轨迹及证据强度**，不再生成一套技术章节全文。

## 2026-10-31 第二轮：历史对话与归档优先深挖

- 增量提取结果：[EVENT_LEDGER](EVENT_LEDGER.md) 的 **52 条**按时间记载的候选学习事件，分为 **44 条 H（带日期历史检索摘要）**、**7 条 D（项目上下文可见用户消息片段）**、**1 条 D+H**。这些是事件而非“52 条独立完整 ChatGPT 消息/线程”。
- 历史对话检索分领域覆盖 P1 GQA/support/backward/profiler、P2 C01/C02/C03/C05/C06 研究选择、P3 S01/S07/S08；也做了“明确检索 archived flag/标题/ID/导出”的针对性查询，**仍无任意一条可确认的 archived 标记、conversation_id、原始完整 transcript**。不得推断“已归档会话有零条”，准确说法是“**归档属性无法判定，完整枚举不可用**”。
- W08 旧的 18 条宏观主张保留作去重/回查，但**不能拿它们替代**新的逐事件 evidence ledger；仓库二次复盘与用户记录标签分开。
- 本地 Codex 专用只读提取与 GPT-only 不可替代缺口：[GAP_AND_CODEX_HANDOFF](GAP_AND_CODEX_HANDOFF.md)。只检查真实 local sessions/patch/git/runs，**不反向编造网页聊天内容**。
- `source_coverage=PARTIAL` 维持；由于完整会话分母和归档状态均未知，不报告任何百分比。
