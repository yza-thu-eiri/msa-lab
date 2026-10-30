# W08 · QA：个人学习事实与原始证据边界

> 此 QA 审核**有没有把对话片段/摘要/历史笔记误写成个人掌握事实**；并未运行旧 GPU 或远端训练，也未取得全部 GPT conversations。审查目标是认知/学习证据，不是技术 Gate。

## 1. 高价值主张交叉核对（抽查覆盖 15/18 个 ID）

| ID | 可用的原始/准原始材料 | 此次保留的最窄事实 | 结果 |
|---|---|---|---|
| W08-01 | 2026-07-28 历史消息检索 + P1 Retrospective GQA 段 | 曾参与 `Hq/Hkv/G` 与 dV 聚合推理；未声称独立精通所有 backward | PASS with M+R |
| W08-02 | 2026-07-30 历史消息检索 | 当时明确缺可逐行观察 Tensor 的 debug 流程；不是“不会 causal” | PASS with M |
| W08-04 | 2026-08-30 用户反馈摘要 + P1 Retrospective | C04 code mapping 和 Profiler 新域为困难，没据此断言整个 P1 没学会 | PASS with M+R |
| W08-05 | 2026-09-02 历史检索中的手推反馈 | 仅记 dV 转置曾漏写，不把全部推导及答案写成逐字原话 | PASS with M |
| W08-07 | 2026-08-26 项目消息片段 | 只说明希望增量解释新 Profiler API，不从中认定熟练全参数配置 | PASS with D |
| W08-08 | 2026-09-03 项目消息片段 + 09-06 检索 | C02 local/+inf/-inf/sentinel/-1 用户真正参与了决策；无法重建完整每轮原话 | PASS with D+M |
| W08-10/11 | 2026-09-07 项目片段 + C03 Closure §3 | C03 主动要求理解模块架构而非重讲 helper；把结果限定为设计摩擦 | PASS with D+R |
| W08-12 | 2026-09-13/16 仅有短章节续学对话 | 没有编出完整 C04/C05 独立作答或 Gate 细节 | PASS: excluded inference |
| W08-13 | C07 Findings 用户纠正与收敛成本记录 | 是第二次记录的研究问题修正，不是完整聊天全文或最终理论结论 | PASS with R |
| W08-14 | 2026-10-29 P3-CS149 摘要 | Work/Span 记录不升格为 S01–S07 稳定掌握 | PASS with M |
| W08-15 | P3 S08 Learner Notes | 保留当场误区/纠正与延迟未测限制，没有写“已独立完成 GPU Scan Kernel” | PASS with R |
| W08-16 | 2026-10-29 项目消息 | 用户明确提出 AI 对话学习遗忘担忧，但没有伪造记忆效果实验 | PASS with D |
| W08-17 | Coaching Protocol 与学习偏好历史 | 把“自动归档、精炼 Review”作为写作约束，不作为具体知识熟练度 | PASS with D+P |
| W08-18 | 2026-10-30 W02 验收反馈 | “总体问题不大”只表示认可整理方向，不作为 19 项无提示闭卷通过 | PASS with D |

其余 W08 主张按同一证据规则阅读，但**本次没有原始 transcript 逐字对照全量 18 条**，不能声称全部历史消息已独立重放。

## 2. 信息完整性 / 去重

- [x] 已读三份 W08 必读 GitHub 资料，其中 P1 Retrospective、P3 C01 Notes 为明确标记的历史复盘；Coaching Protocol 为流程权威。
- [x] 已检查旧课程与 LOCAL_ONLY 模拟审计资料属性，排除把课程“学习者模拟过程”当真实个人学习。
- [x] 已明确分级：D = 直接项目片段、M = 历史检索摘要、R = 二次复盘、P = 规则、X = 排除、U = 不可访问；**没有可认定 full-conversation coverage 的证据**。
- [x] 不替代 P1 Retrospective、C03 Closure、Router Playbook、P3 S08 Notes；提出机制级短回忆卡。
- [ ] 逐条读取所有 GPT 原始历史/已归档会话及 Codex 本地对话：**不可完成，需相应数据渠道**。
- [ ] 对真实 A 类机制的跨周无提示保持做新测：**W08 不执行，保持 UNKNOWN**。

## 3. 最易形成假证据的四个陷阱

1. `用户确认懂了` ≠ `可以独立推导` ≠ `间隔 7/30 天依然掌握`。
2. `AI 写出的优质完整答案` ≠ `用户当时提出的完整模型`。
3. `source-reported historical test passed` ≠ `本轮独立运行`。
4. `可搜索的摘要片段` ≠ `已枚举并阅读整个项目聊天档案`。

## 4. 退出结论

- `material_quality = PASS`：对当前实际可访问的用户消息片段、历史检索摘要和仓库复盘，已保留证据类型、否定词及不能外推之处；缺少逐字独立核对的原始聊天。
- `source_coverage = PARTIAL`：没有全量 GPT 消息（含归档）可枚举集合，不提供虚构百分比。
- `GPT_full_transcript = UNAVAILABLE`；`local_Codex_original_session = NOT_ACCESSED`。
- `learner_long_term_retention = UNKNOWN`。
- `worker_merge = NOT_MERGED`，`learn/phase3` 和所有历史实验/代码未改。
- **W08 文档级阶段性交付完成，停止等待后续用户验收；W09 可以对本地工程日志继续只读补证，但不能代替 ChatGPT 聊天档案。**

## 5. 远端独立检查（2026-10-30）

- 相对 W00 \`f533c6411a0b5c4b16f5eac7087618a733769321\`，**仅新增 5 份 W08 文档**；没有改动 \`src/\`、\`tests/\`、\`CURRENT_STATE.md\`、正式 Review/Wiki 或其他工作包。
- 检查 **28 个**引用到冻结 \`be0f2c8\` 源版本的 GitHub blob 链接（含重复引用），目标文件均存在；W08 文档之间 **1 个**相对链接可解析。HTTP 浏览器渲染与每个锚点行号未逐一验证。
- \`material_quality=PASS\` 只覆盖本轮可访问片段、检索摘要与 GitHub 二次记录的谨慎归类；\`source_coverage=PARTIAL\` 是独立维度，且**全量聊天覆盖率不可计算**。

## 2026-10-31 第二轮增量取证检查

**补充文件：** [EVENT_LEDGER](EVENT_LEDGER.md)（52 条）及 [GAP_AND_CODEX_HANDOFF](GAP_AND_CODEX_HANDOFF.md)（GPT/本地 Codex 分责）。

| 检查项 | 观察/限制 | 判定 |
|---|---|---|
| 取证是否独立于原 18 条概要 | 新增 52 个有日期/阶段/具体用户行为的事件；多数来自带 U@ 时间的历史对话检索，而非课程教材 | PASS within recovered summaries |
| 是否将摘要误称逐字原文 | H 的 44 条不加用户逐字引号，D 也只称项目可见片段；全部缺 conversation_id | PASS，来源受限 |
| 已归档对话是否真的被全部读取 | 检索未提供 archived 标识/会话目录/逐轮原文；无法枚举 archive 及其分母 | **NOT VERIFIED** |
| 是否把本地 Codex 与 GPT 网页聊天混淆 | 补充任务仅核验 local session/git/patch/stdout；明确 GPT-only 缺口 | PASS |
| 是否无依据推断长期保持 | 无延迟无提示实测，所有状态保持 UNKNOWN | PASS |
| 是否可宣布 W08 完整结案 | 尚不能；依赖历史 GPT 全文来源与可能的本地补证 | **NO** |

**更新后的交付口径：** `material_quality=PASS_WITH_LIMITATIONS`（现有 52 条的行为摘要及来源分级），`source_coverage=PARTIAL`（未知 GPT 全量/归档覆盖），`archive_full_transcript=UNAVAILABLE`，`local_Codex_supplement=TASK_PREPARED_NOT_EXECUTED`，`learner_retention=UNKNOWN`，`worker_merge=NO`。

旧 QA 中“阶段性交付完成”的语义只能理解为**可见来源范围内的一轮文档整理完成**，不等于 W08 深度历史挖掘目标已经全部完成。
