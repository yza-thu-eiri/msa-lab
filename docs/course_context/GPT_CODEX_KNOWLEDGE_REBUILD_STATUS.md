# GPT × Codex 知识整理：实际工作报告（2026-10-30）

> **工作分支**：`chore/gpt-codex-knowledge-rebuild`，基于 `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`。这是文档整改进度，不是 P3 学习进度，也不表示已通过 T6 GPU 实验。

## 已落盘的首轮样板（并非全面任务完成）

| 任务 | 文件 | 状态 |
|---|---|---|
| T1 文档 owner 初审 | [KNOWLEDGE_FILE_AUDIT](KNOWLEDGE_FILE_AUDIT.md) | **局部审计**；未逐文件完成全面盘点 |
| T2 Archive 与 Review 收口 | [现有 COACHING_PROTOCOL](../learning/COACHING_PROTOCOL.md)，未制造第二套规则 | 文字规则已写；自动触发未实测 |
| T3 GPT-Codex 交接 | [GPT_CODEX_HANDOFF](GPT_CODEX_HANDOFF.md) | 已写；真实跨端调用未测 |
| T4 P2 技术学习复习入口 | [P2_LEARNING_REVIEW](P2_LEARNING_REVIEW.md) | 少数关键来源的初稿；未全面逐章核对 |
| T4 P2 个人学习复盘 | [PHASE2_LEARNING_RETROSPECTIVE](PHASE2_LEARNING_RETROSPECTIVE.md) | 初稿；未逐条回溯全部 GPT/Codex 对话 |
| T5 P3-C01 历史学习难点 | [C01 Learner Notes](../learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md) | S08 较完整，其余为局部摘要；未全面核对原对话 |
| Karpathy Wiki 试点 | [Wiki 导航](../knowledge/pilot/README.md) | 五个跨阶段机制页 + Schema + A/B 评估问题 |
| Wiki 静态检查工具 | [lint_knowledge_wiki.py](../../scripts/lint_knowledge_wiki.py) | 文件已写；尚未在目标仓库终端执行 |

## 安全审计（GitHub 远端静态检查）

- **最新远端 Tree 差异审计（本报告更新前）**：起点 `257` 个原文件，整理分支 `272` 个文件；新增 `15` 个，删除 `0` 个，修改原有文档 `2` 个（整改计划、P3-C01 Learner Notes）。未修改 `src/` 或 `tests/`。
- 变更目录仅为 `docs/` 和 `scripts/lint_knowledge_wiki.py`；未修改 `src/`、`tests/`、`AGENTS.md`、`CURRENT_STATE.md`、现行课程 `TASK.md`。
- **最新静态链接检查**：在整改分支全部新增/修改的 Markdown 中检查 `58` 个相对链接，`0` 处断链；Wiki 的 pinned-source permalink 对应原始 Tree 中存在的文件路径。此检查不等于真实运行本地 Python lint 脚本。
- **中间事故透明留档**：首次使用 Git Tree API 时错误选择 base_tree，造成只在整理分支的中间提交 `14e08b4` 未完整继承原文件；`0fc7b63` 提交重新以原始 Tree 完整恢复，经最终 Git diff 验证原文件并无删除。源分支自始未被写入。
- 原始 `learn/phase3` 在审计时仍指向 `be0f2c8`，`learn/phase2` 与 `main` 也仍在原先各自 commit；没有合并、重写历史或 force-push。

## 仍必须实际验证

1. **T6：真实 GPT → Codex → GPT**：以 P3-C01 S09 的设备测量为例，Codex 读取并执行允许的测试，在本地保留 GPU/shape/dtype/命令/输出，push 后 GPT 回读；当前环境不能凭 GitHub 文档模拟真实本地 GPU 证据。
2. **T7：真实仓库运行 lint**：在有该分支工作树的环境执行 `python scripts/lint_knowledge_wiki.py`，若出错按 diff 修复；对 GitHub 静态审计已经有初步结果，但不冒充本地 Python 执行成功。
3. **Wiki A/B 的可量化收益**：现有 `docs/knowledge/pilot/EVALUATION.md` 是预注册对照题，尚未记录相同条件下的检索时间、信息误差、维护耗时。
4. **GPT 项目对话的原文级核验**：当前 P3 S01–S07 来源是可恢复的项目对话摘要（非完整可版本化原文），对无法核实的个人掌握程度保持 unknown；不得通过教材反推 learner 已经独立回答。
5. **人工验收**：抽样看 P2 Retrospective、P3 S08 Review、Wiki 一条跨章链，决定是否进入现有学习分支。这是最终选择，不改变已冻结 P1/P2 技术 Gate。

## 合并策略

**保持隔离，不直接 merge。** 所有内容经复核后，优先通过 PR 的 **squash merge** 合入目标 `learn/phase3`，避免把整理分支的中间错误提交作为待长期回放的迁移步骤。最终差异核验仍以目标 head 为准；不得自动将未验证的 Wiki 机制页升级成项目权威教材。

## 后续运行指南

- 课程正常启动继续读 `CURRENT_STATE → active TASK → Learner Notes`，需要细节再到 Archive/Wiki。
- 用户对个人理解的提取和真正无提示恢复，仍由实际学习中的教练负责；Wiki 不测记忆。
- 本文件可做整改任务状态单一查询入口；**它不承担课程运行中的任何动态状态**。

## 状态纠错（2026-10-30）

此前对外声称“主要整改已完成”“T1–T5 完成”**不准确**。现统一改为：**阶段性框架与样板已落盘，完整整理尚未通过任何 T1–T7 全范围验收**。文件数和静态无断链只说明改动风险较低，不能衡量知识覆盖率、理解准确性、自动增长机制或复习收益。正式计划中的 T1–T5 勾选已恢复未完成。后续必须按来源清单与逐项覆盖证据核验后才重新标记完成。

## 最新可独立完成的基础工作（2026-10-30）

- **结构级来源账本**：[KNOWLEDGE_SOURCE_LEDGER](KNOWLEDGE_SOURCE_LEDGER.md) 已从整理分支 Git Tree 枚举 **111 份 Markdown**（包括课程资料、工作日志、Wiki、工具说明）；每份给出 Role/Priority，并全部明确从 `Indexed` 起步，不能冒充 `Read/Verified`。
- **GPT 对话主题索引**：[GPT_CONVERSATION_SOURCE_MAP](GPT_CONVERSATION_SOURCE_MAP.md) 已定位目前可恢复的重点学习对话主题；只有摘要而没有完整历史会话原文的位置显式标记 `summary-only`。
- **自动 / 外部环境 / learner 权限拆分**：在 [主整改计划 §9](GPT_CODEX_KNOWLEDGE_CONSOLIDATION_PLAN.md) 列出 A01–A07、B01–B04、U 类决策。当前只完成部分基础产物，不代表 T1–T7 任一通过全部验收。
- **上传的初始课程包**：已核实 P1–P5 packets、P3 v2.0/v2.1、Phase Summary Template 等为历史课程来源；包含 `LOCAL_ONLY` 的完整归档明确禁止把原包上传到日常项目。整理分支不复制这些 ZIP 内容。
- **当前真正未完成的自动化基础工作**：按账本逐批精读重要原档、形成 claim/source 对照、修正初版 Review 的证据边界、做 Wiki 增量更新与静态质量再核查。由于 GitHub 批量读取受单次操作限制，按批处理并留下覆盖证据，不跳过核查直接标已完成。

## 本轮自主基础工作（2026-10-30，继续批次）

- [全仓 Markdown 来源覆盖账本](KNOWLEDGE_SOURCE_LEDGER.md)：已结构盘点 111 份 Markdown，全部保留 Indexed 与后续 Read/Verified 区分；不包含未 push 的 runs/私有对话。
- [GPT 项目对话来源地图](GPT_CONVERSATION_SOURCE_MAP.md)：按可恢复会话主题定位个人学习难点，明确 summary-only 限制，不写原话级假引用。
- [主张来源对照首批](KNOWLEDGE_CLAIM_PROVENANCE.md)：从 P1 Summary、P1 Retrospective、P2 C03 Closure、C04/C05/C07 Findings、P2 Gate 和 P3 教学材料提取并限定 15 个代表性技术/学习主张。**它是首批而不是完整 C06/C07 深读。**
- [整改计划 §9](GPT_CODEX_KNOWLEDGE_CONSOLIDATION_PLAN.md)：拆分可自主做的 A01–A07、有环境门槛的 B01–B04、需 learner 判断的 U 类；明确不逐文件请示，不对资料缺失虚构已掌握。
- **安全再核验**：与源 commit `be0f2c8` 对比（本条更新前），原文件 `257` 个，整理分支 `275` 个，增加 `18` 个，删除 `0` 个；仅修改原有的计划与 P3-C01 Notes 两份文档；`src/`、`tests/` 无修改。已检查本轮新增的四份核心文档内部相对链接，未发现断链。
- 当前仍是**材料索引 + 首批来源核验**，**不是**历史文档全面整改完成。T1–T7 不应仅凭文件数量或此状态报告标完成。

## P2 Router 证据深挖与 Wiki 增量（第二批，2026-10-30）

- **历史来源处理**：真实逐段读取 Router Playbook 的七个主要判别案（当前完成的是所列关键章节，不含完整细分 cohort/附录）、C07 的用户决策、双层实验与 population judgment。详见 [SOURCE_LEDGER 分段阅读记录](KNOWLEDGE_SOURCE_LEDGER.md)。
- **七案因果账**：[P2_ROUTER_INVESTIGATION_DECISION_INDEX](P2_ROUTER_INVESTIGATION_DECISION_INDEX.md)：Index 是否真的训练、全池 KL 平台、优化/精度、token 功能后果、policy/Oracle、100步真实适应、两层传播与 compute-to-quality；含竞争假设、主要实验读数与边界。
- **来源主张增量**：[KNOWLEDGE_CLAIM_PROVENANCE](KNOWLEDGE_CLAIM_PROVENANCE.md) 新增 10 条 C06/C07 主张，区分 source-reported 与本轮独立复现。
- **精炼复习**：[P2_LEARNING_REVIEW](P2_LEARNING_REVIEW.md) 增加四个可恢复机制，引用七案 Archive 导航，不复制长实验流水。
- **Wiki 增量**：新建 `optimizer-function-gap.md`、`sparse-transition-dynamics.md`，并修订 `support.md`、`routing-evidence.md`、`README.md`、`EVALUATION.md`；[INGEST_LOG](../knowledge/pilot/INGEST_LOG.md) 保留来源、改动和未完成对照。Schema 加入 `source-reported` vs `reproduced` 的独立维度。
- **静态检验（本批）**：变更 23 份 Markdown 的 143 个相对/文档内链接经过 GitHub 远端路径检查，0 断链；七个 Wiki 机制页均具备核心命题与来源，共 15 个 pinned source 引用指向本仓库基线存在的文件。尚未在本地执行 Python lint，也未做 Wiki A/B 用户收益测量。
- **历史保留/安全**：本批审计记录 `learn/phase3@be0f2c8` 未改变；源树原 257 个文件，整理分支在本次最终报告更新前共 279 个文件、0 删除，未修改 `src/` 或 `tests/`。整理期的 Git diff 仍须在最终 T7 重做。
- **不可宣称完成**：C06/C07 的原始 local runs、checkpoint、完整源码执行并未重验；C06/C07 全文/附录也未逐条核对；T1–T7 仍需按完整验收条件推进。

## 第三批：C06 token 反例与产物来源审查（2026-10-30）

- **新增深入阅读范围**：Router Playbook §16–17（4 类预冻结 token cohort、58 个 NLL/correctness 反向案例）、附录 A–D（模型范围、R0–R8 运行账本、工件链接、实验记录合同）；C06 Findings L462–530、C06 Progress L580–797、C07 Progress L84–275。精确区段见 [SOURCE_LEDGER](KNOWLEDGE_SOURCE_LEDGER.md)。**只读历史文档，本批未重跑 GPU。**
- **避免重复笔记**：发现原有 [MSA Router 调查阅读版](../learning/MSA_ROUTER_REVIEW_GUIDE.md) 已是完整 261 行的成熟精炼入口；已把 [P2 Review](P2_LEARNING_REVIEW.md) 改为指向它，新增七案索引仅负责细节溯源，不再复制四问版教材。
- **Wiki 生长**：新增 [Token NLL/Top-1/BF16](../knowledge/pilot/token-decision-boundaries.md) 概念页，更新 Routing/README/Evaluation/INGEST_LOG；当前合计 **8 个机制页**。属于受控来源 ingest，仍未证实自动 ingest 或 A/B 检索收益。
- **实验可复现性审计**：[P2_EXPERIMENT_ARTIFACT_AVAILABILITY](P2_EXPERIMENT_ARTIFACT_AVAILABILITY.md) 核对 Router Playbook 的 69 个链接：33 个本仓库可查、32 个 `runs/` 不在当前 Git Tree、4 个外部参考。历史 run manifest 记录 dirty worktree 且未保存完整 patch；`2371cda` 历史 closure 当时未 push。**远端缺失不等于本地不存在**，后续需 Codex 在原设备上只读核对。
- **来源主张增量**：记录 A/B/C/D cohort、58 个 odd flips、历史 runs 保存边界与 C07 队列最终状态等 4 条可定位结论；来源账本当前累计 **29 条**，均不代表 learner 延迟保持成功。
- **本批静态检查**：检查新改 9 份 Markdown 中 64 个相对链接，0 断链；对比源提交 `be0f2c8`：原有文件 257，当前整理分支 281，新增 24、删除 0，只修改两份原有 docs 文件，`src/` 与 `tests/` 无变动；`learn/phase3` 仍为原 head。此审计不等于 Python lint 实机执行。
- **下批可自主工作**：继续 C06 早期 Findings/Progress 与 Router 研究附录的源码契约对读，检查 Wiki 新页面是否覆盖关键真实边界；逐项追溯 C07 训练状态 / 评估精度相关源码，但不执行训练、不修改 learner-owned source。用户不必在此节点加入。

## 第四批：层位置对照与 C07 源码自校验（2026-10-30）

- 来源账本现将 P2 `C06/findings.md`、`C07/findings.md`、`C07/progress.md` 标为**全文阅读并提取**，但原始实验工件不可从此环境独立复验，故不是 `Verified`。C06 Progress 早期片段及实验未推送状态仍待检查。
- [层位置与 GQA teacher 混合 Wiki](../knowledge/pilot/layer-position-teacher-mixture.md) 使用 matched layer0/layer1 的历史训练对照，保留 teacher entropy 与 Q-head disagreement 的解释假说及尚未消融的因果边界。
- [C07 源码/证据审计](C07_SOURCE_CODE_EVIDENCE_AUDIT.md) 对读 checkpoint intervention、optimizer authority、same-horizon schedule analyzer、population batch runner/aggregator 和 run manifest；发现 HEAD 不包含 dirty patch 与独立聚合缺强制 4-batch assert 的可复现性短板。**不修改历史 training source、测试、checkpoint。**
- 近期已有另一批文档同步落到相同整理分支，提交 SHA 通过远端读取确认；所有修改按当时最新 blob SHA 更新，并没有覆盖并行提交。后续继续遵守此原则。
