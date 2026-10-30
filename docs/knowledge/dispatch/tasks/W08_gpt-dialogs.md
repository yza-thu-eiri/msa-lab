# W08 · GPT 项目历史对话：真实难点/理解转变

**分支**：knowledge/w08-gpt-dialogs  
**唯一写入目录**：docs/knowledge/workstreams/W08/  
**冻结资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker **必须从 W00 最终 SHA** 创建。

## 工作启动

检查 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md、本卡、当前分支与 git status；只在被授权的知识整理分支允许与学习分支名不同。所有原始材料（包括 src/tests、Findings/Progress、正式 Learner Notes/Wiki、其它 worker 目录）只读。本次检验的是**整理后的知识与原文的一致性**，不是重跑历史 GPU 实验。

## 必读来源

- docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md
- docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md
- docs/learning/COACHING_PROTOCOL.md

来源只在真实阅读后标 Read；必须在 SOURCES 记精确已读章节/行号及 commit。其它可按需只读，不用推测缺失资料。

## 独立任务

1. 查找当前实际可访问的本项目对话原文，识别 learner 独立回答、AI 引导确认、误解/纠正、后续再提取证据。
2. 逐条区分 full conversation、project summary、memory-only、inaccessible，不造 URL/message ID 和原话。
3. 只保留 MSA 技术学习的安全摘要，不提交健康、工作、私人对话或私密原文。

**应有增量**：对话覆盖/缺口矩阵、个人实际困难索引和证据等级清单。

## 完整交付

- SOURCES.md：来源具体已读范围、不可访问/仅摘要、固定 SHA。
- CLAIMS.md：原文主张→候选提炼→条件/否定/数值→来源定位→一致性判定。
- REVIEW_CANDIDATES.md：真正有信息增益的短复习材料；成熟总结优先只引用。
- QA.md：至少抽检8条高价值主张（不足则全检），逐条比对原文并列出修正和重复建设检查。
- CONVERSATION_EVIDENCE.md：确有原始记录的学习困难/回答及 summary-only/unavailable 分级，不上传私人会话全文。

## 自我验收和停止

检查原文数值/公式、否定、前提、适用范围及 learner 证据；绝不把 source-reported 当本轮 reproduced，不得通过模型自行修正相互矛盾的历史来源。检查既有 P1 Summary、C03 Closure、Router Review、P3 Notes 去重；确保 git diff 相对 W00 仅在 docs/knowledge/workstreams/W08/，链接有效、原始材料不变。分别给出 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。

若无全部本地/私有来源也允许完成有证据的范围内工作，但 source_coverage 必须标 PARTIAL；不得称全量已处理。

把所有产物放在本目录并 push；报告 WID/BASE/实际读取范围/核查结果/commit SHA，**停止**等待用户逐支验收，不提前合并或接受别的任务。

启动词：按本卡在 W08 独占目录完成读取、来源对照和候选提炼，产出 QA 后停止；不可访问的事实保留缺口，不编造。
