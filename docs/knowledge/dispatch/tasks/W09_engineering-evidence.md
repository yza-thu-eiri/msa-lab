# W09 · Codex/Git/runs：历史工程证据可追溯性

**分支**：knowledge/w09-engineering-evidence  
**唯一写入目录**：docs/knowledge/workstreams/W09/  
**冻结资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker **必须从 W00 最终 SHA** 创建。

## 工作启动

检查 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md、本卡、当前分支与 git status；只在被授权的知识整理分支允许与学习分支名不同。所有原始材料（包括 src/tests、Findings/Progress、正式 Learner Notes/Wiki、其它 worker 目录）只读。本次检验的是**整理后的知识与原文的一致性**，不是重跑历史 GPU 实验。

## 必读来源

- docs/course_context/courses/phase2/C06/HANDOFF.md
- docs/course_context/courses/phase2/GATE_P2/HANDOFF.md
- docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md
- docs/course_context/CURRENT_STATE.md

来源只在真实阅读后标 Read；必须在 SOURCES 记精确已读章节/行号及 commit。其它可按需只读，不用推测缺失资料。

## 独立任务

1. 清点基线 Git Tree 里 src/tests/scripts 和历史报告中的 runs/manifest/checkpoint 引用，区分 tracked、historically-reported-local、observed-local、unavailable。
2. 本地 Codex 未 push 工件仅在实际授权可访问时只读核查，记录 dirty patch 与版本/复现缺口。
3. 不上传 raw checkpoint、训练语料或私密日志，不重跑全部历史 GPU 测试。

**应有增量**：可访问性与复现边界报告（而非误称实际复现）。

## 完整交付

- SOURCES.md：来源具体已读范围、不可访问/仅摘要、固定 SHA。
- CLAIMS.md：原文主张→候选提炼→条件/否定/数值→来源定位→一致性判定。
- REVIEW_CANDIDATES.md：真正有信息增益的短复习材料；成熟总结优先只引用。
- QA.md：至少抽检8条高价值主张（不足则全检），逐条比对原文并列出修正和重复建设检查。
- ARTIFACT_INVENTORY.md：tracked/reported local/actually observed/inaccessible，指出是否可独立复现，不上传私有材料。

## 自我验收和停止

检查原文数值/公式、否定、前提、适用范围及 learner 证据；绝不把 source-reported 当本轮 reproduced，不得通过模型自行修正相互矛盾的历史来源。检查既有 P1 Summary、C03 Closure、Router Review、P3 Notes 去重；确保 git diff 相对 W00 仅在 docs/knowledge/workstreams/W09/，链接有效、原始材料不变。分别给出 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。

若无全部本地/私有来源也允许完成有证据的范围内工作，但 source_coverage 必须标 PARTIAL；不得称全量已处理。

把所有产物放在本目录并 push；报告 WID/BASE/实际读取范围/核查结果/commit SHA，**停止**等待用户逐支验收，不提前合并或接受别的任务。

启动词：按本卡在 W09 独占目录完成读取、来源对照和候选提炼，产出 QA 后停止；不可访问的事实保留缺口，不编造。
