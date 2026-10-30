# W07 · P3-C01：CS149 学习与 GPU 心智模型

**分支**：knowledge/w07-phase3  
**唯一写入目录**：docs/knowledge/workstreams/W07/  
**冻结资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker **必须从 W00 最终 SHA** 创建。

## 工作启动

检查 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md、本卡、当前分支与 git status；只在被授权的知识整理分支允许与学习分支名不同。所有原始材料（包括 src/tests、Findings/Progress、正式 Learner Notes/Wiki、其它 worker 目录）只读。本次检验的是**整理后的知识与原文的一致性**，不是重跑历史 GPU 实验。

## 必读来源

- docs/learning/phase3/C01_CS149_GUIDED/00_GUIDED_STUDY_INDEX.md
- docs/learning/phase3/C01_CS149_GUIDED/01_CS149_ALL_18_LECTURES_MAP.md
- docs/learning/phase3/C01_CS149_GUIDED/02_S01_TO_S09_TEACHING_NOTES.md
- docs/learning/phase3/C01_CS149_GUIDED/03_QUESTION_BANK_AND_CHECKPOINTS.md
- docs/learning/phase3/C01_CS149_GUIDED/04_S01_FULL_LESSON.md
- docs/learning/phase3/C01_CS149_GUIDED/05_LEARNER_NOTES.md
- docs/course_context/courses/phase3/C01/TASK.md
- docs/course_context/CURRENT_STATE.md

来源只在真实阅读后标 Read；必须在 SOURCES 记精确已读章节/行号及 commit。其它可按需只读，不用推测缺失资料。

## 独立任务

1. S01–S09 建四档覆盖：讲义、对话涉及、learner 真正回答、设备实测。
2. 根据可以核验的本人问题提炼 Work/Span、latency hiding、SM/Warp、Reduction/Scan 与同步的难点，不从讲义伪造掌握。
3. S09/GPU Gate 待完成，教学时间模型和真实硬件测量必须分开。

**应有增量**：P3-C01 Study Unit 覆盖矩阵、精炼复习候选及待验证项。

## 完整交付

- SOURCES.md：来源具体已读范围、不可访问/仅摘要、固定 SHA。
- CLAIMS.md：原文主张→候选提炼→条件/否定/数值→来源定位→一致性判定。
- REVIEW_CANDIDATES.md：真正有信息增益的短复习材料；成熟总结优先只引用。
- QA.md：至少抽检8条高价值主张（不足则全检），逐条比对原文并列出修正和重复建设检查。

## 自我验收和停止

检查原文数值/公式、否定、前提、适用范围及 learner 证据；绝不把 source-reported 当本轮 reproduced，不得通过模型自行修正相互矛盾的历史来源。检查既有 P1 Summary、C03 Closure、Router Review、P3 Notes 去重；确保 git diff 相对 W00 仅在 docs/knowledge/workstreams/W07/，链接有效、原始材料不变。分别给出 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。

无法核验来源的结论明确标 unknown；范围缺失标 PARTIAL。

把所有产物放在本目录并 push；报告 WID/BASE/实际读取范围/核查结果/commit SHA，**停止**等待用户逐支验收，不提前合并或接受别的任务。

启动词：按本卡在 W07 独占目录完成读取、来源对照和候选提炼，产出 QA 后停止；不可访问的事实保留缺口，不编造。
