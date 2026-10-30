# W01 · P1：Attention、GQA、Reference、Numerics

**分支**：knowledge/w01-phase1  
**唯一可写目录**：docs/knowledge/workstreams/W01/  
**固定原始资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker 从 W00 完成 SHA 创建。

## 先确认权限与状态

阅读 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md 和本卡，核对分支/共同祖先/git status。知识整理只豁免学习分支名一致，其它文件只读：包括 src/tests、原始 Findings/Progress、正式 Learner Notes/Wiki/课程状态和其他 worker。不得使用旧试点的整理结论替代冻结来源。

## 必读来源（精确路径）

- docs/course_context/PHASE1_SUMMARY.md
- docs/course_context/PHASE1_LEARNING_RETROSPECTIVE.md
- docs/learning/PYTORCH_PHASE1_NOTES.md
- docs/learning/PHASE1_CODE_TASKS.md
- docs/learning/P1_C01_SUPPORT_TASK.md
- docs/learning/P1_C02_MASKED_DENSE_TASK.md
- docs/learning/P1_C03_GATHERED_REFERENCE_TASK.md
- docs/learning/P1_C04_NUMERICS_GRADIENTS_TASK.md
- docs/course_context/P1_C04_FREEZE.md
- docs/course_context/P1_C05_FREEZE.md

SOURCES 必须登记实际读到的段落或行号；文件存在不代表已读。额外按需查看的源也要记版本。

## 只处理以下问题

1. 核对 support、mask/gather、GQA 的数学/物理实现，以及 Reference 的性能和精度边界。
2. 复盘真实 learner 卡点与 API 熟悉度；不能从课程完成推断今天无提示掌握。
3. 优先引用成熟 P1 Summary 和 Retrospective，不重复写阶段总结。

**独有成果**：P1 概念来源映射、可恢复知识卡、跨 P2/P3 的迁移索引。

## 完整交付

- SOURCES.md：文件/版本/已读区段/未读和不可访问。
- CLAIMS.md：原文主张→提炼文字→前提/否定/数字→原文定位→核验结果。
- REVIEW_CANDIDATES.md：精炼恢复卡；已有成熟正文只引用。
- QA.md：至少抽检8条高价值主张（少于8则全检），逐条对照原文，不能只列引用；检查数字、否定、适用边界、个人理解证据、去重。

QA 分开写 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。任何无法访问的实验数据，只能标历史来源报告过，不代表本轮复现。相对 W00 的 git diff 只能有 docs/knowledge/workstreams/W01/；链接自查，源档零改动。写完 QA 并 push 后**停止**，等待用户逐支验收，不自动合并、不接其他任务。

启动词：严格按本任务卡在 W01 独占目录完成来源→主张→复习候选→原文一致性 QA，缺项如实标明，完成后停止。
