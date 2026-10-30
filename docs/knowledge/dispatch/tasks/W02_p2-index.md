# W02 · P2-C01–C03：Index、Selection 与模块集成

**分支**：knowledge/w02-p2-index  
**唯一可写目录**：docs/knowledge/workstreams/W02/  
**固定原始资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker 从 W00 完成 SHA 创建。

## 先确认权限与状态

阅读 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md 和本卡，核对分支/共同祖先/git status。知识整理只豁免学习分支名一致，其它文件只读：包括 src/tests、原始 Findings/Progress、正式 Learner Notes/Wiki/课程状态和其他 worker。不得使用旧试点的整理结论替代冻结来源。

## 必读来源（精确路径）

- docs/learning/P2_C01_INDEX_BLOCKMAX_TASK.md
- docs/learning/P2_C02_SELECTION_DESIGN_TASK.md
- docs/learning/P2_C03_CLOSURE_AND_C04_BRIDGE.md
- docs/learning/PYTORCH_PHASE2_NOTES.md
- src/msa_lab/model/msa_attention.py

SOURCES 必须登记实际读到的段落或行号；文件存在不代表已读。额外按需查看的源也要记版本。

## 只处理以下问题

1. 核对 Qidx/Kidx、causal BlockMax、local-aware top-k、canonical block IDs、valid_count 与有效 token support。
2. 对照 API Notes 区分语法/shape 问题和真正算法设计困难。
3. C03 已有成熟 Closure，记录其信息缺口而不是重写同主题教材。

**独有成果**：Index→Selection→Main 的接口/ownership 复习候选与 C03 增补缺口。

## 完整交付

- SOURCES.md：文件/版本/已读区段/未读和不可访问。
- CLAIMS.md：原文主张→提炼文字→前提/否定/数字→原文定位→核验结果。
- REVIEW_CANDIDATES.md：精炼恢复卡；已有成熟正文只引用。
- QA.md：至少抽检8条高价值主张（少于8则全检），逐条对照原文，不能只列引用；检查数字、否定、适用边界、个人理解证据、去重。

QA 分开写 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。任何无法访问的实验数据，只能标历史来源报告过，不代表本轮复现。相对 W00 的 git diff 只能有 docs/knowledge/workstreams/W02/；链接自查，源档零改动。写完 QA 并 push 后**停止**，等待用户逐支验收，不自动合并、不接其他任务。

启动词：严格按本任务卡在 W02 独占目录完成来源→主张→复习候选→原文一致性 QA，缺项如实标明，完成后停止。
