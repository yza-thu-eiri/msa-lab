# W06 · P2-C07/Gate：双层传播、四状态及切换策略

**分支**：knowledge/w06-p2-c07-gate  
**唯一写入目录**：docs/knowledge/workstreams/W06/  
**冻结资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker **必须从 W00 最终 SHA** 创建。

## 工作启动

检查 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md、本卡、当前分支与 git status；只在被授权的知识整理分支允许与学习分支名不同。所有原始材料（包括 src/tests、Findings/Progress、正式 Learner Notes/Wiki、其它 worker 目录）只读。本次检验的是**整理后的知识与原文的一致性**，不是重跑历史 GPU 实验。

## 必读来源

- docs/course_context/courses/phase2/C07/findings.md
- docs/course_context/courses/phase2/C07/progress.md
- docs/course_context/courses/phase2/C07/task_plan.md
- docs/course_context/courses/phase2/GATE_P2/HANDOFF.md
- docs/course_context/courses/phase2/GATE_P2/findings.md
- docs/course_context/courses/phase2/GATE_P2/progress.md
- docs/learning/P2_C07_TWO_LAYER_INTERACTION_TASK.md
- docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md

来源只在真实阅读后标 Read；必须在 SOURCES 记精确已读章节/行号及 commit。其它可按需只读，不用推测缺失资料。

## 独立任务

1. 确认 FF/SF/FS/SS 是同模型的执行状态，区分冻结同权重回放、真实训练干预与 population 横截面。
2. 提炼 compute/time-to-quality、同步/分层切换、BF16/FP32 evaluator、offline hindsight 与 online 能力边界。
3. 分别保留 Gate 的 tiny/two-layer 范围和 learner 长期掌握未知；C06 仅作前提引用，不重复 W04/W05。

**应有增量**：两层 interaction、schedule、Gate 限制的证据与复习索引。

## 完整交付

- SOURCES.md：来源具体已读范围、不可访问/仅摘要、固定 SHA。
- CLAIMS.md：原文主张→候选提炼→条件/否定/数值→来源定位→一致性判定。
- REVIEW_CANDIDATES.md：真正有信息增益的短复习材料；成熟总结优先只引用。
- QA.md：至少抽检8条高价值主张（不足则全检），逐条比对原文并列出修正和重复建设检查。

## 自我验收和停止

检查原文数值/公式、否定、前提、适用范围及 learner 证据；绝不把 source-reported 当本轮 reproduced，不得通过模型自行修正相互矛盾的历史来源。检查既有 P1 Summary、C03 Closure、Router Review、P3 Notes 去重；确保 git diff 相对 W00 仅在 docs/knowledge/workstreams/W06/，链接有效、原始材料不变。分别给出 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。

无法核验来源的结论明确标 unknown；范围缺失标 PARTIAL。

把所有产物放在本目录并 push；报告 WID/BASE/实际读取范围/核查结果/commit SHA，**停止**等待用户逐支验收，不提前合并或接受别的任务。

启动词：按本卡在 W06 独占目录完成读取、来源对照和候选提炼，产出 QA 后停止；不可访问的事实保留缺口，不编造。
