# W10 · Karpathy 式 Wiki：Schema/Ingest/Lint/评价

**分支**：knowledge/w10-wiki-platform  
**唯一写入目录**：docs/knowledge/workstreams/W10/  
**冻结资料版本**：learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282；worker **必须从 W00 最终 SHA** 创建。

## 工作启动

检查 AGENTS.md、CURRENT_STATE.md、COACHING_PROTOCOL.md、本卡、当前分支与 git status；只在被授权的知识整理分支允许与学习分支名不同。所有原始材料（包括 src/tests、Findings/Progress、正式 Learner Notes/Wiki、其它 worker 目录）只读。本次检验的是**整理后的知识与原文的一致性**，不是重跑历史 GPU 实验。

## 必读来源

- docs/learning/COACHING_PROTOCOL.md
- docs/learning/KNOWLEDGE_RETENTION_MATRIX.md
- docs/course_context/PHASE1_SUMMARY.md
- docs/learning/MSA_ROUTER_REVIEW_GUIDE.md

Karpathy 原始 LLM Wiki 提案入口：https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f 。这是外部资料，任务执行时须记录访问时间/版本；不可访问时明确标记，不从二手总结冒充原文。

来源只在真实阅读后标 Read；必须在 SOURCES 记精确已读章节/行号及 commit。其它可按需只读，不用推测缺失资料。

## 独立任务

1. 设计 claim provenance/来源版本/证据层级/来源冲突/更新与撤销机制。
2. 编写 Python 标准库 lint.py 和正负 fixtures，真实运行并记录退出码、正确拦截与漏检边界。
3. 定义相同来源下 Wiki vs Archive+Review 的 5–8 个跨章节问答及准确性/审查成本/停止阈值；未执行标未测。

**应有增量**：Wiki 平台规则、可执行静态工具、测试夹具与对照评估框架。

## 完整交付

- SOURCES.md：GitHub 既有 Archive/Review 规则与 Karpathy 提案外部来源，记录访问版本。
- SCHEMA.md：知识页字段和增量维护的权威边界。
- lint.py + fixtures/：工作包内部的标准库代码、正负测试及源码引用检查。
- EVALUATION.md：A/B 固定问答、评价指标与收益不足时停止条件。
- QA.md：**实际运行**命令、stdout/exit code、正反例结果、误报/漏报以及未测试项，不以脚本存在冒充通过。

## 自我验收和停止

检查原文数值/公式、否定、前提、适用范围及 learner 证据；绝不把 source-reported 当本轮 reproduced，不得通过模型自行修正相互矛盾的历史来源。检查既有 P1 Summary、C03 Closure、Router Review、P3 Notes 去重；确保 git diff 相对 W00 仅在 docs/knowledge/workstreams/W10/，链接有效、原始材料不变。分别给出 material_quality=PASS/REVISE/INCOMPLETE 与 source_coverage=COMPLETE/PARTIAL。

平台包 QA 是 lint+fixtures 真实运行，不强制虚构8条技术主张。

把所有产物放在本目录并 push；报告 WID/BASE/实际读取范围/核查结果/commit SHA，**停止**等待用户逐支验收，不提前合并或接受别的任务。

启动词：按本卡在 W10 独占目录完成读取、来源对照和候选提炼，产出 QA 后停止；不可访问的事实保留缺口，不编造。
