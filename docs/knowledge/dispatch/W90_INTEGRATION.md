# W90：串行知识合并，非并行内容工作

只消费用户逐支验收的 worker；W90 不与 W01–W10 同时修改正式文档。

## 每包验收和纳入 staging

1. 验证 worker 来自 W00 SHA，且相对 W00 diff 仅位于其 Wxx 专属目录。
2. 审 SOURCES 与至少8条 CLAIMS（W10 用 Schema/lint/fixture 实际结果），逐条对照固定原文、条件、数字、否定、版本。
3. 对照成熟 P1 Summary、P2-C03 Closure、MSA Router Review、P3 Notes；无增量的候选退回改成引用。
4. 用户明确裁决 ACCEPTED / REVISE / ACCEPTED_PARTIAL / BLOCKED；接受 PARTIAL 时必须登记残留不可访问来源。
5. 在 knowledge/integration-staging **只拿该 worker 的专属目录**提交；例如 git restore --source=<worker_SHA> -- docs/knowledge/workstreams/Wxx/，检查 staged paths 后提交。记录 worker SHA、W00 SHA、验收结论、staging SHA。切勿整分支 cherry-pick 旧试点。
6. 合入后做链接/diff 核查再处理下一个包。

## 全部接纳后统一归位

跨工作包整理同义与相互冲突的主张，决定最终唯一 Review/Wiki owner；只有 W90 可修改正式 Review、Retrospective、Wiki 和索引，并且每次改动能追溯已验收原文/候选。不抹去原始 Archive、Findings、Progress、Gate。

执行 W10 lint，使用相同来源比较 Wiki 与 Archive+Review 的正确性、检索/审稿成本；未实际测的指标标 unknown。产出 MERGE_LOG.md、INTEGRATION_QA.md、COVERAGE_MATRIX.md。用户抽样通过后才决定是否向 learn/phase3 提 PR，不自动合并。