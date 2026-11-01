# W09 · 工程证据可追溯：唯一阅读入口

> **2026-11-01 状态更新**：原机器证据后来已经由 Stage G 回收；原文“本地 runs/CodeX 尚未补提”是 **2026-10-31 当时的状态**。最新数据分母、W04 R2 P0 关闭证据及仍未找回的原件，参见 [POST_EXTRACTION_EVIDENCE_UPDATE](POST_EXTRACTION_EVIDENCE_UPDATE.md)。后文保留为原阶段记录，勿误认为现状。


> W09 两阶段已完成：**原始证据索引/可访问性审查 → 四维证据合同深化 → 五章整合与机制图**。这仍是候选学习材料；未获用户最终验收、未补提 local-only runs、未在 W90 集成。

## 推荐阅读（旧材料不删，但不必重复看）

1. **[快速复习卡](QUICK_RECALL.md)**：90 秒恢复 Source/Run/Artifact/Measurement/Claim，以及四个独立证据维度。
2. **[五章整合主阅读稿](INTEGRATED_STUDY_GUIDE.md)**：唯一默认深入阅读入口。配有[证据关系图](figures/provenance.svg)、[四维证据图](figures/evidence_axes.svg)、[Claim/Run Join 图](figures/join_keys.svg)。
3. 按需学习机制：[多维 Provenance 合同](PROVENANCE_DECISION_MODEL.md)。第一阶段简明稿 [EVIDENCE_RECOVERY_GUIDE.md](EVIDENCE_RECOVERY_GUIDE.md) 保留作历史候选，不与新版并列推荐。
4. **查账，不再复制实验说明**：[SOURCES](SOURCES.md) · [ARTIFACT_INVENTORY](ARTIFACT_INVENTORY.md) · [20条 CLAIMS](CLAIMS.md) · [原 QA](QA.md) · [第二阶段整合 QA](INTEGRATION_QA.md)。
5. **最后一次性给 Codex**：[LOCAL_CODEX_EXTRACTION.md](LOCAL_CODEX_EXTRACTION.md)。只读、只授权 MSA 根目录，W09 一次 catalog scan，再派生 W04/W06 既定四份专项交付；W05 暂保留索引入口。

## 真实的完成边界

- **已核**：冻结 Git Tree 的源资产、指定历史提交在远端可读；原始 C06/C07/Gate 文档记录可查；整理稿针对这些来源进行了自 QA。
- **未核**：本地原始 runs、checkpoint bytes、dirty patch、完整技术 Codex 会话，以及由真实日志重算的历史训练指标。
- `material_quality=PASS_WITH_SCOPE`；`source_coverage=PARTIAL`；`user_acceptance=PENDING`。
- 所有更改只限 `docs/knowledge/workstreams/W09/`，不自动合并，不修改其它 worker 的来源或正式学习状态。

**W09 的知识所有权是：工程证据链/可恢复性，而不是 W04/W05/W06 已有的科学结论。**
