# W09 · 全局 provenance

统一 Stage F 来源分母为 1577：1501 artifact、52 marker-classified SESSION_VERBATIM、9 decoded non-project、15 GIT_DIFF。Stage G publication 不改 source identity，但把 5 个其他项目 cwd 假阳性改为 INDEX_ONLY，并实际发布 47 个 MSA session extracts。[source manifest](../00_SOURCE_MANIFEST.csv) 保留全部 source ID、hash、状态和 publication decision。

证据：[master scan manifest](supporting_reports/00_MASTER_SCAN_MANIFEST.md)、[QA](supporting_reports/00_EXTRACTION_QA.md)、[conflicts](supporting_reports/00_SOURCE_CONFLICTS_AND_LIMITATIONS.md)。

边界：run manifest 的 Git SHA 不证明运行时 worktree clean；checkpoint 只做 bytes hash/stat，未加载；INDEX_ONLY 不表示来源不存在。
