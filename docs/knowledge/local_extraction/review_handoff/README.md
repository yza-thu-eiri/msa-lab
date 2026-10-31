# Stage G · MSA 原始技术证据审查入口

本目录把 Stage 0–F 已读取的本地证据转换为 GitHub 可直接读取的交接层；本轮没有重跑训练、GPU、pytest 或修改原始 runs/sessions。

## 覆盖

- 全局 source catalog：**1577** 行，见 [00_SOURCE_MANIFEST.csv](00_SOURCE_MANIFEST.csv)。
- MSA Codex sessions：Stage F 曾按 marker 标为 52 个；Stage G 依据 `session_meta.cwd` 排除其中 **5** 个其他项目假阳性，实际发布 **47** 个。保留按 source line 顺序排列的 `session_meta + user/assistant/tool response_item` 精确原文，分为 **126** 个 UTF-8 chunks，共 **37089980** bytes，见 [sessions/MANIFEST.csv](sessions/MANIFEST.csv)。`compacted` 跨项目历史快照、system/developer context 与强无关项目 marker 记录明确排除并逐 session 计数。
- 自动秘密字段替换：**2** 个匹配；具体 chunk 行在 session manifest 登记。技术内容未做统一匿名化。
- 数值证据：W04 三个关键末窗原行、W05 aggregates/小表/大表切片、W06 28 份 population JSON 与 schedule/manifest，见 [runs/](runs/)。

## 审查路径

1. 从 [主张—证据矩阵](00_CLAIM_EVIDENCE_MATRIX.csv) 选择高价值主张。
2. 用 `source_id + precise_locator` 打开 [session manifest](sessions/MANIFEST.csv) 或 [runs](runs/)。
3. 在 [source manifest](00_SOURCE_MANIFEST.csv) 核对原 alias、SHA、evidence level 与 `FULL_TEXT / EXCERPT / INDEX_ONLY`。
4. 阅读 [独立 QA](00_INDEPENDENT_QA.md) 和 [历史冲突账本](workstreams/supporting_reports/00_SOURCE_CONFLICTS_AND_LIMITATIONS.md)，不要把缺失 stdout、不同 dtype/denominator/horizon 静默合并。

## Work 入口

- [W01 P1 learning](workstreams/W01_P1_LEARNING.md)
- [W02 Index/Selection](workstreams/W02_INDEX_SELECTION_LEARNING.md)
- [W03 KL/Resume](workstreams/W03_KL_RESUME_LEARNING.md)
- [W04 Router fitting](workstreams/W04_ROUTER_FITTING.md)
- [W05 Function/Oracle](workstreams/W05_FUNCTION_ORACLE.md)
- [W06 C07/Gate](workstreams/W06_C07_GATE.md)
- [W07 Phase 3 coverage](workstreams/W07_PHASE3_COVERAGE.md)
- [W08 Session history](workstreams/W08_SESSION_HISTORY.md)
- [W09 Provenance](workstreams/W09_PROVENANCE.md)

## 明确边界

- 9 个 Stage F 已判定不匹配 MSA 的 sessions 未上传；Stage G 另发现并排除 5 个 cwd 位于其他项目的 marker 假阳性。已发布会话中的 `compacted` 跨项目历史快照、system/developer context 与强无关项目 marker 记录也未上传，并在 session/source manifest 登记 EXCERPT/INDEX_ONLY 边界。
- checkpoint、权重、完整数据集、GPU trace 和无必要的大型 token 表不上传 bytes；保留 hash、metadata、必要 aggregate 与切片。
- ChatGPT 网页完整导出未提供；本目录的 sessions 是本地 Codex 原始技术记录。
- PRIVATE 状态依据用户本轮确认和 Stage G 任务卡；本机缺少 `gh` CLI，未通过 GitHub API 重查 visibility。
