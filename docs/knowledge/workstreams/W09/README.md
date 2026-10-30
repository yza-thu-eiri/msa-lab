# W09 · Engineering Evidence：独立分支验收入口

> W09 的专业职责是**证据来源与可恢复性**，不重新解释 W04/W05/W06 的科学结论。历史原始 run 仍属 local-only；当前 Git/source 和文档整理已自审，用户最终验收未完成。

## 阅读顺序

1. [EVIDENCE_RECOVERY_GUIDE.md](EVIDENCE_RECOVERY_GUIDE.md)：首先看这篇简明主稿，理解 `tracked source → run identity → raw artifact → metric reaggregation → claim` 的证据链及四个复现等级。
2. [ARTIFACT_INVENTORY.md](ARTIFACT_INVENTORY.md)：按 P1/P2、C06-A/B/C/D、C07/Gate 分类的资产/风险清单。
3. [CLAIMS.md](CLAIMS.md)：20 条源文一致性主张；[SOURCES.md](SOURCES.md)：精确实际阅读范围与 ZIP/Git Tree 检查。
4. [QA.md](QA.md)：17 组抽样覆盖 20 条主张；质量结论与本地来源覆盖单独判定。
5. [LOCAL_CODEX_EXTRACTION.md](LOCAL_CODEX_EXTRACTION.md)：最终统一交本地 Codex 的只读任务。**一次 inventory**，W04/W05/W06 各复用它，不重复扫描 `runs/`。
6. [REVIEW_CANDIDATES.md](REVIEW_CANDIDATES.md)：迁移到 P3/P4/P5 的工程可追溯性知识卡；[provenance.svg](figures/provenance.svg)：可编辑机制图。

## 当前可证与不可证

- 可证：冻结 Git commit 中 257 文件，src49/tests13/scripts34/configs29/runs0；关键历史 closure/source commit 现在 GitHub 可读取；Gate/Playbook 已记载本地实验与忽略策略。
- 不可证：原机器的 raw logs/checkpoints、真正 runtime dirty diff、长跑来源逐位可重演、Codex 完整会话；因此 `source_coverage=PARTIAL`。
- 本任务不重复执行训练、测试或 GPU profiler，也不将个人历史对话全文上传公开仓库。

**验收流程**：先检查主阅读稿是否忠实而且方便今后追溯，再检查统一 Codex 任务是否够可执行/不越权；最后才能由用户决定 W09 是否进入 W90 staging。
