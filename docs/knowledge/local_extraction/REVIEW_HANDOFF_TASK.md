# Stage G · 完整技术证据交接给 ChatGPT Reviewer（私人仓库原文可提交版）

**状态：待本地 Codex 执行。** Stage 0–F 已完成取证。本任务是用户在 2026-10-31 明确追加的交接授权：**本仓库已核实为 PRIVATE；对本 MSA 项目中审查所必需的原始技术会话、原始日志和分析记录，可以不做脱敏而直接提交 GitHub。** 不再使用“只能提交统计/脱敏摘要”的旧限制。仍不需要重跑 A–F、重新训练或修改原始工件。

**最高目标：让我在 ChatGPT 的 GitHub 连接里直接读到证据，不再只有 Codex 的自述。** 原始事实、反例、出错和修正链、计算口径优先于格式与篇幅。

## 0. 执行位置与优先级

- **唯一写入分支**：`knowledge/local-codex-extraction`。
- **唯一交接目录**：`docs/knowledge/local_extraction/review_handoff/`；同步更新 `docs/knowledge/local_extraction/PROGRESS.md`。
- 本任务与同分支 [PUBLICATION_RULES.md](PUBLICATION_RULES.md)、根 `AGENTS.md` 的 **Stage G 专项授权一致**。它们专门覆盖更早的“原始 sessions/log 只能留在本机”和“只能提交脱敏摘要”的默认约束；其他分支、源码和课程冻结规则不变。
- **原始载体必须是与 MSA 工作相关且审查所需要的内容**。不必隐去姓名、项目本身路径、原技术对话和实验数据中的正常上下文；但私人仓库并非凭据保管库：API key、access token、密码、SSH 私钥、cookie、认证头、真实第三方秘密等仍须剔除/遮盖并登记。不得把与 MSA 无关的私人会话整个一起提交。
- 不提交 3.8GB checkpoint 权重、完整数据集或不必要的原始大文件；除非 reviewer 需要 binary bytes 才能验证一个具体结论，届时单独说明所需文件与 GitHub 可读性。checkpoint 目前以实际 SHA256、配置、元信息及相关检查输出作为证据即可。

## 1. 必须解决的上一轮缺陷

上一轮 Stage F 提交 [PROGRESS.md](PROGRESS.md) 报告：53/53 个 zstd session 成功解码、52 个 MSA session 最终可读、总来源 1577 行、C04/C05 历史 pytest stdout 取回。但远端当时只有进度描述，缺少 reviewer 可见的证据文本。

**Stage G 合格条件不是“再次写一份细一点的总结”**，而是远端能读取原始支撑记录，形成：
`可引用原文/原始日志行 → source_id + session/step locator → 计算或机制结论 → 限制/反证 → Work 消费者`。

## 2. 交付结构（允许增补文件，不得省略核心层次）

在 `review_handoff/` 下按如下结构交付：

```text
review_handoff/
  README.md
  00_SOURCE_MANIFEST.csv
  00_CLAIM_EVIDENCE_MATRIX.csv
  00_INDEPENDENT_QA.md
  sessions/
    MANIFEST.csv
    <MSA-related original session text / exact contiguous extracts, split into readable UTF-8 chunks>
  runs/
    W04/  W05/  W06/
    <original relevant JSON/CSV excerpts/config/manifest + recomputation tables>
  workstreams/
    W01_P1_LEARNING.md
    W02_INDEX_SELECTION_LEARNING.md
    W03_KL_RESUME_LEARNING.md
    W04_ROUTER_FITTING.md
    W05_FUNCTION_ORACLE.md
    W06_C07_GATE.md
    W07_PHASE3_COVERAGE.md
    W08_SESSION_HISTORY.md
    W09_PROVENANCE.md
```

**不要只提交 9 个 Markdown 而不提交其关键原文支撑材料。** 目录/文件名可以合理调整，但 README 必须有准确、可点击的相对索引。

### 2.1 全局来源与主张关联

- `00_SOURCE_MANIFEST.csv`：保留 Stage F 统一 catalog 的全部 **1577 个**来源 ID/类型/逻辑文件/真实 hash/状态/所属 Work。保留可定位的原相对路径、session ID/别名、时间、run 与 source commit；普通技术路径**不要求脱敏**。如果部分 source 不需要上传 bytes，仍在行中标 `INDEX_ONLY` 与具体原因。
- `00_CLAIM_EVIDENCE_MATRIX.csv`：每条高价值主张对应的原始证据文件路径、**精确行/时间或 step 范围**、`source_id`、归属、证据级别、计算方法、支持程度；区分 `DOCUMENT_REPORTED` / `OBSERVED_LOCAL` / `HASH_VERIFIED` / `RECOMPUTED_FROM_LOG` / `SESSION_VERBATIM`。
- 所有被引用的本地私有文件应尽可能在本目录有 reviewer 可读的对应原文片段；**只有本地 locator 而我读不到内容，不算完成原文交接**。

### 2.2 真实 Codex session（重点）

- 优先上传与 P1、P2 C01–C05、C06/C07 的学习/设计/调试直接有关的 52 个 MSA 项目会话中的相关原始技术记录；高价值优先：W01 同期 8 个、W03 同期 6 个、W02/C03、W08/C06/C07。**不强制只用短转述，也不要求一律脱敏**。
- 可以提交完整 MSA 专用 session，或逐段保留上下文连续的 user→assistant→tool→result 序列。禁止把“助手说用户做了什么”当作用户实际发言。每条引用必须指向真实原消息或对应 tool execution。
- 原记录可能来自 `.jsonl.zst`：Codex 在本机解码为**可阅读的 UTF-8 JSONL/Markdown 原文**再提交；**仅提交 .zst/.zip 压缩包不合格**，因为 GitHub 审查接口未必能读取二进制内容。
- 如果会话太大，按顺序拆分文本（建议单文件不超过 **200–500KB**），每个 chunk 头部/manifest 记录 `source_id`、原文件 SHA256、原 JSONL 行/消息 ordinal 范围、拆分后行数和 chunk SHA256；严格按源顺序，不改写/概述原始消息。遇到大段和 MSA 无关的输出可只选相关连续范围，但要显式标 `EXCERPT` 与排除区间。
- Stage F 的两行 NUL-only padding 不视作有效 JSON；manifest 标明跳过原因。提交的原始 user / tool 技术记录必须与私有源一致。可以为安全移除 credentials，但不要默默修改技术句子或运行结果；记录 `REDACTED_SECRET` 标记。
- 对最关键的学习事件，必须提供 **问题—当时回答—Codex 介入—改动—运行结果** 的上下文序列，而不只是最后一个正确答案。

### 2.3 工程运行/实验数字

- **W04**：R0–R8 + R4-pre 10 组关键原始 `config.json`/`run_manifest.json` 和足以复算的 `metrics.jsonl` 相关区间；R4/R5/R8 末 20k 窗口的计算步骤、行数、原值与新值、R3 seed(2026/2027) 判断、R8 两套 config SHA、R5 非安全停止/无 final 的原始记录。
- **W05**：S1 token effects/cohort/odd-flip，S2 Oracle/coverage/forced-local，S3 FULL/SPARSE endpoint 与 trajectory5。应给真实 aggregate JSON/必要 CSV 行级证据、计算脚本或可复算公式、每项分母。83,616 token 大表**不强制全上传**：若本轮结论可用原聚合和代表性原始输入核对则优先这些；若某结论必须全量重算，补完整文本数据或可下载的审查用切片索引，并明确 reviewer 不能独立完成哪一步。
- **W06**：dual-FF checkpoint hash/元信息、FF/SF/FS/SS/2 条 intervention 的 manifest、`schedule_analysis.json`、population 7×4 的 **28 份可读 JSON** 或逐个不丢信息的表格、FP32/BF16 口径、SIGILL 实际有没有失败的原记录、Gate 77-test 输出如存在才提交。
- **W09**：version/dirty diff/manifest 的真实可证范围；不能因为 Git SHA 可查就假设运行时 clean。所有原始表应可对应到源 hash 和本地提取报告。
- 运行日志很大时按 eval step/窗口提取相邻原行；标注为何足以支持聚合。不要把 1000 个完整训练 stdout 行伪造为一次新的测试。不从历史 Findings 倒填 raw 数据。**无原文则写缺口。**
- 如已有本地私有汇总（`W04_LOCAL_EVIDENCE.csv`、`W05_AGGREGATE_CHECKS.csv`、`W06_SCHEDULE_AND_POPULATION_AUDIT.csv` 等），直接提交原报告副本/完整可读 CSV（无需重复浓缩），并补必要 raw source。

### 2.4 按 Work 的可审查结论

在 `workstreams/` 为 W01–W09 提供“事实→机制解释→证据→未能证明”的独立层：

- W01：C02 broad restore 的 **mixed/hunk-level authorization**、C04 backward/LSE/axis、C05 Profiler 原会话依据。
- W02：C01–C03 Selection 合同、local/+inf/sentinel、用户与 Codex 代码归属，凡是 Stage F 有证据的尽量给原话/原 patch。
- W03：KL teacher 归属、两种 detach、C05 mode/状态、exact-resume；上传真实历史 focused/full pytest tool output **相关行+退出码**，包括一次失败和修正后的成功，不得仅写“40 dots PASS”。
- W04–W06：实验原 run 与日志 re-aggregation 的条件、数字、反例和完整限制，不混合不同 precision/denominator/horizon。
- W07：S01–S08 文档级学习与真实 session 可见性分离，S09 GPU evidence 不存在仍为未知/未完成。
- W08：52 个 session 的时间/Work 覆盖表、关键学习转折（learner 主动推理 vs 被提示后认同 vs Codex 代写）、未恢复的 GPT 网页记录缺口。
- W09：全局 source/run/checkpoint/patch provenance 与缺口等级。

## 3. 性能与可读性要求

GitHub 是本轮 **review 传输层**。因此文档与数据应让 GitHub connector 直接拉取：

- 首选 `.md`、`.txt`、`.jsonl`、`.json`、`.csv`；重要证据**不能只藏在 ZIP、ZST、PT 或 Git LFS 二进制里**。
- 每个主张配精确路径、相对链接、原文区间与 owner。大文件分块保留稳定顺序和 hash；提供 MANIFEST 解决跨块定位。
- 把重复的 session/原始 run 存一份，W01/W03/W08 通过 `source_id` 引用同一证据，不复制出不同版本。
- 允许技术原文、路径、姓名等正常工作上下文原样存在；不要为了“脱敏好看”删掉关键 user/tool 轮次、报错、axis、shape、改动边界。

## 4. 范围边界

本任务明确**允许**：将已授权的 **MSA 相关技术原文、必要会话 JSONL、结构化实验日志、run config/manifest、来源索引与技术分析**复制到本条私人知识分支（仅 `review_handoff/`），供 ChatGPT 完整审查。这里的原文交接，不应被原来的“仅能推脱敏摘要”阻止。

本任务仍然**不允许**：凭据/密钥入库、跨项目私人材料、用 force push、向 public 仓库镜像同步、重训/GPU/pytest、新训练数据修改、任意更改旧 code/tests/runs/checkpoint、本地历史记录原文件、W01–W09 或 W90 的已冻结内容。**ChatGPT 网页全量导出未提供，不要用本地 Codex sessions 冒充。**

如确实遇到一个包含无法安全分离凭据的大技术会话：只隔离秘密字段，保留其余有效技术原文并在 manifest 解释遗漏；不要直接删掉整个事件。

## 5. 提交流程与退出

1. 从 [PROGRESS.md](PROGRESS.md) 的 Stage F 结果及本地现有私有文件开始，不重做阶段提取。
2. 列清需要让 reviewer 读取的证据。先处理 W01/W03 原 session 与 C05 历史测试失败→修复链，其次 W04–W06 原 run 和 W09 catalog，最后跨 Work 汇总；可分批 commit/push，但最终 README 与索引必须一致。
3. 将原始或原文摘录的 MSA 技术资料复制到 `review_handoff/`，建立相对链接与 source lineage。若需转码/解压只在安全临时目录操作，不改原文件。
4. 在提交前确认 GitHub 仓库仍为 PRIVATE；执行 secrets scanning、文件列表/大小检查、source_id/sha/行数一致性检查。只 `git add docs/knowledge/local_extraction/review_handoff docs/knowledge/local_extraction/PROGRESS.md`。
5. 提交并普通 `git push origin knowledge/local-codex-extraction`，**禁止 force**。完成后在 `PROGRESS.md` 增补 Stage G 状态（历史 Stage 0–F 不改写）。
6. 报告最终远端 commit SHA、`review_handoff/README.md` 链接、原会话及 raw run 可读数、未提交的技术原始文件及原因、仍需 ChatGPT 判断的问题。状态设为 `AWAIT_CHATGPT_REVIEW` 然后停止。

**验收标准：我应能只凭 GitHub 上的这组可读原始技术证据，独立审查而不是重复转述 Codex 自检。**
