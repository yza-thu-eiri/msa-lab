# MSA Lab｜本地历史证据全面提取：Codex 总任务书 v1.0

**状态**：待在保存原始 MSA 工程和 Codex 会话的本地机器执行。此文是派工书，**不是**本地证据已被检查的报告。  
**对应仓库**：`yza-thu-eiri/msa-lab`  
**冻结学习来源参考**：`learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282`  
**执行方式**：一个 Codex 主任务统一盘点，分专题生成独立结果；不要并行让 7 个 agent 重复遍历同一 `runs/` 或 Codex sessions。  
**授权边界**：仅访问用户已经授权的 MSA 仓库、与其明确关联的本地运行归档、该项目 Codex 技术会话；ChatGPT 导出只有用户明确提供文件后才能读取筛选，不能自动索取或扫描整机其他私人数据。

## 0. 项目数量与去重规则

**7 个有明确本地补提需求的 workstream**：W01、W03、W04、W05、W06、W08、W09。W02 和 W07 无单独的 local-only 取证任务；与它们有关的旧实现、CUDA 学习会话或 GPU 实验来源由 W08/W09 按主题覆盖。

| ID | 任务对象 | 核心要找的“本地独有证据” | 主要结果消费者 | 优先级 |
|---|---|---|---|---|
| W09 | 跨阶段 run、源码、checkpoint、dirty patch 统一盘点 | 每个实验的真实路径、manifest/config、hash、log、patch 来源，供 W04/05/06 共用 | W04–W06、Gate | **P0，先做** |
| W04 | C06-B/B2.5 Router fitting R0–R8 | matched fixed32、训练池/验证池、KL 日志、R3 seed、R4-pre、R5 异常中止 | W04 | P1 |
| W05 | C06-C/D token→Oracle→forced-local→训练适应 | token cohorts、odd flips、support policy、oracle、stage100 与 trajectory5 分离 | W05 | P1 |
| W06 | C07 双层 MSA / Phase2 Gate | dual-FF anchor、四态与四路径、schedule、28/28 population、dtype、SIGILL 与 77 tests 来源 | W06 | P1 |
| W01 | P1 算法/Backward/Profiler 学习过程 | learner 原始 patch、shape/axis 错误与修正、真实 Profiler 日志/trace | W01 | P1 |
| W03 | P2-C04/C05 KL / FULL-SPARSE / resume | 两种 detach、KL reduction、训练状态、safe point、exact resume 与旧版本分歧的原始修订证据 | W03 | P1 |
| W08 | 本地 Codex 技术会话、学习事件与作者归属 | 从用户指令到 Codex 建议、实际改动、失败修复的可定位链；补 W02/W07 的行为证据 | W01–W07、W08 | P1，共用扫描 |

**另一个条件性项目：W08 的 ChatGPT 全量/归档对话**。它不是普通 Codex session；若用户没有主动提供账号导出的 MSA 相关 JSON/ZIP 或指定有权限的本地来源，只列 `BLOCKED_INPUT_NOT_PROVIDED`，不能宣称已读取 GPT 旧对话、不能把 GitHub 的复盘文件当成原始网页对话。

## 1. 操作安全合同：首先检查，再开始提取

1. 输出 `pwd`、`git status --porcelain=v1`、`git branch --show-current`、`git rev-parse HEAD`，识别原项目 clone 与有效 Git roots。当前工作树即使有未提交修改也**只读**。不得 `checkout/switch/reset/clean/stash/rebase/merge/pull/commit/push/gc`，不得改动原文档/代码/日志。
2. 用显式的 `allowed_roots` 白名单限制递归搜索，只搜索用户授权的 MSA 目录、MSA runs 专属备份目录及用户许可的 MSA Codex sessions。可以先检查 Codex 常见 session 存储位置是否存在，但**不对整个 home、WSL 其他用户、其他工作项目做递归扫描**。遇到路径不在白名单中，报告后跳过。
3. 允许读取 JSON/CSV/JSONL、Git 历史、文本日志，计算 SHA256，按已定义公式对**已实际读取的日志**做聚合；不训练、不调用 GPU、不运行 pytest、不 pip 安装、不下载训练数据。若确有必要，先列下一轮审批项。
4. 不加载 `.pt`/`.pth` 模型权重，不调用 `torch.load(..., weights_only=False)`，checkpoint 只允许文件存在性、大小、mtime、SHA256、相邻 manifest 元数据。**不得上传** checkpoint、完整 `metrics.jsonl`、token-level CSV、原始 session、私人聊天、密钥、私有语料。
5. 输出只写到**仓库外、非公开、用户允许的目录**，例如 `<authorized_parent>/msa_local_evidence_export_20261031/`。如果未指定安全的输出根目录且当前路径可能被 Git 自动同步，请先停止写入并请用户设置输出路径；不写到 `docs/knowledge/`。
6. 所有事实标来源：`TRACKED_GIT`、`DOCUMENT_REPORTED`、`OBSERVED_LOCAL`、`HASH_VERIFIED`、`RECOMPUTED_FROM_LOG`、`SESSION_VERBATIM`、`UNAVAILABLE`。`expected hash` 与 `actual hash` 分开；`NOT_FOUND_IN_SCANNED_ROOTS` 不等于全球永久丢失。
7. 将 `user/learner`、`assistant`、`Codex`、`Git commit author`、`actual patch author` 分开；不能由提交作者或代码通过自动认定学习者亲写了全部算法，更不能从当场理解推断隔周记忆稳定。

## 2. Phase A：只做一次全局 inventory（W09 为 authority）

### A1. 检查目录、run 身份和潜在备份

按已获授权的实际本地目录查找：

```text
evidence/profiler_traces/                   # P1 profiler JSON/trace；仅身份与出处
runs/c06_a_dense_until_stopped/            # C06-A Dense baseline；如本地存在
runs/c06_b2_*/                            # C06-B R0
runs/c06_b25_frozen_main_lr_sweep/        # R1–R8、R4-pre、函数审计
runs/c06_c_historical_paired_audit/       # C06-C token / policy / oracle
runs/c06_d_review_stage100/               # C06-D 两种训练分叉
runs/c06_d_review_trajectory5/            # C06-D 独立重跑的5-step轨迹
runs/c07_prepared/                        # C07 dual FF、intervention、schedule
runs/c07_population_interaction/          # C07 population 结果（如存在）
runs/c07_sigill_repro.*/                   # C07 中间失败证据（如存在）
```

上述名称来自历史报告，**不是已经确认在这台机器存在**。还应检查用户指定的 run archive/worktree 备份目录，而不是盲目全盘搜索。

对目录/文件形成统一 catalog：`workstream, logical_id, expected_path, actual_relative_path_or_alias, status, size, mtime, sha256_expected, sha256_actual, git_commit_reported, config_sha_actual, step_range, dtype/eval_contract, notes`。

### A2. 溯源与代码快照

- 区分 Git tracked source、ignored `runs/`、ignored checkpoint、dirty patch、Codex 的临时编辑和当时最终提交。
- 从 `run_manifest.json` 实际读到的 `git_commit`、runtime 信息和 `config.json` 的实际 bytes/hash 建立链接；**相同 commit 不表示旧实验工作区 clean**。
- 只读检查被授权 worktrees 的 `git log`、`git show`、reflog/stash **元数据**、存在的历史 patch 和 session 记录；恢复 patch 需有真实内容，不能靠合理猜测拼接。
- 历史关注的 source commits：`be0f2c8…`、`b8164e5…`、`2371cda`、`2f4f205` 等；以实际可解析的完整 SHA 为准。**不要把旧 Handoff 中“尚未 push”的时态覆盖成当前事实**。
- 预期 hash 中重点核验：dual-FF checkpoint `28d7bf4ed93eb2e5bf464f25a65d8a2a2bbd39d7efe03c2e96485c29376a7ac8`、population summary `50db4dccd9c7a39e49c0d60f3719a46ac60072b10237366772d4843bf556fdae`、schedule analysis `f79ba82945be7221103d411ad07d0e873142aea506fca286a7a99d8b9d6b9ddd`、C06 token-effect summary `2ed3e42b80a294212d49d788df6f680718664c98fbc7e640ec0cd2545d2489bc`。这些只是**历史 expected 值**。

### A3. 一次 session 扫描，多 workstream 复用

在获许可的 Codex 项目 session/archived session 中建立一个**最小索引**：会话 ID/可复查定位、mtime/时间范围、项目匹配理由、章节、是否可读、其包含 learner 指令/修正还是仅 AI 输出。特别核对 Windows/WSL/多个授权 clone 的边界；不自动访问私人对话、密钥或其他项目。

## 3. Phase B：实验专项对账（复用 A 的同一 catalog）

### B1. W04｜Router fitting R0–R8

- 检查 R0/R2 changing-batch、R1–R4 frozen/fixed32、R4-pre、R5 0.1× 不安全停止、R6 batch8、R7 seed3101、R8 rotating microbatch，逐一核 config、run manifest、metrics、checkpoint 身份。
- 对 R3/R4 比较**同一** 32×128 fixed pool；区分 train config seed 2026 与可能的 data-generator seed 2027（代码约定 `seed+1` 仅是解释，**R3 真实 config/generator state 必须实际核验**）。R4-pre 不当 formal；R6 8×128 不直接用自身 KL 与 32 条全池比较；R8 sampled group train KL 不冒充 full-pool KL。
- 若有日志，按同数据/step window/dtype/聚合规则重算末窗 KL/held-out；无文件则 `NOT_OBSERVED`。R5 末 checkpoint 不得补造。
- 输出：`W04_LOCAL_ARTIFACT_INVENTORY.md`、`W04_LOCAL_EVIDENCE.csv`、`W04_R3_SEED_AND_FAIRNESS_AUDIT.md`、`W04_CODEX_HANDOFF.md`。

### B2. W05｜C06-C/D 功能损失与适应

**S1：token effects**：`layer1_step50000_token_effects_summary.json`、token CSV、cohort summary/table/membership、odd_flip replay/casebook；核 83,616 sparse-active、4 cohorts（2021/112/1175/691）、3951 changed、30/28 odd flips；相异来源/分母不能混写。

**S2：selection/policy**：`oracle_selection`、`oracle_mismatch_replay`、`attention_block_morphology`、`attention_recency_ranking`、`forced_local_counterfactual`/`progression`；核 Coverage 0.957631/0.962351、forced/unforced NLL 1.656358/1.653112 等历史**报告值是否由实存日志支撑**；不要要求恢复已记录被删除的 SIGSEGV 不完整 CSV。

**S3：C06-D**：共同 step20k FULL anchor、Full/Sparse 100-step 两条训练和另一次 5-step 采样轨迹，核 `full_checkpoint_audit.json`、`sparse_checkpoint_audit.json`、`support_trajectory.json` 与 prelim/formal 标记；**不要把同一起点的不同 run 当作同一条轨迹**；保留 transient exit139 与正式隔离重跑的历史。

- 输出：`W05_LOCAL_SOURCE_AUDIT.md`，可附小型聚合 CSV。逐行标 S1/S2/S3、文件和 hash、来源报告值、实际抽取值、运行源码 dirty 状态。

### B3. W06｜C07 dual-MSA、schedule、population、Gate

- 审计 `runs/c07_prepared/checkpoint_step_20000_dual_ff.pt` 及 4-mode stage100、FF→SS / FF→SF→SS / FF→FS→SS 的来源和 intervention 记录；保留 checkpoint 源 state 与人为更改 `main_modes` 的区别。
- 查 `sequential_continuation_manifest.json`、`sequential_queue_status.json`、`postanalysis_queue_status.json`、`stage100_summary.json`、`schedule_analysis.json`；对照 SF→SS step20010、FS→SS step20100 fallback 的历史依据，和 20100 vs 20200 **不同 horizon** 的比较。
- 查 FP32 training-loop vs BF16 standalone 评价 code path、config 和日志证据；checkpoint tensors exact **不代表** eval dtype 一样。
- 查 7 checkpoints×4 batches=28/28 的人口审计（分母、success/failure、support churn、interaction/top-1）；SIGILL 中间状态与后续完成按时间线记录，不相互覆盖。
- Gate 77 tests 的原始 stdout/CI/log 若在允许目录内存在，核它们究竟来自哪一份代码；无日志时仅 `DOCUMENT_REPORTED`，本轮不运行测试。
- 输出：`W06_ARTIFACT_INVENTORY.md`、`W06_SCHEDULE_AND_POPULATION_AUDIT.csv`、`W06_HISTORY_CONVERSATION_RECOVERY.md`、`W06_CODEX_HANDOFF.md`。

## 4. Phase C：学员/工程变更真实历史（W01/W03/W08）

### C1. W01｜P1 学习与代码来源（2026-07-26 至 2026-09-05）

重点是**数学→Tensor→Code**的真实过程，不是重新讲 P1：

- C01–C03：GQA、causal support、shape 和 group 的历史困难是否真的低；定位用户亲自提出/修订的选择与代码。
- C04：`dV/dP/dS/dQ/dK`、同一个 K/V 位置跨 query/head 的梯度累加、`scatter_add`、重复 metadata、保存 LSE 与将 LSE 放入 loss 的两种情形；找第一处错误→最小修复→是否曾自己解释。
- C05：Profiler 的 schedule、`prof.step()`、Self CPU/CUDA、trace、`.item()`/同步和 CUDA Event；区分真实 trace 文件、文档报告与示例。
- 对照 P1 Retrospective、P1 C04/C05 Freeze、PyTorch Notes、reference source、benchmark 和当前仍可读的 Codex 会话。
- 输出到 `W01/`：`SOURCE_MANIFEST.md`、`LEARNING_EVENTS.md`、`REVIEW_IMPACT.md`、`GAPS.md`、`PUBLIC_SAFE_SUMMARY.md`。public-safe **仅是待用户批准的草稿**，不自动上传。

### C2. W03｜P2-C04/C05 实现与状态（2026-09-13 至 2026-09-20）

- 搜索 teacher `P.detach()` 与 `x_attn.detach()` 的实际讲解/patch、KL row/token reduction、GQA probability mean、fixed support 中 Index q/k 的梯度；区分用户做的设计与 Codex 产出的代码。
- FULL/SPARSE 从 `global_step`+`warmup_steps` 得到 mode 的最终合同，safe point checkpoint、optimizer/RNG/data cursor、在 FULL 中/切换点/SPARSE 中 exact resume；看**真实旧测试 stdout**是否保留，不把测试源文件存在说成旧运行日志存在。
- 旧课程 v1.5 曾提“checkpoint 保存 mode”，与最终 derived mode 不同。早期 `02_PHASE_PACKETS_P2.zip` 和旧 full course nested v1.5 **属于 2026-07 的课程方案档案**，不是 9 月 ChatGPT 对话；找不到改方案的原始解释就标 unknown。
- 输出到 `W03/`：`W03_LOCAL_SOURCE_INVENTORY.md`、`W03_LOCAL_LEARNER_PATCH_AUDIT.md`、`W03_LOCAL_EVIDENCE_GAPS.md`、`W03_LOCAL_EXTRACTION_QA.md`。

### C3. W08｜一次扫描贯穿 P1/P2/P3 的学习事件

- 按已读取的**真实本地 Codex 会话/patch/终端日志**建立事件：`user goal/constraint → Codex proposed action → actual edit/command → failure → correction → test/output`，事件必须有唯一可复查定位，并且对作者归属诚实。
- 附带覆盖 W02：P2-C01 BlockMax mask 顺序、C02 `+inf local` / stable tie / `Nb` sentinel / `-1`、C03 `Parameter` ownership / `block_ids` consumer / fixed-selection control 的真实用户修改与诊断。
- 附带覆盖 W07：P3 S01–S08 是否存在 Codex 技术练习、Learner 的真实代码修改；**S09/GPU C01 Gate 尚不能由课程讲义视作已完成**。如果现在没有 S09 实测文件，只报告没有在本次 roots 找到，不创建新实验。
- 单独标识 `SESSION_VERBATIM`、`GIT_DIFF`、`RUN_LOG`、`RETROSPECTIVE`、`UNKNOWN`，不得把 AI 的解释内容冒充用户原话；不能从学员的“懂了”推断延迟记忆。
- 输出到 `W08/`：`W08_LOCAL_CODEX_EVENT_SUPPLEMENT.md`，以及 `W08_LOCAL_SESSION_COVERAGE.md`（会话范围/可读性/分母）；与 W01/W03 重合时只留交叉引用，不复制大量事件内容。

## 5. Phase D：ChatGPT 原始对话，仅在用户提供数据时执行

**首先检查用户是否显式提供导出的 MSA 项目相关 JSON/ZIP，或者明确授权读取的路径。**若没有，创建 `W08/GPT_EXPORT_BLOCKER.md`，写 `BLOCKED_INPUT_NOT_PROVIDED`。Codex 本地 sessions 不等于 ChatGPT 对话，不得从项目课程文档还原成虚构逐字 transcript。

若用户**单独提供了** ChatGPT 数据导出，先在本地筛选本项目相关内容；不将完整私人聊天导出到项目目录或 GitHub。输出：

- `W08_GPT_CONVERSATION_MANIFEST.csv`：有真实字段才记录 conversation_id、标题、时间、message counts、archived flag；没有归档标记为 UNKNOWN。
- `W08_GPT_LEARNING_EVENT_LEDGER.csv`：按可定位消息还原学员独立作答、被提示后修正、助手代写输出的界限，链接到 W08 原 52 条候选事件；原文只在私有源中留存。
- `W08_GPT_COVERAGE_QA.md`：真实已筛选对话数/消息数/未覆盖或无法断定来源的条目；不伪造覆盖率。

## 6. 统一结果目录与质量标准

```text
<PRIVATE_OUTPUT_ROOT>/
  00_MASTER_SCAN_MANIFEST.md
  00_MASTER_SUMMARY.md
  00_CROSS_WORKSTREAM_INDEX.csv
  00_SOURCE_CONFLICTS_AND_LIMITATIONS.md
  00_EXTRACTION_QA.md
  W09/ W09_LOCAL_SCAN_MANIFEST.md, W09_ARTIFACT_CATALOG.csv,
       W09_PROVENANCE_GAPS.md, W09_METRIC_RECONCILIATION.csv,
       W09_CODEX_SESSION_TECHNICAL_INDEX.md, W09_BATCH_HANDOFF.md
  W04/ (4 outputs as in B1)
  W05/ W05_LOCAL_SOURCE_AUDIT.md
  W06/ (4 outputs as in B3)
  W01/ (5 outputs as in C1)
  W03/ (4 outputs as in C2)
  W08/ W08_LOCAL_CODEX_EVENT_SUPPLEMENT.md, W08_LOCAL_SESSION_COVERAGE.md,
       GPT_EXPORT_BLOCKER.md OR conditional GPT export outputs
```

跨 workstream 索引字段：`source_id, actual_alias, time_window, workstream_owners, consumers, extraction_method, evidence_level, local_output_ref, artifact_sha, learner_authorship_level, contradictions, followup_needed`。一份原始数据可以服务多个 consumer，但**只能计为一次 source observation**。

**最低 QA 规则**：

1. 每份报告至少列出检查过哪些 roots、命中数、读取数、未访问数、失败原因；不把不存在与无权限混为一类。
2. 对所有输出的数字、SHA、时间、step、路径检查可回到真实 source；抽查每个 WXX 至少 5 个高价值条目（不足 5 全查），跨 run 总体额外抽查至少 10 个指标/哈希。
3. 同一字段若文档历史报告与当前日志重算不一致，不静默修正原文：在 `00_SOURCE_CONFLICTS_AND_LIMITATIONS.md` 并列来源、版本、分母、dtype、aggregator、差异。
4. 逐条区分“资料中写过”“本机真的读到”“本机真的算过”“已复跑训练”；最后一项本轮应始终 `NO`。
5. 对私人会话只输出最小技术性摘录与定位，隐藏个人绝对目录、账号和凭证；**不推送任何原始文件**。
6. 若找不到数据，也必须保留失败的访问范围与证据等级，标记任务 `DONE_WITH_GAPS`，绝不能用原 GitHub 总结填充为独立实测。

## 7. 完成后给用户的简报格式

```text
MSA LOCAL EXTRACTION — FINAL HANDOFF
Roots examined: <names/aliases>
Repo HEAD and dirty-state: <...>
W09 catalog: observed / reported-only / inaccessible / missing
W04 R0–R8: <which runs genuinely observed> / seed & fairness checks
W05 S1/S2/S3: <genuine raw artifacts and recomputations>
W06 C07/Gate: <hash checks / population / precision / log availability>
W01 / W03: <learner-specific technical changes with provenance>
W08 local Codex: <session count, event count, provenance limits>
W08 ChatGPT export: PROVIDED_AND_PARSED | BLOCKED_INPUT_NOT_PROVIDED
Cross-workstream duplicates: <count / how deduplicated>
Contradictions / missing historical dirty patches: <summary>
Outputs: <private output directory>
Source content uploaded to GitHub: NO
Git branches/code/tests/runs changed: NO
STOP. Await user review; do not merge or claim knowledge acceptance.
```

## 8. 原始任务依据（可按需查阅，不要求重复扫描）

- [W09 统一入口](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w09-engineering-evidence/docs/knowledge/workstreams/W09/LOCAL_CODEX_EXTRACTION.md)
- [W09 资产与预期 SHA](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w09-engineering-evidence/docs/knowledge/workstreams/W09/ARTIFACT_INVENTORY.md)
- [W01 学习过程本地回收](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w01-phase1/docs/knowledge/workstreams/W01/CODEX_LOCAL_P1_EXTRACTION_TASK.md)
- [W03 C04/C05 本地回收](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w03-p2-training/docs/knowledge/workstreams/W03/LOCAL_CODEX_EXTRACTION_TASK.md)
- [W04 C06-B 本地补查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w04-p2-c06-fitting/docs/knowledge/workstreams/W04/LOCAL_EVIDENCE_FOLLOWUP.md)
- [W05 C06-C/D 本地补查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w05-p2-c06-function/docs/knowledge/workstreams/W05/LOCAL_CODEX_EXTRACTION_TASK.md)
- [W06 C07/Gate 本地补查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w06-p2-c07-gate/docs/knowledge/workstreams/W06/LOCAL_CODEX_FOLLOWUP.md)
- [W08 本地学习事件补查](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w08-gpt-dialogs/docs/knowledge/workstreams/W08/GAP_AND_CODEX_HANDOFF.md)
- [W08 GPT 聊天导出条件与局限](https://github.com/yza-thu-eiri/msa-lab/blob/knowledge/w08-gpt-dialogs/docs/knowledge/workstreams/W08/GPT_HISTORY_ACQUISITION.md)

**执行指令**：请严格按本任务书在授权的本地 MSA 范围做一次完整、可复核、去重的只读提取。优先保存真实 source provenance；所有 workstream 的专项报告都复用 W09 统一 catalog。不得改仓库、不得跑 GPU/训练/pytest、不得上传原始日志或私人会话。若某资料不可访问，请记录边界并继续其余模块；完成上述输出和 QA 后停止。