# W09 · LOCAL_CODEX_EXTRACTION：跨工作包一次性只读补提任务

> **状态：待用户统一交给本地 Codex，未执行。** 本任务负责统一查找 C06/C07/Gate/P1 的本地实验、Git 轨迹与允许的 Codex 技术会话证据。W04/W06 已有专项补提任务时，应**去重为同一次 inventory scan**，再用它们的具体检查表补充验收；W05 如果以后交任务也复用同一 inventory。不得将任何 raw 工件直接 push 到公共 GitHub。

## 0. 禁止越权和成功判据

- **只读原仓库**。先报告 `pwd`、`git status --porcelain=v1`、`git branch --show-current`、`git rev-parse HEAD`，确认是哪台机器/哪个 clone。**不执行** `git checkout/switch/reset/clean/rebase/merge/pull/commit/push`；不触发训练/pytest/GPU/queue；不删除或更名任何旧 runs。
- 原运行目录可能包含私有语料、个人聊天、文件路径、机器信息、token 细节、模型 checkpoint；只能输出**清洗后的元数据/摘要/小量技术原话定位**，不要拷贝全量原始 `metrics.jsonl`、`events`、checkpoint、完整 session 到公共仓库。
- `torch.load(weights_only=False)` 等反序列化对未可信 checkpoint 有代码执行风险。本任务不加载历史 checkpoint 权重；仅记录路径、大小、SHA256、周边 manifest 描述。任何更深入检查须另获用户批准。
- 如果本地目录/用户授权未提供，写 `not_accessible`；扫描不到写 `not_found_in_examined_roots`；绝不从 Findings 复制数值冒充 `recomputed`。
- **完成标准**：即使未发现任何 run，也交齐明确的覆盖范围/执行命令/异常与缺口，输出文档，**STOP**。

## 1. 一次仓库与本地磁盘只读 inventory

确认原 MSA Git clone、可能的 worktrees、归档根目录。仅在用户授权的 MSA 专用根目录内扫描；**不全盘递归搜索、不遍历企业项目/私人目录**。分组汇总（文件数、大小、mtime、manifest 可读性、原始路径及脱敏 alias、hash 校验）：

| 工作包 | 优先根目录 | 最低覆盖 |
|---|---|---|
| W04 | `runs/c06_b2_*`、`runs/c06_b25_frozen_main_lr_sweep/` | R0–R8、R4-pre、固定训练数据/不同 LR、non-safe R5 |
| W05 | `runs/c06_c_historical_paired_audit/`、`runs/c06_d_review_stage100/`、`runs/c06_d_review_trajectory5/` | token effects/cohorts/odd flips、oracle/support policy、C06-D switch |
| W06 | `runs/c07_prepared/`、`runs/c07_population_interaction/`、`runs/c07_sigill_repro.*/` | 双层 anchor、4-mode/4-path trajectories、schedule/queue、7×4 population |
| P1/P2 | `evidence/profiler_traces/`、项目文档中其他明确的本地证据目录 | 保存的 trace 与 P1 GPU 基础事实（不重跑 benchmark） |

先读每个 run 的 `config.json`、`run_manifest.json`、`metrics.jsonl` 的**结构与总行数/step 范围**，再根据专项任务的字段要求抽取。对每条记录保存 `evidence_status`：
- `tracked_git`：冻结 Git tree 中实际存在的源码/配置；
- `reported_only`：仅文档宣称的本地资产；
- `observed_local`：本轮只读确实发现了原文件并有大小/摘要；
- `verified_hash`：本轮真实算得 SHA256 且与源记录匹配；
- `recomputed_from_log`：根据实际日志按照文档定义重新聚合（**不是训练复跑**）；
- `unavailable`：未获权限/扫描范围不覆盖/未找到，写具体原因。

产物统一使用 **非公开** 本地目录，例如 `w09_evidence_out/`；只能在该目录创建新的脱敏文本和 CSV。

## 2. 关键 source/provenance 核对

1. 记录每个 run 的 `manifest.git_commit`、真实 `config.json` SHA256、command、Python/Torch/CUDA、start/stop/global_step、run directory 与 checkpoint 数量；配置文件及日志**有实际读到才标 observed**。
2. 与历史固定源 commit `be0f2c8...` 及 `be81a97`、`2371cda`、`2f4f205`、`b8164e5...` 的代码树建立版本对应；不要因 commit hash 相同就推断运行时 worktree clean。GitHub 现已确认 `2371cda` 和 `2f4f205` 可以远端读取，**不用重复证明它们现在是否被 push**。
3. 在当前 clone / 已授权的 worktree 与相关 reflog、`git stash list`、用户允许访问的 Codex 技术 session / terminal 记录中，尝试寻找当时的 **dirty diff、文件快照、patch、提交树**；结果分级为 `actual_patch_recovered / plausible_history / unrecoverable_from_examined_sources`。不要把推测上的改动补写为历史事实。
4. 对历史明确的 SHA256（Gate 4 条和 Playbook 中相应 run config hashes）由 `sha256sum` 或 Python hashlib **在本地实际读取文件后**校验；记录 match/mismatch 和实际路径，文件缺失不写验证通过。
5. 识别 R5 `0.1×` decay 的异常停机：历史末见 step291740，但没有确认 final checkpoint。保留 periodic 最后 step290000 的说法为 `document-reported`，不可生成虚构 `checkpoint_final`。
6. 版本和时态要明确：Gate Handoff 10月29日“local closure not pushed”不是最新事实；CURRENT_STATE 10月30日已经记载 remote push，且 GitHub 当前能读取 commit。**不要用旧文本推断现在仍有待 push 的源码**。

## 3. 专项重算只在日志确实恢复后进行

- **W04**：遵照原 [W04 Codex 提取任务] 的 R0–R8 fixed32/held-out KL、run config seed vs data generator seed、R3/R4 matched fair control、R4-pre 单列、R5 非安全停止。相同 train pool / eval dtype / step window 才能横比，不随机挑最优窗口。
- **W05**：按原 Playbook C06-C/D 的 group/denominator/precision 列明 CSV/JSON 的归属；如 W05 以后另给单独的只读脚本需求，汇总而不重复查找同一路径。
- **W06**：按原 [W06 Codex 补提任务] 的 anchor SHA、step20010/20100/20200、intervention exact-state、FP32/BF16 不可混排、population 28/28、SIGILL 后恢复时序。既有 SHA256 为**expected**，不是当前已通过。
- **P1/P2**：可以恢复 profiler trace 文件身份/原测量环境；无需重新跑 benchmark，也无需用 trace 代替 CUDA Event latency。
- 每个运行结论写 `claim_id / metric / source_value / observed_value / aggregation / denominator / precision / horizon / artifact_sha / evidence_status / contradiction`；没有可用日志就留空 `observed_value`。

## 4. Codex 会话与真实工程学习轨迹（次优先级）

只在已授权的本地 Codex session 存储、已知 MSA 工作目录、项目记录中筛查；例如实际安装目录与环境可查，不假定 `~/.codex/sessions` 必然存在或完整。仅提取可引用的技术事件：**任务目标→用户约束/设计纠正→改动/命令→失败→修正→测试结果/停机**。

会话原文与个人信息、私有路径、其它项目内容必须隔离；公开输出只保留技术性最小摘录及本地 source locator/哈希。AI 长篇解释不能冒充 learner 无提示回答；未经实际取到 Codex session，不要给出“个人已掌握”评价。

## 5. 最终仅交六份统一脱敏产物

1. `W09_LOCAL_SCAN_MANIFEST.md`：环境、授权扫描根、实际命令、每个根的可读覆盖、异常。
2. `W09_ARTIFACT_CATALOG.csv`：`workstream,logical_id,artifact_alias,evidence_status,source_report_ref,actual_relpath,size_bytes,sha256_expected,sha256_actual,git_commit,config_hash,notes`。
3. `W09_PROVENANCE_GAPS.md`：run ↔ config ↔ source ↔ git patch 完整程度；区分已远端保存与旧 dirty state 不可完全恢复。
4. `W09_METRIC_RECONCILIATION.csv`：各报告主张与本地日志重算的对照，缺失字段留空，不编数字。
5. `W09_CODEX_SESSION_TECHNICAL_INDEX.md`：获授权范围内会话最小事件、历史纠错线索与未找回项。
6. `W09_BATCH_HANDOFF.md`：对 W04/W05/W06 各输出一份**可直接复制引用的局部结果索引**，标 `complete/partial/unavailable` 和需用户审批的下一步。

## 6. 与已存在任务书去重

- W04/W06 已有细节补提任务，此文件是**统一入口 + source provenance 判别标准**，不是再让 Codex 做两轮扫描。
- W09 先做一次 inventory，W04/W06 专项复核读取同一 catalog 和 raw 数据，不互相覆盖 CSV 的 owner。
- W08 负责完整 GPT 对话真实性；W09 **仅索引本地 Codex 技术会话与工程改动证据**，不能越界导出私人聊天。

**停机条件**：六份文件写到用户指定的非公开目录后报告发现、可用范围、真实缺口，停止，不自动上传、训练、修改课程、合并任何分支。任何希望启用 GPU/读取 raw checkpoint 权重/大规模外传的后续工作需要用户明确授权。

## 7. 统一执行与专项交付的正式衔接（第二阶段增补）

本轮迭代将此前的“六份统一产物”明确为 **W09 总账**，它们**不能自动替代** W04/W06 已约定的四份专项报告。执行时采用一遍只读扫描、一次 catalog 整理，然后在同一批任务中按原 WID 派生：

| 层级 | 必须实际产出 | 不应重复的工作 |
|---|---|---|
| **W09 总账** | 第 5 节六文件；所有扫描范围、artifact 原始来源、配置、哈希和缺口只有一份 canonical record | 不把同一个文件登记成 W04/W06 各自不同的“独立发现” |
| **W04 视图** | `W04_LOCAL_ARTIFACT_INVENTORY.md`、`W04_LOCAL_EVIDENCE.csv`、`W04_R3_SEED_AND_FAIRNESS_AUDIT.md`、`W04_CODEX_HANDOFF.md` | 只按 W04 合同做 R0–R8、matched pool、seed、R5 限定，不重新递归扫描 |
| **W06 视图** | `W06_ARTIFACT_INVENTORY.md`、`W06_SCHEDULE_AND_POPULATION_AUDIT.csv`、`W06_HISTORY_CONVERSATION_RECOVERY.md`、`W06_CODEX_HANDOFF.md` | 只按 W06 合同做 anchor、horizon、dtype、28/28、会话定位，不重新递归扫描 |
| **W05** | 先预留从同一 catalog 导出的 C06-C/D 证据索引；待 W05 独立派工卡确定具体专项产物 | 不擅自写成已完成或编造尚未授权的结果 |

**总账与工作包视图共享同一 artifact identifier**，建议使用 `run_alias + relative_path + actual_sha256_or_unknown`。找不到工件时不能伪造一个 SHA。专项文件只引用 W09 catalog 的 key、补充领域评价方法和差异；遇到不同解释，保留冲突，不覆盖总账或历史源文。

### 用多个正交字段替代含混的单一 status

若写成 `evidence_status=verified_hash`，可能掩盖该文件是不是可公开 source、其统计是否重算、其运行时源码是否已恢复。导出的 CSV 可保留兼容总字段，但需要独立列出：

```text
availability: tracked_remote | observed_local | reported_only |
              not_found_in_examined_roots | inaccessible
actual_sha256: <computed string or blank>
expected_sha256: <historical string or blank>
hash_comparison: matched | mismatched | no_expected | not_checked
metric_recalculation: yes | no | not_applicable
runtime_source_snapshot: clean_proven | patch_recovered |
                         partial | unknown
```

`clean_proven` 只能在**历史运行时**有来源证据时使用；当前 `git status` clean 不代表过去运行时 clean。`not_found_in_examined_roots` 必须绑定脱敏后的 `examined_root_alias` 和扫描规则，不能说“全部设备没有”。只读脚本不能借导出便利把原文件包含的秘密或数据片段复制到输出目录。

### 执行阶段与验收检查

1. **Inventory**：根目录/权限/文件身份/实际读取/哈希。每个进程检查日志记录执行过的具体只读命令和是否有失败。
2. **Join audit**：把报告中的 claim ID 与 run_alias/config_sha/source_commit/eval contract 关联。缺失关联明确列 `unknown`。
3. **Domain reconciliation**：按 W04/W06 原任务规定的相同 window、denominator、precision、horizon 才重算；W05 暂先资产索引。
4. **Delivery QA**：核对所有交付 CSV 的列名/重复 key/引用存在性、每个 missing 事件的扫描范围，确认 **没有训练、pytest、GPU replay、checkpoint 反序列化和公开 push**。

最终交接按 `W09 总账 → W04/W05/W06 专项视图 → 用户验收` 组织，**不是**六份文件强行取代其它工作包的已约定交付。若本地权限不足，依然生成字段完整且值为 `unknown` 的模板、附解释，不能假装已完成领域审计。
