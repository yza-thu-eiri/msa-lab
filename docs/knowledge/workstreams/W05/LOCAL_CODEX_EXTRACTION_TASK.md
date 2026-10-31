# W05 · 本地 Codex 延后补查任务（只读，C06-C 阶段 1）

> 可与 W03、其它 worker 的本地 Codex 任务合并执行。**目前只确认原仓库文档把这些结果指向本地 runs，并不认为数据已经丢失。** 当前整理分支仅需记录来源可用性，不重新训练、不改变成果判定。

## 背景与目标

固定 source `learn/phase3@be0f2c8df17592b4a000fc71f8e7c85b79a5c282` 的 `docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md` 附录 C 记载：`runs/c06_c_historical_paired_audit/` 存有对 layer1 step50k、83,616 active token 的 fixed-checkpoint 审计数据。但 run manifest 所记历史 base commit `b8164e5b25fd4f407e934bfb2068c6a141eeb887` 存在未保存完整 dirty patch。先检查**是否可读及是否与历史报告一致**，不要自造缺失的源码。

## 只读查找清单（按优先级）

1. `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects_summary.json`
2. `runs/c06_c_historical_paired_audit/layer1_step50000_token_effects.csv` （只查行列数、hash；**不导出所有 token 行**）
3. `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_summary.json`
4. `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_table.csv`
5. `runs/c06_c_historical_paired_audit/layer1_step50000_token_cohort_membership.csv`
6. `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.json`
7. `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_replay.csv`
8. `runs/c06_c_historical_paired_audit/layer1_step50000_odd_flip_casebook.md` （只看存在性/结构，不粘贴大量原文）
9. 上述产物的 `run_manifest.json`、`config.json`、生成脚本和当时的 `git status`/源码快照（若存有）。

## 执行规范

- 首先报告当前机器、仓库绝对路径、实际分支/commit，当前 worktree 是否 dirty；**绝不重置、清理、切换/覆盖原训练工作区**。
- 对每份文件标记 `observed/existing`、`missing`、`inaccessible`；记录相对路径、大小、SHA-256、可辨认的 config/model/step/dtype/hash。
- 对 summary JSON 只读读取字段名和 aggregate，核对 83,616 / 4 cohort counts 2,021/112/1,175/691 / 30+28 odd / 3,951 changed / source mean mass loss 4.24%。**字段不一致先核原始 schema，不强行补成一致。**
- 历史错误脚本第一次运行失败后重跑成功的事实独立标识；不得把未保存完整 patch 的 base commit 说成 byte-exact 重建。
- 不运行 GPU、不自动 pip install、不修改源码、checkpoint、日志，不把完整 token 数据、私密语料或大文件发往公开仓库。

## 小型交付

生成 `W05_S1_LOCAL_ARTIFACT_AUDIT.md`（存于**你获授权的本地私有工作位置**）：

| path | status | size/hash | comparable summary | discrepancies | reproduction limitation |
|---|---|---|---|---|---|

另附 `historical_code_patch=known/unknown/lost` 和 `material_access_scope`。只提交脱敏元数据到用户认可的共享位置，**不要自行合并任何知识分支**。此任务属于补全历史来源，不是 W05-S1 文档一致性验收的前置条件。

## W05-S2 / S3：追加只读清单

原 S1 清单继续有效，以下是**对 W05 全包的补充**，不要把它们拆成两次重复的完整扫描。只读检查本地可访问性并输出 small aggregate，禁止重跑训练和导出大文件。

### S2：Oracle / policy 原始产物

位置：`runs/c06_c_historical_paired_audit/`

- `layer1_step50000_oracle_selection.json` 与 `layer1_step50000_oracle_selection_by_token.csv`
- `layer1_step50000_oracle_mismatch_replay.json` 与 `layer1_step50000_oracle_mismatch_replay.csv`
- `layer1_step50000_attention_block_morphology.json`、`_by_group_row.csv`（文件名以完整原前缀为准）
- `layer1_step50000_attention_recency_ranking.json`、`_by_group_row.csv`
- `layer1_step50000_forced_local_counterfactual.json`、`layer1_step50000_forced_local_counterfactual_progression.json`
- 只保留 formal changed group / affected token / progression 的实际 row CSV；历史 source 报告首轮 full-row CSV 在 SIGSEGV 后不完整并已删除，**不应要求找回或重新使用那份文件**。

应能对照的历史摘要：nonlocal exact match 94.449%；Coverage 0.957631/0.962351；42+16 odd support match/mismatch；offset0 FULL teacher local peak/total top2 66.475%/57.262%；forced/unforced NTP 1.656358/1.653112。每个指标保留适用粒度（token vs group），不只检查近似数值。

### S3：共同状态训练分叉、终点与 5-step 轨迹

- C06-D step-20k FULL source checkpoint 及其历史记录的 SHA-256（若当前机器可访问）、显式 SPARSE intervention checkpoint / manifest（禁止修改普通 resume config）。
- `runs/c06_d_review_stage100/full_checkpoint_audit.json`
- `runs/c06_d_review_stage100/sparse_checkpoint_audit.json`
- `runs/c06_d_review_trajectory5/support_trajectory.json` 及其正式/ `*_preliminary` 版本标识。
- 如果存在，读取各 branch config、manifest、source/endpoint SHA 与 metrics JSONL 的**字段和少量必要 aggregate**；检查 stage100 训练 100步和 trajectory 从 step20k 重新100步是不同运行，不要混淆两套 endpoint churn。
- 历史 Progress 明确记录两个累计统计补丁后出现的 transient native exit139、第三次无 writer 隔离重跑成功；按阶段保存状态，不推断全部原始文件可靠或全部不可靠。

### 跨 S1–S3 的最小统一交付

在用户许可的本地目录汇总为 `W05_LOCAL_SOURCE_AUDIT.md`：`stage | expected_path | actually_observed | size/hash | config/step/dtype | source-report discrepancy | can_reproduce | missing_dirty_patch`。

报告遵循 **report-only / no public raw artifact**：GitHub 未跟踪 ≠ 本地不存在。若完整运行期源码 dirty patch 事实上无法恢复，标 `byte_exact_reproduction=not_established`；无法访问某条本地路径只标 `inaccessible`，不能声称本地数据已丢失。不要因此启动新 GPU 实验、修历史脚本或合并知识分支。
